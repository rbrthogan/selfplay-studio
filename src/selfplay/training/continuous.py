from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import re
import time
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from selfplay.config import ExperimentConfig, load_experiment_config_from_mapping
from selfplay.core.types import TrainingExample
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import ActorSearch
from selfplay.training.buffer import ReplayBuffer, ReplayGame, ReplayReserve
from selfplay.training.checkpoints import load_checkpoint, save_checkpoint, update_latest_alias
from selfplay.training.pipeline import AlphaZeroPipeline, ReplayCaptureConfig
from selfplay.utils.worker_lifetime import start_control_manager, watch_learner

_ITERATION_PATTERN = re.compile(r"(?:^|_)iter_(\d+)", re.IGNORECASE)


def _resolve_checkpoint_iteration(path: Path) -> int | None:
    if path.name == "bootstrap.pt":
        return 0
    match = _ITERATION_PATTERN.search(path.stem)
    if not match:
        return None
    return int(match.group(1))


def _worker_payload(
    config: ExperimentConfig,
    self_play_device: torch.device,
    evaluation_device: torch.device,
) -> dict[str, Any]:
    # Resolve "auto" once in the parent. Workers keep their own learner on CPU,
    # so re-resolving there would lose the selected GPU or autotuned placement.
    payload = asdict(config)
    payload["self_play"]["device"] = str(self_play_device)
    payload["evaluation"]["device"] = str(evaluation_device)
    return payload


def _worker_config(
    config_payload: dict[str, Any],
    *,
    suffix: str,
    evaluation_enabled: bool,
) -> ExperimentConfig:
    config = load_experiment_config_from_mapping(config_payload)
    config.training.mode = "synchronous"
    config.training.device = "cpu"
    # Keep learner state on CPU inside worker sidecars, but preserve the configured
    # inference devices so self-play and evaluation can target remote GPUs.
    config.self_play.device = str(config.self_play.device)
    config.evaluation.device = str(config.evaluation.device)
    config.evaluation.mode = "sync"
    config.evaluation.enabled = evaluation_enabled
    config.self_play.keep_game_records = False
    config.self_play.record_root_visits = False
    config.self_play.game_record_budget = 0
    config.evaluation.keep_game_records = False
    config.evaluation.record_root_visits = False
    config.evaluation.game_record_budget = 0
    config.logging.tensorboard = False
    config.logging.root_dir = str(Path(config.logging.root_dir) / ".continuous" / suffix)
    config.logging.checkpoint_dir = str(
        Path(config.logging.checkpoint_dir) / ".continuous" / suffix
    )
    return config


def _resolve_wall_clock_evaluation_request(
    *,
    elapsed_seconds: float,
    next_deadline_seconds: float,
    interval_seconds: float,
    requested_iteration: int,
    completed_iteration: int,
) -> tuple[bool, float]:
    if interval_seconds <= 0.0 or elapsed_seconds < next_deadline_seconds:
        return False, next_deadline_seconds

    advanced_deadline = next_deadline_seconds
    while elapsed_seconds >= advanced_deadline:
        advanced_deadline += interval_seconds

    request_in_flight = int(requested_iteration) > int(completed_iteration)
    return not request_in_flight, advanced_deadline


def _configure_inference_process_threads(device: torch.device) -> None:
    if device.type != "cpu":
        return
    torch.set_num_threads(1)
    with suppress(RuntimeError):
        torch.set_num_interop_threads(1)


def _checkpoint_history(run_dir: Path) -> list[tuple[int, Path]]:
    history: dict[int, Path] = {}
    bootstrap_path = run_dir / "bootstrap.pt"
    if bootstrap_path.exists():
        history[0] = bootstrap_path
    for path in sorted((run_dir / "checkpoints").glob("*.pt")):
        iteration = _resolve_checkpoint_iteration(path)
        if iteration is None:
            continue
        history[iteration] = path
    return sorted(history.items())


def _resume_slots(state, replay: ReplayBuffer, iteration: int) -> dict[int, int]:
    """Restart at the next accepted local index only when reusing the same seed stream."""
    if "actor_slots" in state:
        return {
            int(slot): int(offset)
            for slot, (source, offset) in state["actor_slots"].items()
            if source == iteration
        }

    # Legacy checkpoints only retained the game index with each replay example.
    offsets: dict[int, int] = {}
    for previous in replay.games():
        if not previous.examples:
            continue
        info = previous.examples[0].metadata
        if info.get("self_play_iteration") == iteration and "game_index" in info:
            slot, index = divmod(int(info["game_index"]), 1_000_000)
            offsets[slot] = max(offsets.get(slot, 0), index + 1)
    return offsets


def _policy_simulations(start):
    """Choose the depth once per new self-play snapshot, including actor startup."""
    if start is None:
        return None
    elapsed = time.monotonic() - start
    return 32 if elapsed < 72 else 64 if elapsed < 144 else None


def _batched_actor(
    harness: AlphaZeroPipeline,
    control: Any,
    result_queue: Any,
    first_slot: int,
    width: int,
    observer: Any,
) -> None:
    """Keep independent games in flight, reusing a frozen policy until each ends.

    Slots use the serial actors' seed streams. A newly published policy applies
    only to replacement games. Older snapshots leave memory with their last game.
    """
    device = harness.self_play_device
    replay = ReplayCaptureConfig(enabled=False, record_root_visits=False, budget=0)
    # Each version keeps its own weights, frontier, GPU buffers and caches.
    # Dict insertion order gives each snapshot a bounded round-robin turn.
    active: dict[int, ActorSearch] = {}
    overlap = device.type == "mps" and os.environ.get("SELFPLAY_OVERLAP") != "0"
    options = control.get("search_options", {})
    wider = width == 64 and options.get("window") == 64 and device.type == "mps"
    offsets = control.get("slot_offsets", {})
    indices = [offsets.get(first_slot + i, 0) for i in range(width)]
    begin_game = getattr(observer, "begin_game", None)
    games: dict[int, Any] = {}
    metadata = {}
    last_version = -1
    newest = None
    while not control.get("stop", False):
        if len(games) < width:
            snapshot = control.copy()
            version = int(snapshot["policy_version"])
            iteration = int(snapshot["policy_iteration"])
            if newest is None or version != last_version:
                try:
                    load_checkpoint(
                        snapshot["policy_checkpoint"], harness.model, map_location="cpu"
                    )
                except FileNotFoundError:
                    if control["policy_version"] != version:
                        continue
                    raise
                model = harness.model.frozen_snapshot(device)
                evaluator = TorchPolicyValueEvaluator(harness.game, model, device)
                newest = ActorSearch(
                    evaluator,
                    32 if wider else width,
                    overlap=wider and overlap,
                    adaptive=not wider and options.get("adaptive", False),
                    simulations=_policy_simulations(options.get("early_start")),
                )
                last_version = version
            active[version] = newest
            for slot in range(width):
                if slot in games:
                    continue
                index = (first_slot + slot) * 1_000_000 + indices[slot]
                indices[slot] += 1
                metadata[slot] = (iteration, index, time.perf_counter())
                seed = harness._self_play_seed(iteration, index)
                if slot == 0 and begin_game is not None:
                    begin_game(iteration, version, seed)
                steps = harness.self_play_steps(
                    iteration,
                    index,
                    newest.evaluator,
                    replay,
                    seed,
                    harness.game,
                )
                games[slot] = steps
                newest.add(slot, next(steps))

        version = next(iter(active))
        group = active.pop(version)
        # Revisit control after at most eight logical batches. A Metal batch
        # may be submitted in two parts, both drained before returning here.
        limit = group.batch.calls + 8 - group.prefetched
        group.prefetched = 0
        # Only the newest policy can gain slots if this turn finishes a game.
        # When its next neighbour is older, the neighbour can safely precompute.
        peer = next(iter(active.values()), None) if overlap else None
        if peer is newest:
            peer = None
        midpoint = group.batch.calls + 4
        for _ in range(8):  # Also bound runs consisting entirely of cache hits.
            if not group.moves or group.batch.calls >= limit:
                break
            if peer is None:
                ready = group.advance(limit - group.batch.calls)
            else:
                # A pair costs two batches. Keep the existing eight-call
                # stop bound without changing the order of game notifications.
                if group.batch.calls < midpoint < limit:
                    ready = group.advance_pair(midpoint - group.batch.calls, peer)
                    if group.batch.calls == midpoint:
                        if control.get("stop", False):
                            return
                        if not ready:
                            ready = group.advance_pair(limit - midpoint, peer)
                else:
                    ready = group.advance_pair(limit - group.batch.calls, peer)
            for slot, (move, result) in ready.items():
                iteration, index, started = metadata[slot]
                if observer is not None and slot == 0:
                    observer(index, move, result)
                try:
                    step = games[slot].send(result)
                except StopIteration as finished:
                    outcome = finished.value
                    del games[slot], metadata[slot]
                    result_queue.put(
                        {
                            "actor_id": first_slot + slot,
                            "policy_version": version,
                            "source_iteration": iteration,
                            "completed_at": time.time(),
                            "elapsed_seconds": time.perf_counter() - started,
                            "game_index": index,
                            "search_backend": group.batch.backend,
                            "value_for_player_zero": outcome.value_for_player_zero,
                            "move_count": outcome.move_count,
                            "policy_entropies": outcome.policy_entropies,
                            "truncated": outcome.truncated,
                            "examples": outcome.examples,
                        }
                    )
                else:
                    group.add(slot, step)
            if len(games) < width:
                break  # Only completed slots can adopt the newly published model.
        if group.moves:
            active[version] = group


def _continuous_actor_main(
    config_payload: dict[str, Any],
    control: Any,
    result_queue: Any,
    actor_id: int,
    observer: Any = None,
) -> None:
    try:
        _run_actor(config_payload, control, result_queue, actor_id, observer)
    except BaseException as exc:
        # The learner can observe process exit before draining the result queue.
        # Publish synchronously as well, including errors during actor setup.
        detail = str(exc) or type(exc).__name__
        memory_failure = isinstance(exc, (MemoryError, torch.OutOfMemoryError))
        if memory_failure and "out of memory" not in detail.lower():
            detail = f"Out of memory. {detail}"
        with suppress(Exception):
            message = f"Continuous self-play actor {actor_id} failed: {detail}"
            control.setdefault("actor_error", message)
        with suppress(Exception):
            result_queue.put({"kind": "actor_error", "actor_id": actor_id, "error": detail})
        raise


def _run_actor(
    config_payload: dict[str, Any],
    control: Any,
    result_queue: Any,
    actor_id: int,
    observer: Any,
) -> None:
    watch_learner()
    config = _worker_config(
        config_payload,
        suffix=f"actor-{actor_id}",
        evaluation_enabled=False,
    )
    harness = AlphaZeroPipeline(config, defer_trainer=True)
    harness.logger.close()
    evaluator: Any = None
    loaded_version = -1
    source_iteration = 0
    game_index = control.get("slot_offsets", {}).get(actor_id, 0)
    replay_config = ReplayCaptureConfig(enabled=False, record_root_visits=False, budget=0)
    device = harness.self_play_device
    _configure_inference_process_threads(device)
    try:
        width = int(config.self_play.inference_batch_size)
        # A large design can cap Studio at one active game. Use the same
        # observable search path even for a single frozen slot.
        if width > 1 or observer is not None:
            _batched_actor(
                harness,
                control,
                result_queue,
                actor_id,
                min(width, int(config.self_play.workers) - actor_id),
                observer,
            )
            return
        while not bool(control.get("stop", False)):
            target_version = int(control.get("policy_version", 0))
            if evaluator is None or target_version != loaded_version:
                if evaluator is not None:
                    evaluator.close()
                checkpoint_path = str(control.get("policy_checkpoint", ""))
                if not checkpoint_path:
                    time.sleep(0.05)
                    continue
                load_checkpoint(checkpoint_path, harness.model, map_location=device)
                search_model = harness._prepare_inference_model(harness.model, device)
                assert search_model is not None
                evaluator = harness._make_policy_value_evaluator(
                    harness.game,
                    search_model,
                    device,
                    1,
                )
                loaded_version = target_version
                source_iteration = int(control.get("policy_iteration", 0))

            global_game_index = (actor_id * 1_000_000) + game_index
            started = time.perf_counter()
            result = harness._play_self_play_game(
                source_iteration,
                global_game_index,
                evaluator,
                replay_config,
                harness._self_play_seed(source_iteration, global_game_index),
            )
            result_queue.put(
                {
                    "actor_id": actor_id,
                    "policy_version": loaded_version,
                    "source_iteration": source_iteration,
                    "completed_at": time.time(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "game_index": global_game_index,
                    "value_for_player_zero": result.value_for_player_zero,
                    "move_count": result.move_count,
                    "policy_entropies": result.policy_entropies,
                    "truncated": result.truncated,
                    "examples": result.examples,
                }
            )
            game_index += 1
    finally:
        if evaluator is not None:
            evaluator.close()
        harness.logger.close()


def _continuous_evaluation_main(
    config_payload: dict[str, Any],
    request_state: Any,
    result_queue: Any,
    run_dir: str,
) -> None:
    watch_learner()
    config = _worker_config(
        config_payload,
        suffix="evaluation-sidecar",
        evaluation_enabled=True,
    )
    harness = AlphaZeroPipeline(config, defer_trainer=True)
    harness.logger.close()
    _configure_inference_process_threads(harness.evaluation_device)
    try:
        while not bool(request_state.get("stop", False)):
            requested_iteration = int(request_state.get("requested_iteration", 0))
            completed_iteration = int(request_state.get("last_completed_iteration", 0))
            checkpoint_path = str(request_state.get("checkpoint_path", ""))
            if requested_iteration <= completed_iteration or not checkpoint_path:
                time.sleep(0.1)
                continue
            force_full_monitor = bool(request_state.get("force_full_monitor", False))

            started = time.perf_counter()
            run_root = Path(run_dir)
            harness._iteration_checkpoint_history = _checkpoint_history(run_root)
            harness._bootstrap_inference_model = None
            bootstrap_path = run_root / "bootstrap.pt"
            if harness.config.evaluation.compare_with_bootstrap and bootstrap_path.exists():
                harness._bootstrap_inference_model = harness._load_inference_model_from_checkpoint(
                    bootstrap_path,
                    harness.evaluation_device,
                )
            load_checkpoint(checkpoint_path, harness.model, map_location=harness.device)
            metrics = harness._run_evaluation(
                requested_iteration,
                None,
                force_all_monitors=force_full_monitor,
            )
            result_queue.put(
                {
                    "iteration": requested_iteration,
                    "metrics": metrics,
                    "seconds": time.perf_counter() - started,
                    "force_full_monitor": force_full_monitor,
                }
            )
            request_state["last_completed_iteration"] = requested_iteration
    except BaseException as exc:
        with suppress(BaseException):
            result_queue.put({"error": str(exc)})
        raise
    finally:
        harness.logger.close()


def _stop_worker(process: mp.Process | None) -> None:
    # If spawn itself failed, join() would mask the error and skip manager cleanup.
    if process is None or process.pid is None:
        return
    process.join(timeout=2.0)
    if process.is_alive():
        process.terminate()
        process.join(timeout=2.0)


class ContinuousAlphaZeroPipeline(AlphaZeroPipeline):
    replay_reserve: ReplayReserve | None = None
    on_iteration: Any = None
    collection_metrics: Any = None
    actor_observer: Any = None
    actor_search_options: dict | None = None
    # Studio keeps actor and lag files private and trims their names independently.
    share_actor_references = False
    _actor_slots: dict[int, tuple[int, int]] | None = None
    stop_requested: Any = None
    on_collection_end: Any = None
    # Studio can charge model construction and worker startup to its chunk.
    chunk_start_counter: float | None = None

    def _replay_buffer_max_passes_per_game(self) -> float:
        return float(self.config.training.max_replay_passes_per_game)

    def _effective_evaluation_mode(self) -> str:
        if not self.config.evaluation.enabled:
            return "sync"
        if self.config.evaluation.managed_externally:
            return "external_watch"
        return "async_sidecar"

    def _validate_continuous_configuration(self) -> None:
        if self.config.training.mode != "continuous":
            raise ValueError("Continuous pipeline requires training.mode = 'continuous'.")
        if self.config.training.max_replay_passes_per_game < 0:
            raise ValueError("training.max_replay_passes_per_game must be >= 0.")
        if self.config.training.actor_sync_interval < 1:
            raise ValueError("training.actor_sync_interval must be >= 1.")
        if self.config.training.replay_warmup_examples < 0:
            raise ValueError("training.replay_warmup_examples must be >= 0.")
        if self.config.training.iterations < 1:
            raise ValueError("training.iterations must be >= 1.")
        if self.config.self_play.workers < 1:
            raise ValueError("self_play.workers must be >= 1.")
        capacity = self.replay_buffer.capacity
        if self._replay_warmup_examples() > capacity:
            raise ValueError("Replay warmup exceeds replay buffer capacity.")
        # Each retained game may round its sample budget up to an integer.
        passes = self.replay_buffer.max_replay_passes_per_game
        if self.config.training.batch_size > capacity * max(1, math.ceil(passes)):
            raise ValueError("Replay buffer capacity cannot supply even one training batch.")
        weights = self._replay_sampling_weights()
        if weights and not any(weight > 0 for weight in weights.values()):
            raise ValueError("At least one replay sampling weight must be positive.")

    def _replay_warmup_examples(self) -> int:
        if self.config.training.replay_warmup_examples > 0:
            return int(self.config.training.replay_warmup_examples)
        target = int(self.config.training.batch_size) * self._configured_training_steps()
        passes = self.replay_buffer.max_replay_passes_per_game
        if target > self.replay_buffer.capacity and passes > 1:
            # When the raw default cannot fit, warm up enough positions for
            # the full requested work at the existing per-game replay limit.
            return math.ceil(target / passes)
        return target

    def _configured_training_steps(self) -> int:
        return int(self.config.training.steps_per_epoch) * int(
            self.config.training.epochs_per_iteration
        )

    def _evaluation_wall_clock_interval_seconds(self) -> float:
        minutes = float(self.config.evaluation.wall_clock_interval_minutes)
        if minutes <= 0.0:
            return 0.0
        return minutes * 60.0

    def _available_training_steps(self) -> int:
        batch_size = max(1, int(self.config.training.batch_size))
        remaining_budget = self.replay_buffer.remaining_sample_budget(
            self._replay_sampling_weights(), reserve=self.replay_reserve
        )
        return int(remaining_budget // float(batch_size))

    def _continuous_state(
        self,
        *,
        next_game_id: int,
        policy_version: int,
        latest_evaluated_iteration: int,
    ) -> dict[str, Any]:
        return {
            "actor_slots": dict(self._actor_slots or {}),
            "next_game_id": int(next_game_id),
            "policy_version": int(policy_version),
            "latest_evaluated_iteration": int(latest_evaluated_iteration),
        }

    def _actor_snapshot_path(self, policy_version: int, iteration: int) -> Path:
        actor_dir = self.logger.paths.run_dir / "actor_checkpoints"
        actor_dir.mkdir(parents=True, exist_ok=True)
        return actor_dir / (
            f"{self.config.experiment_name}_actor_v{policy_version:03d}_iter_{iteration:03d}.pt"
        )

    def _queue_depth(self, queue_obj: Any) -> float:
        try:
            return float(queue_obj.qsize())
        except (AttributeError, NotImplementedError):
            return 0.0

    def _publish_actor_snapshot(
        self,
        *,
        iteration: int,
        policy_version: int,
        next_game_id: int,
        latest_evaluated_iteration: int,
    ) -> Path:
        actor_path = self._actor_snapshot_path(policy_version, iteration)
        save_checkpoint(
            actor_path,
            self.model,
            self.config,
            iteration=iteration,
            metadata=self._checkpoint_metadata(
                {
                    "checkpoint_kind": "actor",
                    "published_iteration": iteration,
                    "policy_version": policy_version,
                    "continuous": self._continuous_state(
                        next_game_id=next_game_id,
                        policy_version=policy_version,
                        latest_evaluated_iteration=latest_evaluated_iteration,
                    ),
                }
            ),
        )
        return actor_path

    def _annotate_examples(
        self,
        examples: list[TrainingExample],
        *,
        game_id: int,
        policy_version: int,
        completed_at: float,
        move_count: int,
    ) -> tuple[TrainingExample, ...]:
        annotated: list[TrainingExample] = []
        for example in examples:
            metadata = dict(example.metadata)
            metadata.update(
                {
                    "game_id": game_id,
                    "policy_version": policy_version,
                    "completed_at": completed_at,
                    "move_count": move_count,
                }
            )
            annotated.append(
                TrainingExample(
                    state_tensor=example.state_tensor,
                    policy_target=example.policy_target,
                    value_target=example.value_target,
                    player=example.player,
                    action_mask=example.action_mask,
                    metadata=metadata,
                )
            )
        return tuple(annotated)

    def _drain_actor_results(
        self,
        result_queue: Any,
        *,
        next_game_id: int,
        block: bool = False,
        timeout: float = 0.0,
        deadline: float | None = None,
    ) -> tuple[list[dict[str, Any]], float, int]:
        drained: list[dict[str, Any]] = []
        waited = 0.0
        first = True
        while deadline is None or time.perf_counter() < deadline:
            try:
                if first and block:
                    wait_started = time.perf_counter()
                    payload = result_queue.get(timeout=timeout)
                    waited += time.perf_counter() - wait_started
                else:
                    payload = result_queue.get_nowait()
            except queue.Empty:
                if first and block:
                    waited += time.perf_counter() - wait_started
                break
            first = False
            if payload.get("kind") == "actor_error":
                raise RuntimeError(
                    f"Continuous self-play actor {payload.get('actor_id')} "
                    f"failed: {payload.get('error')}"
                )
            examples = self._annotate_examples(
                payload["examples"],
                game_id=next_game_id,
                policy_version=int(payload["policy_version"]),
                completed_at=float(payload["completed_at"]),
                move_count=int(payload["move_count"]),
            )
            replay_game = ReplayGame(
                game_id=next_game_id,
                policy_version=int(payload["policy_version"]),
                completed_at=float(payload["completed_at"]),
                example_count=len(examples),
                move_count=int(payload["move_count"]),
                outcome_kind=ReplayBuffer._outcome_kind(examples[-1]) if examples else "draw",
                examples=examples,
            )
            self.replay_buffer.extend_games([replay_game])
            if "actor_id" in payload:
                # Record only games the learner accepted. A cancelled slot can
                # retry its uncommitted seed, even after replay evicts old games.
                if self._actor_slots is None:
                    self._actor_slots = {}
                slot = int(payload["actor_id"])
                offset = int(payload["game_index"]) - slot * 1_000_000 + 1
                self._actor_slots[slot] = int(payload["source_iteration"]), offset
            payload["examples"] = examples
            payload["assigned_game_id"] = next_game_id
            drained.append(payload)
            next_game_id += 1
        return drained, waited, next_game_id

    def _summarize_actor_results(self, results: list[dict[str, Any]]) -> dict[str, float]:
        if not results:
            return {
                "games": 0.0,
                "examples": 0.0,
                "avg_length": 0.0,
                "draws": 0.0,
                "player_0_wins": 0.0,
                "player_1_wins": 0.0,
                "truncated_games": 0.0,
                "draw_rate": 0.0,
                "decisive_rate": 0.0,
                "player_0_win_rate": 0.0,
                "player_1_win_rate": 0.0,
                "truncated_rate": 0.0,
                "avg_policy_entropy": 0.0,
                "buffer_size": float(len(self.replay_buffer)),
                "workers_used": float(self.config.self_play.workers),
            }

        outcomes = [float(result["value_for_player_zero"]) for result in results]
        lengths = [int(result["move_count"]) for result in results]
        entropies = [float(entropy) for result in results for entropy in result["policy_entropies"]]
        true_draws = sum(
            1
            for result in results
            if not bool(result["truncated"]) and float(result["value_for_player_zero"]) == 0.0
        )
        truncated_games = sum(1 for result in results if bool(result["truncated"]))
        total = len(results)
        # A frozen policy can fall back independently of the final evaluation.
        # Count its backend at game completion, never infer it from the device.
        backends = {}
        for result in results:
            if backend := result.get("search_backend"):
                key = "games_finished_" + backend.lower().replace(" ", "_")
                backends[key] = backends.get(key, 0.0) + 1.0
        return {
            "games": float(total),
            **backends,
            "examples": float(sum(len(result["examples"]) for result in results)),
            "avg_length": float(sum(lengths) / max(1, total)),
            "draws": float(true_draws),
            "player_0_wins": float(sum(1 for value in outcomes if value > 0.0)),
            "player_1_wins": float(sum(1 for value in outcomes if value < 0.0)),
            "truncated_games": float(truncated_games),
            "draw_rate": float(true_draws) / float(max(1, total)),
            "decisive_rate": float(sum(1 for value in outcomes if value != 0.0))
            / float(max(1, total)),
            "player_0_win_rate": float(sum(1 for value in outcomes if value > 0.0))
            / float(max(1, total)),
            "player_1_win_rate": float(sum(1 for value in outcomes if value < 0.0))
            / float(max(1, total)),
            "truncated_rate": float(truncated_games) / float(max(1, total)),
            "avg_policy_entropy": float(sum(entropies) / len(entropies)) if entropies else 0.0,
            "buffer_size": float(len(self.replay_buffer)),
            "workers_used": float(self.config.self_play.workers),
        }

    def _drain_evaluation_results(
        self, result_queue: Any
    ) -> tuple[list[dict[str, Any]], int, float]:
        results: list[dict[str, Any]] = []
        latest_iteration = 0
        total_seconds = 0.0
        while True:
            try:
                payload = result_queue.get_nowait()
            except queue.Empty:
                break
            if payload.get("error"):
                raise RuntimeError(f"Continuous evaluation sidecar failed: {payload['error']}")
            results.append(payload)
            latest_iteration = max(latest_iteration, int(payload["iteration"]))
            total_seconds += float(payload.get("seconds", 0.0))
        return results, latest_iteration, total_seconds

    def _wait_for_training_readiness(
        self,
        actor_results: Any,
        actor_processes: list[mp.Process],
        *,
        next_game_id: int,
        warmup_examples: int,
        minimum_training_steps: int,
        actor_control: Any = None,
        deadline: float | None = None,
    ) -> tuple[list[dict[str, Any]], float, int]:
        drained: list[dict[str, Any]] = []
        waited = 0.0
        while (
            len(self.replay_buffer) < warmup_examples
            or self._available_training_steps() < minimum_training_steps
        ):
            if self.stop_requested is not None and self.stop_requested():
                break
            timeout = 0.25
            if deadline is not None:
                timeout = min(timeout, deadline - time.perf_counter())
                if timeout <= 0:
                    break
            self._ensure_processes_alive(actor_processes, "self-play actor", actor_control)
            batch, batch_waited, next_game_id = self._drain_actor_results(
                actor_results,
                next_game_id=next_game_id,
                block=True,
                timeout=timeout,
                deadline=deadline,
            )
            drained.extend(batch)
            waited += batch_waited
        return drained, waited, next_game_id

    def _ensure_processes_alive(
        self, processes: list[mp.Process], label: str, actor_control: Any = None
    ) -> None:
        for process in processes:
            if process.exitcode not in (None, 0):
                if actor_control is not None and (detail := actor_control.get("actor_error")):
                    raise RuntimeError(detail)
                raise RuntimeError(f"{label} process exited with code {process.exitcode}")

    def run(
        self,
        initial_checkpoint: str | Path | None = None,
        transfer_checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        latest_resume_checkpoint = self.logger.paths.global_checkpoint_dir / "latest.pt"
        bootstrap_checkpoint = self.logger.paths.run_dir / "bootstrap.pt"
        created_at = datetime.now().astimezone().isoformat()
        resume_iteration = 0
        transfer_summary: Any = None
        policy_version = 0
        latest_evaluated_iteration = 0
        next_game_id = self.replay_buffer.next_game_id()
        offsets: dict[int, int] = {}
        if initial_checkpoint is not None and transfer_checkpoint is not None:
            raise ValueError("Specify only one of initial_checkpoint or transfer_checkpoint.")
        if transfer_checkpoint is not None:
            transfer_summary = self._transfer_checkpoint(transfer_checkpoint)
            self._configure_transfer_depth_warmup(transfer_summary)
            self._apply_transfer_depth_warmup(iteration=0)
        elif initial_checkpoint is not None:
            checkpoint = self.load_weights(initial_checkpoint)
            resume_iteration = int(checkpoint.get("iteration", 0))
            self._restore_transfer_depth_warmup(checkpoint)
            self._apply_transfer_depth_warmup(iteration=resume_iteration)
            continuous_state = (checkpoint.get("metadata") or {}).get("continuous") or {}
            offsets = _resume_slots(continuous_state, self.replay_buffer, resume_iteration)
            next_game_id = int(
                continuous_state.get("next_game_id", self.replay_buffer.next_game_id())
            )
            policy_version = int(continuous_state.get("policy_version", 0))
            latest_evaluated_iteration = int(continuous_state.get("latest_evaluated_iteration", 0))
            del checkpoint  # Allow eviction of resumed replay examples during this chunk.

        self._actor_slots = {i: (resume_iteration, n) for i, n in offsets.items()}
        # Loaded games keep their IDs. Reusing an ID would overwrite an
        # inherited sample budget and charge two different games to one key.
        next_game_id = max(next_game_id, self.replay_buffer.next_game_id())
        self._validate_evaluation_configuration()
        self._validate_continuous_configuration()

        optimizer = (
            self.torch_trainer.optimizer if self.config.training.backend == "torch" else None
        )
        save_checkpoint(
            bootstrap_checkpoint,
            self.model,
            self.config,
            iteration=resume_iteration,
            optimizer=optimizer,
            replay_buffer=self.replay_buffer,
            metadata=self._checkpoint_metadata(
                {
                    "bootstrap": True,
                    "source_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
                    "resume_iteration": resume_iteration,
                    "continuous": self._continuous_state(
                        next_game_id=next_game_id,
                        policy_version=policy_version,
                        latest_evaluated_iteration=latest_evaluated_iteration,
                    ),
                }
            ),
        )
        update_latest_alias(bootstrap_checkpoint, latest_resume_checkpoint)
        latest_checkpoint = bootstrap_checkpoint
        latest_snapshot_iteration = resume_iteration
        self._iteration_checkpoint_history = [(resume_iteration, bootstrap_checkpoint)]

        actor_checkpoint = self._publish_actor_snapshot(
            iteration=resume_iteration,
            policy_version=policy_version,
            next_game_id=next_game_id,
            latest_evaluated_iteration=latest_evaluated_iteration,
        )
        wall_clock_limit_seconds = self._training_wall_clock_limit_seconds()
        wall_clock_interval_seconds = self._evaluation_wall_clock_interval_seconds()
        next_wall_clock_evaluation_seconds = (
            wall_clock_interval_seconds if wall_clock_interval_seconds > 0.0 else math.inf
        )

        training_mode = self.config.training.mode
        evaluation_mode = self._effective_evaluation_mode()
        replay_metadata = self.replay_buffer.replay_metadata()
        replay_warmup_examples = self._replay_warmup_examples()
        self.logger.write_manifest(
            {
                "run_id": self.logger.paths.run_dir.name,
                "experiment_name": self.config.experiment_name,
                "game": self.config.game,
                "agent_family": "alphazero",
                "status": "running",
                "created_at": created_at,
                "device": str(self.device),
                "self_play_device": str(self.self_play_device),
                "evaluation_device": str(self.evaluation_device),
                "run_dir": str(self.logger.paths.run_dir),
                "run_checkpoint_dir": str(self.logger.paths.run_checkpoint_dir),
                "global_checkpoint_dir": str(self.logger.paths.global_checkpoint_dir),
                "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
                "transfer_checkpoint": str(transfer_checkpoint) if transfer_checkpoint else None,
                "bootstrap_checkpoint": str(bootstrap_checkpoint),
                "latest_checkpoint": str(latest_checkpoint),
                "latest_global_checkpoint": str(latest_resume_checkpoint),
                "latest_actor_checkpoint": str(actor_checkpoint),
                "latest_iteration": resume_iteration,
                "latest_snapshot_iteration": latest_snapshot_iteration,
                "latest_evaluated_iteration": latest_evaluated_iteration,
                "current_policy_version": policy_version,
                "training_wall_clock_limit_minutes": float(
                    self.config.training.wall_clock_limit_minutes
                ),
                "training_mode": training_mode,
                "evaluation_mode": evaluation_mode,
                "evaluation_enabled": self.config.evaluation.enabled,
                "evaluation_baselines": {
                    "reference_bot": (
                        None
                        if self.reference_bot is None
                        else {
                            "id": self.reference_bot.bot_id,
                            "name": self.reference_bot.display_name,
                        }
                    ),
                    "random": bool(self.config.evaluation.compare_with_random),
                    "bootstrap": bool(self.config.evaluation.compare_with_bootstrap),
                    "checkpoint_lags": list(self.config.evaluation.compare_with_checkpoint_lags),
                },
                "self_play_training_overlap_requested": False,
                "self_play_training_overlap_enabled": False,
                "inference_device_selection": self.inference_device_selection,
                "transfer_summary": None
                if transfer_summary is None
                else {
                    "source_iteration": transfer_summary.source_iteration,
                    "source_blocks": transfer_summary.source_blocks,
                    "target_blocks": transfer_summary.target_blocks,
                    "source_channels": transfer_summary.source_channels,
                    "target_channels": transfer_summary.target_channels,
                    "replay_examples": transfer_summary.replay_examples,
                    "added_block_indices": list(transfer_summary.added_block_indices),
                },
                "transfer_depth_warmup": self._transfer_depth_warmup_manifest(),
                "replay_games": int(replay_metadata["replay_game_count"]),
                "replay_examples": int(replay_metadata["replay_example_count"]),
                "actor_sync_interval": int(self.config.training.actor_sync_interval),
                "replay_warmup_examples": int(replay_warmup_examples),
                "replay_reserve": asdict(self.replay_reserve) if self.replay_reserve else None,
                "max_replay_passes_per_game": float(
                    self.config.training.max_replay_passes_per_game
                ),
                "sidecar_status": {
                    "running": False,
                    "requested_iteration": resume_iteration,
                    "latest_completed_iteration": latest_evaluated_iteration,
                    "wall_clock_interval_minutes": float(
                        self.config.evaluation.wall_clock_interval_minutes
                    ),
                },
                "config": asdict(self.config),
            }
        )

        ctx = mp.get_context("spawn")
        manager = start_control_manager(ctx)
        actor_control = manager.dict(
            {
                "stop": False,
                "policy_version": int(policy_version),
                "policy_iteration": int(resume_iteration),
                "slot_offsets": offsets,
                "search_options": self.actor_search_options or {},
                "policy_checkpoint": str(actor_checkpoint),
            }
        )
        actor_results = ctx.Queue(maxsize=max(8, int(self.config.self_play.workers) * 2))
        eval_request = manager.dict(
            {
                "stop": False,
                "requested_iteration": int(latest_evaluated_iteration),
                "last_completed_iteration": int(latest_evaluated_iteration),
                "checkpoint_path": "",
                "force_full_monitor": False,
            }
        )
        eval_results = ctx.Queue(maxsize=8)
        run_started = self.chunk_start_counter
        if run_started is None:
            run_started = time.perf_counter()
        deadline = run_started + wall_clock_limit_seconds if wall_clock_limit_seconds > 0 else None

        actor_width = max(1, int(self.config.self_play.inference_batch_size))
        worker_payload = _worker_payload(self.config, self.self_play_device, self.evaluation_device)
        actor_processes = [
            ctx.Process(
                target=_continuous_actor_main,
                args=(
                    worker_payload,
                    actor_control,
                    actor_results,
                    actor_id,
                    self.actor_observer if actor_id == 0 else None,
                ),
            )
            for actor_id in range(0, int(self.config.self_play.workers), actor_width)
        ]
        evaluation_process: mp.Process | None = None
        if self.config.evaluation.enabled and not self.config.evaluation.managed_externally:
            evaluation_process = ctx.Process(
                target=_continuous_evaluation_main,
                args=(worker_payload, eval_request, eval_results, str(self.logger.paths.run_dir)),
            )

        try:
            stop_reason = "iteration_limit"
            last_iteration = resume_iteration
            saved_resume_checkpoint = True  # Bootstrap is already a complete resume checkpoint.
            if (
                self.chunk_start_counter is not None
                and deadline is not None
                and time.perf_counter() >= deadline
            ):
                actor_processes = []
                evaluation_process = None
            for process in actor_processes:
                process.start()
            if evaluation_process is not None:
                evaluation_process.start()

            for iteration in range(resume_iteration + 1, self.config.training.iterations + 1):
                self._ensure_processes_alive(actor_processes, "self-play actor", actor_control)
                if evaluation_process is not None:
                    self._ensure_processes_alive([evaluation_process], "evaluation sidecar")

                iteration_started = time.perf_counter()
                evaluation_rows, drained_eval_iteration, evaluation_logged_seconds = (
                    self._drain_evaluation_results(eval_results)
                )
                for payload in evaluation_rows:
                    self.logger.log_metrics(
                        "evaluation", int(payload["iteration"]), payload["metrics"]
                    )
                latest_evaluated_iteration = max(latest_evaluated_iteration, drained_eval_iteration)

                # Standalone smoke runs historically guarantee one update.
                # An externally timed chunk can stop at its bootstrap instead.
                wait_deadline = deadline
                if self.chunk_start_counter is None and last_iteration == resume_iteration:
                    wait_deadline = None
                self_play_results, learner_idle_seconds, next_game_id = (
                    self._wait_for_training_readiness(
                        actor_results,
                        actor_processes,
                        next_game_id=next_game_id,
                        warmup_examples=replay_warmup_examples,
                        minimum_training_steps=1,
                        actor_control=actor_control,
                        deadline=wait_deadline,
                    )
                )
                more_results, _, next_game_id = self._drain_actor_results(
                    actor_results,
                    next_game_id=next_game_id,
                    deadline=wait_deadline,
                )
                self_play_results.extend(more_results)
                cancelled = self.stop_requested is not None and self.stop_requested()
                if cancelled or (
                    wait_deadline is not None and time.perf_counter() >= wait_deadline
                ):
                    if self.on_collection_end is not None:
                        self.on_collection_end(len(self_play_results), learner_idle_seconds)
                    if self_play_results:
                        # Keep completed games even if too few for the next update.
                        saved_resume_checkpoint = False
                        if last_iteration == resume_iteration:
                            self_play_metrics = self._summarize_actor_results(self_play_results)
                            training_metrics = {}
                    stop_reason = "requested_stop" if cancelled else "wall_clock_limit"
                    break

                self._apply_transfer_depth_warmup(iteration=iteration)
                requested_training_steps = self._configured_training_steps()
                executed_training_steps = min(
                    requested_training_steps,
                    self._available_training_steps(),
                )
                training_started = time.perf_counter()
                training_metrics = self._train_iteration(steps_override=executed_training_steps)
                training_seconds = time.perf_counter() - training_started

                post_train_results, _, next_game_id = self._drain_actor_results(
                    actor_results,
                    next_game_id=next_game_id,
                )
                self_play_results.extend(post_train_results)
                # Compare to the latest *published* weights before this update's
                # publication. Wider actor batches can improve throughput at the
                # cost of more policy versions passing during each game.
                policy_lags = [
                    policy_version - result["policy_version"] for result in self_play_results
                ]
                self_play_metrics = self._summarize_actor_results(self_play_results)
                self.logger.log_metrics("self_play", iteration, self_play_metrics)
                self.logger.log_metrics("training", iteration, training_metrics)

                checkpoint_started = time.perf_counter()
                saved_reference_snapshot = False
                saved_resume_checkpoint = False
                evaluation_requested = False
                forced_wall_clock_evaluation = False
                snapshot_checkpoint_path: Path | None = None
                actor_sync_due = (
                    iteration % int(self.config.training.actor_sync_interval) == 0
                    or iteration == self.config.training.iterations
                )
                iteration_evaluation_due = (
                    evaluation_process is not None
                    and self._should_run_evaluation_matches(iteration)
                )
                elapsed_seconds = time.perf_counter() - run_started
                wall_clock_evaluation_due = False
                if evaluation_process is not None:
                    wall_clock_evaluation_due, next_wall_clock_evaluation_seconds = (
                        _resolve_wall_clock_evaluation_request(
                            elapsed_seconds=elapsed_seconds,
                            next_deadline_seconds=next_wall_clock_evaluation_seconds,
                            interval_seconds=wall_clock_interval_seconds,
                            requested_iteration=int(eval_request.get("requested_iteration", 0)),
                            completed_iteration=int(
                                eval_request.get("last_completed_iteration", 0)
                            ),
                        )
                    )
                evaluation_due = iteration_evaluation_due or wall_clock_evaluation_due

                reference_due = evaluation_due or self._should_save_reference_snapshot(iteration)
                shared = self.share_actor_references and actor_sync_due and reference_due
                if actor_sync_due:
                    policy_version += 1
                if actor_sync_due and not shared:
                    actor_checkpoint = self._publish_actor_snapshot(
                        iteration=iteration,
                        policy_version=policy_version,
                        next_game_id=next_game_id,
                        latest_evaluated_iteration=latest_evaluated_iteration,
                    )
                    actor_control.update(
                        policy_version=int(policy_version),
                        policy_iteration=int(iteration),
                        policy_checkpoint=str(actor_checkpoint),
                    )

                if reference_due:
                    snapshot_checkpoint_path = self._reference_snapshot_path(iteration)
                    save_checkpoint(
                        snapshot_checkpoint_path,
                        self.model,
                        self.config,
                        iteration=iteration,
                        metadata=self._checkpoint_metadata(
                            {
                                "checkpoint_kind": "reference",
                                **(
                                    {
                                        "published_iteration": iteration,
                                        "policy_version": policy_version,
                                    }
                                    if shared
                                    else {}
                                ),
                                "self_play_metrics": self_play_metrics,
                                "training_metrics": training_metrics,
                                "continuous": self._continuous_state(
                                    next_game_id=next_game_id,
                                    policy_version=policy_version,
                                    latest_evaluated_iteration=latest_evaluated_iteration,
                                ),
                            }
                        ),
                    )
                    if shared:
                        # Both consumers need these exact weights. Atomic hard-link publication
                        # (copy fallback) keeps both lifetimes and leaves resume saves separate.
                        actor_checkpoint = self._actor_snapshot_path(policy_version, iteration)
                        update_latest_alias(snapshot_checkpoint_path, actor_checkpoint)
                        actor_control.update(
                            policy_version=int(policy_version),
                            policy_iteration=int(iteration),
                            policy_checkpoint=str(actor_checkpoint),
                        )
                    self._record_iteration_checkpoint(iteration, snapshot_checkpoint_path)
                    latest_checkpoint = snapshot_checkpoint_path
                    latest_snapshot_iteration = iteration
                    saved_reference_snapshot = True

                if self._should_save_resume_checkpoint(iteration):
                    resume_checkpoint_path = self._resume_checkpoint_path(iteration)
                    save_checkpoint(
                        resume_checkpoint_path,
                        self.model,
                        self.config,
                        iteration=iteration,
                        optimizer=optimizer,
                        replay_buffer=self.replay_buffer,
                        metadata=self._checkpoint_metadata(
                            {
                                "checkpoint_kind": "resume",
                                "self_play_metrics": self_play_metrics,
                                "training_metrics": training_metrics,
                                "continuous": self._continuous_state(
                                    next_game_id=next_game_id,
                                    policy_version=policy_version,
                                    latest_evaluated_iteration=latest_evaluated_iteration,
                                ),
                            }
                        ),
                    )
                    update_latest_alias(resume_checkpoint_path, latest_resume_checkpoint)
                    saved_resume_checkpoint = True

                if evaluation_process is not None and evaluation_due:
                    if snapshot_checkpoint_path is None:
                        snapshot_checkpoint_path = self._reference_snapshot_path(iteration)
                        save_checkpoint(
                            snapshot_checkpoint_path,
                            self.model,
                            self.config,
                            iteration=iteration,
                            metadata=self._checkpoint_metadata(
                                {
                                    "checkpoint_kind": "reference",
                                    "self_play_metrics": self_play_metrics,
                                    "training_metrics": training_metrics,
                                    "continuous": self._continuous_state(
                                        next_game_id=next_game_id,
                                        policy_version=policy_version,
                                        latest_evaluated_iteration=latest_evaluated_iteration,
                                    ),
                                }
                            ),
                        )
                        self._record_iteration_checkpoint(iteration, snapshot_checkpoint_path)
                        latest_checkpoint = snapshot_checkpoint_path
                        latest_snapshot_iteration = iteration
                        saved_reference_snapshot = True
                    eval_request["requested_iteration"] = int(iteration)
                    eval_request["checkpoint_path"] = str(snapshot_checkpoint_path)
                    eval_request["force_full_monitor"] = bool(wall_clock_evaluation_due)
                    evaluation_requested = True
                    forced_wall_clock_evaluation = wall_clock_evaluation_due

                checkpoint_seconds = time.perf_counter() - checkpoint_started
                last_iteration = iteration

                evaluation_rows, drained_eval_iteration, extra_eval_seconds = (
                    self._drain_evaluation_results(eval_results)
                )
                evaluation_logged_seconds += extra_eval_seconds
                for payload in evaluation_rows:
                    self.logger.log_metrics(
                        "evaluation", int(payload["iteration"]), payload["metrics"]
                    )
                latest_evaluated_iteration = max(latest_evaluated_iteration, drained_eval_iteration)

                replay_metadata = self.replay_buffer.replay_metadata()
                step_examples_added = float(
                    sum(len(result["examples"]) for result in self_play_results)
                )
                step_games_completed = float(len(self_play_results))
                timing_metrics = self._build_iteration_timing_metrics(
                    self_play_metrics=self_play_metrics,
                    training_metrics=training_metrics,
                    self_play_seconds=float(
                        sum(
                            float(result.get("elapsed_seconds", 0.0))
                            for result in self_play_results
                        )
                    ),
                    self_play_wait_seconds=learner_idle_seconds,
                    self_play_overlapped=False,
                    training_seconds=training_seconds,
                    checkpoint_seconds=checkpoint_seconds,
                    evaluation_seconds=evaluation_logged_seconds,
                    evaluation_due=evaluation_requested,
                    saved_reference_snapshot=saved_reference_snapshot,
                    saved_resume_checkpoint=saved_resume_checkpoint,
                    iteration_seconds=time.perf_counter() - iteration_started,
                )
                timing_metrics.update(replay_metadata)
                if self.collection_metrics is not None:
                    # Persist collection statistics with the corresponding learner step
                    # so recovery can replay only observations up to the durable weights.
                    timing_metrics.update(self.collection_metrics(self_play_results))
                timing_metrics.update(
                    {
                        "result_queue_depth": self._queue_depth(actor_results),
                        "games_completed_since_last_step": step_games_completed,
                        "examples_added_since_last_step": step_examples_added,
                        "learner_idle_seconds": learner_idle_seconds,
                        "published_policy_version": float(policy_version),
                        "actor_policy_lag_sum": float(sum(policy_lags)),
                        "actor_policy_lag_max": float(max(policy_lags, default=0)),
                        "training_steps_requested": float(requested_training_steps),
                        "training_steps_executed": float(
                            training_metrics.get("training_steps", 0.0)
                        ),
                        "replay_reuse_ratio": float(training_metrics.get("sampled_examples", 0.0))
                        / max(1.0, step_examples_added),
                        "evaluation_requested_wall_clock": (
                            1.0 if forced_wall_clock_evaluation else 0.0
                        ),
                        "evaluation_requested_iteration_interval": (
                            1.0
                            if evaluation_requested and not forced_wall_clock_evaluation
                            else 0.0
                        ),
                    }
                )
                self.logger.log_metrics("timing", iteration, timing_metrics)
                self.logger.update_manifest(
                    latest_iteration=iteration,
                    latest_checkpoint=str(latest_checkpoint),
                    latest_global_checkpoint=str(latest_resume_checkpoint),
                    latest_snapshot_iteration=latest_snapshot_iteration,
                    latest_actor_checkpoint=str(actor_checkpoint),
                    latest_evaluated_iteration=latest_evaluated_iteration,
                    current_policy_version=policy_version,
                    replay_games=int(replay_metadata["replay_game_count"]),
                    replay_examples=int(replay_metadata["replay_example_count"]),
                    sidecar_status={
                        "running": bool(evaluation_process is not None),
                        "requested_iteration": int(eval_request.get("requested_iteration", 0)),
                        "latest_completed_iteration": int(
                            eval_request.get("last_completed_iteration", latest_evaluated_iteration)
                        ),
                        "wall_clock_interval_minutes": float(
                            self.config.evaluation.wall_clock_interval_minutes
                        ),
                    },
                )

                requested_stop = self.on_iteration is not None and self.on_iteration(
                    iteration, training_metrics, timing_metrics
                )
                if requested_stop or (
                    wall_clock_limit_seconds > 0.0
                    and (time.perf_counter() - run_started) >= wall_clock_limit_seconds
                ):
                    stop_reason = "requested_stop" if requested_stop else "wall_clock_limit"
                    break

            if not saved_resume_checkpoint:
                resume_checkpoint_path = self._resume_checkpoint_path(last_iteration)
                save_checkpoint(
                    resume_checkpoint_path,
                    self.model,
                    self.config,
                    iteration=last_iteration,
                    optimizer=optimizer,
                    replay_buffer=self.replay_buffer,
                    metadata=self._checkpoint_metadata(
                        {
                            "checkpoint_kind": "resume",
                            "self_play_metrics": self_play_metrics,
                            "training_metrics": training_metrics,
                            "continuous": self._continuous_state(
                                next_game_id=next_game_id,
                                policy_version=policy_version,
                                latest_evaluated_iteration=latest_evaluated_iteration,
                            ),
                        }
                    ),
                )
                update_latest_alias(resume_checkpoint_path, latest_resume_checkpoint)
                self.logger.update_manifest(
                    latest_iteration=last_iteration,
                    latest_checkpoint=str(latest_checkpoint),
                    latest_global_checkpoint=str(latest_resume_checkpoint),
                    latest_snapshot_iteration=latest_snapshot_iteration,
                    latest_evaluated_iteration=latest_evaluated_iteration,
                )

            if evaluation_process is not None:
                final_requested = int(
                    eval_request.get("requested_iteration", latest_evaluated_iteration)
                )
                deadline = time.perf_counter() + 5.0
                while (
                    final_requested
                    > int(eval_request.get("last_completed_iteration", latest_evaluated_iteration))
                    and time.perf_counter() < deadline
                ):
                    time.sleep(0.1)
                evaluation_rows, drained_eval_iteration, _ = self._drain_evaluation_results(
                    eval_results
                )
                for payload in evaluation_rows:
                    self.logger.log_metrics(
                        "evaluation", int(payload["iteration"]), payload["metrics"]
                    )
                latest_evaluated_iteration = max(latest_evaluated_iteration, drained_eval_iteration)
                self.logger.update_manifest(
                    latest_evaluated_iteration=latest_evaluated_iteration,
                    sidecar_status={
                        "running": bool(evaluation_process is not None),
                        "requested_iteration": int(eval_request.get("requested_iteration", 0)),
                        "latest_completed_iteration": int(
                            eval_request.get("last_completed_iteration", latest_evaluated_iteration)
                        ),
                        "wall_clock_interval_minutes": float(
                            self.config.evaluation.wall_clock_interval_minutes
                        ),
                    },
                )

            self.logger.update_manifest(
                status="completed",
                completed_at=datetime.now().astimezone().isoformat(),
                stop_reason=stop_reason,
            )
            return {
                "run_dir": str(self.logger.paths.run_dir),
                "checkpoint": str(latest_resume_checkpoint),
                "device": str(self.device),
                "latest_iteration": int(last_iteration),
                "stop_reason": stop_reason,
            }
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.logger.update_manifest(
                status=status,
                completed_at=datetime.now().astimezone().isoformat(),
                error=str(exc),
            )
            raise
        finally:
            actor_control["stop"] = True
            eval_request["stop"] = True
            # TODO: make actor shutdown graceful for wall-clock chunks. Actors should
            # stop accepting new games, finish any in-flight game, and drain those
            # results into replay before termination so slow tiers are not biased
            # toward only short completed games.
            for process in actor_processes:
                _stop_worker(process)
            _stop_worker(evaluation_process)
            manager.shutdown()
            self.logger.close()
