from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.schema import ExperimentConfig
from selfplay.games import configured_game
from selfplay.models import (
    BatchedPolicyValueEvaluator,
    BoardGameNetwork,
    TorchPolicyValueEvaluator,
    default_batched_evaluator_batch_size,
    default_batched_evaluator_wait_ms,
    load_model_state_dict,
)
from selfplay.search import MCTS
from selfplay.search.batch import (
    GameSteps,
    InferenceBatch,
    Move,
    SnapshotBatches,
    play_batch,
    serial,
)
from selfplay.utils.device import resolve_inference_device, resolve_torch_device

ArenaProgressCallback = Callable[[dict[str, float]], None]


@dataclass(slots=True)
class ArenaSettings:
    games: int = 64
    workers: int = 4
    seed: int = 7
    device: str = "auto"
    random_opening_moves: int | None = None
    max_moves_per_game: int | None = None
    temperature: float | None = None
    simulations: int | None = None
    c_puct: float | None = None


@dataclass(slots=True)
class LoadedCheckpoint:
    path: Path
    config: ExperimentConfig
    model: nn.Module
    game_name: str
    iteration: int


def _load_raw_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _arena_device(requested: str) -> torch.device:
    device = resolve_inference_device(requested)
    if device.type == "cuda" and device.index is None:
        # Parameter devices always have an index. Avoid reloading both models
        # when the requested placement is the current CUDA/ROCm device.
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _on_arena_device(model: nn.Module, device: torch.device) -> bool:
    # PyTorch reports mps:0 on tensors placed with "mps". Keep the requested
    # label in reports and avoid reloading both opponents before each match.
    actual = next(model.parameters()).device
    return actual == device or (
        device.type == "mps" and device.index is None and actual == torch.device("mps", 0)
    )


def load_checkpoint_bundle(
    checkpoint_path: str | Path,
    device: torch.device | str | None = None,
) -> LoadedCheckpoint:
    path = Path(checkpoint_path)
    payload = _load_raw_checkpoint(path)
    config = load_experiment_config_from_mapping(payload["config"])
    game = configured_game(config)
    if device is None:
        training_device = resolve_torch_device(config.training.device)
        device = resolve_inference_device(config.evaluation.device, training_device)
    elif isinstance(device, str):
        # The checkpoint may come from a different host or accelerator.
        # Apply the requested arena placement before allocating the model.
        device = _arena_device(device)
    model = BoardGameNetwork(
        observation_shape=game.observation_shape,
        action_size=game.action_size,
        config=config.model,
    )
    # Load the CPU checkpoint before placement to avoid uploading random weights.
    load_model_state_dict(model, payload["model_state_dict"])
    model = model.to(device)
    model.eval()
    return LoadedCheckpoint(
        path=path,
        config=config,
        model=model,
        game_name=config.game,
        iteration=int(payload.get("iteration", 0)),
    )


def _build_match_config(
    reference_config: ExperimentConfig,
    settings: ArenaSettings,
) -> ExperimentConfig:
    config = load_experiment_config_from_mapping(asdict(reference_config))
    config.training.device = settings.device
    config.evaluation.device = settings.device
    if settings.random_opening_moves is not None:
        config.evaluation.random_opening_moves = int(settings.random_opening_moves)
    if settings.max_moves_per_game is not None:
        config.evaluation.max_moves_per_game = int(settings.max_moves_per_game)
    if settings.temperature is not None:
        config.evaluation.temperature = float(settings.temperature)
    if settings.simulations is not None:
        config.mcts.simulations = int(settings.simulations)
    if settings.c_puct is not None:
        config.mcts.c_puct = float(settings.c_puct)
    return config


def _evaluation_seed(base_seed: int, game_index: int, candidate_player: int) -> int:
    return int(base_seed) * 1_000_003 + int(game_index) * 97 + int(candidate_player)


def _search_worker_count(settings: ArenaSettings, games: int) -> int:
    return min(max(1, int(settings.workers)), max(1, int(games)))


def _make_policy_value_evaluator(
    game: Any,
    model: nn.Module,
    device: torch.device,
    worker_count: int,
) -> TorchPolicyValueEvaluator[Any] | BatchedPolicyValueEvaluator[Any]:
    if worker_count <= 1 or device.type == "cpu":
        return TorchPolicyValueEvaluator(game, model, device)
    return BatchedPolicyValueEvaluator(
        game,
        model,
        device,
        max_batch_size=default_batched_evaluator_batch_size(worker_count),
        max_wait_ms=default_batched_evaluator_wait_ms(device),
    )


@contextmanager
def _limit_cpu_torch_threads_for_parallel_match(
    device: torch.device,
    worker_count: int,
) -> Any:
    if device.type != "cpu" or worker_count <= 1:
        yield
        return
    original_threads = int(torch.get_num_threads())
    if original_threads <= 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original_threads)


def _run_tasks_in_threads(
    worker_count: int,
    game_count: int,
    task: Any,
    *,
    progress_callback: ArenaProgressCallback | None = None,
) -> list[Any]:
    started = time.perf_counter()
    results: list[Any] = []

    def report_progress(game_index: int, result: Any) -> None:
        if progress_callback is None:
            return
        progress_callback(_progress_payload(results, game_index, game_count, started, result))

    if worker_count <= 1 or game_count <= 1:
        for game_index in range(game_count):
            result = task(game_index)
            results.append(result)
            report_progress(game_index, result)
        return results
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="arena") as executor:
        future_to_index = {
            executor.submit(task, game_index): game_index for game_index in range(game_count)
        }
        for future in as_completed(future_to_index):
            game_index = future_to_index[future]
            result = future.result()
            results.append(result)
            report_progress(game_index, result)
    return results


def _progress_payload(
    results: list[Any],
    game_index: int,
    game_count: int,
    started: float,
    result: Any,
) -> dict[str, float]:
    moves = [float(item.get("moves", 0.0)) for item in results]
    truncated = float(sum(float(item.get("truncated", 0.0)) for item in results))
    wins = float(sum(1 for item in results if float(item.get("candidate_value", 0.0)) > 0.0))
    losses = float(sum(1 for item in results if float(item.get("candidate_value", 0.0)) < 0.0))
    completed = float(len(results))
    return {
        "completed_games": completed,
        "total_games": float(game_count),
        "elapsed_seconds": float(time.perf_counter() - started),
        "last_game_index": float(game_index),
        "last_game_moves": float(result.get("moves", 0.0)),
        "last_game_truncated": float(result.get("truncated", 0.0)),
        "avg_length": float(np.mean(moves)) if moves else 0.0,
        "truncated_games": truncated,
        "truncated_rate": truncated / completed if completed else 0.0,
        "decisive_games": wins + losses,
        "decisive_rate": (wins + losses) / completed if completed else 0.0,
    }


def _play_game(**kwargs: Any) -> dict[str, Any]:
    return serial(_match_steps(**kwargs))


def _match_steps(
    *,
    game_name: str,
    candidate_evaluator: TorchPolicyValueEvaluator[Any] | BatchedPolicyValueEvaluator[Any],
    opponent_evaluator: TorchPolicyValueEvaluator[Any] | BatchedPolicyValueEvaluator[Any] | None,
    candidate_player: int,
    game_index: int,
    config: ExperimentConfig,
    seed: int,
    game: Any = None,
) -> GameSteps[dict[str, Any]]:
    if game is None:
        game = configured_game(config)
    rng = np.random.default_rng(seed)
    state = game.seeded_initial_state(seed)
    move_index = 0
    max_moves = config.evaluation.max_moves_per_game or config.self_play.max_moves_per_game
    searches = {candidate_player: MCTS(game, candidate_evaluator, config.mcts, rng)}
    if opponent_evaluator is not None:
        searches[1 - candidate_player] = MCTS(game, opponent_evaluator, config.mcts, rng)

    while not game.is_terminal(state) and move_index < max_moves:
        active_player = game.current_player(state)
        if move_index < config.evaluation.random_opening_moves or (
            opponent_evaluator is None and active_player != candidate_player
        ):
            legal_actions = game.legal_actions(state)
            action = int(rng.choice(legal_actions))
        else:
            search = yield Move(
                searches[active_player],
                state,
                temperature=config.evaluation.temperature,
                noise=False,
            )
            action = search.action
        state = game.next_state_unchecked(state, action)
        move_index += 1

    truncated = not game.is_terminal(state)
    value_for_player_zero = 0.0 if truncated else game.terminal_value(state, 0)
    candidate_value = value_for_player_zero if candidate_player == 0 else -value_for_player_zero
    return {
        "candidate_value": candidate_value,
        "moves": move_index,
        "truncated": 1.0 if truncated else 0.0,
    }


def _summarize(prefix: str, results: list[dict[str, Any]]) -> dict[str, float]:
    values = [result["candidate_value"] for result in results]
    moves = [result["moves"] for result in results]
    truncated = float(sum(result.get("truncated", 0.0) for result in results))
    wins = float(sum(1 for value in values if value > 0))
    draws = float(sum(1 for value in values if value == 0))
    losses = float(sum(1 for value in values if value < 0))
    games = float(len(results))
    decisive_games = wins + losses
    return {
        f"{prefix}_games": games,
        f"{prefix}_wins": wins,
        f"{prefix}_draws": draws,
        f"{prefix}_losses": losses,
        f"{prefix}_decisive_games": decisive_games,
        f"{prefix}_truncated_games": truncated,
        f"{prefix}_win_rate": wins / games if games else 0.0,
        f"{prefix}_draw_rate": draws / games if games else 0.0,
        f"{prefix}_loss_rate": losses / games if games else 0.0,
        f"{prefix}_decisive_rate": decisive_games / games if games else 0.0,
        f"{prefix}_truncated_rate": truncated / games if games else 0.0,
        f"{prefix}_avg_length": float(np.mean(moves)) if moves else 0.0,
    }


def run_checkpoint_match(
    checkpoint_a: LoadedCheckpoint,
    checkpoint_b: LoadedCheckpoint | None,
    settings: ArenaSettings,
    *,
    prefix: str = "arena",
    candidate_check: Callable[[dict], dict | None] | None = None,
    progress_callback: ArenaProgressCallback | None = None,
) -> dict[str, Any]:
    if checkpoint_b is not None and checkpoint_a.game_name != checkpoint_b.game_name:
        raise ValueError(
            f"Checkpoint game mismatch: {checkpoint_a.game_name} vs {checkpoint_b.game_name}"
        )

    evaluation_device = _arena_device(settings.device)
    config = _build_match_config(checkpoint_a.config, settings)
    if not _on_arena_device(checkpoint_a.model, evaluation_device):
        checkpoint_a = load_checkpoint_bundle(checkpoint_a.path, evaluation_device)
    if checkpoint_b is not None and not _on_arena_device(checkpoint_b.model, evaluation_device):
        checkpoint_b = load_checkpoint_bundle(checkpoint_b.path, evaluation_device)

    game_count = max(0, int(settings.games))
    worker_count = _search_worker_count(settings, game_count)
    if checkpoint_b and checkpoint_a.config.rules_js != checkpoint_b.config.rules_js:
        raise ValueError("Checkpoints must share the same game rules.")
    game = configured_game(config)
    width = min(game_count, int(config.self_play.inference_batch_size))
    candidate_evaluator = _make_policy_value_evaluator(
        game,
        checkpoint_a.model,
        evaluation_device,
        1 if width > 1 else worker_count,
    )
    opponent_evaluator = (
        _make_policy_value_evaluator(
            game,
            checkpoint_b.model,
            evaluation_device,
            1 if width > 1 else worker_count,
        )
        if checkpoint_b is not None
        else None
    )
    sample = None
    try:

        def game_steps(game_index: int) -> GameSteps[dict[str, Any]]:
            candidate_player = game_index % 2
            return _match_steps(
                game=game if width > 1 else None,
                game_name=checkpoint_a.game_name,
                candidate_evaluator=candidate_evaluator,
                opponent_evaluator=opponent_evaluator,
                candidate_player=candidate_player,
                game_index=game_index,
                config=config,
                seed=_evaluation_seed(settings.seed, game_index, candidate_player),
            )

        with _limit_cpu_torch_threads_for_parallel_match(evaluation_device, worker_count):
            if width > 1:
                # Each side of a balanced match has its own network. Admit up
                # to a full tensor batch per opponent, retaining the original
                # alternating seats, game indices and seeds. Multi-ply games
                # may split differently. InferenceBatch still caps each call.
                seats = 2 if opponent_evaluator is not None else 1
                window = min(game_count, seats * width)
                tensor_width = (window + seats - 1) // seats
                snapshots = SnapshotBatches()
                for evaluator in (candidate_evaluator, opponent_evaluator):
                    if evaluator is not None:
                        snapshots.batches[id(evaluator)] = InferenceBatch(
                            evaluator.model.frozen_snapshot(evaluation_device),
                            evaluation_device,
                            width=tensor_width,
                        )
                candidate_batch = snapshots.batches[id(candidate_evaluator)]
                candidate_batch.preserve_sample = candidate_check is not None
                results = []
                started = time.perf_counter()

                def report(index: int, result: dict[str, Any]) -> None:
                    results.append(result)
                    if progress_callback:
                        progress_callback(
                            _progress_payload(results, start + index, game_count, started, result)
                        )

                for start in range(0, game_count, window):
                    stop = min(start + window, game_count)
                    play_batch(
                        [game_steps(i) for i in range(start, stop)], snapshots, on_finish=report
                    )
                if candidate_check is not None:
                    # Each side has its own immutable network and CPU cache. Observe
                    # the current candidate only after all seeded games have finished.
                    sample = candidate_check(candidate_batch.cache_for_check())
            else:
                results = _run_tasks_in_threads(
                    worker_count,
                    game_count,
                    lambda i: serial(game_steps(i)),
                    progress_callback=progress_callback,
                )
    finally:
        candidate_evaluator.close()
        if opponent_evaluator is not None:
            opponent_evaluator.close()

    opponent = None if checkpoint_b is None else str(checkpoint_b.path)
    return {
        "settings": {
            "games": int(settings.games),
            "workers": int(worker_count),
            "seed": int(settings.seed),
            "device": str(evaluation_device),
            "random_opening_moves": int(config.evaluation.random_opening_moves),
            "max_moves_per_game": int(
                config.evaluation.max_moves_per_game or config.self_play.max_moves_per_game
            ),
            "temperature": float(config.evaluation.temperature),
            "mcts": {
                "simulations": int(config.mcts.simulations),
                "c_puct": float(config.mcts.c_puct),
            },
        },
        "checkpoint_a": {
            **({"prediction_check": sample} if sample is not None else {}),
            "path": str(checkpoint_a.path),
            "iteration": int(checkpoint_a.iteration),
            "game": checkpoint_a.game_name,
            "model": {
                "channels": int(checkpoint_a.config.model.channels),
                "residual_blocks": int(checkpoint_a.config.model.residual_blocks),
                "value_hidden_size": int(checkpoint_a.config.model.value_hidden_size),
                "policy_hidden_size": int(checkpoint_a.config.model.policy_hidden_size),
            },
        },
        "checkpoint_b": None
        if checkpoint_b is None
        else {
            "path": opponent,
            "iteration": int(checkpoint_b.iteration),
            "game": checkpoint_b.game_name,
            "model": {
                "channels": int(checkpoint_b.config.model.channels),
                "residual_blocks": int(checkpoint_b.config.model.residual_blocks),
                "value_hidden_size": int(checkpoint_b.config.model.value_hidden_size),
                "policy_hidden_size": int(checkpoint_b.config.model.policy_hidden_size),
            },
        },
        "metrics": _summarize(prefix, results),
    }


def to_pretty_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)
