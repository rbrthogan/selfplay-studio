from __future__ import annotations

import copy
import json
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as nnf
from rich.console import Console
from torch import nn

from selfplay.config import ExperimentConfig
from selfplay.core.types import MoveStatistics, TrainingExample
from selfplay.evaluation.reference_bots import ReferenceBot, create_reference_bot
from selfplay.games import configured_game
from selfplay.instrumentation import ExperimentLogger
from selfplay.models import (
    BatchedPolicyValueEvaluator,
    BoardGameNetwork,
    TorchPolicyValueEvaluator,
    default_batched_evaluator_batch_size,
    default_batched_evaluator_wait_ms,
    load_model_state_dict,
)
from selfplay.search import MCTS
from selfplay.search.batch import GameSteps, Move, serial
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.checkpoints import load_checkpoint, save_checkpoint, update_latest_alias
from selfplay.training.scaling import ModelScaler, TransferSummary
from selfplay.training.value_guard import ValueHeadGuard
from selfplay.utils.device import (
    resolve_inference_device,
    resolve_torch_device,
    synchronize_torch_device,
)
from selfplay.utils.seeding import seed_everything

_AUTO_INFERENCE_MIN_SPEEDUP = 1.10
_AUTO_INFERENCE_SELF_PLAY_SEARCHES = 2
_AUTO_INFERENCE_EVALUATION_SEARCHES = 4


def _select_benchmarked_inference_device(
    default_device: torch.device,
    timings: dict[str, float],
    *,
    min_speedup: float = _AUTO_INFERENCE_MIN_SPEEDUP,
) -> torch.device:
    positive_timings = {
        name: value for name, value in timings.items() if 0.0 < value < float("inf")
    }
    if not positive_timings:
        return default_device
    best_name, best_time = min(positive_timings.items(), key=lambda item: item[1])
    default_time = positive_timings.get(str(default_device))
    if default_time is None or best_name == str(default_device):
        return torch.device(best_name)
    if default_time / best_time >= min_speedup:
        return torch.device(best_name)
    return default_device


class TorchTrainerBackend:
    def __init__(
        self,
        model: BoardGameNetwork,
        config: ExperimentConfig,
        device: torch.device,
        rng: np.random.Generator,
        *,
        optimizer_factory=None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.rng = rng
        self.value_guard: ValueHeadGuard | None = None
        if optimizer_factory is None:
            optimizer_factory = torch.optim.AdamW
        self.optimizer = optimizer_factory(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

    def train_iteration(
        self,
        replay_buffer: ReplayBuffer,
        *,
        steps_override: int | None = None,
    ) -> dict[str, float]:
        losses = []
        diagnostics: list[torch.Tensor] = []
        batch_games: list[int] = []
        sampled_counts = {"decisive": 0, "draw": 0, "truncated": 0}
        steps = (
            int(steps_override)
            if steps_override is not None
            else self.config.training.epochs_per_iteration * self.config.training.steps_per_epoch
        )
        if steps <= 0:
            return {
                "buffer_size": float(len(replay_buffer)),
                "sampled_examples": 0.0,
                "training_steps": 0.0,
                "skipped": 1.0,
            }
        sampling_weights = self._replay_sampling_weights()
        # The single loss readback below drains the device queue before these
        # host inputs are released. Sampling order and replay spending stay serial.
        pending_sources = [] if self.device.type in {"cuda", "mps"} else None
        self.model.train()
        for _ in range(steps):
            batch = replay_buffer.sample_batch(
                self.config.training.batch_size,
                self.rng,
                self.device,
                sampling_weights=sampling_weights,
                pending_sources=pending_sources,
            )
            if batch.game_count:
                batch_games.append(batch.game_count)
            for key, value in batch.outcome_counts.items():
                sampled_counts[key] += value
            self.optimizer.zero_grad(set_to_none=True)
            if self.value_guard is not None:
                logits, values, penalty, peaks = self.value_guard.forward(self.model, batch.states)
            else:
                logits, values = self.model(batch.states)
            masked_logits = logits.masked_fill(batch.action_masks <= 0, -1e9)
            log_probs = nnf.log_softmax(masked_logits, dim=1)
            policy_loss = -(batch.policy_targets * log_probs).sum(dim=1).mean()
            value_loss = nnf.mse_loss(values, batch.value_targets)
            total = (
                self.config.training.policy_loss_weight * policy_loss
                + self.config.training.value_loss_weight * value_loss
            )
            if self.value_guard is not None:
                total = total + penalty
            total.backward()
            grad_norm = None
            if self.config.training.gradient_clip_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip_norm,
                )
            self.optimizer.step()
            if self.value_guard is not None:
                diagnostics.extend(self.value_guard.readings(peaks, penalty, values, grad_norm))
            # A scalar .item() synchronizes the entire GPU queue. Transfer the
            # three detached series together once at the end of the iteration.
            losses.extend((total.detach(), policy_loss.detach(), value_loss.detach()))

        readings = torch.stack(losses + diagnostics).cpu().numpy()
        means = readings[: len(losses)].reshape(-1, 3).mean(axis=0, dtype=np.float64)
        health = {}
        if self.value_guard is not None:
            health = self.value_guard.summarize(readings[len(losses) :].reshape(steps, -1))
        if batch_games:
            health["min_games_per_batch"] = float(min(batch_games))
            health["mean_games_per_batch"] = sum(batch_games) / len(batch_games)
        return {
            **health,
            "total_loss": float(means[0]),
            "policy_loss": float(means[1]),
            "value_loss": float(means[2]),
            "buffer_size": float(len(replay_buffer)),
            "sampled_examples": float(sum(sampled_counts.values())),
            "training_steps": float(steps),
            **self._buffer_metrics(replay_buffer),
            **self._sampled_metrics(sampled_counts),
        }

    def _replay_sampling_weights(self) -> dict[str, float] | None:
        strategy = self.config.training.replay_sampling_strategy
        if strategy == "uniform":
            return None
        if strategy != "outcome_weighted":
            raise ValueError(f"Unsupported replay sampling strategy: {strategy}")
        return {
            "decisive": float(self.config.training.replay_decisive_sampling_weight),
            "draw": float(self.config.training.replay_draw_sampling_weight),
            "truncated": float(self.config.training.replay_truncated_sampling_weight),
        }

    @staticmethod
    def _buffer_metrics(replay_buffer: ReplayBuffer) -> dict[str, float]:
        counts = replay_buffer.outcome_statistics()
        return TorchTrainerBackend._outcome_metrics("buffer", counts, len(replay_buffer))

    @staticmethod
    def _sampled_metrics(counts: dict[str, int]) -> dict[str, float]:
        return TorchTrainerBackend._outcome_metrics("sampled", counts, sum(counts.values()))

    @staticmethod
    def _outcome_metrics(prefix: str, counts: dict[str, int], total: int) -> dict[str, float]:
        denominator = max(1, int(total))
        return {
            f"{prefix}_decisive_examples": float(counts["decisive"]),
            f"{prefix}_draw_examples": float(counts["draw"]),
            f"{prefix}_truncated_examples": float(counts["truncated"]),
            f"{prefix}_decisive_fraction": float(counts["decisive"]) / float(denominator),
            f"{prefix}_draw_fraction": float(counts["draw"]) / float(denominator),
            f"{prefix}_truncated_fraction": float(counts["truncated"]) / float(denominator),
        }


@dataclass(slots=True)
class ReplayCaptureConfig:
    enabled: bool
    record_root_visits: bool
    budget: int | None


@dataclass(slots=True)
class ReplayRecordCandidate:
    category: str
    iteration: int | None
    game_index: int
    states: list[Any]
    moves: list[MoveStatistics]
    winner: int | None
    truncated: bool
    interest_score: float


@dataclass(slots=True)
class SelfPlayGameResult:
    game_index: int
    examples: list[TrainingExample]
    value_for_player_zero: float
    move_count: int
    policy_entropies: list[float]
    truncated: bool
    record_candidate: ReplayRecordCandidate | None


@dataclass(slots=True)
class SelfPlayBatchResult:
    iteration: int
    examples: list[TrainingExample]
    metrics: dict[str, float]
    seconds: float


@dataclass(slots=True)
class PendingSelfPlayBatch:
    iteration: int
    future: Future[SelfPlayBatchResult]


@dataclass(slots=True)
class TransferDepthWarmupState:
    added_block_indices: tuple[int, ...]
    warmup_iterations: int
    start_scale: float
    cosine: bool = False


class AlphaZeroPipeline:
    smooth_transfer_depth = False

    def _replay_buffer_max_passes_per_game(self) -> float:
        return 0.0

    def _legal_action_mask_from_actions(self, actions: tuple[int, ...] | list[int]) -> np.ndarray:
        mask = np.zeros(self.game.action_size, dtype=np.float32)
        if actions:
            mask[np.asarray(actions, dtype=np.int64)] = 1.0
        return mask

    def __init__(
        self, config: ExperimentConfig, *, game: Any = None, defer_trainer: bool = False
    ) -> None:
        seed_everything(config.seed)
        self.config = config
        self.console = Console()
        self.rng = np.random.default_rng(config.seed)
        self.game = game if game is not None else configured_game(config)
        self.device = resolve_torch_device(config.training.device)
        self.model = BoardGameNetwork(
            observation_shape=self.game.observation_shape,
            action_size=self.game.action_size,
            config=config.model,
        ).to(self.device)
        if self.device.type == "mps":
            self.model.use_host_training_scalars()
        self.self_play_device = resolve_inference_device(config.self_play.device, self.device)
        self.evaluation_device = resolve_inference_device(config.evaluation.device, self.device)
        self.inference_device_selection = self._autotune_inference_devices()
        self._bootstrap_inference_model: nn.Module | None = None
        self.reference_bot = create_reference_bot(
            config.game,
            config.evaluation.reference_bot,
        )
        self._iteration_checkpoint_history: list[tuple[int, Path]] = []
        self._transfer_depth_warmup: TransferDepthWarmupState | None = None
        self.replay_buffer = ReplayBuffer(
            config.self_play.replay_buffer_size,
            max_replay_passes_per_game=self._replay_buffer_max_passes_per_game(),
        )
        self.logger = ExperimentLogger(config)
        # Actors and evaluation sidecars only read weights. Constructing AdamW
        # would initialize the optimizer stack in every spawned process.
        if not defer_trainer:
            self._reset_trainer()

    def run(
        self,
        initial_checkpoint: str | Path | None = None,
        transfer_checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        latest_resume_checkpoint = self.logger.paths.global_checkpoint_dir / "latest.pt"
        bootstrap_checkpoint = self.logger.paths.run_dir / "bootstrap.pt"
        created_at = datetime.now().astimezone().isoformat()
        resume_iteration = 0
        transfer_summary: TransferSummary | None = None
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
            del checkpoint  # Allow eviction of resumed replay examples during this run.
        self._validate_evaluation_configuration()
        bootstrap_model = copy.deepcopy(self.model).to(self.device)
        if self.config.evaluation.enabled and self.config.evaluation.compare_with_bootstrap:
            self._bootstrap_inference_model = self._prepare_inference_model(
                bootstrap_model,
                self.evaluation_device,
            )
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
                }
            ),
        )
        update_latest_alias(bootstrap_checkpoint, latest_resume_checkpoint)
        latest_checkpoint = bootstrap_checkpoint
        latest_snapshot_iteration = resume_iteration
        self._iteration_checkpoint_history = [(resume_iteration, bootstrap_checkpoint)]
        wall_clock_limit_seconds = self._training_wall_clock_limit_seconds()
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
                "latest_iteration": resume_iteration,
                "latest_snapshot_iteration": latest_snapshot_iteration,
                "training_wall_clock_limit_minutes": float(
                    self.config.training.wall_clock_limit_minutes
                ),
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
                "self_play_training_overlap_requested": bool(
                    self.config.training.overlap_self_play
                ),
                "self_play_training_overlap_enabled": self._self_play_training_overlap_enabled(),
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
                "config": asdict(self.config),
            }
        )
        if self.inference_device_selection.get("benchmarked"):
            self.logger.log_event(
                "inference_device_selection",
                self.inference_device_selection,
            )

        overlap_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="selfplay-overlap")
            if self._self_play_training_overlap_enabled()
            else None
        )
        pending_self_play_batch: PendingSelfPlayBatch | None = None
        run_started = time.perf_counter()
        try:
            stop_reason = "iteration_limit"
            last_iteration = resume_iteration
            for iteration in range(resume_iteration + 1, self.config.training.iterations + 1):
                self.console.print(f"[bold]Iteration {iteration}[/bold] on device {self.device}")
                self._apply_transfer_depth_warmup(iteration=iteration)
                iteration_started = time.perf_counter()
                evaluation_due = self._should_run_evaluation_matches(iteration)

                self_play_wait_seconds = 0.0
                self_play_overlapped = False
                if overlap_executor is not None and len(self.replay_buffer) > 0:
                    pending_self_play_batch = self._submit_overlapped_self_play(
                        overlap_executor,
                        iteration,
                    )
                    self_play_overlapped = True
                    training_started = time.perf_counter()
                    training_metrics = self._train_iteration()
                    training_seconds = time.perf_counter() - training_started
                    self_play_wait_started = time.perf_counter()
                    self_play_batch = self._resolve_pending_self_play(pending_self_play_batch)
                    self_play_wait_seconds = time.perf_counter() - self_play_wait_started
                    pending_self_play_batch = None
                    examples = self_play_batch.examples
                    self_play_metrics = self_play_batch.metrics
                    self_play_seconds = self_play_batch.seconds
                    self.replay_buffer.extend(examples)
                    self.logger.log_metrics("self_play", iteration, self_play_metrics)
                    self.logger.log_metrics("training", iteration, training_metrics)
                else:
                    self_play_batch = self._run_timed_self_play(iteration)
                    examples = self_play_batch.examples
                    self_play_metrics = self_play_batch.metrics
                    self_play_seconds = self_play_batch.seconds
                    self.replay_buffer.extend(examples)
                    self.logger.log_metrics("self_play", iteration, self_play_metrics)
                    training_started = time.perf_counter()
                    training_metrics = self._train_iteration()
                    training_seconds = time.perf_counter() - training_started
                    self.logger.log_metrics("training", iteration, training_metrics)

                checkpoint_started = time.perf_counter()
                snapshot_checkpoint_path: Path | None = None
                saved_reference_snapshot = False
                saved_resume_checkpoint = False
                if self._should_save_reference_snapshot(iteration):
                    snapshot_checkpoint_path = self._reference_snapshot_path(iteration)
                    save_checkpoint(
                        snapshot_checkpoint_path,
                        self.model,
                        self.config,
                        iteration,
                        metadata=self._checkpoint_metadata(
                            {
                                "self_play_metrics": self_play_metrics,
                                "training_metrics": training_metrics,
                                "checkpoint_kind": "reference",
                            }
                        ),
                    )
                    self._record_iteration_checkpoint(iteration, snapshot_checkpoint_path)
                    latest_checkpoint = snapshot_checkpoint_path
                    latest_snapshot_iteration = iteration
                    saved_reference_snapshot = True

                if self._should_save_resume_checkpoint(iteration):
                    resume_checkpoint_path = self._resume_checkpoint_path(iteration)
                    optimizer = (
                        self.torch_trainer.optimizer
                        if self.config.training.backend == "torch"
                        else None
                    )
                    save_checkpoint(
                        resume_checkpoint_path,
                        self.model,
                        self.config,
                        iteration,
                        optimizer=optimizer,
                        replay_buffer=self.replay_buffer,
                        metadata=self._checkpoint_metadata(
                            {
                                "self_play_metrics": self_play_metrics,
                                "training_metrics": training_metrics,
                                "checkpoint_kind": "resume",
                            }
                        ),
                    )
                    update_latest_alias(resume_checkpoint_path, latest_resume_checkpoint)
                    saved_resume_checkpoint = True
                checkpoint_seconds = time.perf_counter() - checkpoint_started
                last_iteration = iteration

                self.logger.update_manifest(
                    latest_iteration=iteration,
                    latest_checkpoint=str(latest_checkpoint),
                    latest_global_checkpoint=str(latest_resume_checkpoint),
                    latest_snapshot_iteration=latest_snapshot_iteration,
                )

                evaluation_metrics: dict[str, float] = {}
                evaluation_seconds = 0.0
                if self.config.evaluation.enabled:
                    evaluation_started = time.perf_counter()
                    if evaluation_due:
                        evaluation_metrics = self._run_evaluation(iteration, bootstrap_model)
                    else:
                        evaluation_metrics = {"evaluation_skipped": 1.0}
                    evaluation_seconds = time.perf_counter() - evaluation_started
                    self.logger.log_metrics("evaluation", iteration, evaluation_metrics)
                    self.console.print(evaluation_metrics)

                self.logger.update_manifest(
                    latest_checkpoint=str(latest_checkpoint),
                    latest_global_checkpoint=str(latest_resume_checkpoint),
                    latest_iteration=iteration,
                    latest_snapshot_iteration=latest_snapshot_iteration,
                )

                self.logger.log_metrics(
                    "timing",
                    iteration,
                    self._build_iteration_timing_metrics(
                        self_play_metrics=self_play_metrics,
                        training_metrics=training_metrics,
                        self_play_seconds=self_play_seconds,
                        self_play_wait_seconds=self_play_wait_seconds,
                        self_play_overlapped=self_play_overlapped,
                        training_seconds=training_seconds,
                        checkpoint_seconds=checkpoint_seconds,
                        evaluation_seconds=evaluation_seconds,
                        evaluation_due=evaluation_due,
                        saved_reference_snapshot=saved_reference_snapshot,
                        saved_resume_checkpoint=saved_resume_checkpoint,
                        iteration_seconds=time.perf_counter() - iteration_started,
                    ),
                )

                if (
                    wall_clock_limit_seconds > 0.0
                    and (time.perf_counter() - run_started) >= wall_clock_limit_seconds
                ):
                    if not saved_resume_checkpoint:
                        resume_checkpoint_path = self._resume_checkpoint_path(iteration)
                        optimizer = (
                            self.torch_trainer.optimizer
                            if self.config.training.backend == "torch"
                            else None
                        )
                        save_checkpoint(
                            resume_checkpoint_path,
                            self.model,
                            self.config,
                            iteration,
                            optimizer=optimizer,
                            replay_buffer=self.replay_buffer,
                            metadata=self._checkpoint_metadata(
                                {
                                    "self_play_metrics": self_play_metrics,
                                    "training_metrics": training_metrics,
                                    "checkpoint_kind": "resume",
                                }
                            ),
                        )
                        update_latest_alias(resume_checkpoint_path, latest_resume_checkpoint)
                        saved_resume_checkpoint = True
                        self.logger.update_manifest(
                            latest_checkpoint=str(latest_checkpoint),
                            latest_global_checkpoint=str(latest_resume_checkpoint),
                            latest_iteration=iteration,
                            latest_snapshot_iteration=latest_snapshot_iteration,
                        )
                    stop_reason = "wall_clock_limit"
                    break

            completed_at = datetime.now().astimezone().isoformat()
            self.logger.update_manifest(
                status="completed",
                completed_at=completed_at,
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
            if pending_self_play_batch is not None:
                with suppress(BaseException):
                    pending_self_play_batch.future.result()
            if overlap_executor is not None:
                overlap_executor.shutdown(wait=True)
            self.logger.close()

    def _training_wall_clock_limit_seconds(self) -> float:
        minutes = float(self.config.training.wall_clock_limit_minutes)
        if minutes <= 0.0:
            return 0.0
        return minutes * 60.0

    def load_weights(self, checkpoint_path: str | Path) -> dict[str, Any]:
        optimizer = (
            self.torch_trainer.optimizer if self.config.training.backend == "torch" else None
        )
        return load_checkpoint(
            checkpoint_path,
            self.model,
            optimizer=optimizer,
            replay_buffer=self.replay_buffer,
            # AdamW restores moments to each parameter's device. Ordinary step
            # counters must stay on the host to avoid per-parameter GPU reads.
            # Fused and capturable groups move their own counters as required.
            map_location="cpu",
        )

    def _transfer_checkpoint(self, checkpoint_path: str | Path) -> TransferSummary:
        return ModelScaler.transfer_checkpoint(
            checkpoint_path,
            game_name=self.config.game,
            observation_shape=self.game.observation_shape,
            action_size=self.game.action_size,
            target_model=self.model,
            target_replay_buffer=self.replay_buffer,
        )

    def _configure_transfer_depth_warmup(self, summary: TransferSummary) -> None:
        warmup_iterations = max(0, int(self.config.training.transfer_depth_warmup_iterations))
        if warmup_iterations <= 0 or not summary.added_block_indices:
            self._transfer_depth_warmup = None
            self.model.reset_block_scales()
            return
        start_scale = float(self.config.training.transfer_depth_warmup_start_scale)
        if start_scale <= 0.0:
            raise ValueError("transfer_depth_warmup_start_scale must be positive.")
        self._transfer_depth_warmup = TransferDepthWarmupState(
            added_block_indices=summary.added_block_indices,
            warmup_iterations=warmup_iterations,
            start_scale=start_scale,
            cosine=self.smooth_transfer_depth,
        )

    def _restore_transfer_depth_warmup(self, checkpoint: dict[str, Any]) -> None:
        metadata = checkpoint.get("metadata") or {}
        payload = metadata.get("transfer_depth_warmup")
        if not isinstance(payload, dict):
            self._transfer_depth_warmup = None
            self.model.reset_block_scales()
            return
        added_block_indices = tuple(int(index) for index in payload.get("added_block_indices", []))
        warmup_iterations = int(payload.get("warmup_iterations", 0))
        start_scale = float(payload.get("start_scale", 1.0))
        if warmup_iterations <= 0 or not added_block_indices:
            self._transfer_depth_warmup = None
            self.model.reset_block_scales()
            return
        self._transfer_depth_warmup = TransferDepthWarmupState(
            added_block_indices=added_block_indices,
            warmup_iterations=warmup_iterations,
            start_scale=start_scale,
            cosine=payload.get("schedule") == "cosine",
        )

    def _transfer_depth_warmup_manifest(self) -> dict[str, Any] | None:
        if self._transfer_depth_warmup is None:
            return None
        return {
            "added_block_indices": list(self._transfer_depth_warmup.added_block_indices),
            "warmup_iterations": self._transfer_depth_warmup.warmup_iterations,
            "start_scale": self._transfer_depth_warmup.start_scale,
            **({"schedule": "cosine"} if self._transfer_depth_warmup.cosine else {}),
        }

    def _checkpoint_metadata(self, base: dict[str, Any]) -> dict[str, Any]:
        metadata = dict(base)
        if self._transfer_depth_warmup is not None:
            metadata["transfer_depth_warmup"] = self._transfer_depth_warmup_manifest()
            metadata["transfer_depth_scale"] = self._current_transfer_depth_scale()
        return metadata

    def _transfer_depth_scale_for_iteration(self, iteration: int) -> float:
        state = self._transfer_depth_warmup
        if state is None:
            return 1.0
        if iteration <= 0:
            return 0.0
        if state.warmup_iterations <= 1:
            return 1.0
        if iteration >= state.warmup_iterations:
            return 1.0
        progress = float(iteration - 1) / float(state.warmup_iterations - 1)
        if state.cosine:
            # Ease in and out without a large final jump in the new blocks' contribution.
            weight = 0.5 * (1 - math.cos(math.pi * progress))
            return state.start_scale + (1 - state.start_scale) * weight
        return math.exp(
            math.log(state.start_scale) + progress * (math.log(1.0) - math.log(state.start_scale))
        )

    def _current_transfer_depth_scale(self) -> float:
        state = self._transfer_depth_warmup
        if state is None:
            return 1.0
        indices = state.added_block_indices
        if not indices:
            return 1.0
        return float(self.model.blocks[indices[0]].residual_scale.item())

    def _apply_transfer_depth_warmup(self, iteration: int) -> None:
        state = self._transfer_depth_warmup
        if state is None:
            self.model.reset_block_scales()
            return
        scale = self._transfer_depth_scale_for_iteration(iteration)
        self.model.set_block_scales({index: scale for index in state.added_block_indices})

    def _create_model_on_device(self, device: torch.device) -> BoardGameNetwork:
        return BoardGameNetwork(
            observation_shape=self.game.observation_shape,
            action_size=self.game.action_size,
            config=self.config.model,
        ).to(device)

    def _copy_model_to_device(
        self,
        model: BoardGameNetwork | None,
        device: torch.device,
    ) -> BoardGameNetwork | None:
        if model is None:
            return None
        model_device = next(model.parameters()).device
        if model_device == device:
            model.eval()
            return model
        copied_model = self._create_model_on_device(device)
        load_model_state_dict(copied_model, model.state_dict())
        copied_model.eval()
        return copied_model

    def _optimize_inference_model(self, model: nn.Module, device: torch.device) -> nn.Module:
        model.eval()
        if device.type != "cpu":
            return model
        example = torch.zeros(
            (1, *self.game.observation_shape),
            dtype=torch.float32,
            device=device,
        )
        with torch.inference_mode():
            traced_model = torch.jit.trace(model, example)
            return torch.jit.freeze(traced_model)

    def _prepare_inference_model(
        self,
        model: BoardGameNetwork | None,
        device: torch.device,
    ) -> nn.Module | None:
        copied_model = self._copy_model_to_device(model, device)
        if copied_model is None:
            return None
        return self._optimize_inference_model(copied_model, device)

    def _load_inference_model_from_checkpoint(
        self,
        checkpoint_path: Path,
        device: torch.device,
    ) -> nn.Module:
        model = self._create_model_on_device(device)
        load_checkpoint(checkpoint_path, model, map_location=device)
        optimized_model = self._optimize_inference_model(model, device)
        optimized_model.eval()
        return optimized_model

    def _should_run_monitor(self, iteration: int, interval: int) -> bool:
        if interval <= 0:
            return False
        return iteration % interval == 0

    def _lag_snapshot_interval(self) -> int | None:
        if not self.config.evaluation.enabled:
            return None
        if not self.config.evaluation.compare_with_checkpoint_lags:
            return None
        interval = max(0, int(self.config.evaluation.compare_with_checkpoint_lag_interval))
        if interval <= 0:
            return None
        stride = interval
        for lag in self.config.evaluation.compare_with_checkpoint_lags:
            lag_value = max(1, int(lag))
            stride = math.gcd(stride, lag_value)
        return max(1, stride)

    def _should_save_reference_snapshot(self, iteration: int) -> bool:
        if not self.config.evaluation.enabled:
            return iteration == self.config.training.iterations
        stride = self._lag_snapshot_interval()
        if stride is not None and iteration % stride == 0:
            return True
        return iteration == self.config.training.iterations

    def _should_save_resume_checkpoint(self, iteration: int) -> bool:
        interval = max(1, int(self.config.training.checkpoint_every))
        return iteration % interval == 0 or iteration == self.config.training.iterations

    def _reference_snapshot_path(self, iteration: int) -> Path:
        return self.logger.checkpoint_path(f"{self.config.experiment_name}_iter_{iteration:03d}.pt")

    def _resume_checkpoint_path(self, iteration: int) -> Path:
        return self.logger.checkpoint_path(
            f"{self.config.experiment_name}_resume_iter_{iteration:03d}.pt"
        )

    def _record_iteration_checkpoint(self, iteration: int, checkpoint_path: Path) -> None:
        if (
            self._iteration_checkpoint_history
            and self._iteration_checkpoint_history[-1][0] == iteration
        ):
            self._iteration_checkpoint_history[-1] = (iteration, checkpoint_path)
            return
        self._iteration_checkpoint_history.append((iteration, checkpoint_path))

    def _checkpoint_lag_monitor_specs(self, iteration: int) -> list[tuple[int, int, Path]]:
        specs: list[tuple[int, int, Path]] = []
        seen_lags: set[int] = set()
        history_by_iteration = dict(self._iteration_checkpoint_history)
        for lag in self.config.evaluation.compare_with_checkpoint_lags:
            lag_value = int(lag)
            if lag_value <= 0 or lag_value in seen_lags:
                continue
            seen_lags.add(lag_value)
            reference_iteration = iteration - lag_value
            if reference_iteration < 0:
                continue
            checkpoint_path = history_by_iteration.get(reference_iteration)
            if checkpoint_path is None:
                continue
            specs.append((lag_value, reference_iteration, checkpoint_path))
        specs.sort(key=lambda item: item[0])
        return specs

    def _should_run_evaluation_matches(self, iteration: int) -> bool:
        if not self.config.evaluation.enabled:
            return False
        if self.reference_bot is not None and self._should_run_monitor(
            iteration,
            self.config.evaluation.reference_bot_interval,
        ):
            return True
        if self.config.evaluation.compare_with_random and self._should_run_monitor(
            iteration,
            self.config.evaluation.compare_with_random_interval,
        ):
            return True
        if self.config.evaluation.compare_with_bootstrap and self._should_run_monitor(
            iteration,
            self.config.evaluation.compare_with_bootstrap_interval,
        ):
            return True
        if self._should_run_monitor(
            iteration,
            self.config.evaluation.compare_with_checkpoint_lag_interval,
        ):
            return bool(self._checkpoint_lag_monitor_specs(iteration))
        return False

    def _autotune_inference_devices(self) -> dict[str, Any]:
        selection: dict[str, Any] = {
            "benchmarked": False,
            "training_device": str(self.device),
            "min_speedup": _AUTO_INFERENCE_MIN_SPEEDUP,
            "self_play": {
                "requested": self.config.self_play.device,
                "selected": str(self.self_play_device),
            },
            "evaluation": {
                "requested": self.config.evaluation.device,
                "selected": str(self.evaluation_device),
            },
        }
        if self.device.type != "mps" or not torch.backends.mps.is_available():
            return selection

        candidate_devices = self._autotune_candidate_devices()
        if len(candidate_devices) < 2:
            return selection
        selection["candidates"] = [str(device) for device in candidate_devices]

        if self.config.self_play.device == "auto":
            stage_selection = self._benchmark_inference_stage(
                stage_name="self_play",
                candidate_devices=candidate_devices,
                benchmark=self._benchmark_self_play_device,
            )
            selection["self_play"] = stage_selection
            self.self_play_device = torch.device(stage_selection["selected"])
            selection["benchmarked"] = True

        if self.config.evaluation.device == "auto" and self.config.evaluation.enabled:
            stage_selection = self._benchmark_inference_stage(
                stage_name="evaluation",
                candidate_devices=candidate_devices,
                benchmark=self._benchmark_evaluation_device,
            )
            selection["evaluation"] = stage_selection
            self.evaluation_device = torch.device(stage_selection["selected"])
            selection["benchmarked"] = True

        return selection

    def _autotune_candidate_devices(self) -> list[torch.device]:
        candidates = [torch.device("cpu")]
        if torch.backends.mps.is_available():
            candidates.append(torch.device("mps"))
        return candidates

    def _benchmark_inference_stage(
        self,
        *,
        stage_name: str,
        candidate_devices: list[torch.device],
        benchmark: Any,
    ) -> dict[str, Any]:
        default_device = resolve_inference_device("auto", self.device)
        timings: dict[str, float] = {}
        errors: dict[str, str] = {}
        for device in candidate_devices:
            key = str(device)
            try:
                timings[key] = float(benchmark(device))
            except Exception as exc:
                timings[key] = float("inf")
                errors[key] = str(exc)
        selected_device = _select_benchmarked_inference_device(default_device, timings)
        timing_summary = ", ".join(
            f"{device}={seconds:.3f}s" for device, seconds in sorted(timings.items())
        )
        self.console.print(
            f"[dim]Inference autotune ({stage_name}): {timing_summary} -> {selected_device}[/dim]"
        )
        payload = {
            "requested": "auto",
            "default": str(default_device),
            "selected": str(selected_device),
            "timings_seconds": timings,
        }
        if errors:
            payload["errors"] = errors
        return payload

    def _benchmark_states(self, count: int, *, seed_offset: int) -> list[Any]:
        states: list[Any] = []
        state = self.game.initial_state()
        rng = np.random.default_rng(self.config.seed + seed_offset)
        while len(states) < max(1, count):
            states.append(state)
            legal_actions = self.game.legal_actions(state)
            if not legal_actions:
                state = self.game.initial_state()
                continue
            action = int(rng.choice(legal_actions))
            next_state = self.game.next_state(state, action)
            state = self.game.initial_state() if self.game.is_terminal(next_state) else next_state
        return states

    def _benchmark_self_play_device(self, device: torch.device) -> float:
        benchmark_model = self._prepare_inference_model(self.model, device)
        assert benchmark_model is not None
        evaluator = TorchPolicyValueEvaluator(self.game, benchmark_model, device)
        states = self._benchmark_states(
            _AUTO_INFERENCE_SELF_PLAY_SEARCHES + 1,
            seed_offset=1_003,
        )
        warmup_rng = np.random.default_rng(self.config.seed + 11)
        MCTS(self.game, evaluator, self.config.mcts, warmup_rng).search(
            states[0],
            temperature=self.config.mcts.root_temperature,
            add_exploration_noise=True,
        )
        synchronize_torch_device(device)

        benchmark_rng = np.random.default_rng(self.config.seed + 12)
        started = time.perf_counter()
        for state in states[1:]:
            MCTS(self.game, evaluator, self.config.mcts, benchmark_rng).search(
                state,
                temperature=self.config.mcts.root_temperature,
                add_exploration_noise=True,
            )
        synchronize_torch_device(device)
        return time.perf_counter() - started

    def _benchmark_evaluation_device(self, device: torch.device) -> float:
        candidate_model = self._prepare_inference_model(self.model, device)
        opponent_model = self._prepare_inference_model(self.model, device)
        assert candidate_model is not None
        assert opponent_model is not None
        evaluators = {
            0: TorchPolicyValueEvaluator(self.game, candidate_model, device),
            1: TorchPolicyValueEvaluator(self.game, opponent_model, device),
        }
        states = self._benchmark_states(
            _AUTO_INFERENCE_EVALUATION_SEARCHES + 1,
            seed_offset=2_009,
        )
        warmup_rng = np.random.default_rng(self.config.seed + 21)
        warmup_state = states[0]
        warmup_player = self.game.current_player(warmup_state)
        MCTS(self.game, evaluators[warmup_player], self.config.mcts, warmup_rng).search(
            warmup_state,
            temperature=self.config.evaluation.temperature,
            add_exploration_noise=False,
        )
        synchronize_torch_device(device)

        benchmark_rng = np.random.default_rng(self.config.seed + 22)
        started = time.perf_counter()
        for state in states[1:]:
            active_player = self.game.current_player(state)
            MCTS(self.game, evaluators[active_player], self.config.mcts, benchmark_rng).search(
                state,
                temperature=self.config.evaluation.temperature,
                add_exploration_noise=False,
            )
        synchronize_torch_device(device)
        return time.perf_counter() - started

    @cached_property
    def torch_trainer(self) -> TorchTrainerBackend:
        return self._make_trainer()

    def _reset_trainer(self) -> None:
        self.torch_trainer = self._make_trainer()

    def _make_trainer(self, *, optimizer_factory=None) -> TorchTrainerBackend:
        return TorchTrainerBackend(
            self.model,
            self.config,
            self.device,
            self.rng,
            optimizer_factory=optimizer_factory,
        )

    def _validate_evaluation_configuration(self) -> None:
        if self.config.evaluation.games_per_iteration < 1:
            raise ValueError("evaluation.games_per_iteration must be >= 1.")
        if self.config.evaluation.wall_clock_interval_minutes < 0:
            raise ValueError("evaluation.wall_clock_interval_minutes must be >= 0.")
        if self.config.evaluation.reference_bot_interval < 0:
            raise ValueError("evaluation.reference_bot_interval must be >= 0.")
        if self.config.evaluation.compare_with_random_interval < 0:
            raise ValueError("evaluation.compare_with_random_interval must be >= 0.")
        if self.config.evaluation.compare_with_bootstrap_interval < 0:
            raise ValueError("evaluation.compare_with_bootstrap_interval must be >= 0.")
        if self.config.evaluation.compare_with_checkpoint_lag_interval < 0:
            raise ValueError("evaluation.compare_with_checkpoint_lag_interval must be >= 0.")
        for lag in self.config.evaluation.compare_with_checkpoint_lags:
            if int(lag) <= 0:
                raise ValueError("evaluation.compare_with_checkpoint_lags must contain > 0.")
        self._validate_replay_sampling_configuration()

    def _validate_replay_sampling_configuration(self) -> None:
        strategy = self.config.training.replay_sampling_strategy
        if strategy not in {"uniform", "outcome_weighted"}:
            raise ValueError(
                "training.replay_sampling_strategy must be 'uniform' or 'outcome_weighted'."
            )
        if self.config.training.wall_clock_limit_minutes < 0:
            raise ValueError("training.wall_clock_limit_minutes must be >= 0.")
        for name, value in (
            (
                "replay_decisive_sampling_weight",
                self.config.training.replay_decisive_sampling_weight,
            ),
            ("replay_draw_sampling_weight", self.config.training.replay_draw_sampling_weight),
            (
                "replay_truncated_sampling_weight",
                self.config.training.replay_truncated_sampling_weight,
            ),
        ):
            if value < 0:
                raise ValueError(f"training.{name} must be >= 0.")
        for name, value in (
            ("self_play.game_record_budget", self.config.self_play.game_record_budget),
            ("evaluation.game_record_budget", self.config.evaluation.game_record_budget),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0 when set.")
        if self.config.self_play.workers < 1:
            raise ValueError("self_play.workers must be >= 1.")

    def _self_play_replay_config(self) -> ReplayCaptureConfig:
        enabled = bool(self.config.self_play.keep_game_records)
        return ReplayCaptureConfig(
            enabled=enabled,
            record_root_visits=enabled and bool(self.config.self_play.record_root_visits),
            budget=self.config.self_play.game_record_budget,
        )

    def _evaluation_replay_config(self) -> ReplayCaptureConfig:
        enabled = self.config.evaluation.keep_game_records
        if enabled is None:
            enabled = self.config.self_play.keep_game_records
        record_root_visits = self.config.evaluation.record_root_visits
        if record_root_visits is None:
            record_root_visits = self.config.self_play.record_root_visits
        budget = self.config.evaluation.game_record_budget
        if budget is None:
            budget = self.config.self_play.game_record_budget
        return ReplayCaptureConfig(
            enabled=bool(enabled),
            record_root_visits=bool(enabled) and bool(record_root_visits),
            budget=budget,
        )

    @staticmethod
    def _select_record_candidates(
        candidates: list[ReplayRecordCandidate],
        budget: int | None,
    ) -> list[ReplayRecordCandidate]:
        if not candidates:
            return []
        if budget is None:
            return sorted(candidates, key=lambda candidate: candidate.game_index)
        if budget <= 0:
            return []
        ranked = sorted(
            candidates,
            key=lambda candidate: (candidate.interest_score, -candidate.game_index),
            reverse=True,
        )[:budget]
        return sorted(ranked, key=lambda candidate: candidate.game_index)

    def _write_selected_game_records(
        self,
        candidates: list[ReplayRecordCandidate],
        budget: int | None,
    ) -> None:
        for candidate in self._select_record_candidates(candidates, budget):
            payload = self._build_game_record(
                category=candidate.category,
                iteration=candidate.iteration,
                game_index=candidate.game_index,
                states=candidate.states,
                moves=candidate.moves,
                winner=candidate.winner,
                truncated=candidate.truncated,
            )
            self.logger.write_game_record(candidate.category, candidate.game_index, payload)

    @staticmethod
    def _self_play_record_interest(
        outcome_kind: str,
        move_count: int,
        max_moves: int,
        move_stats: list[MoveStatistics],
    ) -> float:
        base = {
            "decisive": 100.0,
            "truncated": 60.0,
            "draw": 20.0,
        }.get(outcome_kind, 0.0)
        avg_entropy = (
            float(np.mean([move.policy_entropy for move in move_stats])) if move_stats else 0.0
        )
        avg_root_confidence = (
            float(np.mean([abs(move.root_value) for move in move_stats])) if move_stats else 0.0
        )
        length_fraction = float(move_count) / float(max(1, max_moves))
        return base + (10.0 * avg_entropy) + (5.0 * avg_root_confidence) + (3.0 * length_fraction)

    @staticmethod
    def _evaluation_record_interest(
        candidate_value: float,
        truncated: bool,
        move_count: int,
        max_moves: int,
    ) -> float:
        if candidate_value > 0:
            base = 120.0
        elif candidate_value < 0:
            base = 100.0
        elif truncated:
            base = 50.0
        else:
            base = 20.0
        length_fraction = float(move_count) / float(max(1, max_moves))
        return base + (5.0 * length_fraction)

    @staticmethod
    def _rate_per_second(amount: float, seconds: float) -> float:
        if seconds <= 0:
            return 0.0
        return amount / seconds

    def _self_play_training_overlap_enabled(self) -> bool:
        if not self.config.training.overlap_self_play:
            return False
        if int(self.config.self_play.games_per_iteration) <= 0:
            return False
        return self.self_play_device != self.device

    def _build_iteration_timing_metrics(
        self,
        *,
        self_play_metrics: dict[str, float],
        training_metrics: dict[str, float],
        self_play_seconds: float,
        self_play_wait_seconds: float,
        self_play_overlapped: bool,
        training_seconds: float,
        checkpoint_seconds: float,
        evaluation_seconds: float,
        evaluation_due: bool,
        saved_reference_snapshot: bool,
        saved_resume_checkpoint: bool,
        iteration_seconds: float,
    ) -> dict[str, float]:
        self_play_games = float(self_play_metrics.get("games", 0.0))
        self_play_examples = float(self_play_metrics.get("examples", 0.0))
        sampled_examples = float(training_metrics.get("sampled_examples", 0.0))
        overlap_saved_seconds = max(
            0.0,
            (self_play_seconds + training_seconds + checkpoint_seconds + evaluation_seconds)
            - iteration_seconds,
        )
        return {
            "self_play_seconds": self_play_seconds,
            "self_play_wait_seconds": self_play_wait_seconds,
            "training_seconds": training_seconds,
            "checkpoint_seconds": checkpoint_seconds,
            "evaluation_seconds": evaluation_seconds,
            "iteration_seconds": iteration_seconds,
            "self_play_overlap_requested": (1.0 if self.config.training.overlap_self_play else 0.0),
            "self_play_overlap_enabled": (
                1.0 if self._self_play_training_overlap_enabled() else 0.0
            ),
            "self_play_overlapped": 1.0 if self_play_overlapped else 0.0,
            "overlap_saved_seconds": overlap_saved_seconds,
            "self_play_games_per_second": self._rate_per_second(
                self_play_games,
                self_play_seconds,
            ),
            "self_play_examples_per_second": self._rate_per_second(
                self_play_examples,
                self_play_seconds,
            ),
            "training_samples_per_second": self._rate_per_second(
                sampled_examples,
                training_seconds,
            ),
            "evaluation_due": 1.0 if evaluation_due else 0.0,
            "reference_snapshot_saved": 1.0 if saved_reference_snapshot else 0.0,
            "resume_checkpoint_saved": 1.0 if saved_resume_checkpoint else 0.0,
        }

    def _train_iteration(self, steps_override: int | None = None) -> dict[str, float]:
        if len(self.replay_buffer) == 0:
            return {"buffer_size": 0.0, "skipped": 1.0}
        training_steps = (
            int(steps_override)
            if steps_override is not None
            else self.config.training.epochs_per_iteration * self.config.training.steps_per_epoch
        )
        if training_steps <= 0:
            return {
                "buffer_size": float(len(self.replay_buffer)),
                "sampled_examples": 0.0,
                "training_steps": 0.0,
                "skipped": 1.0,
            }
        if self.config.training.backend == "lightning":
            from selfplay.training.lightning_backend import train_with_lightning

            sample_count = self.config.training.batch_size * training_steps
            examples = self._sample_examples(sample_count)
            summary = train_with_lightning(self.model, examples, self.config, self.device)
            buffer_metrics = TorchTrainerBackend._buffer_metrics(self.replay_buffer)
            sampled_metrics = TorchTrainerBackend._sampled_metrics(
                ReplayBuffer.count_outcomes(examples)
            )
            return {
                "total_loss": summary.total_loss,
                "policy_loss": summary.policy_loss,
                "value_loss": summary.value_loss,
                "buffer_size": float(len(self.replay_buffer)),
                "sampled_examples": float(summary.examples),
                "training_steps": float(training_steps),
                "lightning_examples": float(summary.examples),
                **buffer_metrics,
                **sampled_metrics,
            }
        return self.torch_trainer.train_iteration(
            self.replay_buffer,
            steps_override=training_steps,
        )

    def _sample_examples(self, sample_count: int) -> list[TrainingExample]:
        return self.replay_buffer.sample_examples(
            sample_count,
            self.rng,
            sampling_weights=self._replay_sampling_weights(),
        )

    def _replay_sampling_weights(self) -> dict[str, float] | None:
        strategy = self.config.training.replay_sampling_strategy
        if strategy == "uniform":
            return None
        if strategy != "outcome_weighted":
            raise ValueError(f"Unsupported replay sampling strategy: {strategy}")
        return {
            "decisive": float(self.config.training.replay_decisive_sampling_weight),
            "draw": float(self.config.training.replay_draw_sampling_weight),
            "truncated": float(self.config.training.replay_truncated_sampling_weight),
        }

    def _run_timed_self_play(
        self,
        iteration: int,
        search_model: nn.Module | None = None,
    ) -> SelfPlayBatchResult:
        started = time.perf_counter()
        if search_model is None:
            examples, metrics = self._run_self_play(iteration)
        else:
            examples, metrics = self._run_self_play_with_model(iteration, search_model)
        return SelfPlayBatchResult(
            iteration=iteration,
            examples=examples,
            metrics=metrics,
            seconds=time.perf_counter() - started,
        )

    def _submit_overlapped_self_play(
        self,
        executor: ThreadPoolExecutor,
        iteration: int,
    ) -> PendingSelfPlayBatch:
        search_model = self._prepare_inference_model(self.model, self.self_play_device)
        assert search_model is not None
        return PendingSelfPlayBatch(
            iteration=iteration,
            future=executor.submit(self._run_timed_self_play, iteration, search_model),
        )

    @staticmethod
    def _resolve_pending_self_play(batch: PendingSelfPlayBatch) -> SelfPlayBatchResult:
        result = batch.future.result()
        if result.iteration != batch.iteration:
            raise RuntimeError(
                "Mismatched self-play batch iteration: "
                f"expected {batch.iteration}, got {result.iteration}"
            )
        return result

    def _run_self_play(self, iteration: int) -> tuple[list[TrainingExample], dict[str, float]]:
        search_model = self._prepare_inference_model(self.model, self.self_play_device)
        assert search_model is not None
        return self._run_self_play_with_model(iteration, search_model)

    def _run_self_play_with_model(
        self,
        iteration: int,
        search_model: nn.Module,
    ) -> tuple[list[TrainingExample], dict[str, float]]:
        replay_config = self._self_play_replay_config()
        game_count = max(0, int(self.config.self_play.games_per_iteration))
        worker_count = self._search_worker_count(self.self_play_device, game_count)
        evaluator = self._make_policy_value_evaluator(
            self.game,
            search_model,
            self.self_play_device,
            worker_count,
        )
        try:

            def play_game(game_index: int) -> SelfPlayGameResult:
                return self._play_self_play_game(
                    iteration,
                    game_index,
                    evaluator,
                    replay_config,
                    self._self_play_seed(iteration, game_index),
                )

            results = self._run_game_tasks_in_threads(worker_count, game_count, play_game)
        finally:
            evaluator.close()
        all_examples: list[TrainingExample] = []
        outcomes: list[float] = []
        lengths: list[int] = []
        entropies: list[float] = []
        truncated_games = 0
        true_draw_games = 0
        record_candidates: list[ReplayRecordCandidate] = []

        for result in results:
            all_examples.extend(result.examples)
            outcomes.append(result.value_for_player_zero)
            lengths.append(result.move_count)
            entropies.extend(result.policy_entropies)
            truncated_games += 1 if result.truncated else 0
            true_draw_games += (
                1 if (not result.truncated and result.value_for_player_zero == 0.0) else 0
            )
            if result.record_candidate is not None:
                record_candidates.append(result.record_candidate)

        self._write_selected_game_records(record_candidates, replay_config.budget)

        metrics = {
            "games": float(game_count),
            "examples": float(len(all_examples)),
            "avg_length": float(np.mean(lengths)) if lengths else 0.0,
            "draws": float(true_draw_games),
            "player_0_wins": float(sum(1 for value in outcomes if value > 0)),
            "player_1_wins": float(sum(1 for value in outcomes if value < 0)),
            "truncated_games": float(truncated_games),
            "draw_rate": float(true_draw_games) / float(len(outcomes)) if outcomes else 0.0,
            "decisive_rate": float(np.mean([1.0 if value != 0 else 0.0 for value in outcomes])),
            "player_0_win_rate": float(np.mean([1.0 if value > 0 else 0.0 for value in outcomes])),
            "player_1_win_rate": float(np.mean([1.0 if value < 0 else 0.0 for value in outcomes])),
            "truncated_rate": (float(truncated_games) / float(len(outcomes)) if outcomes else 0.0),
            "avg_policy_entropy": float(np.mean(entropies)) if entropies else 0.0,
            "buffer_size": float(len(self.replay_buffer) + len(all_examples)),
            "workers_used": float(worker_count),
        }
        return all_examples, metrics

    def _play_self_play_game(
        self,
        iteration: int,
        game_index: int,
        evaluator: TorchPolicyValueEvaluator[Any] | BatchedPolicyValueEvaluator[Any],
        replay_config: ReplayCaptureConfig,
        game_seed: int,
    ) -> SelfPlayGameResult:
        return serial(
            self.self_play_steps(
                iteration,
                game_index,
                evaluator,
                replay_config,
                game_seed,
                configured_game(self.config),
            )
        )

    def self_play_steps(
        self,
        iteration: int,
        game_index: int,
        evaluator: Any,
        replay_config: ReplayCaptureConfig,
        game_seed: int,
        game: Any,
    ) -> GameSteps[SelfPlayGameResult]:
        game_rng = np.random.default_rng(game_seed)
        mcts = MCTS(game, evaluator, self.config.mcts, game_rng)
        state = game.seeded_initial_state(game_seed)
        recorded_states = [state] if replay_config.enabled else None
        move_stats: list[MoveStatistics] | None = [] if replay_config.enabled else None
        pending_examples: list[dict[str, Any]] = []
        policy_entropies: list[float] = []
        move_index = 0

        while not game.is_terminal(state) and move_index < self.config.self_play.max_moves_per_game:
            temperature = (
                self.config.mcts.root_temperature
                if move_index < self.config.self_play.sample_move_cutoff
                else 0.0
            )
            search_result = yield Move(mcts, state, temperature, noise=True)
            action = search_result.action
            current_player = game.current_player(state)
            policy_target = game.canonicalize_policy(state, search_result.improved_policy)
            legal_mask = game.canonicalize_policy(
                state,
                self._legal_action_mask_from_actions(search_result.legal_actions),
            )

            pending_examples.append(
                {
                    "state_tensor": game.encode_state(state),
                    "policy_target": policy_target,
                    "player": current_player,
                    "action_mask": legal_mask,
                }
            )
            if move_stats is not None:
                move_stats.append(
                    MoveStatistics(
                        move_index=move_index,
                        player=current_player,
                        action=action,
                        action_label=game.action_to_string(state, action),
                        root_value=search_result.root_value,
                        policy_entropy=search_result.policy_entropy,
                        visit_count=int(search_result.visit_counts.sum()),
                        root_visit_distribution=(
                            [
                                (candidate_action, probability)
                                for candidate_action, probability in search_result.top_actions()
                            ]
                            if replay_config.record_root_visits
                            else []
                        ),
                    )
                )
            policy_entropies.append(search_result.policy_entropy)
            state = game.next_state_unchecked(state, action)
            if recorded_states is not None:
                recorded_states.append(state)
            move_index += 1

        truncated = not game.is_terminal(state)
        value_for_player_zero = 0.0 if truncated else game.terminal_value(state, 0)
        winner = None
        if value_for_player_zero > 0:
            winner = 0
        elif value_for_player_zero < 0:
            winner = 1
        outcome_kind = (
            "truncated" if truncated else "draw" if value_for_player_zero == 0 else "decisive"
        )
        examples: list[TrainingExample] = []
        for record in pending_examples:
            record["value_target"] = (
                value_for_player_zero if record["player"] == 0 else -value_for_player_zero
            )
            metadata = dict(record.get("metadata", {}))
            metadata.update(
                {
                    "outcome_kind": outcome_kind,
                    "truncated": truncated,
                    "winner": winner,
                    "self_play_iteration": iteration,
                    "game_index": game_index,
                }
            )
            record["metadata"] = metadata
            examples.append(TrainingExample(**record))

        record_candidate: ReplayRecordCandidate | None = None
        if recorded_states is not None and move_stats is not None:
            record_candidate = ReplayRecordCandidate(
                category=f"selfplay_iter_{iteration:03d}",
                iteration=iteration,
                game_index=game_index,
                states=recorded_states,
                moves=move_stats,
                winner=winner,
                truncated=truncated,
                interest_score=self._self_play_record_interest(
                    outcome_kind=outcome_kind,
                    move_count=move_index,
                    max_moves=self.config.self_play.max_moves_per_game,
                    move_stats=move_stats,
                ),
            )

        return SelfPlayGameResult(
            game_index=game_index,
            examples=examples,
            value_for_player_zero=value_for_player_zero,
            move_count=move_index,
            policy_entropies=policy_entropies,
            truncated=truncated,
            record_candidate=record_candidate,
        )

    def _run_match_suite(
        self,
        iteration: int,
        bootstrap_model: nn.Module | None,
        games_per_iteration: int,
        category_prefix: str,
        *,
        force_all_monitors: bool = False,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        replay_config = self._evaluation_replay_config()
        game_count = max(0, int(games_per_iteration))
        if (
            category_prefix == "eval"
            and self.reference_bot is not None
            and (
                force_all_monitors
                or self._should_run_monitor(
                    iteration,
                    self.config.evaluation.reference_bot_interval,
                )
            )
        ):
            results, record_candidates = self._collect_match_results(
                iteration,
                opponent_model=None,
                reference_bot=self.reference_bot,
                games_per_iteration=game_count,
                category_prefix=category_prefix,
                opponent_key="bot",
            )
            self._write_selected_game_records(record_candidates, replay_config.budget)
            metrics.update(self._summarize_match_results("vs_bot", results))

        if (
            category_prefix == "eval"
            and self.config.evaluation.compare_with_random
            and (
                force_all_monitors
                or self._should_run_monitor(
                    iteration,
                    self.config.evaluation.compare_with_random_interval,
                )
            )
        ):
            results, record_candidates = self._collect_match_results(
                iteration,
                opponent_model=None,
                reference_bot=None,
                games_per_iteration=game_count,
                category_prefix=category_prefix,
                opponent_key="random",
            )
            self._write_selected_game_records(record_candidates, replay_config.budget)
            metrics.update(self._summarize_match_results("vs_random", results))

        if (
            category_prefix == "eval"
            and self.config.evaluation.compare_with_bootstrap
            and bootstrap_model is not None
            and (
                force_all_monitors
                or self._should_run_monitor(
                    iteration,
                    self.config.evaluation.compare_with_bootstrap_interval,
                )
            )
        ):
            results, record_candidates = self._collect_match_results(
                iteration,
                opponent_model=bootstrap_model,
                reference_bot=None,
                games_per_iteration=game_count,
                category_prefix=category_prefix,
                opponent_key="bootstrap",
            )
            self._write_selected_game_records(record_candidates, replay_config.budget)
            metrics.update(self._summarize_match_results("vs_bootstrap", results))

        if category_prefix == "eval" and (
            force_all_monitors
            or self._should_run_monitor(
                iteration,
                self.config.evaluation.compare_with_checkpoint_lag_interval,
            )
        ):
            for lag, reference_iteration, checkpoint_path in self._checkpoint_lag_monitor_specs(
                iteration
            ):
                lag_model = self._load_inference_model_from_checkpoint(
                    checkpoint_path,
                    self.evaluation_device,
                )
                opponent_key = f"lag_{lag:03d}"
                prefix = f"vs_lag_{lag:03d}"
                results, record_candidates = self._collect_match_results(
                    iteration,
                    opponent_model=lag_model,
                    reference_bot=None,
                    games_per_iteration=game_count,
                    category_prefix=category_prefix,
                    opponent_key=opponent_key,
                )
                self._write_selected_game_records(record_candidates, replay_config.budget)
                metrics.update(self._summarize_match_results(prefix, results))
                metrics[f"{prefix}_reference_iteration"] = float(reference_iteration)

        return metrics

    def _collect_match_results(
        self,
        iteration: int,
        opponent_model: nn.Module | None,
        reference_bot: ReferenceBot | None,
        games_per_iteration: int,
        category_prefix: str,
        opponent_key: str,
        start_game_index: int = 0,
    ) -> tuple[list[dict[str, Any]], list[ReplayRecordCandidate]]:
        candidate_model = getattr(self, "_active_evaluation_candidate_model", None)
        if candidate_model is None:
            candidate_model = self._copy_model_to_device(self.model, self.evaluation_device)
        assert candidate_model is not None
        category = f"{category_prefix}_{opponent_key}_iter_{iteration:03d}"
        game_count = max(0, int(games_per_iteration))
        worker_count = self._search_worker_count(self.evaluation_device, game_count)
        candidate_evaluator = self._make_policy_value_evaluator(
            self.game,
            candidate_model,
            self.evaluation_device,
            worker_count,
        )
        opponent_evaluator = (
            self._make_policy_value_evaluator(
                self.game,
                opponent_model,
                self.evaluation_device,
                worker_count,
            )
            if opponent_model is not None
            else None
        )
        try:

            def play_game(offset: int) -> dict[str, Any]:
                game_index = start_game_index + offset
                return self._play_evaluation_game(
                    candidate_evaluator=candidate_evaluator,
                    opponent_evaluator=opponent_evaluator,
                    reference_bot=reference_bot,
                    candidate_player=game_index % 2,
                    game_index=game_index,
                    evaluation_seed=self._evaluation_seed(iteration, game_index, game_index % 2),
                    category=category,
                )

            results = self._run_game_tasks_in_threads(worker_count, game_count, play_game)
        finally:
            candidate_evaluator.close()
            if opponent_evaluator is not None:
                opponent_evaluator.close()
        record_candidates: list[ReplayRecordCandidate] = []
        for result in results:
            if record_candidate := result.get("record_candidate"):
                record_candidates.append(record_candidate)
        return results, record_candidates

    def _evaluation_seed(self, iteration: int, game_index: int, candidate_player: int) -> int:
        return (
            int(self.config.seed) * 1_000_003
            + int(iteration) * 10_007
            + int(game_index) * 97
            + int(candidate_player)
        )

    def _self_play_seed(self, iteration: int, game_index: int) -> int:
        return (
            int(self.config.seed) * 1_000_003 + int(iteration) * 20_011 + int(game_index) * 193 + 17
        )

    def _search_worker_count(self, device: torch.device, games_per_iteration: int) -> int:
        configured = max(1, int(self.config.self_play.workers))
        if configured <= 1:
            return 1
        return min(configured, max(1, int(games_per_iteration)))

    @staticmethod
    def _batched_evaluator_batch_size(worker_count: int) -> int:
        return default_batched_evaluator_batch_size(worker_count)

    @staticmethod
    def _batched_evaluator_wait_ms(device: torch.device) -> float:
        return default_batched_evaluator_wait_ms(device)

    def _make_policy_value_evaluator(
        self,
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
            max_batch_size=self._batched_evaluator_batch_size(worker_count),
            max_wait_ms=self._batched_evaluator_wait_ms(device),
        )

    @staticmethod
    def _run_game_tasks_in_threads(
        worker_count: int,
        game_count: int,
        task: Any,
    ) -> list[Any]:
        if worker_count <= 1 or game_count <= 1:
            return [task(game_index) for game_index in range(game_count)]
        with ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix="selfplay"
        ) as executor:
            return list(executor.map(task, range(game_count)))

    def _run_evaluation(
        self,
        iteration: int,
        bootstrap_model: BoardGameNetwork | None,
        *,
        force_all_monitors: bool = False,
    ) -> dict[str, float]:
        candidate_model = self._prepare_inference_model(self.model, self.evaluation_device)
        bootstrap_inference_model = self._bootstrap_inference_model
        if bootstrap_inference_model is None:
            bootstrap_inference_model = self._prepare_inference_model(
                bootstrap_model,
                self.evaluation_device,
            )
        self._active_evaluation_candidate_model = candidate_model
        try:
            return self._run_match_suite(
                iteration,
                bootstrap_inference_model,
                games_per_iteration=max(0, int(self.config.evaluation.games_per_iteration)),
                category_prefix="eval",
                force_all_monitors=force_all_monitors,
            )
        finally:
            del self._active_evaluation_candidate_model

    def _play_evaluation_game(
        self,
        candidate_evaluator: TorchPolicyValueEvaluator[Any] | BatchedPolicyValueEvaluator[Any],
        opponent_evaluator: TorchPolicyValueEvaluator[Any]
        | BatchedPolicyValueEvaluator[Any]
        | None,
        reference_bot: ReferenceBot | None,
        candidate_player: int,
        game_index: int,
        evaluation_seed: int,
        category: str,
    ) -> dict[str, Any]:
        game_rng = np.random.default_rng(evaluation_seed)
        game = configured_game(self.config)
        state = game.seeded_initial_state(evaluation_seed)
        replay_config = self._evaluation_replay_config()
        recorded_states = [state] if replay_config.enabled else None
        moves: list[MoveStatistics] | None = [] if replay_config.enabled else None
        move_index = 0
        max_moves = (
            self.config.evaluation.max_moves_per_game or self.config.self_play.max_moves_per_game
        )

        while not game.is_terminal(state) and move_index < max_moves:
            active_player = game.current_player(state)
            if move_index < self.config.evaluation.random_opening_moves:
                legal_actions = game.legal_actions(state)
                action = int(game_rng.choice(legal_actions))
                root_value = 0.0
                visit_distribution = [(action, 1.0)]
            elif active_player == candidate_player:
                search = MCTS(game, candidate_evaluator, self.config.mcts, game_rng).search(
                    state,
                    temperature=self.config.evaluation.temperature,
                    add_exploration_noise=False,
                )
                action = search.action
                root_value = search.root_value
                visit_distribution = (
                    search.top_actions() if replay_config.record_root_visits else []
                )
            elif reference_bot is not None:
                bot_move = reference_bot.select_action(state, game_rng)
                action = int(bot_move.action)
                root_value = float(bot_move.root_value)
                visit_distribution = (
                    list(bot_move.move_distribution) if replay_config.record_root_visits else []
                )
            elif opponent_evaluator is None:
                legal_actions = game.legal_actions(state)
                action = int(game_rng.choice(legal_actions))
                root_value = 0.0
                visit_distribution = [(action, 1.0)]
            else:
                search = MCTS(game, opponent_evaluator, self.config.mcts, game_rng).search(
                    state,
                    temperature=self.config.evaluation.temperature,
                    add_exploration_noise=False,
                )
                action = search.action
                root_value = search.root_value
                visit_distribution = (
                    search.top_actions() if replay_config.record_root_visits else []
                )

            if moves is not None:
                moves.append(
                    MoveStatistics(
                        move_index=move_index,
                        player=active_player,
                        action=action,
                        action_label=game.action_to_string(state, action),
                        root_value=root_value,
                        policy_entropy=0.0,
                        visit_count=0,
                        root_visit_distribution=visit_distribution,
                    )
                )
            state = game.next_state(state, action)
            if recorded_states is not None:
                recorded_states.append(state)
            move_index += 1

        truncated = not game.is_terminal(state)
        value_for_player_zero = 0.0 if truncated else game.terminal_value(state, 0)
        candidate_value = value_for_player_zero if candidate_player == 0 else -value_for_player_zero

        record_candidate: ReplayRecordCandidate | None = None
        if recorded_states is not None and moves is not None:
            record_candidate = ReplayRecordCandidate(
                category=category,
                iteration=None,
                game_index=game_index,
                states=recorded_states,
                moves=moves,
                winner=(
                    0 if value_for_player_zero > 0 else 1 if value_for_player_zero < 0 else None
                ),
                truncated=truncated,
                interest_score=self._evaluation_record_interest(
                    candidate_value=candidate_value,
                    truncated=truncated,
                    move_count=move_index,
                    max_moves=max_moves,
                ),
            )

        return {
            "candidate_value": candidate_value,
            "moves": move_index,
            "draw": 1.0 if candidate_value == 0 else 0.0,
            "truncated": 1.0 if truncated else 0.0,
            "record_candidate": record_candidate,
        }

    @staticmethod
    def _summarize_match_results(
        prefix: str,
        results: list[dict[str, Any]],
    ) -> dict[str, float]:
        values = [result["candidate_value"] for result in results]
        moves = [result["moves"] for result in results]
        truncated = float(sum(result.get("truncated", 0.0) for result in results))
        wins = float(sum(1 for value in values if value > 0))
        draws = float(
            sum(
                1
                for result in results
                if result["candidate_value"] == 0 and not bool(result.get("truncated", 0.0))
            )
        )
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

    def _serialize_position(self, state: Any) -> dict[str, Any]:
        return {
            "player": self.game.current_player(state),
            "player_name": self.game.player_name(self.game.current_player(state)),
            "state": self.game.serialize_state(state),
            "rendered": self.game.render(state),
            "legal_actions": [
                self.game.action_to_string(state, action)
                for action in self.game.legal_actions(state)
            ],
        }

    def _build_game_record(
        self,
        category: str,
        iteration: int | None,
        game_index: int,
        states: list[Any],
        moves: list[MoveStatistics],
        winner: int | None,
        truncated: bool,
    ) -> dict[str, Any]:
        positions = [self._serialize_position(state) for state in states]
        return {
            "category": category,
            "iteration": iteration,
            "game_index": game_index,
            "game": self.game.name,
            "game_metadata": self.game.metadata(),
            "config": {
                "experiment_name": self.config.experiment_name,
                "mcts": asdict(self.config.mcts),
            },
            "winner": winner,
            "truncated": truncated,
            "positions": positions,
            "moves": [
                {
                    "move_index": move.move_index,
                    "player": move.player,
                    "player_name": self.game.player_name(move.player),
                    "action": move.action,
                    "action_label": move.action_label,
                    "root_value": move.root_value,
                    "policy_entropy": move.policy_entropy,
                    "visit_count": move.visit_count,
                    "root_visit_distribution": [
                        {
                            "action": action,
                            "action_label": self.game.action_to_string(
                                states[move.move_index],
                                action,
                            ),
                            "probability": probability,
                        }
                        for action, probability in move.root_visit_distribution
                    ],
                }
                for move in moves
            ],
        }


def load_record(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
