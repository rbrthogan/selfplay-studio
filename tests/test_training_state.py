from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch

from selfplay.config.schema import ExperimentConfig
from selfplay.core.types import TrainingExample
from selfplay.models import BoardGameNetwork
from selfplay.training.checkpoints import save_checkpoint
from selfplay.training.pipeline import AlphaZeroPipeline


def make_config(tmp_path: Path, name: str, iterations: int) -> ExperimentConfig:
    config = ExperimentConfig()
    config.experiment_name = name
    config.game = "tictactoe"
    config.logging.root_dir = str(tmp_path / name / "run")
    config.logging.checkpoint_dir = str(tmp_path / name / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.training.iterations = iterations
    config.training.epochs_per_iteration = 1
    config.training.steps_per_epoch = 1
    config.training.batch_size = 1
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16
    config.self_play.games_per_iteration = 1
    config.self_play.max_moves_per_game = 9
    config.self_play.replay_buffer_size = 16
    config.evaluation.enabled = False
    return config


def make_example(pipeline: AlphaZeroPipeline) -> TrainingExample:
    state = pipeline.game.initial_state()
    action_mask = pipeline.game.canonicalize_policy(
        state,
        pipeline.game.legal_action_mask(state),
    ).astype(np.float32)
    policy_target = action_mask / action_mask.sum()
    return TrainingExample(
        state_tensor=pipeline.game.encode_state(state).astype(np.float32),
        policy_target=policy_target,
        value_target=0.0,
        player=pipeline.game.current_player(state),
        action_mask=action_mask,
        metadata={"outcome_kind": "draw", "truncated": False},
    )


def self_play_metrics() -> dict[str, float]:
    return {
        "games": 1.0,
        "examples": 1.0,
        "avg_length": 1.0,
        "draws": 1.0,
        "player_0_wins": 0.0,
        "player_1_wins": 0.0,
        "truncated_games": 0.0,
        "draw_rate": 1.0,
        "decisive_rate": 0.0,
        "player_0_win_rate": 0.0,
        "player_1_win_rate": 0.0,
        "truncated_rate": 0.0,
        "avg_policy_entropy": 0.0,
        "buffer_size": 1.0,
    }


def optimizer_steps(optimizer: torch.optim.Optimizer) -> list[int]:
    steps: list[int] = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is None:
            continue
        if isinstance(step, torch.Tensor):
            steps.append(int(step.item()))
        else:
            steps.append(int(step))
    return steps


def metric_steps(metrics_path: Path, stream: str) -> list[int]:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [int(row["step"]) for row in rows if row["stream"] == stream]


def metric_rows(metrics_path: Path, stream: str) -> list[dict[str, object]]:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [row for row in rows if row["stream"] == stream]


def transfer_depth_scale(start_scale: float, warmup_iterations: int, iteration: int) -> float:
    if iteration <= 0:
        return 0.0
    if warmup_iterations <= 1 or iteration >= warmup_iterations:
        return 1.0
    progress = float(iteration - 1) / float(warmup_iterations - 1)
    return float(np.exp(np.log(start_scale) * (1.0 - progress)))


def test_optimizer_state_persists_across_iterations(tmp_path: Path) -> None:
    config = make_config(tmp_path, "persist", iterations=2)
    pipeline = AlphaZeroPipeline(config)
    example = make_example(pipeline)
    pipeline._run_self_play = lambda iteration: ([example], self_play_metrics())  # type: ignore[method-assign]

    pipeline.run()

    steps = optimizer_steps(pipeline.torch_trainer.optimizer)
    assert steps
    assert max(steps) == 2
    assert min(steps) == 2


def test_resume_loads_optimizer_state_and_continues_iteration_count(tmp_path: Path) -> None:
    first_config = make_config(tmp_path, "first", iterations=1)
    first_pipeline = AlphaZeroPipeline(first_config)
    first_example = make_example(first_pipeline)
    first_pipeline._run_self_play = (  # type: ignore[method-assign]
        lambda iteration: ([first_example], self_play_metrics())
    )
    first_result = first_pipeline.run()

    resumed_config = make_config(tmp_path, "resumed", iterations=2)
    resumed_pipeline = AlphaZeroPipeline(resumed_config)
    resumed_example = make_example(resumed_pipeline)
    resumed_pipeline._run_self_play = (  # type: ignore[method-assign]
        lambda iteration: ([resumed_example], self_play_metrics())
    )

    resumed_pipeline.run(initial_checkpoint=Path(first_result["checkpoint"]))

    metrics_path = tmp_path / "resumed" / "run" / "metrics.jsonl"
    assert metric_steps(metrics_path, "self_play") == [2]
    assert metric_steps(metrics_path, "training") == [2]

    steps = optimizer_steps(resumed_pipeline.torch_trainer.optimizer)
    assert steps
    assert max(steps) == 2
    assert min(steps) == 2


def test_resume_restores_replay_buffer_contents(tmp_path: Path) -> None:
    first_config = make_config(tmp_path, "buffer-first", iterations=1)
    first_pipeline = AlphaZeroPipeline(first_config)
    first_example = make_example(first_pipeline)
    first_pipeline._run_self_play = (  # type: ignore[method-assign]
        lambda iteration: ([first_example], self_play_metrics())
    )
    first_result = first_pipeline.run()

    resumed_config = make_config(tmp_path, "buffer-resumed", iterations=2)
    resumed_pipeline = AlphaZeroPipeline(resumed_config)
    resumed_example = make_example(resumed_pipeline)
    observed_buffer_sizes: list[int] = []

    def resumed_self_play(iteration: int) -> tuple[list[TrainingExample], dict[str, float]]:
        del iteration
        observed_buffer_sizes.append(len(resumed_pipeline.replay_buffer))
        return [resumed_example], self_play_metrics()

    resumed_pipeline._run_self_play = resumed_self_play  # type: ignore[method-assign]
    resumed_pipeline.run(initial_checkpoint=Path(first_result["checkpoint"]))

    assert observed_buffer_sizes == [1]
    assert len(resumed_pipeline.replay_buffer) == 2


def test_cosine_transfer_eases_new_blocks_and_preserves_legacy_resume(tmp_path: Path) -> None:
    from types import SimpleNamespace

    config = make_config(tmp_path, "depth-warmup", iterations=12)
    config.model.residual_blocks = 2
    config.training.transfer_depth_warmup_iterations = 10
    config.training.transfer_depth_warmup_start_scale = 1e-4
    pipeline = AlphaZeroPipeline(config)
    pipeline.smooth_transfer_depth = True
    pipeline._configure_transfer_depth_warmup(SimpleNamespace(added_block_indices=(1,)))
    scales = [pipeline._transfer_depth_scale_for_iteration(i) for i in range(11)]
    assert scales[0] == 0 and scales[1] == 1e-4 and scales[-1] == 1
    assert np.all(np.diff(scales) > 0) and max(np.diff(scales)) < 0.18
    assert scales[-2] > 0.96
    pipeline._apply_transfer_depth_warmup(9)
    assert float(pipeline.model.blocks[0].residual_scale) == 1
    checkpoint = {"metadata": pipeline._checkpoint_metadata({})}
    pipeline.smooth_transfer_depth = False
    pipeline._restore_transfer_depth_warmup(checkpoint)
    assert pipeline._transfer_depth_scale_for_iteration(9) == scales[9]
    del checkpoint["metadata"]["transfer_depth_warmup"]["schedule"]
    pipeline.smooth_transfer_depth = True
    pipeline._restore_transfer_depth_warmup(checkpoint)
    assert 0.35 < pipeline._transfer_depth_scale_for_iteration(9) < 0.36


def test_resume_restores_transfer_depth_warmup_state(tmp_path: Path) -> None:
    import pytest

    source_config = make_config(tmp_path, "transfer-source", iterations=1)
    source_model = BoardGameNetwork((3, 3, 3), 9, source_config.model)
    source_checkpoint = tmp_path / "transfer-source.pt"
    save_checkpoint(source_checkpoint, source_model, source_config, iteration=1)

    transferred_config = make_config(tmp_path, "transfer-first", iterations=2)
    transferred_config.model.residual_blocks = 3
    transferred_config.training.transfer_depth_warmup_iterations = 4
    transferred_config.training.transfer_depth_warmup_start_scale = 1e-3
    transferred_pipeline = AlphaZeroPipeline(transferred_config)
    transferred_example = make_example(transferred_pipeline)
    observed_first_run_scales: list[float] = []

    def first_self_play(iteration: int) -> tuple[list[TrainingExample], dict[str, float]]:
        del iteration
        observed_first_run_scales.append(
            float(transferred_pipeline.model.blocks[1].residual_scale.item())
        )
        return [transferred_example], self_play_metrics()

    transferred_pipeline._run_self_play = first_self_play  # type: ignore[method-assign]
    first_result = transferred_pipeline.run(transfer_checkpoint=source_checkpoint)

    resumed_config = make_config(tmp_path, "transfer-resumed", iterations=3)
    resumed_config.model.residual_blocks = 3
    resumed_config.training.transfer_depth_warmup_iterations = 4
    resumed_config.training.transfer_depth_warmup_start_scale = 1e-3
    resumed_pipeline = AlphaZeroPipeline(resumed_config)
    resumed_example = make_example(resumed_pipeline)
    observed_resumed_scales: list[float] = []

    def resumed_self_play(iteration: int) -> tuple[list[TrainingExample], dict[str, float]]:
        del iteration
        observed_resumed_scales.append(
            float(resumed_pipeline.model.blocks[1].residual_scale.item())
        )
        return [resumed_example], self_play_metrics()

    resumed_pipeline._run_self_play = resumed_self_play  # type: ignore[method-assign]
    resumed_pipeline.run(initial_checkpoint=Path(first_result["checkpoint"]))

    assert observed_first_run_scales == pytest.approx(
        [
            transfer_depth_scale(1e-3, 4, 1),
            transfer_depth_scale(1e-3, 4, 2),
        ]
    )
    assert observed_resumed_scales == pytest.approx([transfer_depth_scale(1e-3, 4, 3)])


def test_overlap_self_play_trains_on_warm_buffer_before_adding_new_games(tmp_path: Path) -> None:
    config = make_config(tmp_path, "overlap", iterations=1)
    config.training.overlap_self_play = True
    pipeline = AlphaZeroPipeline(config)
    pipeline.replay_buffer.extend([make_example(pipeline)])

    training_started = threading.Event()
    observed_train_buffer_sizes: list[int] = []
    observed_self_play_buffer_sizes: list[int] = []

    def fake_train_iteration() -> dict[str, float]:
        observed_train_buffer_sizes.append(len(pipeline.replay_buffer))
        training_started.set()
        return {
            "total_loss": 1.0,
            "policy_loss": 0.5,
            "value_loss": 0.5,
            "buffer_size": float(len(pipeline.replay_buffer)),
            "sampled_examples": 1.0,
        }

    def fake_run_self_play_with_model(
        iteration: int,
        search_model: object,
    ) -> tuple[list[TrainingExample], dict[str, float]]:
        del iteration, search_model
        observed_self_play_buffer_sizes.append(len(pipeline.replay_buffer))
        assert training_started.wait(timeout=2.0)
        return [make_example(pipeline)], self_play_metrics()

    pipeline._train_iteration = fake_train_iteration  # type: ignore[method-assign]
    pipeline._run_self_play_with_model = fake_run_self_play_with_model  # type: ignore[method-assign]
    pipeline._self_play_training_overlap_enabled = lambda: True  # type: ignore[method-assign]
    pipeline.run()

    assert observed_train_buffer_sizes == [1]
    assert observed_self_play_buffer_sizes == [1]
    assert len(pipeline.replay_buffer) == 2

    timing_row = metric_rows(tmp_path / "overlap" / "run" / "metrics.jsonl", "timing")[-1]
    assert timing_row["metrics"]["self_play_overlapped"] == 1.0
    assert timing_row["metrics"]["self_play_overlap_enabled"] == 1.0


def test_overlap_waits_for_buffer_warmup_before_switching_on(tmp_path: Path) -> None:
    config = make_config(tmp_path, "overlap-warmup", iterations=1)
    config.training.overlap_self_play = True
    pipeline = AlphaZeroPipeline(config)
    example = make_example(pipeline)
    call_order: list[tuple[str, int]] = []

    def fake_self_play(iteration: int) -> tuple[list[TrainingExample], dict[str, float]]:
        del iteration
        call_order.append(("self_play", len(pipeline.replay_buffer)))
        return [example], self_play_metrics()

    def fake_train_iteration() -> dict[str, float]:
        call_order.append(("training", len(pipeline.replay_buffer)))
        return {
            "total_loss": 1.0,
            "policy_loss": 0.5,
            "value_loss": 0.5,
            "buffer_size": float(len(pipeline.replay_buffer)),
            "sampled_examples": 1.0,
        }

    pipeline._run_self_play = fake_self_play  # type: ignore[method-assign]
    pipeline._train_iteration = fake_train_iteration  # type: ignore[method-assign]
    pipeline.run()

    assert call_order == [("self_play", 0), ("training", 1)]
    timing_row = metric_rows(tmp_path / "overlap-warmup" / "run" / "metrics.jsonl", "timing")[-1]
    assert timing_row["metrics"]["self_play_overlap_requested"] == 1.0
    assert timing_row["metrics"]["self_play_overlapped"] == 0.0


def test_checkpoint_every_throttles_resume_checkpoint_writes(tmp_path: Path) -> None:
    config = make_config(tmp_path, "checkpoint-interval", iterations=3)
    config.training.checkpoint_every = 2
    pipeline = AlphaZeroPipeline(config)
    example = make_example(pipeline)
    pipeline._run_self_play = lambda iteration: ([example], self_play_metrics())  # type: ignore[method-assign]

    result = pipeline.run()

    checkpoint_dir = tmp_path / "checkpoint-interval" / "run" / "checkpoints"
    checkpoint_names = sorted(path.name for path in checkpoint_dir.glob("*.pt"))
    assert checkpoint_names == [
        "checkpoint-interval_iter_003.pt",
        "checkpoint-interval_resume_iter_002.pt",
        "checkpoint-interval_resume_iter_003.pt",
    ]
    assert Path(result["checkpoint"]).exists()


def test_sparse_monitoring_skips_evaluation_work_when_no_monitor_is_due(tmp_path: Path) -> None:
    config = make_config(tmp_path, "sparse-monitor", iterations=2)
    config.evaluation.enabled = True
    config.evaluation.compare_with_bootstrap = False
    config.evaluation.compare_with_checkpoint_lags = [10]
    config.evaluation.compare_with_checkpoint_lag_interval = 10
    pipeline = AlphaZeroPipeline(config)
    example = make_example(pipeline)
    pipeline._run_self_play = lambda iteration: ([example], self_play_metrics())  # type: ignore[method-assign]

    def unexpected(*args: object, **kwargs: object) -> dict[str, float]:
        raise AssertionError("_run_evaluation should not be called when no monitor is due")

    pipeline._run_evaluation = unexpected  # type: ignore[method-assign]
    pipeline.run()

    metrics_path = tmp_path / "sparse-monitor" / "run" / "metrics.jsonl"
    evaluation_rows = metric_rows(metrics_path, "evaluation")
    assert len(evaluation_rows) == 2
    assert all(row["metrics"].get("evaluation_skipped") == 1.0 for row in evaluation_rows)


def test_iteration_lag_monitor_uses_iteration_history(tmp_path: Path) -> None:
    config = make_config(tmp_path, "iteration-lag", iterations=1)
    config.evaluation.enabled = True
    config.evaluation.compare_with_checkpoint_lags = [10]
    config.evaluation.compare_with_checkpoint_lag_interval = 10

    pipeline = AlphaZeroPipeline(config)
    pipeline._iteration_checkpoint_history = [
        (0, Path("bootstrap.pt")),
        (10, Path("iter_010.pt")),
        (20, Path("iter_020.pt")),
    ]

    assert pipeline._checkpoint_lag_monitor_specs(20) == [(10, 10, Path("iter_010.pt"))]
