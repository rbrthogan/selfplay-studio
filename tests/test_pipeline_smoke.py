from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import selfplay.training.pipeline as pipeline_module
from selfplay.config.schema import ExperimentConfig
from selfplay.models import BatchedPolicyValueEvaluator, BoardGameNetwork, TorchPolicyValueEvaluator
from selfplay.training.pipeline import (
    AlphaZeroPipeline,
    SelfPlayGameResult,
    _select_benchmarked_inference_device,
)


@pytest.mark.parametrize("game_name", ["checkers", "connect4", "continuum"])
def test_pipeline_runs_end_to_end(tmp_path: Path, game_name: str) -> None:
    config = ExperimentConfig()
    config.experiment_name = "smoke"
    config.game = game_name
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.training.iterations = 1
    config.training.epochs_per_iteration = 1
    config.training.steps_per_epoch = 1
    config.training.batch_size = 4
    config.model.channels = 16
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 32
    config.self_play.games_per_iteration = 1
    config.self_play.max_moves_per_game = 20
    config.self_play.replay_buffer_size = 64
    config.mcts.simulations = 4
    config.evaluation.games_per_iteration = 1
    config.evaluation.compare_with_bootstrap = True
    config.evaluation.compare_with_bootstrap_interval = 1
    config.evaluation.compare_with_checkpoint_lags = []
    config.evaluation.random_opening_moves = 2

    pipeline = AlphaZeroPipeline(config)
    result = pipeline.run()

    assert Path(result["checkpoint"]).exists()
    assert (tmp_path / "run" / "metrics.jsonl").exists()
    manifest_path = tmp_path / "run" / "run.json"
    assert manifest_path.exists()
    assert any((tmp_path / "run" / "checkpoints").glob("*.pt"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["self_play_device"] == "cpu"
    assert manifest["evaluation_device"] == "cpu"
    assert manifest["inference_device_selection"]["self_play"]["selected"] == "cpu"
    assert manifest["inference_device_selection"]["evaluation"]["selected"] == "cpu"
    metrics_rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluation_rows = [row for row in metrics_rows if row["stream"] == "evaluation"]
    timing_rows = [row for row in metrics_rows if row["stream"] == "timing"]
    assert evaluation_rows
    assert timing_rows
    assert "vs_bootstrap_games" in evaluation_rows[-1]["metrics"]
    assert "self_play_seconds" in timing_rows[-1]["metrics"]
    assert "self_play_overlap_requested" in timing_rows[-1]["metrics"]
    assert "self_play_overlapped" in timing_rows[-1]["metrics"]
    assert "training_seconds" in timing_rows[-1]["metrics"]
    assert "iteration_seconds" in timing_rows[-1]["metrics"]


def test_pipeline_keeps_training_progress_without_reverting(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "continuous-smoke"
    config.game = "checkers"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.training.iterations = 1
    config.training.epochs_per_iteration = 1
    config.training.steps_per_epoch = 1
    config.training.batch_size = 4
    config.model.channels = 16
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 32
    config.self_play.games_per_iteration = 1
    config.self_play.max_moves_per_game = 20
    config.self_play.replay_buffer_size = 64
    config.mcts.simulations = 4
    config.evaluation.compare_with_random = False
    config.evaluation.compare_with_bootstrap = False
    config.evaluation.compare_with_checkpoint_lags = []

    pipeline = AlphaZeroPipeline(config)
    baseline = {
        name: tensor.detach().clone() for name, tensor in pipeline.model.state_dict().items()
    }

    pipeline._run_self_play = lambda iteration: (  # type: ignore[method-assign]
        [],
        {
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
            "buffer_size": 0.0,
        },
    )

    def fake_train_iteration() -> dict[str, float]:
        with torch.no_grad():
            for parameter in pipeline.model.parameters():
                parameter.add_(1.0)
        return {
            "total_loss": 1.0,
            "policy_loss": 0.5,
            "value_loss": 0.5,
            "buffer_size": 0.0,
        }

    pipeline._train_iteration = fake_train_iteration  # type: ignore[method-assign]
    pipeline._run_evaluation = lambda iteration, bootstrap_model: {  # type: ignore[method-assign]
        "vs_bootstrap_games": 1.0,
        "vs_bootstrap_wins": 0.0,
        "vs_bootstrap_draws": 0.0,
        "vs_bootstrap_losses": 1.0,
        "vs_bootstrap_decisive_games": 1.0,
        "vs_bootstrap_win_rate": 0.0,
        "vs_bootstrap_draw_rate": 0.0,
        "vs_bootstrap_loss_rate": 1.0,
        "vs_bootstrap_decisive_rate": 1.0,
        "vs_bootstrap_avg_length": 1.0,
    }

    pipeline.run()

    assert any(
        not torch.allclose(tensor, baseline[name])
        for name, tensor in pipeline.model.state_dict().items()
    )

    manifest = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert manifest["latest_iteration"] == 1
    assert "latest_checkpoint" in manifest


def test_identical_evaluation_bootstrap_and_lag_share_seeded_openings(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "seeded-eval"
    config.game = "checkers"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.self_play.keep_game_records = False
    config.mcts.simulations = 4
    config.evaluation.games_per_iteration = 4
    config.evaluation.compare_with_random = False
    config.evaluation.compare_with_bootstrap = True
    config.evaluation.compare_with_bootstrap_interval = 1
    config.evaluation.compare_with_checkpoint_lags = [1]
    config.evaluation.compare_with_checkpoint_lag_interval = 1
    config.evaluation.random_opening_moves = 4

    pipeline = AlphaZeroPipeline(config)
    pipeline._iteration_checkpoint_history = [(0, Path("bootstrap.pt"))]
    pipeline._load_inference_model_from_checkpoint = (  # type: ignore[method-assign]
        lambda checkpoint_path, device: copy_model(pipeline)
    )
    metrics = pipeline._run_match_suite(1, copy_model(pipeline), 4, "eval")

    for suffix in (
        "games",
        "wins",
        "draws",
        "losses",
        "decisive_games",
        "win_rate",
        "draw_rate",
        "loss_rate",
        "decisive_rate",
        "truncated_games",
        "truncated_rate",
        "avg_length",
    ):
        assert metrics[f"vs_lag_001_{suffix}"] == metrics[f"vs_bootstrap_{suffix}"]


def test_eval_monitoring_uses_intervals_and_checkpoint_lags(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "eval-monitors"
    config.game = "checkers"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.evaluation.compare_with_random = False
    config.evaluation.compare_with_bootstrap = True
    config.evaluation.compare_with_bootstrap_interval = 5
    config.evaluation.compare_with_checkpoint_lags = [2]
    config.evaluation.compare_with_checkpoint_lag_interval = 5

    pipeline = AlphaZeroPipeline(config)
    pipeline._iteration_checkpoint_history = [
        (0, Path("bootstrap.pt")),
        (3, Path("iter_003.pt")),
    ]
    calls: list[tuple[str, int]] = []

    def fake_collect(
        iteration: int,
        opponent_model: torch.nn.Module | None,
        reference_bot: object | None,
        games_per_iteration: int,
        category_prefix: str,
        opponent_key: str,
        start_game_index: int = 0,
    ) -> tuple[list[dict[str, float | None]], list[object]]:
        del iteration, opponent_model, reference_bot, category_prefix, start_game_index
        calls.append((opponent_key, games_per_iteration))
        return [{"candidate_value": 1.0, "moves": 1, "truncated": 0.0}], []

    pipeline._collect_match_results = fake_collect  # type: ignore[method-assign]
    pipeline._load_inference_model_from_checkpoint = (  # type: ignore[method-assign]
        lambda checkpoint_path, device: copy_model(pipeline)
    )

    off_cycle = pipeline._run_match_suite(4, copy_model(pipeline), 8, "eval")
    assert calls == []
    assert "vs_bootstrap_games" not in off_cycle

    calls.clear()
    on_cycle = pipeline._run_match_suite(5, copy_model(pipeline), 8, "eval")
    assert calls == [
        ("bootstrap", 8),
        ("lag_002", 8),
    ]
    assert on_cycle["vs_bootstrap_games"] == 1.0
    assert on_cycle["vs_lag_002_games"] == 1.0
    assert on_cycle["vs_lag_002_reference_iteration"] == 3.0


def test_eval_monitoring_runs_reference_bot_when_due(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "eval-bot"
    config.game = "connect4"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.evaluation.reference_bot = "auto"
    config.evaluation.reference_bot_interval = 3
    config.evaluation.compare_with_bootstrap = False
    config.evaluation.compare_with_checkpoint_lags = []

    pipeline = AlphaZeroPipeline(config)
    calls: list[tuple[str, int]] = []

    def fake_collect(
        iteration: int,
        opponent_model: torch.nn.Module | None,
        reference_bot: object | None,
        games_per_iteration: int,
        category_prefix: str,
        opponent_key: str,
        start_game_index: int = 0,
    ) -> tuple[list[dict[str, float | None]], list[object]]:
        del iteration, opponent_model, category_prefix, start_game_index
        calls.append((opponent_key, games_per_iteration))
        assert reference_bot is pipeline.reference_bot
        return [{"candidate_value": 1.0, "moves": 1, "truncated": 0.0}], []

    pipeline._collect_match_results = fake_collect  # type: ignore[method-assign]

    off_cycle = pipeline._run_match_suite(2, None, 6, "eval")
    assert calls == []
    assert "vs_bot_games" not in off_cycle

    on_cycle = pipeline._run_match_suite(3, None, 6, "eval")
    assert calls == [("bot", 6)]
    assert on_cycle["vs_bot_games"] == 1.0


def test_self_play_game_record_budget_limits_saved_replays(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "budgeted-replays"
    config.game = "checkers"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.model.channels = 16
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 32
    config.self_play.games_per_iteration = 3
    config.self_play.max_moves_per_game = 20
    config.self_play.replay_buffer_size = 64
    config.self_play.keep_game_records = True
    config.self_play.record_root_visits = False
    config.self_play.game_record_budget = 1
    config.mcts.simulations = 4

    pipeline = AlphaZeroPipeline(config)
    examples, metrics = pipeline._run_self_play(1)

    records = sorted((tmp_path / "run" / "games").glob("selfplay_iter_001_*.json"))
    assert examples
    assert metrics["games"] == 3.0
    assert len(records) == 1

    payload = json.loads(records[0].read_text(encoding="utf-8"))
    assert payload["category"] == "selfplay_iter_001"
    assert payload["positions"]
    assert payload["moves"]


def test_match_summary_separates_true_draws_from_truncations(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "summary-smoke"
    config.game = "checkers"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"

    pipeline = AlphaZeroPipeline(config)
    metrics = pipeline._summarize_match_results(
        "vs_lag_010",
        [
            {"candidate_value": 1.0, "moves": 12, "truncated": 0.0},
            {"candidate_value": 0.0, "moves": 18, "truncated": 0.0},
            {"candidate_value": 0.0, "moves": 20, "truncated": 1.0},
        ],
    )

    assert metrics["vs_lag_010_games"] == 3.0
    assert metrics["vs_lag_010_wins"] == 1.0
    assert metrics["vs_lag_010_draws"] == 1.0
    assert metrics["vs_lag_010_losses"] == 0.0
    assert metrics["vs_lag_010_truncated_games"] == 1.0
    assert metrics["vs_lag_010_decisive_games"] == 1.0
    assert metrics["vs_lag_010_draw_rate"] == 1.0 / 3.0
    assert metrics["vs_lag_010_truncated_rate"] == 1.0 / 3.0


def test_select_benchmarked_inference_device_requires_clear_speedup() -> None:
    default_device = torch.device("cpu")

    assert _select_benchmarked_inference_device(
        default_device,
        {"cpu": 1.0, "mps": 0.96},
    ) == torch.device("cpu")
    assert _select_benchmarked_inference_device(
        default_device,
        {"cpu": 1.0, "mps": 0.82},
    ) == torch.device("mps")


def test_pipeline_autotune_can_pick_mps_per_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ExperimentConfig()
    config.experiment_name = "autotune-smoke"
    config.game = "checkers"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"

    pipeline = AlphaZeroPipeline(config)
    pipeline.device = torch.device("mps")
    pipeline.self_play_device = torch.device("cpu")
    pipeline.evaluation_device = torch.device("cpu")
    monkeypatch.setattr(pipeline_module.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        pipeline,
        "_benchmark_self_play_device",
        lambda device: 1.0 if device.type == "cpu" else 0.75,
    )
    monkeypatch.setattr(
        pipeline,
        "_benchmark_evaluation_device",
        lambda device: 1.0 if device.type == "cpu" else 0.96,
    )

    selection = pipeline._autotune_inference_devices()

    assert selection["benchmarked"] is True
    assert selection["self_play"]["selected"] == "mps"
    assert selection["evaluation"]["selected"] == "cpu"
    assert pipeline.self_play_device == torch.device("mps")
    assert pipeline.evaluation_device == torch.device("cpu")


def test_self_play_workers_preserve_game_order(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "selfplay-workers"
    config.game = "tictactoe"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.self_play.device = "cpu"
    config.self_play.games_per_iteration = 3
    config.self_play.workers = 3
    config.self_play.keep_game_records = False
    config.self_play.max_moves_per_game = 9
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16

    pipeline = AlphaZeroPipeline(config)
    pipeline.self_play_device = torch.device("cpu")

    def fake_self_play_game(
        iteration: int,
        game_index: int,
        evaluator: object,
        replay_config: object,
        game_seed: int,
    ) -> SelfPlayGameResult:
        del iteration, evaluator, replay_config, game_seed
        state = pipeline.game.initial_state()
        action_mask = pipeline.game.canonicalize_policy(
            state,
            pipeline.game.legal_action_mask(state),
        ).astype(np.float32)
        policy_target = action_mask / action_mask.sum()
        example = pipeline_module.TrainingExample(
            state_tensor=pipeline.game.encode_state(state).astype(np.float32),
            policy_target=policy_target,
            value_target=0.0,
            player=pipeline.game.current_player(state),
            action_mask=action_mask,
            metadata={"outcome_kind": "draw", "truncated": False, "game_index": game_index},
        )
        return SelfPlayGameResult(
            game_index=game_index,
            examples=[example],
            value_for_player_zero=0.0,
            move_count=game_index + 1,
            policy_entropies=[float(game_index)],
            truncated=False,
            record_candidate=None,
        )

    pipeline._play_self_play_game = fake_self_play_game  # type: ignore[method-assign]

    examples, metrics = pipeline._run_self_play(1)

    assert [example.metadata["game_index"] for example in examples] == [0, 1, 2]
    assert metrics["workers_used"] == 3.0
    assert metrics["avg_length"] == 2.0


def test_collect_match_results_preserves_game_order_with_workers(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "eval-workers"
    config.game = "tictactoe"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.training.device = "cpu"
    config.evaluation.device = "cpu"
    config.self_play.workers = 3
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16

    pipeline = AlphaZeroPipeline(config)
    pipeline.evaluation_device = torch.device("cpu")
    pipeline._active_evaluation_candidate_model = copy_model(pipeline)

    def fake_evaluation_game(
        candidate_evaluator: object,
        opponent_evaluator: object | None,
        reference_bot: object | None,
        candidate_player: int,
        game_index: int,
        evaluation_seed: int,
        category: str,
    ) -> dict[str, float]:
        del (
            candidate_evaluator,
            opponent_evaluator,
            reference_bot,
            candidate_player,
            evaluation_seed,
            category,
        )
        return {
            "candidate_value": float(game_index),
            "moves": float(game_index + 1),
            "draw": 0.0,
            "truncated": 0.0,
        }

    pipeline._play_evaluation_game = fake_evaluation_game  # type: ignore[method-assign]

    results, record_candidates = pipeline._collect_match_results(
        iteration=3,
        opponent_model=None,
        reference_bot=None,
        games_per_iteration=3,
        category_prefix="eval",
        opponent_key="previous",
        start_game_index=5,
    )

    assert [result["candidate_value"] for result in results] == [5.0, 6.0, 7.0]
    assert record_candidates == []
    del pipeline._active_evaluation_candidate_model


def test_search_workers_allow_parallel_mps_and_disable_cpu_batching(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.experiment_name = "worker-selection"
    config.game = "tictactoe"
    config.logging.root_dir = str(tmp_path / "run")
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints")
    config.logging.tensorboard = False
    config.self_play.workers = 4
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16

    pipeline = AlphaZeroPipeline(config)

    assert pipeline._search_worker_count(torch.device("cpu"), 3) == 3
    assert pipeline._search_worker_count(torch.device("mps"), 3) == 3

    cpu_evaluator = pipeline._make_policy_value_evaluator(
        pipeline.game,
        pipeline.model,
        torch.device("cpu"),
        4,
    )
    assert isinstance(cpu_evaluator, TorchPolicyValueEvaluator)

    mps_evaluator = pipeline._make_policy_value_evaluator(
        pipeline.game,
        pipeline.model,
        torch.device("mps"),
        16,
    )
    assert isinstance(mps_evaluator, BatchedPolicyValueEvaluator)
    assert mps_evaluator.max_batch_size == 32
    assert mps_evaluator.max_wait_seconds == 0.001
    mps_evaluator.close()


def copy_model(pipeline: AlphaZeroPipeline) -> BoardGameNetwork:
    clone = BoardGameNetwork(
        observation_shape=pipeline.game.observation_shape,
        action_size=pipeline.game.action_size,
        config=pipeline.config.model,
    ).to(pipeline.device)
    clone.load_state_dict(pipeline.model.state_dict())
    return clone
