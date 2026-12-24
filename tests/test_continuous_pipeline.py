from __future__ import annotations

import json
import queue
import warnings
from pathlib import Path

import torch

from selfplay.config.schema import ExperimentConfig
from selfplay.dashboard.repository import RunRepository
from selfplay.training import AlphaZeroPipeline, ContinuousAlphaZeroPipeline, create_pipeline
from selfplay.training.continuous import (
    _configure_inference_process_threads,
    _continuous_actor_main,
    _continuous_evaluation_main,
    _resolve_wall_clock_evaluation_request,
    _worker_config,
    _worker_payload,
)


def make_continuous_config(
    tmp_path: Path,
    name: str,
    *,
    iterations: int,
    evaluation_enabled: bool = False,
    max_replay_passes_per_game: float = 16.0,
) -> ExperimentConfig:
    config = ExperimentConfig()
    config.experiment_name = name
    config.game = "tictactoe"
    config.logging.root_dir = str(tmp_path / "runs" / name)
    config.logging.checkpoint_dir = str(tmp_path / "checkpoints" / name)
    config.logging.tensorboard = False
    config.training.mode = "continuous"
    config.training.device = "cpu"
    config.training.iterations = iterations
    config.training.epochs_per_iteration = 1
    config.training.steps_per_epoch = 1
    config.training.batch_size = 1
    config.training.checkpoint_every = 1
    config.training.actor_sync_interval = 1
    config.training.replay_warmup_examples = 1
    config.training.max_replay_passes_per_game = max_replay_passes_per_game
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16
    config.self_play.games_per_iteration = 1
    config.self_play.max_moves_per_game = 9
    config.self_play.replay_buffer_size = 16
    config.self_play.workers = 1
    config.self_play.keep_game_records = False
    config.mcts.simulations = 4
    config.evaluation.enabled = evaluation_enabled
    config.evaluation.mode = "async_sidecar"
    config.evaluation.games_per_iteration = 1
    config.evaluation.compare_with_bootstrap = evaluation_enabled
    config.evaluation.compare_with_bootstrap_interval = 1
    config.evaluation.compare_with_checkpoint_lags = []
    config.evaluation.keep_game_records = False
    return config


def read_metrics(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def read_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_create_pipeline_selects_continuous_mode(tmp_path: Path) -> None:
    config = make_continuous_config(tmp_path, "factory", iterations=1)
    pipeline = create_pipeline(config)
    assert isinstance(pipeline, ContinuousAlphaZeroPipeline)


def test_create_pipeline_defaults_to_continuous_mode() -> None:
    config = ExperimentConfig()
    pipeline = create_pipeline(config)
    assert isinstance(pipeline, ContinuousAlphaZeroPipeline)


def test_create_pipeline_warns_for_deprecated_synchronous_mode() -> None:
    config = ExperimentConfig()
    config.training.mode = "synchronous"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        pipeline = create_pipeline(config)
    assert isinstance(pipeline, AlphaZeroPipeline)
    assert any(issubclass(item.category, DeprecationWarning) for item in caught)


def test_continuous_pipeline_runs_and_dashboard_can_load_summary(tmp_path: Path) -> None:
    config = make_continuous_config(tmp_path, "continuous-smoke", iterations=2)
    pipeline = create_pipeline(config)
    result = pipeline.run()

    manifest = read_manifest(tmp_path / "runs" / "continuous-smoke" / "run.json")
    metrics = read_metrics(tmp_path / "runs" / "continuous-smoke" / "metrics.jsonl")

    assert Path(result["checkpoint"]).exists()
    assert manifest["training_mode"] == "continuous"
    assert manifest["current_policy_version"] >= 2
    assert Path(str(manifest["latest_actor_checkpoint"])).exists()
    assert [row["step"] for row in metrics if row["stream"] == "training"] == [1, 2]
    assert [row["step"] for row in metrics if row["stream"] == "self_play"] == [1, 2]
    assert [row["step"] for row in metrics if row["stream"] == "timing"] == [1, 2]
    first = next(row for row in metrics if row["stream"] == "timing")["metrics"]
    assert "result_queue_depth" in first
    assert first["actor_policy_lag_sum"] == first["actor_policy_lag_max"] == 0
    for row in metrics:
        if row["stream"] == "timing":
            measured = row["metrics"]
            assert 0 <= measured["actor_policy_lag_max"] <= measured["actor_policy_lag_sum"]
            assert measured["actor_policy_lag_max"] <= measured["published_policy_version"]

    repo = RunRepository(tmp_path / "runs")
    summary = repo.load_run_summary("continuous-smoke")
    assert summary["manifest"]["training_mode"] == "continuous"
    assert "training" in summary["latest_metrics"]


def test_continuous_pipeline_resume_keeps_iteration_numbers_monotonic(tmp_path: Path) -> None:
    first_config = make_continuous_config(tmp_path, "continuous-first", iterations=1)
    first_result = create_pipeline(first_config).run()

    resumed_config = make_continuous_config(tmp_path, "continuous-resumed", iterations=2)
    resumed_pipeline = create_pipeline(resumed_config)
    resumed_pipeline.run(initial_checkpoint=Path(first_result["checkpoint"]))

    metrics = read_metrics(tmp_path / "runs" / "continuous-resumed" / "metrics.jsonl")
    manifest = read_manifest(tmp_path / "runs" / "continuous-resumed" / "run.json")

    assert [row["step"] for row in metrics if row["stream"] == "training"] == [2]
    assert manifest["latest_iteration"] == 2
    assert manifest["current_policy_version"] >= 2


def test_continuous_pipeline_sidecar_logs_evaluation_metrics(tmp_path: Path) -> None:
    config = make_continuous_config(
        tmp_path,
        "continuous-eval",
        iterations=1,
        evaluation_enabled=True,
    )
    create_pipeline(config).run()

    metrics = read_metrics(tmp_path / "runs" / "continuous-eval" / "metrics.jsonl")
    manifest = read_manifest(tmp_path / "runs" / "continuous-eval" / "run.json")
    evaluation_rows = [row for row in metrics if row["stream"] == "evaluation"]

    assert evaluation_rows
    assert "vs_bootstrap_games" in evaluation_rows[-1]["metrics"]
    assert manifest["latest_evaluated_iteration"] >= 1


def test_continuous_pipeline_sidecar_can_trigger_from_wall_clock(tmp_path: Path) -> None:
    config = make_continuous_config(
        tmp_path,
        "continuous-wall-clock-eval",
        iterations=1,
        evaluation_enabled=True,
    )
    config.evaluation.reference_bot = "auto"
    config.evaluation.reference_bot_interval = 999
    config.evaluation.compare_with_bootstrap = False
    config.evaluation.compare_with_checkpoint_lags = []
    config.evaluation.wall_clock_interval_minutes = 1e-6
    create_pipeline(config).run()

    metrics = read_metrics(tmp_path / "runs" / "continuous-wall-clock-eval" / "metrics.jsonl")
    timing_rows = [row for row in metrics if row["stream"] == "timing"]
    evaluation_rows = [row for row in metrics if row["stream"] == "evaluation"]

    assert evaluation_rows
    assert "vs_bot_games" in evaluation_rows[-1]["metrics"]
    assert any(
        float(row["metrics"].get("evaluation_requested_wall_clock", 0.0)) == 1.0
        for row in timing_rows
    )


def test_wall_clock_evaluation_request_skips_busy_sidecar() -> None:
    due, next_deadline = _resolve_wall_clock_evaluation_request(
        elapsed_seconds=125.0,
        next_deadline_seconds=60.0,
        interval_seconds=60.0,
        requested_iteration=20,
        completed_iteration=10,
    )

    assert due is False
    assert next_deadline == 180.0

    due, next_deadline = _resolve_wall_clock_evaluation_request(
        elapsed_seconds=181.0,
        next_deadline_seconds=180.0,
        interval_seconds=60.0,
        requested_iteration=20,
        completed_iteration=20,
    )

    assert due is True
    assert next_deadline == 240.0


def test_configure_inference_process_threads_clamps_cpu_workers(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    monkeypatch.setattr(
        torch,
        "set_num_threads",
        lambda value: calls.append(("threads", int(value))),
    )
    monkeypatch.setattr(
        torch,
        "set_num_interop_threads",
        lambda value: calls.append(("interop", int(value))),
    )

    _configure_inference_process_threads(torch.device("cpu"))

    assert calls == [("threads", 1), ("interop", 1)]


def test_configure_inference_process_threads_leaves_accelerators_alone(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    monkeypatch.setattr(
        torch,
        "set_num_threads",
        lambda value: calls.append(("threads", int(value))),
    )
    monkeypatch.setattr(
        torch,
        "set_num_interop_threads",
        lambda value: calls.append(("interop", int(value))),
    )

    _configure_inference_process_threads(torch.device("mps"))

    assert calls == []


def test_continuous_pipeline_limits_training_steps_to_replay_budget(tmp_path: Path) -> None:
    config = make_continuous_config(
        tmp_path,
        "continuous-budgeted",
        iterations=2,
        max_replay_passes_per_game=0.25,
    )
    config.training.steps_per_epoch = 4
    create_pipeline(config).run()

    metrics = read_metrics(tmp_path / "runs" / "continuous-budgeted" / "metrics.jsonl")
    timing_rows = [row for row in metrics if row["stream"] == "timing"]

    assert timing_rows
    assert any(
        float(row["metrics"]["training_steps_executed"])
        < float(row["metrics"]["training_steps_requested"])
        for row in timing_rows
    )
    assert all("replay_remaining_sample_budget" in row["metrics"] for row in timing_rows)


def test_continuous_pipeline_stops_at_wall_clock_limit(tmp_path: Path) -> None:
    config = make_continuous_config(
        tmp_path,
        "continuous-wall-clock-stop",
        iterations=50,
    )
    config.training.wall_clock_limit_minutes = 1e-6

    result = create_pipeline(config).run()
    manifest = read_manifest(tmp_path / "runs" / "continuous-wall-clock-stop" / "run.json")

    assert result["stop_reason"] == "wall_clock_limit"
    assert manifest["stop_reason"] == "wall_clock_limit"
    assert 1 <= int(manifest["latest_iteration"]) < 50


def test_continuous_worker_config_preserves_inference_devices() -> None:
    config = ExperimentConfig()
    config.training.device = "cuda:0"
    config.self_play.device = "cuda:1"
    config.evaluation.device = "cuda:2"

    worker_config = _worker_config(
        {
            "experiment_name": config.experiment_name,
            "game": config.game,
            "seed": config.seed,
            "mcts": {},
            "self_play": {"device": "cuda:1"},
            "training": {"device": "cuda:0"},
            "evaluation": {"device": "cuda:2"},
            "logging": {},
            "model": {},
        },
        suffix="actor-0",
        evaluation_enabled=True,
    )

    assert worker_config.training.device == "cpu"
    assert worker_config.self_play.device == "cuda:1"
    assert worker_config.evaluation.device == "cuda:2"


def test_continuous_workers_keep_parent_auto_placement() -> None:
    config = ExperimentConfig()
    config.self_play.device = config.evaluation.device = "auto"

    for learner, search, evaluation in [
        ("cuda:1", "cuda:1", "cuda:1"),
        ("mps", "mps", "cpu"),
        ("mps", "cpu", "mps"),
    ]:
        config.training.device = learner
        payload = _worker_payload(config, torch.device(search), torch.device(evaluation))
        worker = _worker_config(payload, suffix="test", evaluation_enabled=True)

        assert worker.training.device == "cpu"
        assert worker.self_play.device == search
        assert worker.evaluation.device == evaluation
        assert config.self_play.device == config.evaluation.device == "auto"


def test_inference_workers_skip_optimizer_startup(tmp_path: Path, monkeypatch) -> None:
    config = make_continuous_config(tmp_path, "worker-init", iterations=1)
    cpu = torch.device("cpu")
    config.self_play.device = config.evaluation.device = "cpu"
    payload = _worker_payload(config, cpu, cpu)

    def unexpected_optimizer(*args, **kwargs):
        raise AssertionError("An inference worker initialized an optimizer")

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim, "AdamW", unexpected_optimizer)
        patch.setattr(
            "selfplay.training.continuous._configure_inference_process_threads", lambda _: None
        )
        _continuous_actor_main(payload, {"stop": True}, queue.Queue(), 0)
        _continuous_evaluation_main(payload, {"stop": True}, queue.Queue(), str(tmp_path))
        harness = AlphaZeroPipeline(config, defer_trainer=True)
    try:
        # A deferred harness can still be reused for training and caches the optimizer.
        optimizer = harness.torch_trainer.optimizer
        assert isinstance(optimizer, torch.optim.AdamW)
        assert harness.torch_trainer.optimizer is optimizer
    finally:
        harness.logger.close()


def test_continuous_actor_uses_configured_self_play_device(
    monkeypatch,
) -> None:
    control = {
        "stop": False,
        "policy_version": 1,
        "policy_iteration": 3,
        "policy_checkpoint": "/tmp/policy.pt",
    }
    result_queue: queue.Queue[dict[str, object]] = queue.Queue()
    seen: dict[str, object] = {}

    class FakeEvaluator:
        def close(self) -> None:
            return None

    class FakeHarness:
        def __init__(self, _config, *, defer_trainer=False) -> None:
            assert defer_trainer
            self.self_play_device = torch.device("cuda:1")
            self.game = object()
            self.model = object()
            self.logger = type("Logger", (), {"close": staticmethod(lambda: None)})()

        def _prepare_inference_model(self, model, device):
            seen["prepare_device"] = str(device)
            assert model is self.model
            return object()

        def _make_policy_value_evaluator(self, game, model, device, worker_count):
            seen["evaluator_device"] = str(device)
            seen["worker_count"] = worker_count
            assert game is self.game
            assert worker_count == 1
            return FakeEvaluator()

        def _self_play_seed(self, iteration: int, game_index: int) -> int:
            return iteration + game_index

        def _play_self_play_game(self, *args):
            control["stop"] = True
            return type(
                "Result",
                (),
                {
                    "value_for_player_zero": 1.0,
                    "move_count": 4,
                    "policy_entropies": [0.1],
                    "truncated": False,
                    "examples": [],
                },
            )()

    def fake_load_checkpoint(_path, _model, *, map_location):
        seen["load_device"] = str(map_location)

    monkeypatch.setattr("selfplay.training.continuous.AlphaZeroPipeline", FakeHarness)
    monkeypatch.setattr("selfplay.training.continuous.load_checkpoint", fake_load_checkpoint)

    _continuous_actor_main(
        {
            "experiment_name": "actor-device",
            "game": "tictactoe",
            "seed": 7,
            "mcts": {},
            "self_play": {"device": "cuda:1"},
            "training": {"device": "cuda:0"},
            "evaluation": {"device": "cpu"},
            "logging": {},
            "model": {},
        },
        control,
        result_queue,
        actor_id=0,
    )

    payload = result_queue.get_nowait()
    assert payload["policy_version"] == 1
    assert seen["load_device"] == "cuda:1"
    assert seen["prepare_device"] == "cuda:1"
    assert seen["evaluator_device"] == "cuda:1"
