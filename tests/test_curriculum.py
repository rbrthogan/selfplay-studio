from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

from rich.console import Console

from selfplay.config.tiers import DEFAULT_NO_BOT_CURRICULUM_CONTROLLER
from selfplay.probe import ProbeResult
from selfplay.training import curriculum as curriculum_module
from selfplay.training.curriculum import AutoCurriculumRunner, AutoCurriculumSettings


def make_probe(*, recommended_tier: str) -> ProbeResult:
    return ProbeResult(
        game_name="tictactoe",
        num_rollouts=32,
        avg_branching_factor=4.0,
        avg_game_length=6.0,
        draw_rate=0.1,
        truncation_rate=0.0,
        log10_state_space=3.0,
        recommended_tier=recommended_tier,
        recommended_dirichlet_alpha=0.5,
    )


def make_runner(
    tmp_path: Path,
    monkeypatch,
    *,
    recommended_tier: str,
    max_tier: str,
    max_start_tier: str = "Medium",
) -> AutoCurriculumRunner:
    probe_result = make_probe(recommended_tier=recommended_tier)

    class FakeProbe:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def run(self) -> ProbeResult:
            return probe_result

    monkeypatch.setattr(curriculum_module, "GameProbe", FakeProbe)
    return AutoCurriculumRunner.create(
        AutoCurriculumSettings(
            game="tictactoe",
            max_tier=max_tier,
            max_start_tier=max_start_tier,
            plan_only=True,
            probe_rollouts=32,
            run_root=str(tmp_path / "runs"),
        )
    )


def prepare_stage_artifacts(
    runner: AutoCurriculumRunner,
    tmp_path: Path,
    *,
    stage_index: int,
    latest_iteration: int,
    wall_minutes: float,
) -> tuple[Path, Path, Path]:
    stage = runner.manifest["stages"][stage_index]
    tier = str(stage["tier"])
    short_lag, _ = curriculum_module.tier_normalized_checkpoint_lags(tier)

    bootstrap_path = tmp_path / f"{tier.lower()}_bootstrap.pt"
    bootstrap_path.write_text("bootstrap", encoding="utf-8")
    short_path = tmp_path / f"{tier.lower()}_iter_{latest_iteration - short_lag:03d}.pt"
    short_path.write_text("short", encoding="utf-8")
    current_path = tmp_path / f"{tier.lower()}_current.pt"
    current_path.write_text("current", encoding="utf-8")

    stage["wall_seconds"] = wall_minutes * 60.0
    stage["chunks"] = [
        {
            "latest_checkpoint": str(current_path),
            "latest_iteration": latest_iteration,
            "latest_evaluated_iteration": 0,
        }
    ]
    stage["checkpoint_history"] = [
        {"iteration": 0, "path": str(bootstrap_path), "kind": "bootstrap"},
        {
            "iteration": latest_iteration - short_lag,
            "path": str(short_path),
            "kind": "reference",
        },
    ]
    return current_path, short_path, bootstrap_path


def test_auto_curriculum_plan_caps_start_tier_before_max_tier(tmp_path: Path, monkeypatch) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Large",
        max_tier="XLarge",
        max_start_tier="Medium",
    )

    result = runner.run()
    manifest = json.loads((Path(result["run_dir"]) / "run.json").read_text(encoding="utf-8"))

    assert result["status"] == "planned"
    assert manifest["stage_tiers"] == ["Medium", "Large", "XLarge"]
    assert manifest["probe"]["recommended_tier"] == "Large"
    assert manifest["probe"]["start_tier"] == "Medium"
    assert manifest["recipe"]["controller"] == DEFAULT_NO_BOT_CURRICULUM_CONTROLLER
    assert runner.settings().max_tier == "XLarge"
    assert runner.settings().max_start_tier == "Medium"
    assert runner.settings().game == "tictactoe"
    assert runner.settings().search_device == "mps"
    assert runner.settings().self_play_workers == 16
    assert manifest["recipe"]["search_device"] == "mps"
    assert manifest["recipe"]["self_play_workers"] == 16
    assert manifest["recipe"]["lag_workers"] == 16
    assert manifest["recipe"]["lag_games"] == 16
    assert runner.settings().lag_games == 16


def test_auto_curriculum_promotes_after_three_plateau_checks(tmp_path: Path, monkeypatch) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Small",
        max_tier="Medium",
    )
    prepare_stage_artifacts(
        runner, tmp_path, stage_index=0, latest_iteration=100, wall_minutes=25.0
    )

    def fake_arena_expected_score(*args, **kwargs) -> dict[str, object]:
        del args, kwargs
        return {"expected_score": 0.55, "metrics": {}}

    monkeypatch.setattr(curriculum_module, "arena_expected_score", fake_arena_expected_score)

    first = runner.decide_stage_action(stage_index=0)
    second = runner.decide_stage_action(stage_index=0)
    third = runner.decide_stage_action(stage_index=0)

    assert first["promote"] is False
    assert first["reason"] == "lag_plateau"
    assert first["consecutive_plateau_checks"] == 1
    assert second["promote"] is False
    assert second["reason"] == "lag_plateau"
    assert second["consecutive_plateau_checks"] == 2
    assert third["promote"] is True
    assert third["reason"] == "plateau_confirmed"
    assert third["consecutive_plateau_checks"] == 3


def test_auto_curriculum_final_stage_requires_longer_dwell_and_then_stops(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Small",
        max_tier="Small",
    )
    prepare_stage_artifacts(
        runner, tmp_path, stage_index=0, latest_iteration=100, wall_minutes=21.0
    )

    decision = runner.decide_stage_action(stage_index=0)
    assert decision["reason"] == "minimum_dwell"
    assert decision["stop"] is False

    runner.manifest["stages"][0]["wall_seconds"] = 241.0 * 60.0

    def fake_arena_expected_score(*args, **kwargs) -> dict[str, object]:
        del args, kwargs
        return {"expected_score": 0.55, "metrics": {}}

    monkeypatch.setattr(curriculum_module, "arena_expected_score", fake_arena_expected_score)

    first = runner.decide_stage_action(stage_index=0)
    second = runner.decide_stage_action(stage_index=0)
    third = runner.decide_stage_action(stage_index=0)

    assert first["stop"] is False
    assert first["reason"] == "lag_plateau"
    assert second["stop"] is False
    assert second["reason"] == "lag_plateau"
    assert third["stop"] is True
    assert third["reason"] == "final_plateau_confirmed"


def test_auto_curriculum_controller_prefers_search_device_and_clears_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Small",
        max_tier="Medium",
    )
    current_path, short_path, bootstrap_path = prepare_stage_artifacts(
        runner,
        tmp_path,
        stage_index=0,
        latest_iteration=100,
        wall_minutes=25.0,
    )
    del current_path, short_path, bootstrap_path
    stage = runner.manifest["stages"][0]
    _, long_lag = curriculum_module.tier_normalized_checkpoint_lags(str(stage["tier"]))
    long_path = tmp_path / f"{stage['tier'].lower()}_iter_{100 - long_lag:03d}.pt"
    long_path.write_text("long", encoding="utf-8")
    stage["checkpoint_history"].append(
        {
            "iteration": 100 - long_lag,
            "path": str(long_path),
            "kind": "reference",
        }
    )
    runner.manifest["recipe"]["training_device"] = "mps"
    runner.manifest["recipe"]["search_device"] = "cpu"

    calls: list[tuple[str, str, int | None]] = []

    def fake_arena_expected_score(*args, **kwargs) -> dict[str, object]:
        del args
        state = runner.manifest.get("controller_state")
        calls.append(
            (
                str(kwargs.get("device")),
                str(state.get("phase")),
                None
                if state.get("reference_iteration") is None
                else int(state["reference_iteration"]),
            )
        )
        return {"expected_score": 0.8, "metrics": {}}

    monkeypatch.setattr(curriculum_module, "arena_expected_score", fake_arena_expected_score)

    decision = runner.decide_stage_action(stage_index=0)

    assert decision["reason"] == "lag_improving"
    assert calls == [
        ("cpu", "short_lag_match", 52),
        ("cpu", "long_lag_match", 4),
    ]
    assert runner.manifest["controller_state"] is None


def test_auto_curriculum_controller_logs_lag_match_progress(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Small",
        max_tier="Medium",
    )
    prepare_stage_artifacts(
        runner, tmp_path, stage_index=0, latest_iteration=100, wall_minutes=25.0
    )
    stage = runner.manifest["stages"][0]
    _, long_lag = curriculum_module.tier_normalized_checkpoint_lags(str(stage["tier"]))
    long_path = tmp_path / f"{stage['tier'].lower()}_iter_{100 - long_lag:03d}.pt"
    long_path.write_text("long", encoding="utf-8")
    stage["checkpoint_history"].append(
        {
            "iteration": 100 - long_lag,
            "path": str(long_path),
            "kind": "reference",
        }
    )
    output = StringIO()
    runner.console = Console(file=output, force_terminal=False, color_system=None, width=120)

    def fake_arena_expected_score(*args, **kwargs) -> dict[str, object]:
        del args
        progress_callback = kwargs["progress_callback"]
        progress_callback(
            {
                "completed_games": 1.0,
                "total_games": 16.0,
                "last_game_moves": 42.0,
                "last_game_truncated": 0.0,
                "avg_length": 42.0,
                "truncated_games": 0.0,
                "elapsed_seconds": 1.5,
            }
        )
        return {"expected_score": 0.8, "metrics": {}}

    monkeypatch.setattr(curriculum_module, "arena_expected_score", fake_arena_expected_score)

    runner.decide_stage_action(stage_index=0)

    rendered = output.getvalue()
    assert "short lag progress 1/16" in rendered
    assert "long lag progress 1/16" in rendered
    assert "last_len=42" in rendered
    assert "last_trunc=0" in rendered


def test_auto_curriculum_chunk_config_manages_evaluation_externally(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Medium",
        max_tier="Medium",
    )

    chunk_run_dir = tmp_path / "chunk"
    checkpoint_dir = tmp_path / "checkpoints"
    config = runner.build_chunk_config(
        tier="Medium",
        probe=runner.manifest["probe"],
        experiment_name="test-medium",
        run_dir=chunk_run_dir,
        checkpoint_dir=checkpoint_dir,
        chunk_minutes=10.0,
    )

    assert config.evaluation.enabled is True
    assert config.evaluation.managed_externally is True
    assert config.evaluation.games_per_iteration == 8
    assert config.self_play.device == "mps"
    assert config.evaluation.device == "mps"
    assert config.self_play.workers == 16


def test_auto_curriculum_resume_localizes_remote_paths(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "connect4-local-resume"
    chunk_dir = run_dir / "stages" / "large" / "chunk_001"
    checkpoint_dir = run_dir / "checkpoints" / "large" / "chunk_001"
    chunk_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    local_checkpoint = checkpoint_dir / "latest.pt"
    local_checkpoint.write_text("checkpoint", encoding="utf-8")

    remote_root = "/opt/selfplay/runs/connect4-gcp-full_20260406_225500"
    remote_chunk_dir = f"{remote_root}/stages/large/chunk_001"
    remote_checkpoint_dir = f"{remote_root}/checkpoints/large/chunk_001"

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "experiment_name": run_dir.name,
                "game": "connect4",
                "status": "running",
                "created_at": "2026-04-11T09:00:00+01:00",
                "current_stage_index": 0,
                "current_stage_tier": "Large",
                "latest_checkpoint": f"{remote_checkpoint_dir}/latest.pt",
                "latest_global_checkpoint": f"{remote_checkpoint_dir}/latest.pt",
                "stage_tiers": ["Large"],
                "probe": {
                    "recommended_tier": "Large",
                    "recommended_dirichlet_alpha": 0.5,
                    "start_tier": "Large",
                },
                "recipe": {
                    "game": "connect4",
                    "max_tier": "Large",
                    "max_start_tier": "Large",
                    "chunk_minutes": 10.0,
                    "iterations_per_chunk": 1000,
                    "seed": 7,
                    "training_device": "cuda:0",
                    "search_device": "cpu",
                    "lag_games": 8,
                    "lag_workers": 1,
                    "probe_rollouts": 32,
                    "probe_max_moves": 200,
                    "minimum_dwell_minutes": 20.0,
                    "final_stage_dwell_minutes": 40.0,
                    "plateau_expected_score_threshold": 0.6,
                    "plateau_confirmations_required": 2,
                    "run_forever_at_max_tier": False,
                    "run_root": str(run_dir.parent),
                    "controller": DEFAULT_NO_BOT_CURRICULUM_CONTROLLER,
                    "plan_only": False,
                },
                "current_chunk": {
                    "stage_index": 0,
                    "tier": "Large",
                    "chunk_index": 1,
                    "planned_minutes": 10.0,
                    "run_dir": remote_chunk_dir,
                    "checkpoint_dir": remote_checkpoint_dir,
                    "config_path": f"{remote_root}/configs/large/chunk_001.toml",
                    "initial_checkpoint": None,
                    "transfer_checkpoint": None,
                    "started_at": "2026-04-11T09:01:00+01:00",
                },
                "stages": [
                    {
                        "tier": "Large",
                        "status": "running",
                        "started_at": "2026-04-11T09:00:00+01:00",
                        "wall_seconds": 0.0,
                        "final_iteration": 0,
                        "final_evaluated_iteration": 0,
                        "consecutive_plateau_checks": 0,
                        "chunks": [],
                        "checkpoint_history": [],
                        "decisions": [],
                    }
                ],
                "decisions": [],
            }
        ),
        encoding="utf-8",
    )
    (chunk_dir / "run.json").write_text(
        json.dumps(
            {
                "experiment_name": "chunk_001",
                "game": "connect4",
                "agent_family": "alphazero",
                "status": "completed",
                "latest_checkpoint": f"{remote_checkpoint_dir}/latest.pt",
                "latest_global_checkpoint": f"{remote_checkpoint_dir}/latest.pt",
                "latest_iteration": 23,
                "latest_evaluated_iteration": 0,
            }
        ),
        encoding="utf-8",
    )

    runner = AutoCurriculumRunner.resume(run_dir)

    assert runner.manifest["current_chunk"] is None
    assert runner.manifest["latest_checkpoint"] == str(local_checkpoint)
    assert runner.current_stage_checkpoint(0) == local_checkpoint
    chunk_payload = runner.manifest["stages"][0]["chunks"][0]
    assert chunk_payload["run_dir"] == str(chunk_dir)
    assert chunk_payload["latest_checkpoint"] == str(local_checkpoint)

    child_manifest = json.loads((chunk_dir / "run.json").read_text(encoding="utf-8"))
    assert child_manifest["latest_global_checkpoint"] == str(local_checkpoint)


def test_auto_curriculum_apply_recipe_overrides_updates_devices(
    tmp_path: Path, monkeypatch
) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Small",
        max_tier="Small",
    )

    runner.apply_recipe_overrides(
        training_device="mps",
        search_device="cpu",
        chunk_minutes=5.0,
        self_play_workers=6,
        lag_workers=6,
    )

    assert runner.settings().training_device == "mps"
    assert runner.settings().search_device == "cpu"
    assert runner.settings().chunk_minutes == 5.0
    assert runner.settings().self_play_workers == 6
    assert runner.settings().lag_workers == 6


def test_auto_curriculum_recipe_override_extends_stage_plan(tmp_path: Path, monkeypatch) -> None:
    runner = make_runner(
        tmp_path,
        monkeypatch,
        recommended_tier="Medium",
        max_tier="Large",
    )
    runner.manifest["recipe"]["max_tier"] = "XLarge"

    runner.apply_recipe_overrides(max_tier="XLarge")

    assert runner.manifest["stage_tiers"] == ["Medium", "Large", "XLarge"]
    assert [stage["tier"] for stage in runner.manifest["stages"]] == [
        "Medium",
        "Large",
        "XLarge",
    ]
    assert runner.manifest["stages"][-1] == curriculum_module.empty_stage_manifest("XLarge")
