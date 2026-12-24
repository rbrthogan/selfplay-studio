from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient

from selfplay.dashboard import create_dashboard_app
from selfplay.dashboard.repository import RunRepository


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def _build_curriculum_run(root_dir: Path) -> Path:
    run_dir = root_dir / "checkers-auto"
    small_chunk_1 = run_dir / "stages" / "small" / "chunk_001"
    small_chunk_2 = run_dir / "stages" / "small" / "chunk_002"
    medium_chunk_1 = run_dir / "stages" / "medium" / "chunk_001"

    for chunk_dir in [small_chunk_1, small_chunk_2, medium_chunk_1]:
        (chunk_dir / "games").mkdir(parents=True)
        (chunk_dir / "checkpoints").mkdir(parents=True)

    small_checkpoint_2 = small_chunk_2 / "checkpoints" / "checkers-small_iter_004.pt"
    medium_checkpoint_1 = medium_chunk_1 / "checkpoints" / "checkers-medium_iter_002.pt"
    for path in [
        small_chunk_1 / "bootstrap.pt",
        small_chunk_1 / "checkpoints" / "checkers-small_iter_002.pt",
        small_chunk_2 / "bootstrap.pt",
        small_checkpoint_2,
        medium_chunk_1 / "bootstrap.pt",
        medium_checkpoint_1,
    ]:
        path.write_text("", encoding="utf-8")

    _write_json(
        run_dir / "run.json",
        {
            "run_id": "checkers-auto",
            "experiment_name": "checkers-auto",
            "game": "checkers",
            "agent_family": "alphazero_curriculum",
            "status": "running",
            "created_at": "2026-03-30T11:00:00+00:00",
            "current_stage_index": 1,
            "current_stage_tier": "Medium",
            "latest_checkpoint": str(medium_checkpoint_1),
            "latest_global_checkpoint": str(medium_checkpoint_1),
            "latest_iteration": 2,
            "latest_evaluated_iteration": 2,
            "stage_tiers": ["Small", "Medium"],
            "controller_state": {
                "stage_index": 1,
                "tier": "Medium",
                "phase": "long_lag_match",
                "device": "mps",
                "current_checkpoint": str(medium_checkpoint_1),
                "reference_checkpoint": str(small_checkpoint_2),
                "reference_iteration": 4,
                "started_at": "2026-03-30T11:30:00+00:00",
            },
            "current_chunk": {
                "stage_index": 1,
                "tier": "Medium",
                "chunk_index": 1,
                "run_dir": "stages/medium/chunk_001",
                "started_at": "2026-03-30T11:20:00+00:00",
            },
            "recipe": {
                "controller": "tier_normalized_lag",
                "plateau_confirmations_required": 2,
            },
            "decisions": [
                {
                    "checked_at": "2026-03-30T11:29:30+00:00",
                    "tier": "Medium",
                    "stage_index": 1,
                    "reason": "insufficient_iteration_history",
                    "promote": False,
                    "stop": False,
                    "stage_elapsed_minutes": 30.0,
                    "minimum_dwell_minutes": 20.0,
                    "short_lag_iterations": 20,
                    "long_lag_iterations": 40,
                    "controller_seconds": 0.0001,
                },
                {
                    "checked_at": "2026-03-30T11:31:00+00:00",
                    "tier": "Medium",
                    "stage_index": 1,
                    "reason": "lag_plateau",
                    "promote": False,
                    "stop": False,
                    "stage_elapsed_minutes": 31.0,
                    "minimum_dwell_minutes": 20.0,
                    "short_lag_iterations": 20,
                    "long_lag_iterations": 40,
                    "consecutive_plateau_checks": 1,
                    "controller_seconds": 42.0,
                },
            ],
            "stages": [
                {
                    "tier": "Small",
                    "status": "completed",
                    "final_iteration": 4,
                    "chunks": [
                        {
                            "chunk_index": 1,
                            "run_dir": "stages/small/chunk_001",
                            "latest_iteration": 2,
                            "latest_evaluated_iteration": 2,
                        },
                        {
                            "chunk_index": 2,
                            "run_dir": "stages/small/chunk_002",
                            "latest_iteration": 4,
                            "latest_evaluated_iteration": 4,
                        },
                    ],
                },
                {
                    "tier": "Medium",
                    "status": "running",
                    "wall_seconds": 1860.0,
                    "consecutive_plateau_checks": 1,
                    "chunks": [
                        {
                            "chunk_index": 1,
                            "run_dir": "stages/medium/chunk_001",
                            "latest_iteration": 2,
                            "latest_evaluated_iteration": 2,
                        }
                    ],
                },
            ],
        },
    )

    for chunk_dir, checkpoint_path, latest_iteration in [
        (small_chunk_1, small_chunk_1 / "checkpoints" / "checkers-small_iter_002.pt", 2),
        (small_chunk_2, small_checkpoint_2, 4),
        (medium_chunk_1, medium_checkpoint_1, 2),
    ]:
        _write_json(
            chunk_dir / "run.json",
            {
                "experiment_name": chunk_dir.name,
                "game": "checkers",
                "agent_family": "alphazero",
                "status": "completed",
                "latest_checkpoint": str(checkpoint_path),
                "latest_global_checkpoint": str(checkpoint_path),
                "latest_iteration": latest_iteration,
                "latest_evaluated_iteration": latest_iteration,
            },
        )

    _write_jsonl(
        small_chunk_1 / "metrics.jsonl",
        [
            {"stream": "training", "step": 1, "metrics": {"total_loss": 1.2}},
            {"stream": "self_play", "step": 2, "metrics": {"avg_policy_entropy": 0.9}},
        ],
    )
    _write_jsonl(
        small_chunk_2 / "metrics.jsonl",
        [
            {"stream": "training", "step": 3, "metrics": {"total_loss": 0.9}},
            {"stream": "evaluation", "step": 4, "metrics": {"vs_lag_48_win_rate": 0.5}},
        ],
    )
    _write_jsonl(
        medium_chunk_1 / "metrics.jsonl",
        [
            {"stream": "training", "step": 1, "metrics": {"total_loss": 0.7}},
            {"stream": "evaluation", "step": 2, "metrics": {"vs_lag_40_win_rate": 0.625}},
        ],
    )

    first_game = small_chunk_1 / "games" / "selfplay_iter_002_0000.json"
    middle_game = small_chunk_2 / "games" / "selfplay_iter_004_0000.json"
    latest_game = medium_chunk_1 / "games" / "selfplay_iter_002_0001.json"
    _write_json(
        first_game,
        {
            "category": "selfplay_iter_002",
            "iteration": 2,
            "game_index": 0,
            "winner": 0,
            "truncated": False,
            "moves": [{"move_index": 0}],
            "positions": [{"rendered": "board"}],
        },
    )
    _write_json(
        middle_game,
        {
            "category": "selfplay_iter_004",
            "iteration": 4,
            "game_index": 0,
            "winner": 1,
            "truncated": False,
            "moves": [{"move_index": 0}, {"move_index": 1}],
            "positions": [{"rendered": "board"}],
        },
    )
    _write_json(
        latest_game,
        {
            "category": "selfplay_iter_002",
            "iteration": 2,
            "game_index": 1,
            "winner": 1,
            "truncated": False,
            "moves": [{"move_index": 0}, {"move_index": 1}, {"move_index": 2}],
            "positions": [{"rendered": "board"}],
        },
    )
    os.utime(first_game, (1_000, 1_000))
    os.utime(middle_game, (2_000, 2_000))
    os.utime(latest_game, (3_000, 3_000))

    benchmark_chunk = (
        root_dir / "benchmarks" / "old-benchmark" / "runs" / "fixed" / "small" / "chunk_001"
    )
    benchmark_chunk.mkdir(parents=True)
    _write_json(
        benchmark_chunk / "run.json",
        {
            "experiment_name": "benchmark-chunk",
            "game": "checkers",
            "agent_family": "alphazero",
            "status": "completed",
        },
    )
    _write_jsonl(
        benchmark_chunk / "metrics.jsonl",
        [{"stream": "training", "step": 1, "metrics": {"total_loss": 2.0}}],
    )
    return run_dir


def test_repository_discovers_run_and_games(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "checkers-demo"
    games_dir = run_dir / "games"
    checkpoints_dir = run_dir / "checkpoints"
    games_dir.mkdir(parents=True)
    checkpoints_dir.mkdir(parents=True)

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "experiment_name": "checkers-demo",
                "game": "checkers",
                "agent_family": "alphazero",
                "status": "completed",
                "created_at": "2026-03-14T17:00:00+00:00",
                "device": "mps",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "stream": "training",
                "step": 1,
                "metrics": {"total_loss": 1.23},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "games" / "selfplay_iter_001_0000.json").write_text(
        json.dumps(
            {
                "category": "selfplay",
                "game_index": 0,
                "winner": 0,
                "truncated": False,
                "moves": [{"move_index": 0}],
                "positions": [{"rendered": "board"}],
            }
        ),
        encoding="utf-8",
    )
    later_game = run_dir / "games" / "eval_random_iter_001_0001.json"
    later_game.write_text(
        json.dumps(
            {
                "category": "eval_random_iter_001",
                "game_index": 1,
                "winner": 1,
                "truncated": False,
                "moves": [{"move_index": 0}, {"move_index": 1}],
                "positions": [{"rendered": "board"}],
            }
        ),
        encoding="utf-8",
    )
    os.utime(run_dir / "games" / "selfplay_iter_001_0000.json", (1_000, 1_000))
    os.utime(later_game, (2_000, 2_000))
    (run_dir / "bootstrap.pt").write_text("", encoding="utf-8")
    (run_dir / "checkpoints" / "checkers-demo_iter_001.pt").write_text("", encoding="utf-8")

    repository = RunRepository(tmp_path / "runs")
    runs = repository.list_runs()
    detail = repository.load_run_detail("checkers-demo")
    games_result = repository.list_games("checkers-demo")

    assert len(runs) == 1
    assert runs[0]["experiment_name"] == "checkers-demo"
    assert runs[0]["checkpoint_files"] == ["checkers-demo_iter_001.pt"]
    assert [checkpoint["file"] for checkpoint in detail["checkpoints"]] == [
        "checkers-demo_iter_001.pt",
        "bootstrap.pt",
    ]
    assert detail["checkpoints"][0]["iteration"] == 1
    assert detail["checkpoints"][1]["iteration"] == 0
    games = games_result["games"]
    assert games[0]["file"] == "eval_random_iter_001_0001.json"
    assert games[0]["iteration"] == 1
    assert games[0]["move_count"] == 2
    assert games[0]["modified_at"] == 2_000


def test_repository_lists_arcade_games_with_featured_bots(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"

    latest_checkers = runs_root / "checkers-lab" / "checkpoints" / "checkers-lab_iter_003.pt"
    latest_checkers.parent.mkdir(parents=True)
    latest_checkers.write_text("", encoding="utf-8")
    _write_json(
        runs_root / "checkers-lab" / "run.json",
        {
            "experiment_name": "checkers-lab",
            "game": "checkers",
            "agent_family": "alphazero",
            "status": "completed",
            "created_at": "2026-04-06T12:00:00+00:00",
            "latest_checkpoint": str(latest_checkers),
        },
    )

    older_checkers = (
        runs_root / "checkers-baseline" / "checkpoints" / "checkers-baseline_iter_001.pt"
    )
    older_checkers.parent.mkdir(parents=True)
    older_checkers.write_text("", encoding="utf-8")
    _write_json(
        runs_root / "checkers-baseline" / "run.json",
        {
            "experiment_name": "checkers-baseline",
            "game": "checkers",
            "agent_family": "alphazero",
            "status": "completed",
            "created_at": "2026-04-01T12:00:00+00:00",
            "latest_checkpoint": str(older_checkers),
        },
    )

    no_bot_run = runs_root / "tictactoe-scaffold"
    _write_json(
        no_bot_run / "run.json",
        {
            "experiment_name": "tictactoe-scaffold",
            "game": "tictactoe",
            "agent_family": "alphazero",
            "status": "created",
            "created_at": "2026-04-07T08:00:00+00:00",
        },
    )

    repository = RunRepository(runs_root)
    catalog = repository.list_arcade_games()

    checkers = next(record for record in catalog if record["game"] == "checkers")
    assert checkers["available"] is True
    assert checkers["run_count"] == 2
    assert checkers["bot_count"] == 2
    assert checkers["featured_bot"]["run_id"] == "checkers-lab"
    assert checkers["featured_bot"]["checkpoint"]["file"] == "checkers-lab_iter_003.pt"

    tictactoe = next(record for record in catalog if record["game"] == "tictactoe")
    assert tictactoe["available"] is False
    assert tictactoe["bot_count"] == 0
    assert tictactoe["featured_bot"] is None


def test_repository_collapses_curriculum_runs_and_filters_benchmarks(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _build_curriculum_run(runs_root)

    standard_run = runs_root / "checkers-demo"
    _write_json(
        standard_run / "run.json",
        {
            "experiment_name": "checkers-demo",
            "game": "checkers",
            "agent_family": "alphazero",
            "status": "completed",
            "created_at": "2026-03-29T11:00:00+00:00",
        },
    )
    _write_jsonl(
        standard_run / "metrics.jsonl",
        [{"stream": "training", "step": 1, "metrics": {"total_loss": 1.5}}],
    )

    repository = RunRepository(runs_root)
    runs = repository.list_runs()

    assert [run["run_id"] for run in runs] == ["checkers-auto", "checkers-demo"]
    assert runs[0]["run_kind"] == "curriculum"
    assert runs[0]["curriculum"]["stage_tiers"] == ["Small", "Medium"]


def test_curriculum_run_detail_stitches_metrics_games_and_checkpoints(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _build_curriculum_run(runs_root)
    repository = RunRepository(runs_root)

    detail = repository.load_run_detail("checkers-auto")
    games_result = repository.list_games("checkers-auto")
    checkpoints = repository.list_checkpoints("checkers-auto")
    loaded_game = repository.load_game(
        "checkers-auto",
        "stages/medium/chunk_001/games/selfplay_iter_002_0001.json",
    )

    assert detail["run_kind"] == "curriculum"
    assert detail["curriculum"]["controller"] == "tier_normalized_lag"
    assert detail["curriculum"]["stage_latest_iteration"] == 2
    assert detail["curriculum"]["stage_latest_evaluated_iteration"] == 2
    assert detail["curriculum"]["current_chunk_index"] == 1
    assert detail["curriculum"]["plateau_confirmations"] == 1
    assert detail["curriculum"]["plateau_confirmations_required"] == 2
    assert detail["curriculum"]["controller_state"]["phase"] == "long_lag_match"
    assert detail["curriculum"]["latest_decision"]["reason"] == "lag_plateau"
    assert [decision["reason"] for decision in detail["curriculum"]["recent_decisions"]] == [
        "insufficient_iteration_history",
        "lag_plateau",
    ]
    assert detail["curriculum"]["stage_markers"] == [
        {
            "stage_index": 0,
            "tier": "Small",
            "status": "completed",
            "chunk_count": 2,
            "start_step": 1,
            "end_step": 4,
            "local_end_step": 4,
            "wall_minutes": 0.0,
            "started_at": None,
            "completed_at": None,
        },
        {
            "stage_index": 1,
            "tier": "Medium",
            "status": "running",
            "chunk_count": 1,
            "start_step": 5,
            "end_step": 6,
            "local_end_step": 2,
            "wall_minutes": 31.0,
            "started_at": None,
            "completed_at": None,
        },
    ]
    assert [row["step"] for row in detail["metrics"]] == [1, 2, 3, 4, 5, 6]
    assert [row["stage_tier"] for row in detail["metrics"]] == [
        "Small",
        "Small",
        "Small",
        "Small",
        "Medium",
        "Medium",
    ]
    assert games_result["total"] == 3
    assert (
        games_result["games"][0]["file"]
        == "stages/medium/chunk_001/games/selfplay_iter_002_0001.json"
    )
    assert games_result["games"][0]["display_file"] == "selfplay_iter_002_0001.json"
    assert games_result["games"][0]["iteration"] == 6
    assert games_result["games"][0]["stage_tier"] == "Medium"
    assert loaded_game["game_index"] == 1
    assert (
        checkpoints[0]["relative_path"]
        == "stages/medium/chunk_001/checkpoints/checkers-medium_iter_002.pt"
    )
    assert checkpoints[0]["global_iteration"] == 6
    assert checkpoints[0]["stage_tier"] == "Medium"
    assert [
        checkpoint["relative_path"] for checkpoint in checkpoints if checkpoint["is_bootstrap"]
    ] == [
        "stages/medium/chunk_001/bootstrap.pt",
        "stages/small/chunk_001/bootstrap.pt",
    ]


def test_curriculum_run_detail_merges_controller_lag_metrics_into_evaluation_rows(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_dir = _build_curriculum_run(runs_root)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest["decisions"][-1]["short_match"] = {
        "checkpoint_a": {"iteration": 2},
        "checkpoint_b": {"iteration": 0},
        "metrics": {
            "lag_check_games": 16.0,
            "lag_check_wins": 10.0,
            "lag_check_draws": 2.0,
            "lag_check_losses": 4.0,
            "lag_check_decisive_games": 14.0,
            "lag_check_truncated_games": 0.0,
            "lag_check_win_rate": 0.625,
            "lag_check_draw_rate": 0.125,
            "lag_check_loss_rate": 0.25,
            "lag_check_decisive_rate": 0.875,
            "lag_check_truncated_rate": 0.0,
            "lag_check_avg_length": 48.0,
        },
    }
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

    repository = RunRepository(runs_root)
    detail = repository.load_run_detail("checkers-auto")

    evaluation_row = next(
        row for row in detail["metrics"] if row["stream"] == "evaluation" and row["step"] == 6
    )
    assert evaluation_row["metrics"]["vs_lag_020_win_rate"] == 0.625
    assert evaluation_row["metrics"]["vs_lag_020_draw_rate"] == 0.125
    assert evaluation_row["metrics"]["vs_lag_020_reference_iteration"] == 0.0
    assert evaluation_row["metrics"]["vs_lag_40_win_rate"] == 0.625
    assert detail["latest_metrics"]["evaluation"]["vs_lag_020_win_rate"] == 0.625


def test_curriculum_run_summary_uses_controller_lag_metrics_when_latest_eval_row_is_empty(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_dir = _build_curriculum_run(runs_root)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest["latest_iteration"] = 2
    manifest["latest_evaluated_iteration"] = 2
    manifest["decisions"][-1]["short_match"] = {
        "checkpoint_a": {"iteration": 2},
        "checkpoint_b": {"iteration": 0},
        "metrics": {
            "lag_check_games": 16.0,
            "lag_check_wins": 9.0,
            "lag_check_draws": 1.0,
            "lag_check_losses": 6.0,
            "lag_check_decisive_games": 15.0,
            "lag_check_truncated_games": 0.0,
            "lag_check_win_rate": 0.5625,
            "lag_check_draw_rate": 0.0625,
            "lag_check_loss_rate": 0.375,
            "lag_check_decisive_rate": 0.9375,
            "lag_check_truncated_rate": 0.0,
            "lag_check_avg_length": 52.0,
        },
    }
    manifest["decisions"][-1]["long_match"] = {
        "checkpoint_a": {"iteration": 2},
        "checkpoint_b": {"iteration": 0},
        "metrics": {
            "lag_check_games": 16.0,
            "lag_check_wins": 4.0,
            "lag_check_draws": 0.0,
            "lag_check_losses": 12.0,
            "lag_check_decisive_games": 16.0,
            "lag_check_truncated_games": 0.0,
            "lag_check_win_rate": 0.25,
            "lag_check_draw_rate": 0.0,
            "lag_check_loss_rate": 0.75,
            "lag_check_decisive_rate": 1.0,
            "lag_check_truncated_rate": 0.0,
            "lag_check_avg_length": 60.0,
        },
    }
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

    medium_metrics = run_dir / "stages" / "medium" / "chunk_001" / "metrics.jsonl"
    _write_jsonl(
        medium_metrics,
        [
            {"stream": "training", "step": 1, "metrics": {"total_loss": 0.7}},
            {"stream": "evaluation", "step": 2, "metrics": {}},
        ],
    )

    repository = RunRepository(runs_root)
    summary = repository.load_run_summary("checkers-auto")
    detail = repository.load_run_detail("checkers-auto")

    assert summary["latest_metrics"]["evaluation"]["vs_lag_020_win_rate"] == 0.5625
    latest_eval_row = next(
        row for row in detail["metrics"] if row["stream"] == "evaluation" and row["step"] == 6
    )
    assert latest_eval_row["metrics"]["vs_lag_020_win_rate"] == 0.5625
    assert latest_eval_row["metrics"]["vs_lag_040_win_rate"] == 0.25


def test_repository_ignores_empty_scaffold_directories(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    empty_default = runs_root / "default"
    (empty_default / "games").mkdir(parents=True)
    (empty_default / "checkpoints").mkdir()
    (empty_default / "metrics.jsonl").write_text("", encoding="utf-8")
    (empty_default / "events.jsonl").write_text("", encoding="utf-8")

    repository = RunRepository(runs_root)

    assert repository.list_runs() == []


def test_dashboard_game_endpoint_supports_nested_curriculum_paths(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _build_curriculum_run(runs_root)
    client = TestClient(create_dashboard_app(runs_root))

    response = client.get(
        "/api/runs/checkers-auto/game",
        params={"file_name": "stages/medium/chunk_001/games/selfplay_iter_002_0001.json"},
    )

    assert response.status_code == 200
    assert response.json()["game_index"] == 1


def test_curriculum_run_detail_includes_live_current_chunk(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_dir = _build_curriculum_run(runs_root)
    current_chunk = run_dir / "stages" / "medium" / "chunk_002"
    (current_chunk / "games").mkdir(parents=True)
    (current_chunk / "checkpoints").mkdir(parents=True)
    current_checkpoint = current_chunk / "checkers-medium_iter_003.pt"
    current_checkpoint.write_text("", encoding="utf-8")

    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest["current_chunk"] = {
        "stage_index": 1,
        "tier": "Medium",
        "chunk_index": 2,
        "run_dir": str(current_chunk),
    }
    manifest["latest_checkpoint"] = str(current_checkpoint)
    manifest["latest_global_checkpoint"] = str(current_checkpoint)
    manifest["latest_iteration"] = 3
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

    _write_json(
        current_chunk / "run.json",
        {
            "experiment_name": "chunk_002",
            "game": "checkers",
            "agent_family": "alphazero",
            "status": "running",
            "latest_checkpoint": str(current_checkpoint),
            "latest_global_checkpoint": str(current_checkpoint),
            "latest_iteration": 3,
            "latest_evaluated_iteration": 3,
        },
    )
    _write_jsonl(
        current_chunk / "metrics.jsonl",
        [
            {"stream": "training", "step": 3, "metrics": {"total_loss": 0.5}},
            {"stream": "evaluation", "step": 3, "metrics": {"vs_bot_win_rate": 0.75}},
        ],
    )

    repository = RunRepository(runs_root)
    detail = repository.load_run_detail("checkers-auto")

    assert any(
        row["stream"] == "evaluation"
        and row["stage_tier"] == "Medium"
        and row["chunk_index"] == 2
        and row["step"] == 7
        for row in detail["metrics"]
    )


def test_curriculum_run_detail_dedupes_superseded_chunk_metrics(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_dir = _build_curriculum_run(runs_root)
    medium_chunk_2 = run_dir / "stages" / "medium" / "chunk_002"
    medium_chunk_3 = run_dir / "stages" / "medium" / "chunk_003"
    for chunk_dir in [medium_chunk_2, medium_chunk_3]:
        (chunk_dir / "games").mkdir(parents=True)
        (chunk_dir / "checkpoints").mkdir(parents=True)

    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest["stages"][1]["chunks"].extend(
        [
            {
                "chunk_index": 2,
                "run_dir": "stages/medium/chunk_002",
                "latest_iteration": 3,
                "latest_evaluated_iteration": 2,
            },
            {
                "chunk_index": 3,
                "run_dir": "stages/medium/chunk_003",
                "latest_iteration": 3,
                "latest_evaluated_iteration": 2,
            },
        ]
    )
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

    for chunk_dir, chunk_index, loss in [
        (medium_chunk_2, 2, 0.6),
        (medium_chunk_3, 3, 0.5),
    ]:
        checkpoint_path = chunk_dir / "checkpoints" / f"checkers-medium_iter_003_{chunk_index}.pt"
        checkpoint_path.write_text("", encoding="utf-8")
        _write_json(
            chunk_dir / "run.json",
            {
                "experiment_name": chunk_dir.name,
                "game": "checkers",
                "agent_family": "alphazero",
                "status": "completed",
                "latest_checkpoint": str(checkpoint_path),
                "latest_global_checkpoint": str(checkpoint_path),
                "latest_iteration": 3,
                "latest_evaluated_iteration": 2,
            },
        )
        _write_jsonl(
            chunk_dir / "metrics.jsonl",
            [
                {
                    "stream": "training",
                    "step": 3,
                    "timestamp": f"2026-04-08T0{chunk_index}:00:00+00:00",
                    "metrics": {"total_loss": loss},
                },
            ],
        )

    repository = RunRepository(runs_root)
    detail = repository.load_run_detail("checkers-auto")

    duplicate_rows = [
        row for row in detail["metrics"] if row["stream"] == "training" and row["step"] == 7
    ]
    assert len(duplicate_rows) == 1
    assert duplicate_rows[0]["chunk_index"] == 3
    assert duplicate_rows[0]["metrics"]["total_loss"] == 0.5


def test_curriculum_run_detail_remaps_remote_absolute_paths_in_mirror(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_dir = _build_curriculum_run(runs_root)
    current_chunk = run_dir / "stages" / "medium" / "chunk_002"
    (current_chunk / "games").mkdir(parents=True)
    (current_chunk / "checkpoints").mkdir(parents=True)
    current_checkpoint = current_chunk / "checkers-medium_iter_003.pt"
    current_checkpoint.write_text("", encoding="utf-8")

    remote_run_dir = Path("/opt/selfplay/runs") / run_dir.name

    def remoteize(local_path: Path) -> str:
        return str(remote_run_dir / local_path.relative_to(run_dir))

    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest["current_chunk"] = {
        "stage_index": 1,
        "tier": "Medium",
        "chunk_index": 2,
        "run_dir": remoteize(current_chunk),
    }
    manifest["latest_checkpoint"] = remoteize(current_checkpoint)
    manifest["latest_global_checkpoint"] = remoteize(current_checkpoint)
    for stage in manifest["stages"]:
        for chunk in stage.get("chunks", []):
            chunk["run_dir"] = remoteize(run_dir / str(chunk["run_dir"]))
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

    for chunk_dir, checkpoint_path, latest_iteration in [
        (
            run_dir / "stages" / "small" / "chunk_001",
            run_dir
            / "stages"
            / "small"
            / "chunk_001"
            / "checkpoints"
            / "checkers-small_iter_002.pt",
            2,
        ),
        (
            run_dir / "stages" / "small" / "chunk_002",
            run_dir
            / "stages"
            / "small"
            / "chunk_002"
            / "checkpoints"
            / "checkers-small_iter_004.pt",
            4,
        ),
        (
            run_dir / "stages" / "medium" / "chunk_001",
            run_dir
            / "stages"
            / "medium"
            / "chunk_001"
            / "checkpoints"
            / "checkers-medium_iter_002.pt",
            2,
        ),
        (current_chunk, current_checkpoint, 3),
    ]:
        _write_json(
            chunk_dir / "run.json",
            {
                "experiment_name": chunk_dir.name,
                "game": "checkers",
                "agent_family": "alphazero",
                "status": "running" if chunk_dir == current_chunk else "completed",
                "latest_checkpoint": remoteize(checkpoint_path),
                "latest_global_checkpoint": remoteize(checkpoint_path),
                "latest_iteration": latest_iteration,
                "latest_evaluated_iteration": latest_iteration,
            },
        )
    _write_jsonl(
        current_chunk / "metrics.jsonl",
        [
            {"stream": "training", "step": 3, "metrics": {"total_loss": 0.5}},
            {"stream": "evaluation", "step": 3, "metrics": {"vs_bot_win_rate": 0.75}},
        ],
    )

    repository = RunRepository(runs_root)
    detail = repository.load_run_detail("checkers-auto")

    assert detail["curriculum"]["stage_markers"][-1]["tier"] == "Medium"
    assert any(
        row["stream"] == "evaluation"
        and row["stage_tier"] == "Medium"
        and row["chunk_index"] == 2
        and row["step"] == 7
        for row in detail["metrics"]
    )
    assert detail["latest_metrics"]["evaluation"]["vs_bot_win_rate"] == 0.75


def test_load_manifest_applies_gcp_status_override(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "connect4-auto"
    run_dir.mkdir(parents=True)
    _write_json(
        run_dir / "run.json",
        {
            "experiment_name": "connect4-auto",
            "status": "running",
            "stop_reason": None,
        },
    )
    _write_json(
        run_dir / ".gcp-status-override.json",
        {
            "status": "interrupted",
            "stop_reason": "spot_preempted",
        },
    )

    repository = RunRepository(runs_root)
    detail = repository.load_run_summary("connect4-auto")

    assert detail["status"] == "interrupted"
    assert detail["manifest"]["stop_reason"] == "spot_preempted"
