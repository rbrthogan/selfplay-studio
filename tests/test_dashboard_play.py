from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from selfplay.config import ExperimentConfig, LoggingConfig, MCTSConfig, ModelConfig, TrainingConfig
from selfplay.dashboard import create_dashboard_app
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.training.checkpoints import save_checkpoint


@pytest.mark.parametrize(
    ("game_name", "human_side"),
    [
        ("brace", "white"),
        ("checkers", "black"),
        ("connect4", "red"),
        ("continuum", "responder"),
        ("othello", "white"),
        ("gyre", "onyx"),
        ("moraine", "white"),
        ("vector5", "black"),
    ],
)
def test_dashboard_play_session_uses_selected_checkpoint(
    tmp_path: Path,
    game_name: str,
    human_side: str,
) -> None:
    root_dir, run_id, checkpoint_name = build_dashboard_run(tmp_path, game_name)
    client = TestClient(create_dashboard_app(root_dir))

    detail = client.get(f"/api/runs/{run_id}")
    assert detail.status_code == 200
    checkpoints = detail.json()["checkpoints"]
    assert checkpoints[0]["relative_path"] == f"checkpoints/{checkpoint_name}"
    assert checkpoints[0]["iteration"] == 1

    start = client.post(
        f"/api/runs/{run_id}/play",
        json={
            "checkpoint": f"checkpoints/{checkpoint_name}",
            "human_player": human_side,
        },
    )
    assert start.status_code == 200
    session = start.json()
    assert session["checkpoint"]["file"] == checkpoint_name
    assert session["checkpoint"]["iteration"] == 1
    assert session["status"] == "human_turn"
    assert session["human_side"] == human_side
    assert session["legal_actions"]
    assert session["game"] == game_name
    assert session["game_metadata"]["player_names"]

    response = client.post(
        f"/api/play/{session['session_id']}/move",
        json={"action": session["legal_actions"][0]["action"]},
    )
    assert response.status_code == 200
    updated_session = response.json()
    assert updated_session["move_count"] >= 2
    assert updated_session["last_move"]["source"] == "model"
    assert updated_session["current_player"] == updated_session["human_player"]


@pytest.mark.parametrize(
    ("game_name", "human_side"),
    [
        ("brace", "white"),
        ("checkers", "black"),
        ("connect4", "red"),
        ("othello", "white"),
        ("gyre", "onyx"),
        ("moraine", "white"),
        ("vector5", "black"),
    ],
)
def test_arcade_session_endpoint_starts_from_selected_bot(
    tmp_path: Path,
    game_name: str,
    human_side: str,
) -> None:
    root_dir, run_id, checkpoint_name = build_dashboard_run(tmp_path, game_name)
    client = TestClient(create_dashboard_app(root_dir))

    catalog = client.get("/api/arcade/games")
    assert catalog.status_code == 200
    game_record = next(record for record in catalog.json() if record["game"] == game_name)
    assert game_record["available"] is True
    assert game_record["featured_bot"]["run_id"] == run_id

    start = client.post(
        "/api/arcade/sessions",
        json={
            "run_id": run_id,
            "checkpoint": f"checkpoints/{checkpoint_name}",
            "human_player": human_side,
        },
    )

    assert start.status_code == 200
    session = start.json()
    assert session["game"] == game_name
    assert session["checkpoint"]["file"] == checkpoint_name
    assert session["human_side"] == human_side
    assert session["status"] == "human_turn"


def test_ecliptic_dashboard_play_defaults_to_white_first_move(tmp_path: Path) -> None:
    root_dir, run_id, checkpoint_name = build_dashboard_run(tmp_path, "ecliptic")
    client = TestClient(create_dashboard_app(root_dir))

    start = client.post(
        f"/api/runs/{run_id}/play",
        json={
            "checkpoint": f"checkpoints/{checkpoint_name}",
            "human_player": None,
        },
    )

    assert start.status_code == 200
    session = start.json()
    assert session["game"] == "ecliptic"
    assert session["human_side"] == "white"
    assert session["status"] == "human_turn"
    assert session["move_count"] == 0
    assert session["legal_actions"]


def test_dashboard_arcade_catalog_excludes_continuum(tmp_path: Path) -> None:
    root_dir, _, _ = build_dashboard_run(tmp_path, "continuum")
    client = TestClient(create_dashboard_app(root_dir))

    response = client.get("/api/arcade/games")

    assert response.status_code == 200
    assert "continuum" not in {record["game"] for record in response.json()}


@pytest.mark.parametrize(
    ("stale_side", "expected_side"),
    [("player 1", "white"), ("player 2", "black")],
)
def test_ecliptic_dashboard_play_accepts_stale_generic_side_labels(
    tmp_path: Path,
    stale_side: str,
    expected_side: str,
) -> None:
    root_dir, run_id, checkpoint_name = build_dashboard_run(tmp_path, "ecliptic")
    client = TestClient(create_dashboard_app(root_dir))

    start = client.post(
        f"/api/runs/{run_id}/play",
        json={
            "checkpoint": f"checkpoints/{checkpoint_name}",
            "human_player": stale_side,
        },
    )

    assert start.status_code == 200
    session = start.json()
    assert session["human_side"] == expected_side
    assert session["game_metadata"]["player_names"] == ["white", "black"]


def build_dashboard_run(tmp_path: Path, game_name: str) -> tuple[Path, str, str]:
    root_dir = tmp_path / "runs"
    run_id = f"{game_name}-demo"
    run_dir = root_dir / run_id
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    (run_dir / "games").mkdir()

    config = ExperimentConfig(
        experiment_name=run_id,
        game=game_name,
        mcts=MCTSConfig(simulations=4),
        training=TrainingConfig(device="cpu"),
        model=ModelConfig(
            channels=16,
            residual_blocks=1,
            value_hidden_size=32,
            policy_hidden_size=32,
        ),
        logging=LoggingConfig(
            root_dir=str(run_dir),
            checkpoint_dir=str(tmp_path / "global-checkpoints"),
            tensorboard=False,
        ),
    )
    game = create_game(config.game)
    model = BoardGameNetwork(
        game.observation_shape,
        game.action_size,
        config.model,
    )
    checkpoint_name = f"{run_id}_iter_001.pt"
    checkpoint_path = checkpoints_dir / checkpoint_name
    save_checkpoint(checkpoint_path, model, config, iteration=1)

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_name": run_id,
                "game": config.game,
                "agent_family": "alphazero",
                "status": "completed",
                "created_at": "2026-03-14T18:00:00+00:00",
                "latest_checkpoint": str(checkpoint_path),
                "config": asdict(config),
            }
        ),
        encoding="utf-8",
    )
    return root_dir, run_id, checkpoint_name


def build_curriculum_dashboard_run(tmp_path: Path, game_name: str) -> tuple[Path, str, str]:
    root_dir = tmp_path / "runs"
    run_id = f"{game_name}-auto"
    run_dir = root_dir / run_id
    chunk_dir = run_dir / "stages" / "small" / "chunk_001"
    checkpoints_dir = chunk_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    (chunk_dir / "games").mkdir()

    config = ExperimentConfig(
        experiment_name=f"{run_id}-small-c001",
        game=game_name,
        mcts=MCTSConfig(simulations=4),
        training=TrainingConfig(device="cpu"),
        model=ModelConfig(
            channels=16,
            residual_blocks=1,
            value_hidden_size=32,
            policy_hidden_size=32,
        ),
        logging=LoggingConfig(
            root_dir=str(chunk_dir),
            checkpoint_dir=str(tmp_path / "global-checkpoints"),
            tensorboard=False,
        ),
    )
    game = create_game(config.game)
    model = BoardGameNetwork(
        game.observation_shape,
        game.action_size,
        config.model,
    )
    checkpoint_name = f"{run_id}_small_iter_001.pt"
    checkpoint_path = checkpoints_dir / checkpoint_name
    save_checkpoint(checkpoint_path, model, config, iteration=1)

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_name": run_id,
                "game": config.game,
                "agent_family": "alphazero_curriculum",
                "status": "running",
                "created_at": "2026-03-30T10:00:00+00:00",
                "current_stage_index": 0,
                "current_stage_tier": "Small",
                "latest_checkpoint": str(checkpoint_path),
                "latest_global_checkpoint": str(checkpoint_path),
                "stage_tiers": ["Small"],
                "recipe": {"controller": "tier_normalized_lag"},
                "stages": [
                    {
                        "tier": "Small",
                        "status": "running",
                        "chunks": [
                            {
                                "chunk_index": 1,
                                "run_dir": "stages/small/chunk_001",
                                "latest_iteration": 1,
                                "latest_evaluated_iteration": 1,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (chunk_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": f"{run_id}-small-c001",
                "experiment_name": f"{run_id}-small-c001",
                "game": config.game,
                "agent_family": "alphazero",
                "status": "completed",
                "created_at": "2026-03-30T10:00:00+00:00",
                "latest_checkpoint": str(checkpoint_path),
                "latest_global_checkpoint": str(checkpoint_path),
                "config": asdict(config),
                "latest_iteration": 1,
            }
        ),
        encoding="utf-8",
    )
    return root_dir, run_id, checkpoint_name


@pytest.mark.parametrize(
    ("game_name", "human_side"),
    [("checkers", "black"), ("connect4", "red")],
)
def test_dashboard_play_session_uses_curriculum_checkpoint_path(
    tmp_path: Path,
    game_name: str,
    human_side: str,
) -> None:
    root_dir, run_id, checkpoint_name = build_curriculum_dashboard_run(tmp_path, game_name)
    client = TestClient(create_dashboard_app(root_dir))

    detail = client.get(f"/api/runs/{run_id}")
    assert detail.status_code == 200
    checkpoints = detail.json()["checkpoints"]
    assert (
        checkpoints[0]["relative_path"] == f"stages/small/chunk_001/checkpoints/{checkpoint_name}"
    )
    assert checkpoints[0]["stage_tier"] == "Small"
    assert checkpoints[0]["global_iteration"] == 1

    start = client.post(
        f"/api/runs/{run_id}/play",
        json={
            "checkpoint": f"stages/small/chunk_001/checkpoints/{checkpoint_name}",
            "human_player": human_side,
        },
    )
    assert start.status_code == 200
    session = start.json()
    assert session["checkpoint"]["file"] == checkpoint_name
    assert (
        session["checkpoint"]["relative_path"]
        == f"stages/small/chunk_001/checkpoints/{checkpoint_name}"
    )
    assert session["checkpoint"]["iteration"] == 1
    assert session["status"] == "human_turn"
