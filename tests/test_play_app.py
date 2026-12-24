from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi.testclient import TestClient

from selfplay.config import ExperimentConfig, LoggingConfig, MCTSConfig, ModelConfig, TrainingConfig
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.play_app import create_play_app
from selfplay.training.checkpoints import save_checkpoint


def test_play_app_lists_registered_games_and_othello_bot(tmp_path: Path) -> None:
    root_dir, run_id, checkpoint_name = build_play_run(tmp_path, "othello")
    client = TestClient(create_play_app(root_dir))

    games_response = client.get("/games")
    assert games_response.status_code == 200
    games = games_response.json()
    assert "continuum" not in {record["game"] for record in games}

    othello = next(record for record in games if record["game"] == "othello")
    assert othello["available"] is True
    assert othello["bot_count"] == 1
    assert othello["featured_bot_id"] == f"{run_id}::checkpoints/{checkpoint_name}"

    checkers = next(record for record in games if record["game"] == "checkers")
    assert checkers["available"] is False
    assert checkers["bots"] == []

    shadow_point = next(record for record in games if record["game"] == "shadow_point")
    assert shadow_point["title"] == "Shadow-Point"
    assert shadow_point["available"] is False

    gyre_variant = next(record for record in games if record["game"] == "gyre_variant1")
    assert gyre_variant["title"] == "Gyre Variant 1"
    assert gyre_variant["available"] is False
    assert gyre_variant["game_metadata"]["replay_renderer"] == "gyre"

    gyre_rob = next(record for record in games if record["game"] == "gyre_rob")
    assert gyre_rob["title"] == "Gyre Rob"
    assert gyre_rob["available"] is False
    assert gyre_rob["game_metadata"]["replay_renderer"] == "gyre"

    bots_response = client.get("/games/othello/bots")
    assert bots_response.status_code == 200
    bots_payload = bots_response.json()
    assert bots_payload["available"] is True
    assert bots_payload["bots"][0]["bot_id"] == f"{run_id}::checkpoints/{checkpoint_name}"
    assert bots_payload["bots"][0]["compute"] == "server"


def test_play_app_starts_moves_and_resets_session(tmp_path: Path) -> None:
    root_dir, run_id, checkpoint_name = build_play_run(tmp_path, "othello")
    client = TestClient(create_play_app(root_dir))

    bot_id = f"{run_id}::checkpoints/{checkpoint_name}"
    start = client.post(
        "/sessions",
        json={
            "game": "othello",
            "bot_id": bot_id,
            "human_player": "white",
        },
    )
    assert start.status_code == 200
    session = start.json()
    assert session["selected_bot_id"] == bot_id
    assert session["selected_bot"]["bot_id"] == bot_id
    assert session["status"] == "human_turn"
    assert session["human_side"] == "white"
    assert session["move_count"] >= 1

    move = client.post(
        f"/sessions/{session['session_id']}/move",
        json={"action": session["legal_actions"][0]["action"]},
    )
    assert move.status_code == 200
    updated = move.json()
    assert updated["move_count"] >= session["move_count"] + 1
    assert updated["current_player"] == updated["human_player"]

    reset = client.post(f"/sessions/{session['session_id']}/reset")
    assert reset.status_code == 200
    reset_payload = reset.json()
    assert reset_payload["status"] == "human_turn"
    assert reset_payload["move_count"] >= 1


def test_play_app_lists_and_plays_checkers_when_available(tmp_path: Path) -> None:
    root_dir, run_id, checkpoint_name = build_play_run(tmp_path, "checkers")
    client = TestClient(create_play_app(root_dir))

    games_response = client.get("/games")
    assert games_response.status_code == 200
    games = games_response.json()

    checkers = next(record for record in games if record["game"] == "checkers")
    assert checkers["available"] is True
    assert checkers["bot_count"] == 1
    assert checkers["featured_bot_id"] == f"{run_id}::checkpoints/{checkpoint_name}"

    bot_id = f"{run_id}::checkpoints/{checkpoint_name}"
    start = client.post(
        "/sessions",
        json={
            "game": "checkers",
            "bot_id": bot_id,
            "human_player": "white",
        },
    )
    assert start.status_code == 200
    session = start.json()
    assert session["game"] == "checkers"
    assert session["status"] == "human_turn"
    assert session["human_side"] == "white"
    assert session["selected_bot_id"] == bot_id
    assert session["legal_actions"]

    move = client.post(
        f"/sessions/{session['session_id']}/move",
        json={"action": session["legal_actions"][0]["action"]},
    )
    assert move.status_code == 200
    updated = move.json()
    assert updated["game"] == "checkers"
    assert updated["move_count"] >= session["move_count"] + 1


def test_play_app_discovers_loose_checkpoints_outside_runs(tmp_path: Path) -> None:
    root_dir, checkpoint_path = build_loose_play_checkpoint(tmp_path, "checkers")
    client = TestClient(create_play_app(root_dir))

    games_response = client.get("/games")
    assert games_response.status_code == 200
    games = games_response.json()

    checkers = next(record for record in games if record["game"] == "checkers")
    assert checkers["available"] is True
    assert checkers["bot_count"] == 1
    assert checkers["featured_bot"]["checkpoint"]["relative_path"] == str(
        checkpoint_path.relative_to(tmp_path)
    )

    bot_id = checkers["featured_bot_id"]
    start = client.post(
        "/sessions",
        json={
            "game": "checkers",
            "bot_id": bot_id,
            "human_player": "white",
        },
    )
    assert start.status_code == 200
    session = start.json()
    assert session["game"] == "checkers"
    assert session["selected_bot_id"] == bot_id
    assert session["legal_actions"]


def test_play_app_ignores_unpublished_loose_checkpoints(tmp_path: Path) -> None:
    root_dir = tmp_path / "runs"
    root_dir.mkdir(parents=True, exist_ok=True)
    build_checkpoint_at(
        tmp_path / "checkpoints" / "scratch" / "checkers-demo" / "latest.pt",
        "checkers",
    )
    published = build_checkpoint_at(
        tmp_path / "checkpoints" / "published" / "checkers" / "checkers-demo" / "latest.pt",
        "checkers",
    )

    client = TestClient(create_play_app(root_dir))
    payload = client.get("/games/checkers/bots")
    assert payload.status_code == 200
    bots = payload.json()["bots"]
    assert len(bots) == 1
    assert bots[0]["checkpoint"]["relative_path"] == str(published.relative_to(tmp_path))


def test_play_app_prefers_published_bot_over_run_bot(tmp_path: Path) -> None:
    root_dir, run_id, checkpoint_name = build_play_run(tmp_path, "checkers")
    published = build_checkpoint_at(
        tmp_path / "checkpoints" / "published" / "checkers" / "checkers-demo" / "latest.pt",
        "checkers",
    )

    client = TestClient(create_play_app(root_dir))
    games = client.get("/games")
    assert games.status_code == 200
    checkers = next(record for record in games.json() if record["game"] == "checkers")

    assert checkers["featured_bot"]["run_kind"] == "published"
    assert checkers["featured_bot"]["checkpoint"]["relative_path"] == str(
        published.relative_to(tmp_path)
    )
    assert checkers["featured_bot_id"] != f"{run_id}::checkpoints/{checkpoint_name}"


def build_play_run(tmp_path: Path, game_name: str) -> tuple[Path, str, str]:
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


def build_loose_play_checkpoint(tmp_path: Path, game_name: str) -> tuple[Path, Path]:
    root_dir = tmp_path / "runs"
    root_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = build_checkpoint_at(
        tmp_path / "checkpoints" / "published" / game_name / f"{game_name}-demo" / "latest.pt",
        game_name,
    )
    return root_dir, checkpoint_path


def build_checkpoint_at(checkpoint_path: Path, game_name: str) -> Path:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoints_root = next(
        parent for parent in checkpoint_path.parents if parent.name == "checkpoints"
    )
    workspace_root = checkpoints_root.parent
    config = ExperimentConfig(
        experiment_name=f"{game_name}-demo",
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
            root_dir=str(workspace_root / "runs" / f"{game_name}-demo"),
            checkpoint_dir=str(workspace_root / "global-checkpoints"),
            tensorboard=False,
        ),
    )
    game = create_game(config.game)
    model = BoardGameNetwork(
        game.observation_shape,
        game.action_size,
        config.model,
    )
    save_checkpoint(checkpoint_path, model, config, iteration=7)
    return checkpoint_path
