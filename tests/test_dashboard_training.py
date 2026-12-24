from __future__ import annotations

import sys
from pathlib import Path

import toml
from fastapi.testclient import TestClient

from selfplay.dashboard import create_dashboard_app


def test_training_presets_are_listed_and_loadable(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    preset_path = config_dir / "checkers_small.toml"
    preset_path.write_text(
        """
experiment_name = "checkers-small"
game = "checkers"

[mcts]
simulations = 32

[self_play]
games_per_iteration = 4

[training]
iterations = 2
device = "cpu"

[evaluation]
games_per_iteration = 2

[logging]
root_dir = "runs/checkers-small"
checkpoint_dir = "checkpoints"
""".strip(),
        encoding="utf-8",
    )

    client = TestClient(
        create_dashboard_app(
            root_dir=tmp_path / "runs",
            config_dir=config_dir,
            workspace_dir=tmp_path,
        )
    )

    response = client.get("/api/training/presets")

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": "checkers_small.toml",
            "source": "builtin",
            "summary": {
                "backend": "torch",
                "checkpoint_dir": "checkpoints",
                "device": "cpu",
                "evaluation_games": 2,
                "experiment_name": "checkers-small",
                "game": "checkers",
                "iterations": 2,
                "root_dir": "runs/checkers-small",
                "seed": 7,
                "self_play_games": 4,
                "simulations": 32,
            },
        }
    ]

    detail = client.get("/api/training/presets/checkers_small.toml")

    assert detail.status_code == 200
    assert detail.json()["text"].startswith('experiment_name = "checkers-small"')


def test_training_job_launch_writes_overridden_config(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "checkers_small.toml").write_text(
        """
experiment_name = "checkers-small"
game = "checkers"

[training]
iterations = 2
device = "cpu"

[logging]
root_dir = "runs/checkers-small"
checkpoint_dir = "checkpoints"
""".strip(),
        encoding="utf-8",
    )
    resume_checkpoint = tmp_path / "resume.pt"
    resume_checkpoint.write_text("checkpoint", encoding="utf-8")

    captured: dict[str, object] = {}

    class FakeProcess:
        pid = 4242

        def poll(self) -> None:
            return None

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr("selfplay.dashboard.training.subprocess.Popen", fake_popen)

    client = TestClient(
        create_dashboard_app(
            root_dir=tmp_path / "runs",
            config_dir=config_dir,
            workspace_dir=tmp_path,
        )
    )

    response = client.post(
        "/api/training/jobs",
        json={
            "preset_id": "checkers_small.toml",
            "config_text": (config_dir / "checkers_small.toml").read_text(encoding="utf-8"),
            "experiment_name": "Lab Checkers",
            "checkpoint_dir": "checkpoints/lab-checkers",
            "resume_checkpoint": str(resume_checkpoint),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "running"
    assert payload["experiment_name"] == "Lab Checkers"
    assert payload["run_id"].startswith("lab-checkers-")
    assert payload["checkpoint_dir"] == "checkpoints/lab-checkers"
    assert payload["resume_checkpoint"] == str(resume_checkpoint.resolve())
    assert payload["pid"] == 4242

    saved_config = toml.load(Path(payload["config_path"]))
    assert saved_config["experiment_name"] == "Lab Checkers"
    assert saved_config["logging"]["root_dir"] == payload["run_dir"]
    assert saved_config["logging"]["checkpoint_dir"] == "checkpoints/lab-checkers"

    assert captured["command"] == [
        sys.executable,
        "-m",
        "selfplay.cli.main",
        "train",
        "--config",
        payload["config_path"],
        "--checkpoint",
        str(resume_checkpoint.resolve()),
    ]
    assert captured["kwargs"]["cwd"] == tmp_path.resolve()


_MINIMAL_CONFIG = """
experiment_name = "test-preset"
game = "checkers"

[training]
iterations = 2
device = "cpu"

[logging]
root_dir = "runs/test-preset"
checkpoint_dir = "checkpoints"
""".strip()


def _make_client(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "builtin.toml").write_text(_MINIMAL_CONFIG, encoding="utf-8")
    return TestClient(
        create_dashboard_app(
            root_dir=tmp_path / "runs",
            config_dir=config_dir,
            workspace_dir=tmp_path,
        )
    )


def test_save_user_preset(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    response = client.post(
        "/api/training/presets",
        json={"name": "My Experiment", "config_text": _MINIMAL_CONFIG},
    )
    assert response.status_code == 200
    preset = response.json()
    assert preset["id"].startswith("user/")
    assert preset["source"] == "user"
    assert preset["summary"]["experiment_name"] == "test-preset"

    presets = client.get("/api/training/presets").json()
    user_presets = [p for p in presets if p["source"] == "user"]
    assert len(user_presets) == 1
    assert user_presets[0]["id"] == preset["id"]


def test_update_user_preset(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post(
        "/api/training/presets",
        json={"name": "Updatable", "config_text": _MINIMAL_CONFIG},
    ).json()

    updated_config = _MINIMAL_CONFIG.replace("iterations = 2", "iterations = 10")
    response = client.put(
        f"/api/training/presets/{created['id']}",
        json={"config_text": updated_config},
    )
    assert response.status_code == 200
    assert response.json()["summary"]["iterations"] == 10


def test_delete_user_preset(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post(
        "/api/training/presets",
        json={"name": "Deletable", "config_text": _MINIMAL_CONFIG},
    ).json()

    response = client.delete(f"/api/training/presets/{created['id']}")
    assert response.status_code == 200
    assert response.json() == {"deleted": created["id"]}

    presets = client.get("/api/training/presets").json()
    assert all(p["id"] != created["id"] for p in presets)


def test_cannot_delete_builtin_preset(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    response = client.delete("/api/training/presets/builtin.toml")
    assert response.status_code == 400
    assert "Only user presets" in response.json()["detail"]


def test_cannot_update_builtin_preset(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    response = client.put(
        "/api/training/presets/builtin.toml",
        json={"config_text": _MINIMAL_CONFIG},
    )
    assert response.status_code == 400
    assert "Only user presets" in response.json()["detail"]


def test_schema_endpoint(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    response = client.get("/api/training/schema")
    assert response.status_code == 200
    schema = response.json()
    assert "sections" in schema
    section_names = [s["name"] for s in schema["sections"]]
    assert "general" in section_names
    assert "training" in section_names
    assert "mcts" in section_names

    training_section = next(s for s in schema["sections"] if s["name"] == "training")
    field_names = [f["name"] for f in training_section["fields"]]
    assert "iterations" in field_names
    assert "learning_rate" in field_names

    lr_field = next(f for f in training_section["fields"] if f["name"] == "learning_rate")
    assert lr_field["primary"] is True
    assert lr_field["type"] == "number"
