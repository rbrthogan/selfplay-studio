"""Simulate worker death on either side of the durable checkpoint rename."""

import json
from types import SimpleNamespace

import pytest
import torch

from selfplay.studio.curriculum import StudioRunner
from selfplay.training.curriculum import empty_stage_manifest, write_json


@pytest.mark.parametrize("displayed,durable", [(3, 1), (3, 0), (2, 3)])
def test_resume_reconciles_live_telemetry_and_lag_history(tmp_path, displayed, durable):
    folder = tmp_path / "stages" / "medium" / "chunk_001"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    target = tmp_path / "checkpoints" / "medium" / "chunk_001"
    target.mkdir(parents=True)
    latest = target / "latest.pt"
    stage = dict(empty_stage_manifest("Medium"), status="running")
    chunk = dict(
        tier="Medium",
        stage_index=0,
        chunk_index=1,
        planned_minutes=10,
        run_dir=str(folder),
        checkpoint_dir=str(target),
        config_path="config.toml",
        started_at="2026-02-01T10:00:00+00:00",
    )
    write_json(
        tmp_path / "run.json",
        dict(
            status="running",
            current_stage_index=0,
            current_chunk=chunk,
            stages=[stage],
            recipe={},
            decisions=[],
        ),
    )
    write_json(
        folder / "run.json",
        dict(
            status="running",
            latest_iteration=displayed,
            latest_global_checkpoint=str(latest),
        ),
    )
    torch.save(
        dict(iteration=durable, metadata={"continuous": {"next_game_id": 41 + durable}}), latest
    )
    rows = []
    for i in range(1, 4):
        (models / f"study_iter_{i}.pt").touch()
        rows.append(
            dict(stream="training", step=i, metrics={"training_steps": 2, "total_loss": 6 - i})
        )
        rows.append(
            dict(
                stream="timing", step=i, metrics={"training_seconds": 2, "learner_idle_seconds": 3}
            )
        )
    (folder / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = dict(
        iteration=displayed,
        tier="Medium",
        games=40 + displayed,
        training_steps=100 + 2 * displayed,
        losses=[6 - i for i in range(displayed + 1)],
        loss_steps=list(range(100, 101 + 2 * displayed, 2)),
        scales=[dict(tier="Medium", after_step=100)],
    )
    run = SimpleNamespace(
        data=data, timing={"training": 12 + displayed * 2, "learner_idle": 50 + displayed * 3}
    )
    runner = StudioRunner.resume(tmp_path)
    assert runner.manifest["latest_iteration"] == durable
    assert [r["iteration"] for r in runner.current_stage()["checkpoint_history"]] == list(
        range(1, durable + 1)
    )
    for _ in range(2):
        runner.restore_recovered_progress(run)
        assert data["iteration"] == durable
        assert data["training_steps"] == 100 + 2 * durable
        assert data["losses"] == [6 - i for i in range(durable + 1)]
        assert data["loss_steps"] == list(range(100, 101 + 2 * durable, 2))
        assert data["games"] == 40 + durable
        assert run.timing == {"training": 12 + durable * 2, "learner_idle": 50 + durable * 3}


@pytest.mark.parametrize("tier,short,long", [("Small", 48, 96), ("Medium", 40, 80)])
def test_trim_preserves_exact_opponents_on_both_sides_of_recovery(tmp_path, tier, short, long):
    from selfplay.training.curriculum import checkpoint_at_or_before

    folder = tmp_path / "chunk"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    stage = empty_stage_manifest(tier)
    runner = StudioRunner(
        tmp_path,
        dict(
            current_chunk={"run_dir": str(folder)},
            current_stage_index=0,
            stage_tiers=[tier, "Large"],
            stages=[stage, empty_stage_manifest("Large")],
        ),
    )
    runner.studio = SimpleNamespace(data={"profile": "extended"})
    for i in range(1, 293):
        (models / f"study_iter_{i:03}.pt").touch()
        if i % 100 == 0:
            (models / f"study_resume_iter_{i:03}.pt").touch()
        if i % 8 == 0:
            runner.trim_scratch(i)
    assert not (models / "study_iter_100.pt").exists()
    for lag in (short, long):
        assert (models / f"study_iter_{292 - lag:03}.pt").is_file()

    # Simulate a crash just before the next durable save. No new weights
    # published after 200 can be used once we roll back to that iteration.
    stage["chunks"].append(dict(latest_iteration=200, recovery={}))
    runner._update_stage_history(stage, folder)
    history = stage["checkpoint_history"]
    assert not (models / "study_iter_292.pt").exists()
    assert [item["iteration"] for item in history] == list(range(200 - long, 201))
    for lag in (short, long):
        target = 230 - lag
        assert checkpoint_at_or_before(history, target)["iteration"] == target


def test_recovery_ignores_only_unfinished_last_record(tmp_path):
    from selfplay.training.curriculum import read_jsonl

    path = tmp_path / "metrics.jsonl"
    partial = '{"step":1}\n{"step":'
    path.write_text(partial)
    assert read_jsonl(path) == [{"step": 1}]
    path.write_text(partial + "\n")
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)


def test_failed_manifest_rename_preserves_previous_checkpoint(tmp_path, monkeypatch):
    from pathlib import Path

    from selfplay.config import ExperimentConfig
    from selfplay.instrumentation.logger import ExperimentLogger

    config = ExperimentConfig()
    config.logging.tensorboard = False
    config.logging.root_dir = config.logging.checkpoint_dir = str(tmp_path)
    logger = ExperimentLogger(config)
    try:
        logger.write_manifest({"latest_iteration": 100})

        def fail(*args):
            raise OSError("interrupted write")

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="interrupted write"):
            logger.update_manifest(latest_iteration=101)
        assert json.loads(logger.paths.manifest_path.read_text()) == {"latest_iteration": 100}
    finally:
        logger.close()


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_manifest_updates_survive_a_windows_reader(tmp_path, monkeypatch, winerror):
    from pathlib import Path

    from selfplay.config import ExperimentConfig
    from selfplay.instrumentation.logger import ExperimentLogger

    config = ExperimentConfig()
    config.logging.tensorboard = False
    config.logging.root_dir = config.logging.checkpoint_dir = str(tmp_path / "learner")
    logger = ExperimentLogger(config)
    original = Path.replace
    delays = []
    locked = set()

    def busy(self, destination):
        if destination.is_file() and destination not in locked:
            assert json.loads(destination.read_bytes()) == {"latest_iteration": 1}
            locked.add(destination)
            error = PermissionError("open download")
            error.winerror = winerror
            raise error
        return original(self, destination)

    monkeypatch.setattr(Path, "replace", busy)
    monkeypatch.setattr("selfplay.utils.publish.time.sleep", delays.append)
    try:
        for iteration in (1, 2):
            payload = {"latest_iteration": iteration}
            write_json(tmp_path / "run.json", payload)
            logger.write_manifest(payload)
        assert locked == {tmp_path / "run.json", logger.paths.manifest_path}
        assert delays == [0.005, 0.005]
        assert all(json.loads(path.read_bytes()) == {"latest_iteration": 2} for path in locked)
    finally:
        logger.close()


@pytest.mark.parametrize("final_tier", [False, True])
@pytest.mark.parametrize("published", [200, 300])
def test_full_curriculum_restores_sparse_lag_opponents(
    tmp_path, monkeypatch, final_tier, published
):
    from dataclasses import asdict

    from selfplay.training import curriculum
    from selfplay.training.checkpoints import update_latest_alias

    folder = tmp_path / "stages" / "medium" / "chunk_001"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    latest = tmp_path / "checkpoints" / "medium" / "chunk_001" / "latest.pt"
    stage = dict(empty_stage_manifest("Medium"), status="running")
    tiers = ["Medium"] if final_tier else ["Medium", "Large"]
    settings = curriculum.AutoCurriculumSettings(
        game="connect4", training_device="cpu", search_device="cpu", max_tier=tiers[-1]
    )
    chunk = dict(
        tier="Medium",
        stage_index=0,
        chunk_index=1,
        planned_minutes=60,
        run_dir=str(folder),
        checkpoint_dir=str(latest.parent),
        config_path="config.toml",
        started_at=curriculum.now_iso(),
    )
    manifest = dict(
        current_chunk=chunk,
        current_stage_index=0,
        stage_tiers=tiers,
        stages=[stage, *(empty_stage_manifest(t) for t in tiers[1:])],
        decisions=[],
        recipe=asdict(settings),
    )
    studio = SimpleNamespace(
        path=tmp_path, data={"profile": "curriculum"}, update=lambda **kw: None
    )
    runner = StudioRunner(tmp_path, manifest)
    runner.studio = studio
    torch.save({"iteration": 0}, folder / "bootstrap.pt")
    # Medium saves references every 10 updates, full checkpoints every 100.
    # Interrupt either side of the alias replacement at 300, after trimming at 296.
    for i in range(1, 301):
        if i % 10 == 0:
            (models / f"study_iter_{i:03}.pt").touch()
        if i % 100 == 0:
            path = models / f"study_resume_iter_{i:03}.pt"
            torch.save({"iteration": i}, path)
            if i <= published:
                update_latest_alias(path, latest)
        if i % 8 == 0:
            runner.trim_scratch(i)
    write_json(tmp_path / "run.json", manifest)
    write_json(
        folder / "run.json",
        dict(status="running", latest_iteration=299, latest_global_checkpoint=str(latest)),
    )
    runner = StudioRunner.resume(tmp_path)
    assert runner.manifest["latest_iteration"] == published
    stage = runner.current_stage()
    assert all(r["iteration"] <= published for r in stage["checkpoint_history"])

    # The next chunk completes 23 updates. Both targets are between snapshots.
    next_dir = folder.parent / "chunk_002"
    (next_dir / "checkpoints").mkdir(parents=True)
    for i in (published + 10, published + 20):
        (next_dir / "checkpoints" / f"study_iter_{i:03}.pt").touch()
    end = published + 23
    current = next_dir / "latest.pt"
    torch.save({"iteration": end}, current)
    stage["chunks"].append(dict(latest_iteration=end, latest_checkpoint=str(current)))
    runner._update_stage_history(stage, next_dir)
    stage["wall_seconds"] = 60 * settings.final_stage_dwell_minutes
    runner.studio = studio
    calls = []

    def match(a, b, *, games, seed, **kwargs):
        assert a == current and b.is_file()
        opponent = curriculum.resolve_checkpoint_iteration(b)
        calls.append((opponent, games, seed))
        return dict(
            checkpoint_a=dict(iteration=end),
            checkpoint_b=dict(iteration=opponent),
            expected_score=0.5,
        )

    monkeypatch.setattr(curriculum, "arena_expected_score", match)
    runner.decide_stage_action(stage_index=0)
    assert calls == [(published - 20, 16, 7), (published - 60, 16, 8)]


def test_full_curriculum_retains_sparse_floor_without_changing_normal_history(tmp_path):
    folder = tmp_path / "chunk"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    stage = empty_stage_manifest("Medium")
    runner = StudioRunner(
        tmp_path,
        dict(
            current_chunk={"run_dir": str(folder)},
            current_stage_index=0,
            stage_tiers=["Medium"],
            stages=[stage],
        ),
    )
    runner.studio = SimpleNamespace(data={"profile": "curriculum"})
    for i in range(100, 291, 10):
        if i != 120:
            (models / f"study_iter_{i:03}.pt").touch()
    (models / "study_resume_iter_200.pt").touch()
    runner.trim_scratch(296)
    assert (models / "study_iter_110.pt").is_file()
    assert not (models / "study_iter_100.pt").exists()
    stage["chunks"].append(dict(latest_iteration=296))
    runner._update_stage_history(stage, folder)
    assert [r["iteration"] for r in stage["checkpoint_history"]] == list(range(210, 291, 10))
