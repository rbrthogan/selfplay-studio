"""Synthetic Studio snapshots only. No training, subprocesses or device probes."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from selfplay.studio import curriculum, worker
from selfplay.studio.jobs import load, save
from selfplay.studio.lag_window import LagWindow
from selfplay.training.curriculum import scan_new_stage_checkpoints

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires directory-relative unlink")


@pytest.fixture
def run(tmp_path):
    root = tmp_path.resolve() / ".studio" / ("a" * 32)
    root.mkdir(parents=True)
    save(
        root / "status.json",
        dict(
            id=root.name,
            status="running",
            profile="extended",
            curriculum=True,
            detail="Starting",
            device="cpu",
            search_device="cpu",
            method="builtin",
        ),
    )
    return worker.Run(root)


@pytest.fixture
def trained(run):
    root = run.path
    assert LagWindow.eligible(run)
    owner = "studio_20261212_170000"
    folder = root / "curriculum" / owner / "stages" / "medium" / "chunk_002"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    chunk = dict(run_dir=str(folder), tier="Medium", chunk_index=2)
    manifest = dict(
        run_id=owner, stage_tiers=["Medium", "Large"], current_chunk=chunk, current_stage_index=0
    )
    window = run.lag_window = LagWindow(root, manifest)
    refs = {}
    for i in range(1, 13):
        refs[i] = models / f"studio-medium-c002_iter_{i:03d}.pt"
        refs[i].write_bytes(b"weights")
        if i != 3:  # Existing file without a worker save event.
            window.record(i)
    for name in ("studio-medium-c002_resume_iter_002.pt", "other_iter_002.pt", "latest.pt"):
        (models / name).write_bytes(b"keep")
    stage = dict(
        tier="Medium",
        checkpoint_history=scan_new_stage_checkpoints(folder, include_bootstrap=False),
        chunks=[
            dict(
                **chunk,
                child_status="completed",
                latest_iteration=12,
                manifest={"latest_checkpoint": str(refs[11])},
            )
        ],
    )
    manifest.update(
        status="completed",
        stop_reason="max_wall_clock_limit",
        current_chunk=None,
        stages=[stage],
        latest_global_checkpoint=str(refs[10]),
    )
    save(folder / "run.json", stage)
    save(root / "curriculum" / owner / "run.json", manifest)
    for name in ("checkpoints/final.pt", "replay.json", "strength/iter_001.pt", "worker.log"):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"keep")
    window.seal()
    summary = dict(id=root.name, stop_reason=manifest["stop_reason"])
    save(root / "summary.json", summary)
    run.update(status="completed", stage="Results", metrics=summary, curriculum_id=owner)
    return run, refs


def test_reclaim_only_recorded_unmodified_lag_opponents(trained):
    run, refs = trained
    window = run.lag_window
    history = window.manifest["stages"][0]["checkpoint_history"]
    by_path = {row["path"]: row for row in history}
    by_path[str(refs[4])]["kind"] = "bootstrap"
    by_path[str(refs[5])]["iteration"] = 2
    refs[6].write_bytes(b"changed")
    (run.path / "strength" / "saved.pt").hardlink_to(refs[7])
    refs[8].rename(refs[8].with_suffix(".old"))
    refs[8].symlink_to(refs[1].parent / "latest.pt")
    refs[9].rename(refs[9].with_suffix(".old"))
    refs[9].write_bytes(b"weights")
    before = {p: p.read_bytes() for p in run.path.rglob("*") if p.is_file()}
    window.release()
    window.release()
    after = {p: p.read_bytes() for p in run.path.rglob("*") if p.is_file()}
    assert after == {p: content for p, content in before.items() if p not in (refs[1], refs[2])}


@pytest.mark.parametrize(
    "reason",
    [
        "stop",
        "interrupted",
        "completed_tier",
        "wrong_owner",
        "resumed",
        "failed",
        "wrong_summary",
        "missing_summary",
        "missing_final",
        "replaced_final",
        "linked_dir",
        "changed_uid",
    ],
)
def test_keep_on_uncertain_provenance_or_outcome(trained, reason, monkeypatch):
    run, refs = trained
    window = run.lag_window
    if reason == "stop":
        (run.path / "stop").touch()
    elif reason == "interrupted":
        window.manifest["status"] = "interrupted"
    elif reason == "completed_tier":
        window.manifest["stop_reason"] = "max_tier_completed"
    elif reason == "wrong_owner":
        run.update(curriculum_id="another")
    elif reason == "resumed":
        run.update(resumed=1.0)
    elif reason == "failed":
        run.update(status="failed")
    elif reason == "wrong_summary":
        save(run.path / "summary.json", {})
    elif reason in ("missing_summary", "missing_final"):
        path = run.path / (
            "summary.json" if reason == "missing_summary" else "checkpoints/final.pt"
        )
        path.rename(path.with_suffix(".partial"))
    elif reason == "replaced_final":
        (run.path / "checkpoints" / "final.pt").write_bytes(b"different")
    elif reason == "linked_dir":
        folder = refs[1].parent.parent
        target = folder.rename(folder.with_name("elsewhere"))
        folder.symlink_to(target, target_is_directory=True)
    elif reason == "changed_uid":
        monkeypatch.setattr(os, "geteuid", lambda: -1)
    window.release()
    assert all(p.is_file() for p in refs.values())


def test_prior_and_non_studio_runs_are_ineligible(run):
    for field, value in (
        ("id", "other"),
        ("profile", "curriculum"),
        ("resumed", 1.0),
        ("retest_of", "parent"),
        ("curriculum_id", "old"),
        ("status", "completed"),
    ):
        data = {**run.data, field: value}
        assert not LagWindow.eligible(SimpleNamespace(path=run.path, data=data))
    (run.path / "curriculum").mkdir()
    assert not LagWindow.eligible(run)


@pytest.mark.parametrize(
    "error", [RuntimeError("evaluation failed"), KeyboardInterrupt(), OSError("close"), None]
)
def test_post_success_only_and_preserve_original_error(run, monkeypatch, error):
    monkeypatch.setattr(worker, "accelerator_runtime", lambda *_: {})
    monkeypatch.setattr(worker, "probe", lambda *_: None)
    monkeypatch.setattr(
        worker, "implement", lambda *_: (SimpleNamespace(name="demo"), 8, 1, [], [])
    )
    pipeline = Mock()
    monkeypatch.setattr(curriculum, "train", lambda *_: pipeline)
    run.lag_window = Mock()
    run.evaluate = Mock(side_effect=None if isinstance(error, OSError) else error)
    if error is not None:
        pipeline.logger.close.side_effect = (
            error if isinstance(error, OSError) else OSError("secondary")
        )
        with pytest.raises(type(error)) as raised:
            run.run()
        assert raised.value is error
        run.lag_window.release.assert_not_called()
    else:
        run.lag_window.release.side_effect = PermissionError("locked")
        run.run()
        run.lag_window.release.assert_called_once()
    pipeline.logger.close.assert_called_once()
    assert load(run.path / "status.json")["id"] == run.path.name
