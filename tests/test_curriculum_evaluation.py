from __future__ import annotations

import json
from pathlib import Path

from selfplay.training.curriculum_evaluation import (
    _latest_pending_target,
    _record_external_evaluation_completion,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_latest_pending_target_skips_bootstrap_only_current_chunk(tmp_path: Path) -> None:
    run_dir = tmp_path / "auto-run"
    completed_chunk = run_dir / "stages" / "medium" / "chunk_001"
    current_chunk = run_dir / "stages" / "medium" / "chunk_002"
    for chunk_dir in [completed_chunk, current_chunk]:
        (chunk_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    completed_checkpoint = completed_chunk / "checkpoints" / "demo_iter_010.pt"
    completed_checkpoint.write_text("", encoding="utf-8")
    current_bootstrap = current_chunk / "bootstrap.pt"
    current_bootstrap.write_text("", encoding="utf-8")

    manifest = {
        "agent_family": "alphazero_curriculum",
        "current_stage_index": 0,
        "stages": [
            {
                "tier": "Medium",
                "chunks": [
                    {
                        "chunk_index": 1,
                        "run_dir": str(completed_chunk),
                        "latest_iteration": 10,
                    }
                ],
            }
        ],
        "current_chunk": {
            "stage_index": 0,
            "chunk_index": 2,
            "run_dir": str(current_chunk),
        },
    }
    _write_json(run_dir / "run.json", manifest)
    _write_json(
        completed_chunk / "run.json",
        {
            "latest_checkpoint": str(completed_checkpoint),
            "latest_snapshot_iteration": 10,
            "latest_iteration": 10,
            "config": {"game": "checkers"},
        },
    )
    _write_json(
        current_chunk / "run.json",
        {
            "latest_checkpoint": str(current_bootstrap),
            "latest_snapshot_iteration": 0,
            "latest_iteration": 2,
            "config": {"game": "checkers"},
        },
    )

    target = _latest_pending_target(run_dir, manifest, {})

    assert target is not None
    assert target.chunk_index == 1
    assert target.iteration == 10
    assert target.checkpoint_path == completed_checkpoint.resolve()


def test_latest_pending_target_skips_current_chunk_by_default(tmp_path: Path) -> None:
    run_dir = tmp_path / "auto-run"
    completed_chunk = run_dir / "stages" / "medium" / "chunk_001"
    current_chunk = run_dir / "stages" / "medium" / "chunk_002"
    for chunk_dir in [completed_chunk, current_chunk]:
        (chunk_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    completed_checkpoint = completed_chunk / "checkpoints" / "demo_iter_010.pt"
    current_checkpoint = current_chunk / "checkpoints" / "demo_iter_012.pt"
    completed_checkpoint.write_text("", encoding="utf-8")
    current_checkpoint.write_text("", encoding="utf-8")

    manifest = {
        "agent_family": "alphazero_curriculum",
        "current_stage_index": 0,
        "stages": [
            {
                "tier": "Medium",
                "chunks": [
                    {
                        "chunk_index": 1,
                        "run_dir": str(completed_chunk),
                        "latest_iteration": 10,
                    }
                ],
            }
        ],
        "current_chunk": {
            "stage_index": 0,
            "chunk_index": 2,
            "run_dir": str(current_chunk),
        },
    }
    _write_json(run_dir / "run.json", manifest)
    _write_json(
        completed_chunk / "run.json",
        {
            "latest_checkpoint": str(completed_checkpoint),
            "latest_snapshot_iteration": 10,
            "latest_iteration": 10,
            "config": {"game": "checkers"},
        },
    )
    _write_json(
        current_chunk / "run.json",
        {
            "latest_checkpoint": str(current_checkpoint),
            "latest_snapshot_iteration": 12,
            "latest_iteration": 12,
            "config": {"game": "checkers"},
        },
    )

    target = _latest_pending_target(run_dir, manifest, {})

    assert target is not None
    assert target.chunk_index == 1
    assert target.iteration == 10
    assert target.checkpoint_path == completed_checkpoint.resolve()


def test_latest_pending_target_can_include_current_chunk_snapshot(tmp_path: Path) -> None:
    run_dir = tmp_path / "auto-run"
    completed_chunk = run_dir / "stages" / "medium" / "chunk_001"
    current_chunk = run_dir / "stages" / "medium" / "chunk_002"
    for chunk_dir in [completed_chunk, current_chunk]:
        (chunk_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    completed_checkpoint = completed_chunk / "checkpoints" / "demo_iter_010.pt"
    current_checkpoint = current_chunk / "checkpoints" / "demo_iter_012.pt"
    completed_checkpoint.write_text("", encoding="utf-8")
    current_checkpoint.write_text("", encoding="utf-8")

    manifest = {
        "agent_family": "alphazero_curriculum",
        "current_stage_index": 0,
        "stages": [
            {
                "tier": "Medium",
                "chunks": [
                    {
                        "chunk_index": 1,
                        "run_dir": str(completed_chunk),
                        "latest_iteration": 10,
                    }
                ],
            }
        ],
        "current_chunk": {
            "stage_index": 0,
            "chunk_index": 2,
            "run_dir": str(current_chunk),
        },
    }
    _write_json(run_dir / "run.json", manifest)
    _write_json(
        completed_chunk / "run.json",
        {
            "latest_checkpoint": str(completed_checkpoint),
            "latest_snapshot_iteration": 10,
            "latest_iteration": 10,
            "config": {"game": "checkers"},
        },
    )
    _write_json(
        current_chunk / "run.json",
        {
            "latest_checkpoint": str(current_checkpoint),
            "latest_snapshot_iteration": 12,
            "latest_iteration": 12,
            "config": {"game": "checkers"},
        },
    )

    target = _latest_pending_target(
        run_dir,
        manifest,
        {},
        force_full_monitors=True,
        include_current_chunk=True,
    )

    assert target is not None
    assert target.chunk_index == 2
    assert target.iteration == 12
    assert target.checkpoint_path == current_checkpoint.resolve()


def test_latest_pending_target_skips_checkpoint_without_due_monitor(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "auto-run"
    chunk_dir = run_dir / "stages" / "medium" / "chunk_001"
    checkpoint = chunk_dir / "checkpoints" / "demo_iter_010.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("", encoding="utf-8")

    manifest = {
        "agent_family": "alphazero_curriculum",
        "current_stage_index": 0,
        "stages": [
            {
                "tier": "Medium",
                "chunks": [
                    {
                        "chunk_index": 1,
                        "run_dir": str(chunk_dir),
                        "latest_iteration": 10,
                    }
                ],
            }
        ],
    }
    _write_json(run_dir / "run.json", manifest)
    _write_json(
        chunk_dir / "run.json",
        {
            "latest_checkpoint": str(checkpoint),
            "latest_snapshot_iteration": 10,
            "latest_iteration": 10,
            "config": {
                "game": "go9x9",
                "evaluation": {
                    "enabled": True,
                    "reference_bot": "auto",
                    "reference_bot_interval": 10,
                    "compare_with_random": False,
                    "compare_with_bootstrap": False,
                    "compare_with_checkpoint_lags": [40, 80],
                    "compare_with_checkpoint_lag_interval": 10,
                },
            },
        },
    )

    assert _latest_pending_target(run_dir, manifest, {}) is None


def test_latest_pending_target_skips_already_completed_checkpoints(tmp_path: Path) -> None:
    run_dir = tmp_path / "auto-run"
    completed_chunk = run_dir / "stages" / "medium" / "chunk_001"
    current_chunk = run_dir / "stages" / "medium" / "chunk_002"
    for chunk_dir in [completed_chunk, current_chunk]:
        (chunk_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    completed_checkpoint = completed_chunk / "checkpoints" / "demo_iter_010.pt"
    current_checkpoint = current_chunk / "checkpoints" / "demo_iter_012.pt"
    completed_checkpoint.write_text("", encoding="utf-8")
    current_checkpoint.write_text("", encoding="utf-8")

    manifest = {
        "agent_family": "alphazero_curriculum",
        "current_stage_index": 0,
        "stages": [
            {
                "tier": "Medium",
                "chunks": [
                    {
                        "chunk_index": 1,
                        "run_dir": str(completed_chunk),
                        "latest_iteration": 10,
                    }
                ],
            }
        ],
        "current_chunk": {
            "stage_index": 0,
            "chunk_index": 2,
            "run_dir": str(current_chunk),
        },
    }
    _write_json(run_dir / "run.json", manifest)
    _write_json(
        completed_chunk / "run.json",
        {
            "latest_checkpoint": str(completed_checkpoint),
            "latest_snapshot_iteration": 10,
            "latest_iteration": 10,
            "config": {"game": "checkers"},
        },
    )
    _write_json(
        current_chunk / "run.json",
        {
            "latest_checkpoint": str(current_checkpoint),
            "latest_snapshot_iteration": 12,
            "latest_iteration": 12,
            "config": {"game": "checkers"},
        },
    )

    state = {
        "completed_checkpoints": [
            str(completed_checkpoint.resolve()),
            str(current_checkpoint.resolve()),
        ]
    }
    target = _latest_pending_target(run_dir, manifest, state)

    assert target is None


def test_latest_pending_target_localizes_remote_completed_checkpoint_paths(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "auto-run"
    chunk_dir = run_dir / "stages" / "medium" / "chunk_001"
    checkpoint = chunk_dir / "checkpoints" / "demo_iter_010.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("", encoding="utf-8")

    remote_root = "/opt/selfplay/runs/connect4-gcp-full_20260406_225500"
    manifest = {
        "agent_family": "alphazero_curriculum",
        "current_stage_index": 0,
        "stages": [
            {
                "tier": "Medium",
                "chunks": [
                    {
                        "chunk_index": 1,
                        "run_dir": f"{remote_root}/stages/medium/chunk_001",
                        "latest_iteration": 10,
                    }
                ],
            }
        ],
    }
    _write_json(run_dir / "run.json", manifest)
    _write_json(
        chunk_dir / "run.json",
        {
            "latest_checkpoint": f"{remote_root}/stages/medium/"
            "chunk_001/checkpoints/demo_iter_010.pt",
            "latest_snapshot_iteration": 10,
            "latest_iteration": 10,
            "config": {"game": "checkers"},
        },
    )

    state = {
        "completed_checkpoints": [
            f"{remote_root}/stages/medium/chunk_001/checkpoints/demo_iter_010.pt"
        ]
    }

    target = _latest_pending_target(run_dir, manifest, state)

    assert target is None


def test_record_external_evaluation_completion_updates_child_and_parent_manifests(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "auto-run"
    chunk_dir = run_dir / "stages" / "medium" / "chunk_002"
    checkpoint = chunk_dir / "checkpoints" / "demo_iter_012.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("", encoding="utf-8")
    _write_json(
        run_dir / "run.json",
        {
            "agent_family": "alphazero_curriculum",
            "latest_evaluated_iteration": 0,
            "current_stage_index": 0,
            "current_chunk": {
                "stage_index": 0,
                "chunk_index": 2,
                "run_dir": str(chunk_dir),
                "latest_evaluated_iteration": 0,
            },
            "stages": [
                {
                    "tier": "Medium",
                    "chunks": [
                        {
                            "chunk_index": 1,
                            "run_dir": str(run_dir / "stages" / "medium" / "chunk_001"),
                            "latest_evaluated_iteration": 4,
                        },
                        {
                            "chunk_index": 2,
                            "run_dir": str(chunk_dir),
                            "latest_evaluated_iteration": 0,
                        },
                    ],
                }
            ],
        },
    )
    _write_json(
        chunk_dir / "run.json",
        {
            "latest_iteration": 12,
            "latest_evaluated_iteration": 0,
            "sidecar_status": {
                "running": True,
                "requested_iteration": 10,
                "latest_completed_iteration": 0,
            },
        },
    )

    _record_external_evaluation_completion(
        run_dir,
        result={
            "checkpoint_path": str(checkpoint),
            "iteration": 12,
            "chunk_run_dir": str(chunk_dir),
            "duration_seconds": 1.5,
            "metrics": {"vs_bot_win_rate": 0.75},
        },
        force_full_monitors=False,
    )

    child_manifest = json.loads((chunk_dir / "run.json").read_text(encoding="utf-8"))
    parent_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    assert child_manifest["latest_evaluated_iteration"] == 12
    assert child_manifest["evaluation_status"]["last_completed_iteration"] == 12
    assert child_manifest["evaluation_status"]["metric_keys"] == ["vs_bot_win_rate"]
    assert child_manifest["sidecar_status"]["running"] is False
    assert child_manifest["sidecar_status"]["latest_completed_iteration"] == 12
    assert parent_manifest["latest_evaluated_iteration"] == 12
    assert parent_manifest["current_chunk"]["latest_evaluated_iteration"] == 12
    assert parent_manifest["stages"][0]["chunks"][1]["latest_evaluated_iteration"] == 12
