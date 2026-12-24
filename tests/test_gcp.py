from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from selfplay.gcp import (
    DEFAULT_CPU_MACHINE_TYPE,
    GCP_RUN_METADATA_NAME,
    GCP_STATUS_OVERRIDE_NAME,
    REMOTE_TORCH_INDEX_URL,
    REMOTE_TORCH_VERSION,
    REMOTE_TORCHVISION_VERSION,
    build_remote_train_auto_command,
    build_remote_watch_auto_eval_command,
    build_startup_script,
    build_workspace_archive,
    copy_best_checkpoint,
    default_workspace_spec,
    discover_image_family,
    discover_machine_type_zones,
    ensure_gpu_quota,
    maintain_remote_train_auto,
    mirrored_run_id_for_launch,
    mirrored_run_id_for_resume_path,
    pick_best_checkpoint,
    reconcile_gcp_run_statuses,
    remaining_gpu_quota,
    resolve_cuda_machine_type,
    resolve_remote_run_target,
)


def test_build_workspace_archive_excludes_runtime_directories(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("note\n", encoding="utf-8")
    (tmp_path / "apps").mkdir()
    (tmp_path / "apps" / "dashboard.ts").write_text("skip\n", encoding="utf-8")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "artifact.txt").write_text("skip\n", encoding="utf-8")
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "trace.log").write_text("skip\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("skip\n", encoding="utf-8")

    archive_path = build_workspace_archive(tmp_path, tmp_path / "workspace.tar.gz")
    with tarfile.open(archive_path, "r:gz") as handle:
        names = sorted(handle.getnames())

    assert "src/main.py" in names
    assert "docs/note.md" not in names
    assert "apps/dashboard.ts" not in names
    assert "runs/artifact.txt" not in names
    assert "output/trace.log" not in names
    assert ".git/config" not in names


def test_build_remote_train_auto_command_pins_remote_run_root() -> None:
    command = build_remote_train_auto_command(
        game="connect4",
        resume_run=None,
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cuda:1",
        lag_games=32,
        lag_workers=4,
        experiment_name="remote-connect4",
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=120.0,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
    )

    assert command[:4] == ["python", "-m", "selfplay.cli.main", "train-auto"]
    assert "--run-root" in command
    assert command[command.index("--run-root") + 1] == "runs"
    assert command[command.index("--training-device") + 1] == "cuda:0"
    assert command[command.index("--search-device") + 1] == "cuda:1"
    assert command[command.index("--minimum-dwell-minutes") + 1] == "5.0"
    assert command[command.index("--final-stage-dwell-minutes") + 1] == "15.0"
    assert command[command.index("--plateau-expected-score-threshold") + 1] == "0.75"
    assert command[command.index("--plateau-confirmations-required") + 1] == "3"


def test_build_remote_train_auto_command_uses_resume_run() -> None:
    command = build_remote_train_auto_command(
        game=None,
        resume_run="runs/connect4-existing",
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cpu",
        lag_games=32,
        lag_workers=4,
        experiment_name=None,
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=None,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
    )

    assert command == [
        "python",
        "-m",
        "selfplay.cli.main",
        "train-auto",
        "--resume-run",
        "runs/connect4-existing",
    ]


def test_build_remote_watch_auto_eval_command_targets_latest_symlink() -> None:
    command, target = build_remote_watch_auto_eval_command(
        game="tictactoe",
        evaluation_device="cpu",
        poll_seconds=9.0,
    )

    assert target == "runs/tictactoe_auto_latest"
    assert command[:4] == ["python", "-m", "selfplay.cli.main", "watch-auto-eval"]
    assert command[4] == target
    assert "--respect-monitor-intervals" in command
    assert command[command.index("--evaluation-device") + 1] == "cpu"


def test_build_remote_watch_auto_eval_command_targets_explicit_run() -> None:
    command, target = build_remote_watch_auto_eval_command(
        game=None,
        run_target="runs/connect4-existing",
        evaluation_device="cpu",
        poll_seconds=9.0,
    )

    assert target == "runs/connect4-existing"
    assert command[4] == "runs/connect4-existing"


def test_build_startup_script_syncs_bucket_before_and_after_run(tmp_path: Path) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    script = build_startup_script(
        type(
            "Spec",
            (),
            {
                "workspace": workspace,
                "launch_id": "20260406-120000",
                "instance_name": "sp-test",
                "archive_uri": "gs://demo/archive.tar.gz",
                "command": ["python", "-m", "selfplay.cli.main", "train-auto", "connect4"],
                "run_target": "runs/connect4_auto_latest",
                "evaluation_command": [
                    "python",
                    "-m",
                    "selfplay.cli.main",
                    "watch-auto-eval",
                    "runs/connect4_auto_latest",
                ],
                "evaluation_target": "runs/connect4_auto_latest",
                "sync_interval_seconds": 30,
                "job_status_uri": f"{workspace.remote_jobs_uri}/20260406-120000.json",
                "startup_log_uri": f"{workspace.remote_logs_uri}/startup.log",
                "command_log_uri": f"{workspace.remote_logs_uri}/command.log",
                "evaluation_log_uri": f"{workspace.remote_logs_uri}/evaluation.log",
            },
        )()
    )

    assert 'gcloud storage rsync --recursive "$RUNS_URI" "$WORKDIR/runs"' in script
    assert 'gcloud storage rsync --recursive "$WORKDIR/runs" "$RUNS_URI"' in script
    assert 'gcloud storage cp "$COMMAND_LOG" "$COMMAND_LOG_URI"' in script
    assert 'gcloud storage cp "$EVAL_LOG" "$EVALUATION_LOG_URI"' in script
    assert "PYTHON_VENV_PACKAGE=\"$(python3 - <<'EOF'" in script
    assert "python3 -m venv /tmp/selfplay-venv-check" in script
    assert (
        'apt-get install -y python3-pip python3-venv "$PYTHON_VENV_PACKAGE" '
        "|| apt-get install -y python3-pip python3-venv" in script
    )
    assert "python3 -m venv .venv" in script
    assert "python -m pip install --upgrade pip setuptools wheel" in script
    assert f'"torch=={REMOTE_TORCH_VERSION}"' in script
    assert f'"torchvision=={REMOTE_TORCHVISION_VERSION}"' in script
    assert f"--index-url {REMOTE_TORCH_INDEX_URL}" in script
    assert 'python -m pip install ".[lightning]"' in script
    assert "selfplay-run-train" in script
    assert "selfplay-run-eval" in script
    assert "RUN_TARGET=runs/connect4_auto_latest" in script
    assert f"{GCP_RUN_METADATA_NAME}" in script
    assert "write_run_metadata()" in script
    assert 'if [[ -e "$EVALUATION_TARGET" ]]; then' in script
    assert '/usr/local/bin/selfplay-run-train >>"$COMMAND_LOG" 2>&1 &' in script
    assert '/usr/local/bin/selfplay-run-eval >>"$EVAL_LOG" 2>&1 &' in script
    assert 'if [[ -n "$EVAL_PID" ]] && ! kill -0 "$EVAL_PID" 2>/dev/null; then' in script
    assert 'kill "$TRAIN_PID" || true' in script
    assert 'if kill -0 "$EVAL_PID" 2>/dev/null; then' in script
    assert 'kill "$EVAL_PID" || true' in script
    assert 'if [[ "$EVAL_STATUS" -eq 143 ]]; then' in script
    assert "shutdown -h now" in script


def test_remaining_gpu_quota_parses_project_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_command(
        command: list[str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(
                {
                    "quotas": [
                        {"metric": "CPUS_ALL_REGIONS", "limit": 32.0, "usage": 4.0},
                        {"metric": "GPUS_ALL_REGIONS", "limit": 4.0, "usage": 1.0},
                    ]
                }
            ),
            stderr="",
        )

    monkeypatch.setattr("selfplay.gcp._run_command", fake_run_command)

    assert remaining_gpu_quota("demo-project") == 3.0


def test_discover_image_family_prefers_pytorch_family(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            subprocess.CompletedProcess(
                ["gcloud"],
                0,
                stdout="pytorch-2-7-cu128-ubuntu-2204-nvidia-570\n",
                stderr="",
            ),
        ]
    )

    monkeypatch.setattr("selfplay.gcp.subprocess.run", lambda *args, **kwargs: next(responses))

    assert discover_image_family() == "pytorch-2-7-cu128-ubuntu-2204-nvidia-570"


def test_discover_image_family_falls_back_after_invalid_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            subprocess.CompletedProcess(["gcloud"], 1, stdout="", stderr="bad filter"),
            subprocess.CompletedProcess(
                ["gcloud"],
                0,
                stdout="common-cu128-ubuntu-2204-nvidia-570\n",
                stderr="",
            ),
        ]
    )

    monkeypatch.setattr("selfplay.gcp.subprocess.run", lambda *args, **kwargs: next(responses))

    assert discover_image_family() == "common-cu128-ubuntu-2204-nvidia-570"


def test_discover_machine_type_zones_filters_exact_machine_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run_command(
        command: list[str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(
                [
                    {
                        "name": DEFAULT_CPU_MACHINE_TYPE,
                        "zone": "https://www.googleapis.com/compute/v1/projects/demo/zones/us-central1-a",
                    },
                    {
                        "name": "other-type",
                        "zone": "https://www.googleapis.com/compute/v1/projects/demo/zones/us-central1-b",
                    },
                    {
                        "name": DEFAULT_CPU_MACHINE_TYPE,
                        "zone": "https://www.googleapis.com/compute/v1/projects/demo/zones/us-central1-c",
                    },
                ]
            ),
            stderr="",
        )

    monkeypatch.setattr("selfplay.gcp._run_command", fake_run_command)

    assert discover_machine_type_zones("demo-project", DEFAULT_CPU_MACHINE_TYPE) == [
        "us-central1-a",
        "us-central1-c",
    ]


def test_ensure_gpu_quota_raises_when_project_has_no_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("selfplay.gcp.remaining_gpu_quota", lambda _project: 0.0)

    with pytest.raises(RuntimeError, match="Request a GPU quota increase"):
        ensure_gpu_quota("demo-project", gpu_count=2)


def test_pick_best_checkpoint_prefers_best_evaluation_score(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "remote-run"
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    (checkpoints_dir / "remote-run_iter_001.pt").write_text("1", encoding="utf-8")
    (checkpoints_dir / "remote-run_iter_002.pt").write_text("2", encoding="utf-8")
    (checkpoints_dir / "remote-run_iter_003.pt").write_text("3", encoding="utf-8")

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "experiment_name": "remote-run",
                "latest_checkpoint": str(checkpoints_dir / "remote-run_iter_003.pt"),
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "stream": "evaluation",
                        "step": 1,
                        "metrics": {"vs_bootstrap_promotion_score": 0.55},
                    }
                ),
                json.dumps(
                    {
                        "stream": "evaluation",
                        "step": 2,
                        "metrics": {"vs_bootstrap_promotion_score": 0.72},
                    }
                ),
                json.dumps(
                    {
                        "stream": "evaluation",
                        "step": 3,
                        "metrics": {"vs_bootstrap_promotion_score": 0.64},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    selected = pick_best_checkpoint(run_dir)

    assert selected == checkpoints_dir / "remote-run_iter_002.pt"


def test_copy_best_checkpoint_defaults_to_remote_best_directory(tmp_path: Path) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "remote-run"
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    best_checkpoint = checkpoints_dir / "remote-run_iter_004.pt"
    best_checkpoint.write_text("weights", encoding="utf-8")
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "experiment_name": "remote-run",
                "latest_global_checkpoint": str(best_checkpoint),
            }
        ),
        encoding="utf-8",
    )

    copied = copy_best_checkpoint(workspace, run_id="remote-run")

    assert copied == tmp_path / "checkpoints" / "remote-best" / "remote-run" / "best.pt"
    assert copied.read_text(encoding="utf-8") == "weights"


def test_copy_best_checkpoint_remaps_remote_absolute_checkpoint_paths(tmp_path: Path) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "remote-run"
    checkpoint_path = run_dir / "checkpoints" / "micro" / "chunk_001" / "latest.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_text("weights", encoding="utf-8")
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "experiment_name": "remote-run",
                "latest_global_checkpoint": (
                    "/opt/selfplay/runs/remote-run/checkpoints/micro/chunk_001/latest.pt"
                ),
            }
        ),
        encoding="utf-8",
    )

    copied = copy_best_checkpoint(workspace, run_id="remote-run")

    assert copied == tmp_path / "checkpoints" / "remote-best" / "remote-run" / "best.pt"
    assert copied.read_text(encoding="utf-8") == "weights"


def test_resolve_remote_run_target_accepts_mirrored_run_directory(tmp_path: Path) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)

    assert resolve_remote_run_target(workspace, run_dir) == "runs/connect4-existing"


def test_mirrored_run_id_for_resume_path_returns_relative_run_id(tmp_path: Path) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)

    assert mirrored_run_id_for_resume_path(workspace, run_dir) == "connect4-existing"


def test_mirrored_run_id_for_launch_scans_gcp_run_metadata(tmp_path: Path) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)
    (run_dir / GCP_RUN_METADATA_NAME).write_text(
        json.dumps({"launch_id": "launch-123"}),
        encoding="utf-8",
    )

    assert mirrored_run_id_for_launch(workspace, "launch-123") == "connect4-existing"


def test_reconcile_gcp_run_statuses_marks_preempted_run_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"experiment_name": "connect4-existing", "status": "running"}),
        encoding="utf-8",
    )
    (run_dir / GCP_RUN_METADATA_NAME).write_text(
        json.dumps({"instance_name": "sp-test", "launch_id": "launch-123"}),
        encoding="utf-8",
    )

    def fake_run_command(
        command: list[str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        if command[:4] == ["gcloud", "compute", "instances", "list"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=json.dumps(
                    [
                        {
                            "name": "sp-test",
                            "status": "TERMINATED",
                            "lastStopTimestamp": "2026-04-06T16:14:02.739-07:00",
                            "scheduling": {"provisioningModel": "SPOT"},
                        }
                    ]
                ),
                stderr="",
            )
        if command[:4] == ["gcloud", "compute", "operations", "list"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=json.dumps(
                    [
                        {
                            "targetLink": "https://www.googleapis.com/compute/v1/projects/demo/instances/sp-test",
                            "status": "DONE",
                        }
                    ]
                ),
                stderr="",
            )
        raise AssertionError(command)

    monkeypatch.setattr("selfplay.gcp._run_command", fake_run_command)

    reconcile_gcp_run_statuses(workspace)

    payload = json.loads((run_dir / GCP_STATUS_OVERRIDE_NAME).read_text(encoding="utf-8"))
    assert payload["status"] == "interrupted"
    assert payload["stop_reason"] == "spot_preempted"
    assert payload["gcp"]["instance_status"] == "TERMINATED"


def test_maintain_remote_train_auto_relaunches_interrupted_run_until_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_text("weights", encoding="utf-8")

    sync_calls = {"count": 0}

    def write_run(status: str, *, stop_reason: str | None = None) -> None:
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "experiment_name": "connect4-existing",
                    "status": status,
                    "stop_reason": stop_reason,
                    "latest_global_checkpoint": str(checkpoint_path),
                }
            ),
            encoding="utf-8",
        )
        override_path = run_dir / GCP_STATUS_OVERRIDE_NAME
        if status == "interrupted":
            override_path.write_text(
                json.dumps({"status": "interrupted", "stop_reason": stop_reason}),
                encoding="utf-8",
            )
        else:
            override_path.unlink(missing_ok=True)

    write_run("interrupted", stop_reason="spot_preempted")

    def fake_sync_workspace(_workspace) -> None:
        sync_calls["count"] += 1
        if sync_calls["count"] == 2:
            write_run("running")
        elif sync_calls["count"] >= 3:
            write_run("completed")

    launches: list[tuple[str | None, str | Path | None]] = []

    def fake_provision_remote_train_auto(**kwargs):
        launches.append((kwargs["game"], kwargs["resume_run"]))
        return type(
            "Launch",
            (),
            {
                "launch_id": f"launch-{len(launches)}",
                "instance_name": f"sp-test-{len(launches)}",
                "zone": "us-central1-a",
                "provisioning_model": "SPOT",
                "archive_uri": "gs://demo/archive.tar.gz",
                "startup_script_path": tmp_path / "startup.sh",
            },
        )()

    copied_checkpoint = tmp_path / "best.pt"

    def fake_copy_best_checkpoint(_workspace, *, run_id: str | None = None, destination=None):
        copied_checkpoint.write_text(f"{run_id}:{destination}", encoding="utf-8")
        return copied_checkpoint

    monkeypatch.setattr("selfplay.gcp.sync_workspace", fake_sync_workspace)
    monkeypatch.setattr(
        "selfplay.gcp.provision_remote_train_auto", fake_provision_remote_train_auto
    )
    monkeypatch.setattr("selfplay.gcp.copy_best_checkpoint", fake_copy_best_checkpoint)
    monkeypatch.setattr("selfplay.gcp.time.sleep", lambda _seconds: None)

    result = maintain_remote_train_auto(
        workspace=workspace,
        game=None,
        resume_run=run_dir,
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cpu",
        lag_games=32,
        lag_workers=4,
        experiment_name=None,
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=None,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
        accelerator_type="nvidia-l4",
        gpu_count=1,
        machine_type="g2-standard-8",
        spot=True,
        poll_seconds=1,
        fetch_best_on_complete=True,
    )

    assert launches == [(None, run_dir)]
    assert result.run_id == "connect4-existing"
    assert result.status == "completed"
    assert result.launches == 1
    assert result.best_checkpoint == copied_checkpoint


def test_maintain_remote_train_auto_tracks_fresh_launch_until_run_is_mirrored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-fresh"
    checkpoint_path = run_dir / "checkpoints" / "best.pt"

    sync_calls = {"count": 0}

    def fake_sync_workspace(_workspace) -> None:
        sync_calls["count"] += 1
        if sync_calls["count"] < 2:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("weights", encoding="utf-8")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / GCP_RUN_METADATA_NAME).write_text(
            json.dumps({"launch_id": "launch-1"}),
            encoding="utf-8",
        )
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "experiment_name": "connect4-fresh",
                    "status": "completed",
                    "latest_global_checkpoint": str(checkpoint_path),
                }
            ),
            encoding="utf-8",
        )

    launches: list[tuple[str | None, str | Path | None]] = []

    def fake_provision_remote_train_auto(**kwargs):
        launches.append((kwargs["game"], kwargs["resume_run"]))
        return type(
            "Launch",
            (),
            {
                "launch_id": "launch-1",
                "instance_name": "sp-test-1",
                "zone": "us-central1-a",
                "provisioning_model": "SPOT",
                "archive_uri": "gs://demo/archive.tar.gz",
                "startup_script_path": tmp_path / "startup.sh",
            },
        )()

    monkeypatch.setattr("selfplay.gcp.sync_workspace", fake_sync_workspace)
    monkeypatch.setattr(
        "selfplay.gcp.provision_remote_train_auto", fake_provision_remote_train_auto
    )
    monkeypatch.setattr(
        "selfplay.gcp.copy_best_checkpoint", lambda *_args, **_kwargs: checkpoint_path
    )
    monkeypatch.setattr("selfplay.gcp.time.sleep", lambda _seconds: None)

    result = maintain_remote_train_auto(
        workspace=workspace,
        game="connect4",
        resume_run=None,
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cpu",
        lag_games=32,
        lag_workers=4,
        experiment_name="connect4-fresh",
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=None,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
        accelerator_type="nvidia-l4",
        gpu_count=1,
        machine_type="g2-standard-8",
        spot=True,
        poll_seconds=1,
        fetch_best_on_complete=True,
    )

    assert launches == [("connect4", None)]
    assert result.run_id == "connect4-fresh"
    assert result.status == "completed"
    assert result.launches == 1
    assert result.best_checkpoint == checkpoint_path


def test_maintain_remote_train_auto_retries_after_launch_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-fresh"
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    sync_calls = {"count": 0}

    def fake_sync_workspace(_workspace) -> None:
        sync_calls["count"] += 1
        if sync_calls["count"] < 3:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("weights", encoding="utf-8")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / GCP_RUN_METADATA_NAME).write_text(
            json.dumps({"launch_id": "launch-2"}),
            encoding="utf-8",
        )
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "experiment_name": "connect4-fresh",
                    "status": "completed",
                    "latest_global_checkpoint": str(checkpoint_path),
                }
            ),
            encoding="utf-8",
        )

    launches = {"count": 0}

    def fake_provision_remote_train_auto(**kwargs):
        launches["count"] += 1
        if launches["count"] == 1:
            raise RuntimeError("quota temporarily unavailable")
        return type(
            "Launch",
            (),
            {
                "launch_id": "launch-2",
                "instance_name": "sp-test-2",
                "zone": "us-central1-a",
                "provisioning_model": "SPOT",
                "archive_uri": "gs://demo/archive.tar.gz",
                "startup_script_path": tmp_path / "startup.sh",
            },
        )()

    messages: list[str] = []

    monkeypatch.setattr("selfplay.gcp.sync_workspace", fake_sync_workspace)
    monkeypatch.setattr(
        "selfplay.gcp.provision_remote_train_auto", fake_provision_remote_train_auto
    )
    monkeypatch.setattr(
        "selfplay.gcp.copy_best_checkpoint", lambda *_args, **_kwargs: checkpoint_path
    )
    monkeypatch.setattr("selfplay.gcp.time.sleep", lambda _seconds: None)

    result = maintain_remote_train_auto(
        workspace=workspace,
        game="connect4",
        resume_run=None,
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cpu",
        lag_games=32,
        lag_workers=4,
        experiment_name="connect4-fresh",
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=None,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
        accelerator_type="nvidia-l4",
        gpu_count=1,
        machine_type="g2-standard-8",
        spot=True,
        poll_seconds=1,
        fetch_best_on_complete=True,
        status_callback=messages.append,
    )

    assert launches["count"] == 2
    assert any("failed" in message for message in messages)
    assert result.run_id == "connect4-fresh"
    assert result.status == "completed"
    assert result.launches == 2


def test_maintain_remote_train_auto_does_not_double_launch_while_pending_vm_is_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_text("weights", encoding="utf-8")

    sync_calls = {"count": 0}

    def write_run(status: str) -> None:
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "experiment_name": "connect4-existing",
                    "status": status,
                    "latest_global_checkpoint": str(checkpoint_path),
                }
            ),
            encoding="utf-8",
        )
        override_path = run_dir / GCP_STATUS_OVERRIDE_NAME
        if status == "interrupted":
            override_path.write_text(
                json.dumps({"status": "interrupted", "stop_reason": "spot_preempted"}),
                encoding="utf-8",
            )
        else:
            override_path.unlink(missing_ok=True)

    write_run("interrupted")

    def fake_sync_workspace(_workspace) -> None:
        sync_calls["count"] += 1
        if sync_calls["count"] >= 3:
            write_run("completed")

    launches = {"count": 0}

    def fake_provision_remote_train_auto(**_kwargs):
        launches["count"] += 1
        return type(
            "Launch",
            (),
            {
                "launch_id": "launch-1",
                "instance_name": "sp-test-1",
                "zone": "us-central1-a",
                "provisioning_model": "SPOT",
                "archive_uri": "gs://demo/archive.tar.gz",
                "startup_script_path": tmp_path / "startup.sh",
            },
        )()

    active_checks = {"count": 0}

    def fake_instance_status(_project: str, instance_name: str) -> str | None:
        assert instance_name == "sp-test-1"
        active_checks["count"] += 1
        return "RUNNING"

    monkeypatch.setattr("selfplay.gcp.sync_workspace", fake_sync_workspace)
    monkeypatch.setattr(
        "selfplay.gcp.provision_remote_train_auto", fake_provision_remote_train_auto
    )
    monkeypatch.setattr(
        "selfplay.gcp.copy_best_checkpoint", lambda *_args, **_kwargs: checkpoint_path
    )
    monkeypatch.setattr("selfplay.gcp.instance_status", fake_instance_status)
    monkeypatch.setattr("selfplay.gcp.time.sleep", lambda _seconds: None)

    result = maintain_remote_train_auto(
        workspace=workspace,
        game=None,
        resume_run=run_dir,
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cpu",
        lag_games=32,
        lag_workers=4,
        experiment_name=None,
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=None,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
        accelerator_type="nvidia-l4",
        gpu_count=1,
        machine_type="g2-standard-8",
        spot=True,
        poll_seconds=1,
        fetch_best_on_complete=True,
    )

    assert launches["count"] == 1
    assert active_checks["count"] >= 1
    assert result.run_id == "connect4-existing"
    assert result.status == "completed"


def test_maintain_remote_train_auto_relaunches_remote_job_failed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = default_workspace_spec(project="demo-project", workspace_dir=tmp_path)
    run_dir = workspace.mirror_root / "runs" / "connect4-existing"
    run_dir.mkdir(parents=True)
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_text("weights", encoding="utf-8")

    sync_calls = {"count": 0}

    def write_run(status: str, *, stop_reason: str | None = None) -> None:
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "experiment_name": "connect4-existing",
                    "status": status,
                    "stop_reason": stop_reason,
                    "latest_global_checkpoint": str(checkpoint_path),
                }
            ),
            encoding="utf-8",
        )
        override_path = run_dir / GCP_STATUS_OVERRIDE_NAME
        override_path.unlink(missing_ok=True)

    write_run("failed", stop_reason="remote_job_failed")

    def fake_sync_workspace(_workspace) -> None:
        sync_calls["count"] += 1
        if sync_calls["count"] == 2:
            write_run("running")
        elif sync_calls["count"] >= 3:
            write_run("completed")

    launches = {"count": 0}

    def fake_provision_remote_train_auto(**_kwargs):
        launches["count"] += 1
        return type(
            "Launch",
            (),
            {
                "launch_id": "launch-1",
                "instance_name": "sp-test-1",
                "zone": "us-central1-a",
                "provisioning_model": "SPOT",
                "archive_uri": "gs://demo/archive.tar.gz",
                "startup_script_path": tmp_path / "startup.sh",
            },
        )()

    monkeypatch.setattr("selfplay.gcp.sync_workspace", fake_sync_workspace)
    monkeypatch.setattr(
        "selfplay.gcp.provision_remote_train_auto", fake_provision_remote_train_auto
    )
    monkeypatch.setattr(
        "selfplay.gcp.copy_best_checkpoint", lambda *_args, **_kwargs: checkpoint_path
    )
    monkeypatch.setattr("selfplay.gcp.time.sleep", lambda _seconds: None)

    result = maintain_remote_train_auto(
        workspace=workspace,
        game=None,
        resume_run=run_dir,
        max_tier="XLarge",
        max_start_tier="Medium",
        chunk_minutes=10.0,
        iterations_per_chunk=1000,
        probe_rollouts=256,
        probe_max_moves=200,
        training_device="cuda:0",
        search_device="cpu",
        lag_games=32,
        lag_workers=4,
        experiment_name=None,
        run_forever_at_max_tier=False,
        seed=7,
        max_wall_clock_minutes=None,
        minimum_dwell_minutes=5.0,
        final_stage_dwell_minutes=15.0,
        plateau_expected_score_threshold=0.75,
        plateau_confirmations_required=3,
        accelerator_type="nvidia-l4",
        gpu_count=1,
        machine_type="g2-standard-8",
        spot=True,
        poll_seconds=1,
        fetch_best_on_complete=True,
    )

    assert launches["count"] == 1
    assert result.run_id == "connect4-existing"
    assert result.status == "completed"


def test_resolve_cuda_machine_type_maps_two_l4s_to_g2_standard_24() -> None:
    assert resolve_cuda_machine_type("nvidia-l4", 2) == "g2-standard-24"
