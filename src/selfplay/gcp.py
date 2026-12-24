from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from selfplay.checkpoint_store import pick_best_checkpoint

DEFAULT_GCP_SERVICES = (
    "compute.googleapis.com",
    "iam.googleapis.com",
    "storage.googleapis.com",
)
DEFAULT_BUCKET_LOCATION = "US"
DEFAULT_IMAGE_FAMILY = "pytorch-2-7-cu128-ubuntu-2204-nvidia-570"
DEFAULT_IMAGE_PROJECT = "deeplearning-platform-release"
DEFAULT_BOOT_DISK_SIZE_GB = 100
DEFAULT_SYNC_INTERVAL_SECONDS = 30
DEFAULT_EXTERNAL_EVAL_POLL_SECONDS = 15.0
REMOTE_TORCH_VERSION = "2.10.0"
REMOTE_TORCHVISION_VERSION = "0.25.0"
REMOTE_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
DEFAULT_CPU_MACHINE_TYPE = "c3-highcpu-22"
GCP_RUN_METADATA_NAME = "gcp-run.json"
GCP_STATUS_OVERRIDE_NAME = ".gcp-status-override.json"
PREFERRED_IMAGE_FILTERS = (
    "family~^pytorch-.*cu12.*ubuntu-2204",
    "family~^common-cu12.*ubuntu-2204",
)
_EXCLUDED_ROOTS = {
    ".git",
    ".claude",
    ".mypy_cache",
    ".playwright-cli",
    ".pytest_cache",
    ".ruff_cache",
    ".selfplay-gcp",
    ".venv",
    "__pycache__",
    "apps",
    "checkpoints",
    "docs",
    "node_modules",
    "output",
    "runs",
    "tests",
    "tools",
    "venv",
}


@dataclass(slots=True)
class GCPWorkspaceSpec:
    project: str
    workspace_dir: Path
    bucket: str
    workspace_slug: str
    prefix: str
    service_account_id: str
    service_account_email: str
    mirror_root: Path

    @property
    def remote_root_uri(self) -> str:
        return f"gs://{self.bucket}/{self.prefix}"

    @property
    def remote_runs_uri(self) -> str:
        return f"{self.remote_root_uri}/runs"

    @property
    def remote_checkpoints_uri(self) -> str:
        return f"{self.remote_root_uri}/checkpoints"

    @property
    def remote_jobs_uri(self) -> str:
        return f"{self.remote_root_uri}/jobs"

    @property
    def remote_logs_uri(self) -> str:
        return f"{self.remote_root_uri}/logs"


@dataclass(slots=True)
class GCPLaunchResult:
    launch_id: str
    instance_name: str
    zone: str
    provisioning_model: str
    archive_uri: str
    startup_script_path: Path


@dataclass(slots=True)
class GCPManagedRunResult:
    run_id: str
    status: str
    launches: int
    mirror_root: Path
    best_checkpoint: Path | None = None


@dataclass(slots=True)
class RemoteAutoTrainSpec:
    workspace: GCPWorkspaceSpec
    launch_id: str
    instance_name: str
    archive_uri: str
    command: list[str]
    run_target: str
    evaluation_command: list[str] | None
    evaluation_target: str | None
    sync_interval_seconds: int

    @property
    def job_status_uri(self) -> str:
        return f"{self.workspace.remote_jobs_uri}/{self.launch_id}.json"

    @property
    def startup_log_uri(self) -> str:
        return f"{self.workspace.remote_logs_uri}/{self.launch_id}-startup.log"

    @property
    def command_log_uri(self) -> str:
        return f"{self.workspace.remote_logs_uri}/{self.launch_id}-command.log"

    @property
    def evaluation_log_uri(self) -> str:
        return f"{self.workspace.remote_logs_uri}/{self.launch_id}-evaluation.log"


def _run_command(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=check,
        capture_output=True,
        text=True,
    )


def _slugify(value: str) -> str:
    lowered = value.strip().lower()
    pieces = [character if character.isalnum() else "-" for character in lowered]
    slug = "".join(pieces).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "selfplay"


def _short_hash(value: str, length: int = 10) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def workspace_slug(workspace_dir: str | Path) -> str:
    resolved = Path(workspace_dir).resolve()
    base = _slugify(resolved.name)[:24]
    return f"{base}-{_short_hash(str(resolved), length=8)}"


def default_bucket_name(project: str, workspace_dir: str | Path) -> str:
    prefix = _slugify(project)[:24]
    workspace = workspace_slug(workspace_dir).replace("_", "-")[:20]
    suffix = _short_hash(f"{project}:{Path(workspace_dir).resolve()}", length=8)
    return f"sp-{prefix}-{workspace}-{suffix}"[:63].strip("-")


def default_service_account_id(workspace_dir: str | Path) -> str:
    return f"selfplay-{_short_hash(str(Path(workspace_dir).resolve()), length=18)}"[:30]


def default_workspace_spec(
    *,
    project: str,
    workspace_dir: str | Path,
    bucket: str | None = None,
) -> GCPWorkspaceSpec:
    resolved_workspace = Path(workspace_dir).resolve()
    slug = workspace_slug(resolved_workspace)
    resolved_bucket = bucket or default_bucket_name(project, resolved_workspace)
    account_id = default_service_account_id(resolved_workspace)
    return GCPWorkspaceSpec(
        project=project,
        workspace_dir=resolved_workspace,
        bucket=resolved_bucket,
        workspace_slug=slug,
        prefix=f"workspaces/{slug}",
        service_account_id=account_id,
        service_account_email=f"{account_id}@{project}.iam.gserviceaccount.com",
        mirror_root=resolved_workspace / ".selfplay-gcp" / slug,
    )


def ensure_gcp_services(project: str, services: Iterable[str] = DEFAULT_GCP_SERVICES) -> None:
    _run_command(
        [
            "gcloud",
            "services",
            "enable",
            *services,
            "--project",
            project,
        ]
    )


def remaining_gpu_quota(project: str) -> float | None:
    result = _run_command(
        [
            "gcloud",
            "compute",
            "project-info",
            "describe",
            "--project",
            project,
            "--format",
            "json(quotas)",
        ]
    )
    payload = json.loads(result.stdout or "{}")
    for quota in payload.get("quotas", []):
        if str(quota.get("metric", "")).strip().upper() != "GPUS_ALL_REGIONS":
            continue
        limit = float(quota.get("limit", 0.0))
        usage = float(quota.get("usage", 0.0))
        return max(0.0, limit - usage)
    return None


def ensure_gpu_quota(project: str, gpu_count: int) -> None:
    available = remaining_gpu_quota(project)
    if available is None or available >= gpu_count:
        return
    raise RuntimeError(
        f"GCP project {project!r} has only {available:.0f} GPU quota remaining in "
        f"GPUS_ALL_REGIONS, but this launch needs {gpu_count}. Request a GPU quota "
        "increase in Google Cloud Console and retry."
    )


def ensure_bucket(
    workspace: GCPWorkspaceSpec,
    *,
    location: str = DEFAULT_BUCKET_LOCATION,
) -> None:
    describe = subprocess.run(
        [
            "gcloud",
            "storage",
            "buckets",
            "describe",
            f"gs://{workspace.bucket}",
            "--project",
            workspace.project,
        ],
        capture_output=True,
        text=True,
    )
    if describe.returncode == 0:
        return
    _run_command(
        [
            "gcloud",
            "storage",
            "buckets",
            "create",
            f"gs://{workspace.bucket}",
            "--project",
            workspace.project,
            "--location",
            location,
            "--uniform-bucket-level-access",
        ]
    )


def ensure_service_account(workspace: GCPWorkspaceSpec) -> None:
    describe = subprocess.run(
        [
            "gcloud",
            "iam",
            "service-accounts",
            "describe",
            workspace.service_account_email,
            "--project",
            workspace.project,
        ],
        capture_output=True,
        text=True,
    )
    if describe.returncode != 0:
        _run_command(
            [
                "gcloud",
                "iam",
                "service-accounts",
                "create",
                workspace.service_account_id,
                "--project",
                workspace.project,
                "--display-name",
                f"SelfPlay {workspace.workspace_slug}",
            ]
        )
    _run_command(
        [
            "gcloud",
            "storage",
            "buckets",
            "add-iam-policy-binding",
            f"gs://{workspace.bucket}",
            "--member",
            f"serviceAccount:{workspace.service_account_email}",
            "--role",
            "roles/storage.objectAdmin",
        ]
    )


def _should_archive(relative_path: Path) -> bool:
    if not relative_path.parts:
        return False
    return not any(part in _EXCLUDED_ROOTS for part in relative_path.parts)


def build_workspace_archive(workspace_dir: str | Path, archive_path: str | Path) -> Path:
    root = Path(workspace_dir).resolve()
    archive = Path(archive_path).resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if not _should_archive(relative):
                continue
            handle.add(path, arcname=str(relative))
    return archive


def upload_workspace_archive(archive_path: str | Path, archive_uri: str) -> None:
    _run_command(
        [
            "gcloud",
            "storage",
            "cp",
            str(Path(archive_path).resolve()),
            archive_uri,
        ]
    )


def default_launch_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def default_instance_name(workspace_dir: str | Path, launch_id: str) -> str:
    slug = workspace_slug(workspace_dir).split("-")[0]
    return f"sp-{slug[:12]}-{launch_id.replace('-', '')}"[:63]


def default_archive_uri(workspace: GCPWorkspaceSpec, launch_id: str) -> str:
    return f"{workspace.remote_root_uri}/archives/{launch_id}/workspace.tar.gz"


def _shell_command(parts: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def build_remote_train_auto_command(
    *,
    game: str | None,
    resume_run: str | None,
    max_tier: str,
    max_start_tier: str,
    chunk_minutes: float,
    iterations_per_chunk: int,
    probe_rollouts: int,
    probe_max_moves: int,
    training_device: str,
    search_device: str,
    lag_games: int,
    lag_workers: int,
    experiment_name: str | None,
    run_forever_at_max_tier: bool,
    seed: int,
    max_wall_clock_minutes: float | None,
    minimum_dwell_minutes: float,
    final_stage_dwell_minutes: float,
    plateau_expected_score_threshold: float,
    plateau_confirmations_required: int,
) -> list[str]:
    command = [
        "python",
        "-m",
        "selfplay.cli.main",
        "train-auto",
    ]
    if resume_run:
        command.extend(["--resume-run", resume_run])
        return command
    if not game:
        raise ValueError("A game name is required when resume_run is not provided.")
    command.extend(
        [
            game,
            "--max-tier",
            max_tier,
            "--max-start-tier",
            max_start_tier,
            "--chunk-minutes",
            str(chunk_minutes),
            "--iterations-per-chunk",
            str(iterations_per_chunk),
            "--probe-rollouts",
            str(probe_rollouts),
            "--probe-max-moves",
            str(probe_max_moves),
            "--training-device",
            training_device,
            "--search-device",
            search_device,
            "--lag-games",
            str(lag_games),
            "--lag-workers",
            str(lag_workers),
            "--run-root",
            "runs",
            "--minimum-dwell-minutes",
            str(minimum_dwell_minutes),
            "--final-stage-dwell-minutes",
            str(final_stage_dwell_minutes),
            "--plateau-expected-score-threshold",
            str(plateau_expected_score_threshold),
            "--plateau-confirmations-required",
            str(plateau_confirmations_required),
            "--seed",
            str(seed),
        ]
    )
    if experiment_name:
        command.extend(["--experiment-name", experiment_name])
    if max_wall_clock_minutes is not None:
        command.extend(["--max-wall-clock-minutes", str(max_wall_clock_minutes)])
    if run_forever_at_max_tier:
        command.append("--run-forever-at-max-tier")
    return command


def build_remote_watch_auto_eval_command(
    *,
    game: str | None,
    run_target: str | None = None,
    evaluation_device: str | None,
    poll_seconds: float = DEFAULT_EXTERNAL_EVAL_POLL_SECONDS,
) -> tuple[list[str], str]:
    target = run_target or (None if game is None else f"runs/{game}_auto_latest")
    if not target:
        raise ValueError("A run_target or game name is required for external evaluation.")
    command = [
        "python",
        "-m",
        "selfplay.cli.main",
        "watch-auto-eval",
        target,
        "--poll-seconds",
        str(poll_seconds),
        "--respect-monitor-intervals",
    ]
    if evaluation_device:
        command.extend(["--evaluation-device", evaluation_device])
    return command, target


def resolve_remote_run_target(
    workspace: GCPWorkspaceSpec,
    resume_run: str | Path | None,
) -> str | None:
    if resume_run is None:
        return None
    candidate = Path(resume_run).resolve()
    if candidate.is_file():
        candidate = candidate.parent
    roots = (
        (workspace.mirror_root / "runs").resolve(),
        (workspace.workspace_dir / "runs").resolve(),
    )
    for root in roots:
        with suppress(ValueError):
            relative = candidate.relative_to(root)
            return str(Path("runs") / relative)
    raise ValueError(
        "Resume run must live under the local runs/ directory "
        "or the mirrored .selfplay-gcp runs/ directory."
    )


def build_startup_script(spec: RemoteAutoTrainSpec) -> str:
    train_command = _shell_command(spec.command)
    evaluation_command = (
        None if spec.evaluation_command is None else _shell_command(spec.evaluation_command)
    )
    evaluation_target = "" if spec.evaluation_target is None else spec.evaluation_target
    evaluation_script_block = ""
    evaluation_launch_block = ""
    if evaluation_command is not None:
        evaluation_script_block = f"""
cat > /usr/local/bin/selfplay-run-eval <<'EOF'
#!/bin/bash
set -euo pipefail
cd /opt/selfplay
source /opt/selfplay/.venv/bin/activate
{evaluation_command}
EOF
chmod +x /usr/local/bin/selfplay-run-eval
"""
        evaluation_launch_block = """
if [[ -n "$EVALUATION_TARGET" ]]; then
  while true; do
    if [[ -e "$EVALUATION_TARGET" ]]; then
      /usr/local/bin/selfplay-run-eval >>"$EVAL_LOG" 2>&1 &
      EVAL_PID=$!
      break
    fi
    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
      break
    fi
    sleep 1
  done
fi
"""

    return f"""#!/bin/bash
set -euo pipefail
exec > >(tee -a /var/log/selfplay-startup.log) 2>&1

WORKDIR=/opt/selfplay
ARCHIVE_URI={shlex.quote(spec.archive_uri)}
RUNS_URI={shlex.quote(spec.workspace.remote_runs_uri)}
CHECKPOINTS_URI={shlex.quote(spec.workspace.remote_checkpoints_uri)}
JOB_STATUS_URI={shlex.quote(spec.job_status_uri)}
STARTUP_LOG_URI={shlex.quote(spec.startup_log_uri)}
COMMAND_LOG_URI={shlex.quote(spec.command_log_uri)}
EVALUATION_LOG_URI={shlex.quote(spec.evaluation_log_uri)}
SYNC_INTERVAL={int(spec.sync_interval_seconds)}
INSTANCE_NAME={shlex.quote(spec.instance_name)}
RUN_TARGET={shlex.quote(spec.run_target)}
EVALUATION_TARGET={shlex.quote(evaluation_target)}
PYTHON_VENV_PACKAGE="$(python3 - <<'EOF'
import sys
print(f"python{{sys.version_info.major}}.{{sys.version_info.minor}}-venv")
EOF
)"

if ! command -v pip3 >/dev/null 2>&1 ||\
 ! python3 -m venv /tmp/selfplay-venv-check >/dev/null 2>&1; then
  rm -rf /tmp/selfplay-venv-check
  apt-get update
  apt-get install -y python3-pip python3-venv "$PYTHON_VENV_PACKAGE" ||\
 apt-get install -y python3-pip python3-venv
fi
rm -rf /tmp/selfplay-venv-check

mkdir -p "$WORKDIR" "$WORKDIR/runs" "$WORKDIR/checkpoints"
gcloud storage cp "$ARCHIVE_URI" /tmp/selfplay-workspace.tar.gz
tar -xzf /tmp/selfplay-workspace.tar.gz -C "$WORKDIR"

gcloud storage rsync --recursive "$RUNS_URI" "$WORKDIR/runs" || true
gcloud storage rsync --recursive "$CHECKPOINTS_URI" "$WORKDIR/checkpoints" || true

cd "$WORKDIR"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade --force-reinstall \
  "torch=={REMOTE_TORCH_VERSION}" \
  "torchvision=={REMOTE_TORCHVISION_VERSION}" \
  --index-url {shlex.quote(REMOTE_TORCH_INDEX_URL)}
python -m pip install ".[lightning]"

cat > /usr/local/bin/selfplay-run-train <<'EOF'
#!/bin/bash
set -euo pipefail
cd /opt/selfplay
source /opt/selfplay/.venv/bin/activate
{train_command}
EOF
chmod +x /usr/local/bin/selfplay-run-train
{evaluation_script_block}
COMMAND_LOG="$WORKDIR/remote-command.log"
EVAL_LOG="$WORKDIR/remote-eval.log"
export COMMAND_LOG EVAL_LOG
: > "$COMMAND_LOG"
: > "$EVAL_LOG"

write_run_metadata() {{
  if [[ -z "$RUN_TARGET" || ! -e "$RUN_TARGET" ]]; then
    return 1
  fi
  RESOLVED_RUN_TARGET="$(python3 - "$RUN_TARGET" <<'EOF'
import os
import sys

target = os.path.realpath(sys.argv[1])
if os.path.isfile(target):
    target = os.path.dirname(target)
print(target)
EOF
)"
  if [[ -z "$RESOLVED_RUN_TARGET" || ! -d "$RESOLVED_RUN_TARGET" ]]; then
    return 1
  fi
  cat > "$RESOLVED_RUN_TARGET/{GCP_RUN_METADATA_NAME}" <<EOF
{{
  "instance_name": "$INSTANCE_NAME",
  "launch_id": {json.dumps(spec.launch_id)},
  "project": {json.dumps(spec.workspace.project)},
  "job_status_uri": {json.dumps(spec.job_status_uri)},
  "startup_log_uri": {json.dumps(spec.startup_log_uri)},
  "command_log_uri": {json.dumps(spec.command_log_uri)},
  "evaluation_log_uri": {json.dumps(spec.evaluation_log_uri)}
}}
EOF
  return 0
}}

cat > /usr/local/bin/selfplay-sync-loop <<EOF
#!/bin/bash
set -euo pipefail
while true; do
  gcloud storage rsync --recursive "$WORKDIR/runs" "$RUNS_URI" || true
  gcloud storage rsync --recursive "$WORKDIR/checkpoints" "$CHECKPOINTS_URI" || true
  if [[ -f "$COMMAND_LOG" ]]; then
    gcloud storage cp "$COMMAND_LOG" "$COMMAND_LOG_URI" || true
  fi
  if [[ -f "$EVAL_LOG" ]]; then
    gcloud storage cp "$EVAL_LOG" "$EVALUATION_LOG_URI" || true
  fi
  sleep "$SYNC_INTERVAL"
done
EOF
chmod +x /usr/local/bin/selfplay-sync-loop
/usr/local/bin/selfplay-sync-loop &
SYNC_PID=$!

EVAL_PID=""
EVAL_STATUS=0
STATUS=0

set +e
/usr/local/bin/selfplay-run-train >>"$COMMAND_LOG" 2>&1 &
TRAIN_PID=$!
if [[ -n "$RUN_TARGET" ]]; then
  while true; do
    if write_run_metadata; then
      break
    fi
    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
      break
    fi
    sleep 1
  done
fi
{evaluation_launch_block}

TRAIN_STATUS=0
while true; do
  if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
    wait "$TRAIN_PID"
    TRAIN_STATUS=$?
    STATUS=$TRAIN_STATUS
    if [[ -n "$EVAL_PID" ]]; then
      if kill -0 "$EVAL_PID" 2>/dev/null; then
        kill "$EVAL_PID" || true
      fi
      wait "$EVAL_PID" || EVAL_STATUS=$?
      if [[ "$EVAL_STATUS" -eq 143 ]]; then
        EVAL_STATUS=0
      fi
      if [[ "$STATUS" -eq 0 && "$EVAL_STATUS" -ne 0 ]]; then
        STATUS=$EVAL_STATUS
      fi
    fi
    break
  fi

  if [[ -n "$EVAL_PID" ]] && ! kill -0 "$EVAL_PID" 2>/dev/null; then
    wait "$EVAL_PID" || EVAL_STATUS=$?
    if [[ "$EVAL_STATUS" -eq 143 ]]; then
      EVAL_STATUS=0
    fi
    STATUS=${{EVAL_STATUS:-1}}
    if [[ "$STATUS" -eq 0 ]]; then
      STATUS=1
    fi
    if kill -0 "$TRAIN_PID" 2>/dev/null; then
      kill "$TRAIN_PID" || true
      wait "$TRAIN_PID" || TRAIN_STATUS=$?
    fi
    break
  fi

  sleep 1
done
set -e

kill "$SYNC_PID" || true
wait "$SYNC_PID" 2>/dev/null || true

gcloud storage cp /var/log/selfplay-startup.log "$STARTUP_LOG_URI" || true
gcloud storage cp "$COMMAND_LOG" "$COMMAND_LOG_URI" || true
if [[ -f "$EVAL_LOG" ]]; then
  gcloud storage cp "$EVAL_LOG" "$EVALUATION_LOG_URI" || true
fi
gcloud storage rsync --recursive "$WORKDIR/runs" "$RUNS_URI" || true
gcloud storage rsync --recursive "$WORKDIR/checkpoints" "$CHECKPOINTS_URI" || true

cat > "$WORKDIR/job-status.json" <<EOF
{{
  "instance_name": "$INSTANCE_NAME",
  "launch_id": {json.dumps(spec.launch_id)},
  "status": $STATUS,
  "train_status": $TRAIN_STATUS,
  "evaluation_status": $EVAL_STATUS,
  "command_log_uri": {json.dumps(spec.command_log_uri)},
  "evaluation_log_uri": {json.dumps(spec.evaluation_log_uri)},
  "startup_log_uri": {json.dumps(spec.startup_log_uri)},
  "remote_runs_uri": {json.dumps(spec.workspace.remote_runs_uri)},
  "remote_checkpoints_uri": {json.dumps(spec.workspace.remote_checkpoints_uri)}
}}
EOF
gcloud storage cp "$WORKDIR/job-status.json" "$JOB_STATUS_URI" || true

shutdown -h now
exit "$STATUS"
"""


def resolve_cuda_machine_type(accelerator_type: str, gpu_count: int) -> str:
    normalized = accelerator_type.strip().lower()
    if normalized != "nvidia-l4":
        raise ValueError(
            "Automatic machine-type selection currently supports only nvidia-l4. "
            "Pass --machine-type explicitly for other GPUs."
        )
    mapping = {
        1: "g2-standard-8",
        2: "g2-standard-24",
        4: "g2-standard-48",
        8: "g2-standard-96",
    }
    if gpu_count not in mapping:
        raise ValueError("nvidia-l4 supports 1, 2, 4, or 8 GPUs per instance.")
    return mapping[gpu_count]


def discover_candidate_zones(project: str, accelerator_type: str) -> list[str]:
    result = _run_command(
        [
            "gcloud",
            "compute",
            "accelerator-types",
            "list",
            "--project",
            project,
            "--format",
            "json(zone,name)",
        ]
    )
    payload = json.loads(result.stdout or "[]")
    zones = [
        item["zone"].rsplit("/", 1)[-1]
        for item in payload
        if str(item.get("name", "")).strip().lower() == accelerator_type.strip().lower()
    ]
    return sorted(set(zones))


def discover_machine_type_zones(project: str, machine_type: str) -> list[str]:
    result = _run_command(
        [
            "gcloud",
            "compute",
            "machine-types",
            "list",
            "--project",
            project,
            "--filter",
            f"name={machine_type}",
            "--format",
            "json(zone,name)",
        ]
    )
    payload = json.loads(result.stdout or "[]")
    zones = [
        item["zone"].rsplit("/", 1)[-1]
        for item in payload
        if str(item.get("name", "")).strip().lower() == machine_type.strip().lower()
    ]
    return sorted(set(zones))


def discover_image_family() -> str:
    for filter_expression in PREFERRED_IMAGE_FILTERS:
        result = subprocess.run(
            [
                "gcloud",
                "compute",
                "images",
                "list",
                "--project",
                DEFAULT_IMAGE_PROJECT,
                "--no-standard-images",
                "--filter",
                filter_expression,
                "--sort-by",
                "~creationTimestamp",
                "--limit",
                "1",
                "--format",
                "value(family)",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            continue
        family = (result.stdout or "").strip()
        if family:
            return family
    return DEFAULT_IMAGE_FAMILY


def create_instance(
    *,
    workspace: GCPWorkspaceSpec,
    instance_name: str,
    zone: str,
    machine_type: str,
    accelerator_type: str | None,
    gpu_count: int,
    startup_script_path: str | Path,
    spot: bool,
    boot_disk_size_gb: int = DEFAULT_BOOT_DISK_SIZE_GB,
    image_family: str | None = None,
) -> None:
    command = [
        "gcloud",
        "compute",
        "instances",
        "create",
        instance_name,
        "--project",
        workspace.project,
        "--zone",
        zone,
        "--machine-type",
        machine_type,
        "--maintenance-policy",
        "TERMINATE",
        "--boot-disk-size",
        f"{boot_disk_size_gb}GB",
        "--boot-disk-type",
        "pd-balanced",
        "--image-project",
        DEFAULT_IMAGE_PROJECT,
        "--image-family",
        image_family or discover_image_family(),
        "--service-account",
        workspace.service_account_email,
        "--scopes",
        "https://www.googleapis.com/auth/cloud-platform",
        "--metadata",
        "enable-oslogin=TRUE",
        "--metadata-from-file",
        f"startup-script={Path(startup_script_path).resolve()}",
    ]
    if accelerator_type and gpu_count > 0:
        command.extend(
            [
                "--accelerator",
                f"type={accelerator_type},count={gpu_count}",
            ]
        )
    if spot:
        command.extend(["--provisioning-model", "SPOT"])
    _run_command(command)


def provision_remote_train_auto(
    *,
    workspace: GCPWorkspaceSpec,
    game: str | None,
    resume_run: str | Path | None,
    max_tier: str,
    max_start_tier: str,
    chunk_minutes: float,
    iterations_per_chunk: int,
    probe_rollouts: int,
    probe_max_moves: int,
    training_device: str,
    search_device: str,
    lag_games: int,
    lag_workers: int,
    experiment_name: str | None,
    run_forever_at_max_tier: bool,
    seed: int,
    max_wall_clock_minutes: float | None,
    minimum_dwell_minutes: float,
    final_stage_dwell_minutes: float,
    plateau_expected_score_threshold: float,
    plateau_confirmations_required: int,
    accelerator_type: str,
    gpu_count: int,
    machine_type: str | None,
    spot: bool,
    sync_interval_seconds: int = DEFAULT_SYNC_INTERVAL_SECONDS,
    boot_disk_size_gb: int = DEFAULT_BOOT_DISK_SIZE_GB,
) -> GCPLaunchResult:
    launch_id = default_launch_id()
    instance_name = default_instance_name(workspace.workspace_dir, launch_id)
    archive_uri = default_archive_uri(workspace, launch_id)

    ensure_gcp_services(workspace.project)
    ensure_bucket(workspace)
    ensure_service_account(workspace)
    if gpu_count > 0:
        ensure_gpu_quota(workspace.project, gpu_count)

    with tempfile.TemporaryDirectory(prefix="selfplay-gcp-") as temp_dir:
        temp_root = Path(temp_dir)
        archive_path = build_workspace_archive(
            workspace.workspace_dir,
            temp_root / "workspace.tar.gz",
        )
        upload_workspace_archive(archive_path, archive_uri)
        remote_run_target = resolve_remote_run_target(workspace, resume_run)
        run_target = remote_run_target or f"runs/{game}_auto_latest"
        remote_command = build_remote_train_auto_command(
            game=game,
            resume_run=remote_run_target,
            max_tier=max_tier,
            max_start_tier=max_start_tier,
            chunk_minutes=chunk_minutes,
            iterations_per_chunk=iterations_per_chunk,
            probe_rollouts=probe_rollouts,
            probe_max_moves=probe_max_moves,
            training_device=training_device,
            search_device=search_device,
            lag_games=lag_games,
            lag_workers=lag_workers,
            experiment_name=experiment_name,
            run_forever_at_max_tier=run_forever_at_max_tier,
            seed=seed,
            max_wall_clock_minutes=max_wall_clock_minutes,
            minimum_dwell_minutes=minimum_dwell_minutes,
            final_stage_dwell_minutes=final_stage_dwell_minutes,
            plateau_expected_score_threshold=plateau_expected_score_threshold,
            plateau_confirmations_required=plateau_confirmations_required,
        )
        evaluation_command, evaluation_target = build_remote_watch_auto_eval_command(
            game=game,
            run_target=run_target,
            evaluation_device=search_device,
        )
        spec = RemoteAutoTrainSpec(
            workspace=workspace,
            launch_id=launch_id,
            instance_name=instance_name,
            archive_uri=archive_uri,
            command=remote_command,
            run_target=run_target,
            evaluation_command=evaluation_command,
            evaluation_target=evaluation_target,
            sync_interval_seconds=sync_interval_seconds,
        )
        startup_script_path = temp_root / "startup.sh"
        startup_script_path.write_text(build_startup_script(spec), encoding="utf-8")

        if gpu_count > 0:
            resolved_machine_type = machine_type or resolve_cuda_machine_type(
                accelerator_type,
                gpu_count,
            )
            zones = discover_candidate_zones(workspace.project, accelerator_type)
            if not zones:
                raise RuntimeError(f"No zones advertising accelerator type {accelerator_type!r}.")
            resolved_accelerator_type = accelerator_type
        else:
            resolved_machine_type = machine_type or DEFAULT_CPU_MACHINE_TYPE
            zones = discover_machine_type_zones(workspace.project, resolved_machine_type)
            if not zones:
                raise RuntimeError(f"No zones advertising machine type {resolved_machine_type!r}.")
            resolved_accelerator_type = None

        creation_errors: list[str] = []
        attempt_models = [("SPOT", True)] if spot else []
        attempt_models.append(("STANDARD", False))
        for model_name, model_is_spot in attempt_models:
            for zone in zones:
                try:
                    create_instance(
                        workspace=workspace,
                        instance_name=instance_name,
                        zone=zone,
                        machine_type=resolved_machine_type,
                        accelerator_type=resolved_accelerator_type,
                        gpu_count=gpu_count,
                        startup_script_path=startup_script_path,
                        spot=model_is_spot,
                        boot_disk_size_gb=boot_disk_size_gb,
                    )
                    return GCPLaunchResult(
                        launch_id=launch_id,
                        instance_name=instance_name,
                        zone=zone,
                        provisioning_model=model_name,
                        archive_uri=archive_uri,
                        startup_script_path=startup_script_path,
                    )
                except subprocess.CalledProcessError as exc:
                    stderr = (exc.stderr or "").strip()
                    creation_errors.append(f"{model_name} {zone}: {stderr or exc}")
                    continue
        raise RuntimeError("Unable to create a GPU instance.\n" + "\n".join(creation_errors[-10:]))


def sync_workspace(workspace: GCPWorkspaceSpec) -> None:
    workspace.mirror_root.mkdir(parents=True, exist_ok=True)
    targets = {
        workspace.remote_runs_uri: workspace.mirror_root / "runs",
        workspace.remote_checkpoints_uri: workspace.mirror_root / "checkpoints",
        workspace.remote_jobs_uri: workspace.mirror_root / "jobs",
        workspace.remote_logs_uri: workspace.mirror_root / "logs",
    }
    for source, destination in targets.items():
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "gcloud",
                "storage",
                "rsync",
                "--recursive",
                source,
                str(destination),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    reconcile_gcp_run_statuses(workspace)


def _read_optional_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_job_statuses(workspace: GCPWorkspaceSpec) -> dict[str, dict[str, object]]:
    jobs_root = workspace.mirror_root / "jobs"
    statuses: dict[str, dict[str, object]] = {}
    if not jobs_root.exists():
        return statuses
    for path in jobs_root.glob("*.json"):
        payload = _read_optional_json(path)
        if not payload:
            continue
        launch_id = str(payload.get("launch_id") or path.stem).strip()
        if launch_id:
            statuses[launch_id] = payload
    return statuses


def _list_instances(project: str) -> dict[str, dict[str, object]]:
    result = _run_command(
        [
            "gcloud",
            "compute",
            "instances",
            "list",
            "--project",
            project,
            "--format",
            "json(name,status,lastStartTimestamp,lastStopTimestamp,zone,scheduling.provisioningModel)",
        ],
        check=False,
    )
    if result.returncode != 0:
        return {}
    payload = json.loads(result.stdout or "[]")
    return {str(item.get("name")): item for item in payload if str(item.get("name", "")).strip()}


def _list_preempted_instances(project: str) -> set[str]:
    result = _run_command(
        [
            "gcloud",
            "compute",
            "operations",
            "list",
            "--project",
            project,
            "--filter",
            "operationType=compute.instances.preempted",
            "--format",
            "json(targetLink,status)",
        ],
        check=False,
    )
    if result.returncode != 0:
        return set()
    payload = json.loads(result.stdout or "[]")
    return {
        str(item.get("targetLink", "")).rsplit("/", 1)[-1]
        for item in payload
        if str(item.get("status", "")).strip().upper() == "DONE"
        and str(item.get("targetLink", "")).strip()
    }


def _write_status_override(run_dir: Path, payload: dict[str, object]) -> None:
    override_path = run_dir / GCP_STATUS_OVERRIDE_NAME
    override_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def reconcile_gcp_run_statuses(workspace: GCPWorkspaceSpec) -> None:
    runs_root = workspace.mirror_root / "runs"
    metadata_paths = list(runs_root.rglob(GCP_RUN_METADATA_NAME))
    if not metadata_paths:
        return
    instances = _list_instances(workspace.project)
    preempted_instances = _list_preempted_instances(workspace.project)
    job_statuses = _load_job_statuses(workspace)
    active_statuses = {"PROVISIONING", "STAGING", "RUNNING", "REPAIRING"}
    final_manifest_statuses = {"completed", "failed", "interrupted"}
    for metadata_path in metadata_paths:
        run_dir = metadata_path.parent
        manifest = _read_optional_json(run_dir / "run.json") or {}
        override_path = run_dir / GCP_STATUS_OVERRIDE_NAME
        if str(manifest.get("status", "")).strip().lower() in final_manifest_statuses:
            override_path.unlink(missing_ok=True)
            continue
        metadata = _read_optional_json(metadata_path) or {}
        launch_id = str(metadata.get("launch_id") or "").strip()
        instance_name = str(metadata.get("instance_name") or "").strip()
        job_status = None if not launch_id else job_statuses.get(launch_id)
        if job_status is not None:
            exit_status = int(job_status.get("status", 1))
            _write_status_override(
                run_dir,
                {
                    "status": "completed" if exit_status == 0 else "failed",
                    "stop_reason": (
                        "remote_job_finished" if exit_status == 0 else "remote_job_failed"
                    ),
                    "completed_at": manifest.get("completed_at"),
                    "gcp": {
                        "instance_name": instance_name,
                        "launch_id": launch_id,
                        "job_status": exit_status,
                    },
                },
            )
            continue
        instance = instances.get(instance_name)
        if (
            instance is not None
            and str(instance.get("status", "")).strip().upper() in active_statuses
        ):
            override_path.unlink(missing_ok=True)
            continue
        stop_reason = (
            "spot_preempted" if instance_name in preempted_instances else "remote_instance_stopped"
        )
        _write_status_override(
            run_dir,
            {
                "status": "interrupted",
                "stop_reason": stop_reason,
                "completed_at": None if instance is None else instance.get("lastStopTimestamp"),
                "gcp": {
                    "instance_name": instance_name,
                    "launch_id": launch_id,
                    "instance_status": None if instance is None else instance.get("status"),
                    "provisioning_model": None
                    if instance is None
                    else (instance.get("scheduling") or {}).get("provisioningModel"),
                    "last_stop_timestamp": None
                    if instance is None
                    else instance.get("lastStopTimestamp"),
                },
            },
        )


def mirrored_run_id_for_resume_path(
    workspace: GCPWorkspaceSpec,
    resume_run: str | Path,
) -> str:
    target = resolve_remote_run_target(workspace, resume_run)
    if target is None:
        raise ValueError("Unable to resolve a mirrored run id from the resume path.")
    return str(Path(target).relative_to("runs"))


def mirrored_run_id_for_launch(
    workspace: GCPWorkspaceSpec,
    launch_id: str,
) -> str | None:
    runs_root = workspace.mirror_root / "runs"
    if not runs_root.exists():
        return None
    for metadata_path in runs_root.rglob(GCP_RUN_METADATA_NAME):
        payload = _read_optional_json(metadata_path) or {}
        if str(payload.get("launch_id") or "").strip() != launch_id:
            continue
        return str(metadata_path.parent.relative_to(runs_root))
    return None


def load_mirrored_run_summary(
    workspace: GCPWorkspaceSpec,
    run_id: str,
) -> dict[str, object] | None:
    runs_root = workspace.mirror_root / "runs"
    if not runs_root.exists():
        return None
    from selfplay.dashboard.repository import RunRepository

    repository = RunRepository(runs_root)
    try:
        return repository.load_run_summary(run_id)
    except FileNotFoundError:
        return None


def instance_status(project: str, instance_name: str) -> str | None:
    instance = _list_instances(project).get(instance_name)
    if instance is None:
        return None
    status = str(instance.get("status", "")).strip().upper()
    return status or None


def start_sync_thread(
    workspace: GCPWorkspaceSpec,
    *,
    poll_seconds: int = DEFAULT_SYNC_INTERVAL_SECONDS,
) -> threading.Thread:
    def loop() -> None:
        while True:
            with suppress(Exception):
                sync_workspace(workspace)
            time.sleep(max(1, int(poll_seconds)))

    thread = threading.Thread(target=loop, name="selfplay-gcp-sync", daemon=True)
    thread.start()
    return thread


def latest_run_id(workspace: GCPWorkspaceSpec) -> str | None:
    runs_root = workspace.mirror_root / "runs"
    if not runs_root.exists():
        return None
    from selfplay.dashboard.repository import RunRepository

    summaries = RunRepository(runs_root).list_runs()
    if not summaries:
        return None
    return str(summaries[0]["run_id"])


def copy_best_checkpoint(
    workspace: GCPWorkspaceSpec,
    *,
    run_id: str | None = None,
    destination: str | Path | None = None,
) -> Path:
    selected_run_id = run_id or latest_run_id(workspace)
    if selected_run_id is None:
        raise FileNotFoundError("No mirrored runs are available yet.")
    run_dir = workspace.mirror_root / "runs" / selected_run_id
    checkpoint = pick_best_checkpoint(run_dir)
    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError(f"Unable to locate a checkpoint for run {selected_run_id!r}.")
    resolved_destination = (
        Path(destination).resolve()
        if destination is not None
        else workspace.workspace_dir / "checkpoints" / "remote-best" / selected_run_id / "best.pt"
    )
    resolved_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, resolved_destination)
    return resolved_destination


def maintain_remote_train_auto(
    *,
    workspace: GCPWorkspaceSpec,
    game: str | None,
    resume_run: str | Path | None,
    max_tier: str,
    max_start_tier: str,
    chunk_minutes: float,
    iterations_per_chunk: int,
    probe_rollouts: int,
    probe_max_moves: int,
    training_device: str,
    search_device: str,
    lag_games: int,
    lag_workers: int,
    experiment_name: str | None,
    run_forever_at_max_tier: bool,
    seed: int,
    max_wall_clock_minutes: float | None,
    minimum_dwell_minutes: float,
    final_stage_dwell_minutes: float,
    plateau_expected_score_threshold: float,
    plateau_confirmations_required: int,
    accelerator_type: str,
    gpu_count: int,
    machine_type: str | None,
    spot: bool,
    sync_interval_seconds: int = DEFAULT_SYNC_INTERVAL_SECONDS,
    boot_disk_size_gb: int = DEFAULT_BOOT_DISK_SIZE_GB,
    poll_seconds: int = DEFAULT_SYNC_INTERVAL_SECONDS,
    fetch_best_on_complete: bool = True,
    destination: str | Path | None = None,
    max_launch_attempts: int | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> GCPManagedRunResult:
    if resume_run is None and game is None:
        raise ValueError("A game name or resume run is required.")
    tracked_run_id = (
        None if resume_run is None else mirrored_run_id_for_resume_path(workspace, resume_run)
    )
    launches = 0
    pending_launch: GCPLaunchResult | None = None
    active_instance_statuses = {"PROVISIONING", "STAGING", "RUNNING", "REPAIRING"}

    def announce(message: str) -> None:
        if status_callback is not None:
            status_callback(message)

    def pending_launch_is_active() -> bool:
        if pending_launch is None:
            return False
        status = instance_status(workspace.project, pending_launch.instance_name)
        return status in active_instance_statuses

    def ensure_launch_capacity() -> None:
        if max_launch_attempts is None:
            return
        if launches < max_launch_attempts:
            return
        raise RuntimeError(
            f"Reached the maximum launch attempts ({max_launch_attempts}) before the run completed."
        )

    def launch_remote(resume_path: str | Path | None) -> GCPLaunchResult | None:
        nonlocal launches
        ensure_launch_capacity()
        launches += 1
        try:
            launch_result = provision_remote_train_auto(
                workspace=workspace,
                game=game if resume_path is None else None,
                resume_run=resume_path,
                max_tier=max_tier,
                max_start_tier=max_start_tier,
                chunk_minutes=chunk_minutes,
                iterations_per_chunk=iterations_per_chunk,
                probe_rollouts=probe_rollouts,
                probe_max_moves=probe_max_moves,
                training_device=training_device,
                search_device=search_device,
                lag_games=lag_games,
                lag_workers=lag_workers,
                experiment_name=experiment_name,
                run_forever_at_max_tier=run_forever_at_max_tier,
                seed=seed,
                max_wall_clock_minutes=max_wall_clock_minutes,
                minimum_dwell_minutes=minimum_dwell_minutes,
                final_stage_dwell_minutes=final_stage_dwell_minutes,
                plateau_expected_score_threshold=plateau_expected_score_threshold,
                plateau_confirmations_required=plateau_confirmations_required,
                accelerator_type=accelerator_type,
                gpu_count=gpu_count,
                machine_type=machine_type,
                spot=spot,
                sync_interval_seconds=sync_interval_seconds,
                boot_disk_size_gb=boot_disk_size_gb,
            )
        except RuntimeError as exc:
            announce(f"Launch {launches} failed: {exc}")
            return None
        mode = "resume" if resume_path is not None else "fresh"
        announce(
            f"Launch {launches}: {mode} remote run on {launch_result.instance_name} "
            f"({launch_result.zone}, {launch_result.provisioning_model})."
        )
        return launch_result

    while True:
        sync_workspace(workspace)
        if tracked_run_id is None and pending_launch is not None:
            tracked_run_id = mirrored_run_id_for_launch(workspace, pending_launch.launch_id)
            if tracked_run_id is not None:
                announce(
                    "Mirrored run detected for launch "
                    f"{pending_launch.launch_id}: {tracked_run_id}."
                )

        summary = (
            None if tracked_run_id is None else load_mirrored_run_summary(workspace, tracked_run_id)
        )
        if summary is not None:
            status = str(summary.get("status", "unknown")).strip().lower()
            if status == "completed":
                best_checkpoint = (
                    copy_best_checkpoint(
                        workspace,
                        run_id=tracked_run_id,
                        destination=destination,
                    )
                    if fetch_best_on_complete
                    else None
                )
                announce(f"Run {tracked_run_id} completed.")
                return GCPManagedRunResult(
                    run_id=tracked_run_id,
                    status=status,
                    launches=launches,
                    mirror_root=workspace.mirror_root,
                    best_checkpoint=best_checkpoint,
                )
            if status == "failed":
                stop_reason = summary.get("manifest", {}).get("stop_reason")
                if str(stop_reason or "").strip().lower() == "remote_job_failed":
                    if pending_launch_is_active():
                        announce(
                            f"Run {tracked_run_id} failed ({stop_reason}); "
                            f"waiting for launch {pending_launch.launch_id} to register."
                        )
                        time.sleep(max(1, int(poll_seconds)))
                        continue
                    announce(f"Run {tracked_run_id} failed ({stop_reason}); relaunching.")
                    pending_launch = launch_remote(workspace.mirror_root / "runs" / tracked_run_id)
                    if pending_launch is None:
                        time.sleep(max(1, int(poll_seconds)))
                        continue
                    time.sleep(max(1, int(poll_seconds)))
                    continue
                raise RuntimeError(f"Run {tracked_run_id} failed with stop_reason={stop_reason!r}.")
            if status == "interrupted":
                stop_reason = summary.get("manifest", {}).get("stop_reason")
                if pending_launch_is_active():
                    announce(
                        f"Run {tracked_run_id} interrupted ({stop_reason or 'unknown'}); "
                        f"waiting for launch {pending_launch.launch_id} to register."
                    )
                    time.sleep(max(1, int(poll_seconds)))
                    continue
                announce(
                    f"Run {tracked_run_id} interrupted ({stop_reason or 'unknown'}); relaunching."
                )
                pending_launch = launch_remote(workspace.mirror_root / "runs" / tracked_run_id)
                if pending_launch is None:
                    time.sleep(max(1, int(poll_seconds)))
                    continue
                time.sleep(max(1, int(poll_seconds)))
                continue
            if status == "planned":
                if pending_launch_is_active():
                    announce(
                        f"Run {tracked_run_id} is planned and launch {pending_launch.launch_id} "
                        "is still booting."
                    )
                    time.sleep(max(1, int(poll_seconds)))
                    continue
                announce(f"Run {tracked_run_id} is planned but not active; launching it.")
                pending_launch = launch_remote(workspace.mirror_root / "runs" / tracked_run_id)
                if pending_launch is None:
                    time.sleep(max(1, int(poll_seconds)))
                    continue
                time.sleep(max(1, int(poll_seconds)))
                continue
            pending_launch = None
        elif pending_launch is not None:
            status = instance_status(workspace.project, pending_launch.instance_name)
            if status not in active_instance_statuses:
                announce(
                    f"Launch {pending_launch.launch_id} ended before the mirrored run registered; "
                    "retrying."
                )
                pending_launch = launch_remote(None if resume_run is None else resume_run)
                if pending_launch is None:
                    time.sleep(max(1, int(poll_seconds)))
                    continue
                time.sleep(max(1, int(poll_seconds)))
                continue
        else:
            pending_launch = launch_remote(resume_run)
            if pending_launch is None:
                time.sleep(max(1, int(poll_seconds)))
                continue
            time.sleep(max(1, int(poll_seconds)))
            continue

        time.sleep(max(1, int(poll_seconds)))
