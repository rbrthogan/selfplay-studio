from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, get_args, get_origin, get_type_hints

import toml

from selfplay.config import load_experiment_config, load_experiment_config_from_mapping
from selfplay.config.schema import (
    EvaluationConfig,
    ExperimentConfig,
    LoggingConfig,
    MCTSConfig,
    ModelConfig,
    SelfPlayConfig,
    TrainingConfig,
)

_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(slots=True)
class TrainingJobRecord:
    job_id: str
    status: str
    preset_id: str | None
    experiment_name: str
    run_id: str
    run_dir: str
    checkpoint_dir: str
    config_path: str
    log_path: str
    resume_checkpoint: str | None
    pid: int | None
    exit_code: int | None
    created_at: str
    started_at: str
    completed_at: str | None = None
    error: str | None = None


def summarize_config(path: str | Path) -> dict[str, Any]:
    config = load_experiment_config(path)
    return _summarize_loaded_config(config)


def _summarize_loaded_config(config: Any) -> dict[str, Any]:
    def get_attr(obj, attr, default=None):
        if isinstance(obj, dict):
            return obj.get(attr, default)
        return getattr(obj, attr, default)

    return {
        "experiment_name": config.experiment_name,
        "game": config.game,
        "seed": config.seed,
        "device": get_attr(config.training, "device"),
        "backend": get_attr(config.training, "backend"),
        "iterations": get_attr(config.training, "iterations"),
        "self_play_games": get_attr(config.self_play, "games_per_iteration"),
        "evaluation_games": (
            get_attr(config.evaluation, "games_per_iteration", 0)
            if get_attr(config.evaluation, "enabled", False)
            else 0
        ),
        "simulations": get_attr(config.mcts, "simulations"),
        "root_dir": get_attr(config.logging, "root_dir"),
        "checkpoint_dir": get_attr(config.logging, "checkpoint_dir"),
    }


class TrainingJobManager:
    def __init__(
        self,
        root_dir: str | Path,
        config_dir: str | Path = "configs",
        workspace_dir: str | Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.config_dir = Path(config_dir).resolve()
        self.workspace_dir = (
            Path(workspace_dir).resolve() if workspace_dir is not None else Path.cwd().resolve()
        )
        self.job_root = self.root_dir / ".dashboard" / "jobs"
        self.job_root.mkdir(parents=True, exist_ok=True)
        self.user_presets_dir = self.root_dir / ".dashboard" / "presets"
        self.user_presets_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, TrainingJobRecord] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._lock = Lock()
        self._load_existing_jobs()

    def list_presets(self) -> list[dict[str, Any]]:
        presets: list[dict[str, Any]] = []
        if self.config_dir.exists():
            for path in self._preset_paths():
                preset = self.load_preset(str(path.relative_to(self.config_dir)))
                presets.append(preset)
        for path in self._user_preset_paths():
            preset = self._load_user_preset(path)
            presets.append(preset)
        presets.sort(key=lambda preset: preset["summary"]["experiment_name"].lower())
        return [
            {
                "id": preset["id"],
                "source": preset["source"],
                "summary": preset["summary"],
            }
            for preset in presets
        ]

    def load_preset(self, preset_id: str) -> dict[str, Any]:
        if preset_id.startswith("user/"):
            user_path = self._resolve_user_preset_path(preset_id)
            return self._load_user_preset(user_path)
        path = self._resolve_preset_path(preset_id)
        return {
            "id": str(path.relative_to(self.config_dir)),
            "source": "builtin",
            "text": path.read_text(encoding="utf-8"),
            "summary": summarize_config(path),
        }

    def _load_user_preset(self, path: Path) -> dict[str, Any]:
        preset_id = "user/" + str(path.relative_to(self.user_presets_dir))
        return {
            "id": preset_id,
            "source": "user",
            "text": path.read_text(encoding="utf-8"),
            "summary": summarize_config(path),
        }

    def save_preset(self, name: str, config_text: str) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("Preset name must not be empty")
        load_experiment_config_from_mapping(toml.loads(config_text))
        slug = _slugify(name)
        filename = f"{slug}.toml"
        path = self.user_presets_dir / filename
        index = 1
        while path.exists():
            index += 1
            filename = f"{slug}-{index}.toml"
            path = self.user_presets_dir / filename
        path.write_text(config_text, encoding="utf-8")
        return self._load_user_preset(path)

    def update_preset(self, preset_id: str, config_text: str) -> dict[str, Any]:
        if not preset_id.startswith("user/"):
            raise ValueError("Only user presets can be updated")
        path = self._resolve_user_preset_path(preset_id)
        load_experiment_config_from_mapping(toml.loads(config_text))
        path.write_text(config_text, encoding="utf-8")
        return self._load_user_preset(path)

    def get_run_config_text(self, run_id: str) -> str:
        """Return a past run's config as TOML text, cleaned up for reuse."""
        manifest_path = self.root_dir / run_id / "run.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No run manifest found for '{run_id}'")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = data.get("config")
        if config is None:
            raise ValueError(f"Run '{run_id}' has no config in its manifest")
        # Reset run-specific absolute logging paths to portable defaults.
        if "logging" in config:
            name = config.get("experiment_name", "run")
            config["logging"]["root_dir"] = f"runs/{name}"
            config["logging"]["checkpoint_dir"] = f"checkpoints/{name}"
        return toml.dumps(config)

    def delete_preset(self, preset_id: str) -> None:
        if not preset_id.startswith("user/"):
            raise ValueError("Only user presets can be deleted")
        path = self._resolve_user_preset_path(preset_id)
        path.unlink()

    def _resolve_user_preset_path(self, preset_id: str) -> Path:
        relative = preset_id.removeprefix("user/")
        candidate = (self.user_presets_dir / relative).resolve()
        root = self.user_presets_dir.resolve()
        if root not in candidate.parents and candidate != root:
            raise ValueError(f"Preset '{preset_id}' resolves outside of {root}")
        if not candidate.exists():
            raise FileNotFoundError(f"Unknown user preset '{preset_id}'")
        return candidate

    def _user_preset_paths(self) -> list[Path]:
        if not self.user_presets_dir.exists():
            return []
        return sorted(self.user_presets_dir.rglob("*.toml"))

    def launch_job(
        self,
        *,
        config_text: str,
        preset_id: str | None = None,
        experiment_name: str | None = None,
        checkpoint_dir: str | None = None,
        resume_checkpoint: str | None = None,
    ) -> dict[str, Any]:
        raw_config = toml.loads(config_text)
        config = load_experiment_config_from_mapping(raw_config)
        resolved_experiment_name = (experiment_name or "").strip() or config.experiment_name
        run_id = self._next_run_id(resolved_experiment_name)
        resolved_checkpoint_dir = self._resolve_checkpoint_dir(
            checkpoint_dir,
            resolved_experiment_name,
        )
        resolved_resume_checkpoint = self._resolve_resume_checkpoint(resume_checkpoint)

        config.experiment_name = resolved_experiment_name
        config.logging.root_dir = str(self.root_dir / run_id)
        config.logging.checkpoint_dir = resolved_checkpoint_dir

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.job_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        config_path = job_dir / "config.toml"
        log_path = job_dir / "train.log"
        config_path.write_text(toml.dumps(asdict(config)), encoding="utf-8")

        command = [
            sys.executable,
            "-m",
            "selfplay.cli.main",
            "train",
            "--config",
            str(config_path),
        ]
        if resolved_resume_checkpoint is not None:
            command.extend(["--checkpoint", str(resolved_resume_checkpoint)])

        launched_at = datetime.now().astimezone().isoformat()
        log_handle = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=self.workspace_dir,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        log_handle.close()

        job = TrainingJobRecord(
            job_id=job_id,
            status="running",
            preset_id=preset_id,
            experiment_name=resolved_experiment_name,
            run_id=run_id,
            run_dir=str(self.root_dir / run_id),
            checkpoint_dir=resolved_checkpoint_dir,
            config_path=str(config_path),
            log_path=str(log_path),
            resume_checkpoint=(
                str(resolved_resume_checkpoint) if resolved_resume_checkpoint is not None else None
            ),
            pid=process.pid,
            exit_code=None,
            created_at=launched_at,
            started_at=launched_at,
        )

        with self._lock:
            self._jobs[job_id] = job
            self._processes[job_id] = process
            self._persist_job(job)
        return self._serialize_job(job)

    def read_log(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise FileNotFoundError(f"Unknown job '{job_id}'")
        log_path = Path(job.log_path)
        if not log_path.exists():
            return ""
        return log_path.read_text(encoding="utf-8", errors="replace")

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            job_ids = list(self._jobs)

        jobs = [self.get_job(job_id) for job_id in job_ids]
        jobs.sort(key=lambda job: job["started_at"], reverse=True)
        return jobs

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs[job_id]
            process = self._processes.get(job_id)
        self._refresh_job(job, process)
        return self._serialize_job(job)

    def _refresh_job(
        self,
        job: TrainingJobRecord,
        process: subprocess.Popen[str] | None,
    ) -> None:
        manifest = self._load_run_manifest(job)

        if process is not None:
            exit_code = process.poll()
            if exit_code is None:
                job.status = manifest.get("status", "running")
                self._persist_job(job)
                return
            job.exit_code = exit_code
            self._processes.pop(job.job_id, None)

        if (
            process is None
            and job.pid is not None
            and job.completed_at is None
            and self._pid_is_alive(job.pid)
        ):
            job.status = manifest.get("status", "running")
            self._persist_job(job)
            return

        manifest_status = manifest.get("status")
        job.status = manifest_status or ("completed" if (job.exit_code or 0) == 0 else "failed")
        job.completed_at = manifest.get("completed_at") or job.completed_at
        job.error = manifest.get("error") or job.error
        self._persist_job(job)

    def _serialize_job(self, job: TrainingJobRecord) -> dict[str, Any]:
        return {
            **asdict(job),
            "log_tail": self._tail(Path(job.log_path)),
        }

    def _load_existing_jobs(self) -> None:
        for job_manifest in sorted(self.job_root.glob("*/job.json")):
            payload = json.loads(job_manifest.read_text(encoding="utf-8"))
            job = TrainingJobRecord(**payload)
            self._jobs[job.job_id] = job

    def _persist_job(self, job: TrainingJobRecord) -> None:
        path = self.job_root / job.job_id / "job.json"
        path.write_text(json.dumps(asdict(job), indent=2), encoding="utf-8")

    def _resolve_preset_path(self, preset_id: str) -> Path:
        candidate = (self.config_dir / preset_id).resolve()
        config_root = self.config_dir.resolve()
        if config_root not in candidate.parents and candidate != config_root:
            raise ValueError(f"Preset '{preset_id}' resolves outside of {config_root}")
        if not candidate.exists():
            raise FileNotFoundError(f"Unknown preset '{preset_id}'")
        return candidate

    def _preset_paths(self) -> list[Path]:
        return sorted(self.config_dir.rglob("*.toml"))

    def _next_run_id(self, experiment_name: str) -> str:
        base = _slugify(experiment_name)
        timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        candidate = f"{base}-{timestamp}"
        index = 1
        while (self.root_dir / candidate).exists():
            index += 1
            candidate = f"{base}-{timestamp}-{index}"
        return candidate

    def _resolve_checkpoint_dir(self, checkpoint_dir: str | None, experiment_name: str) -> str:
        candidate = (checkpoint_dir or "").strip()
        if not candidate:
            candidate = f"checkpoints/{_slugify(experiment_name)}"
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            return path.as_posix()
        return str(path.resolve())

    def _resolve_resume_checkpoint(self, checkpoint: str | None) -> Path | None:
        candidate = (checkpoint or "").strip()
        if not candidate:
            return None
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            path = self.workspace_dir / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Resume checkpoint '{checkpoint}' does not exist")
        return path

    def _load_run_manifest(self, job: TrainingJobRecord) -> dict[str, Any]:
        manifest_path = Path(job.run_dir) / "run.json"
        if not manifest_path.exists():
            return {}
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _tail(self, path: Path, max_lines: int = 12) -> str:
        if not path.exists():
            return ""
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True


def _slugify(value: str) -> str:
    collapsed = _SLUG_PATTERN.sub("-", value.strip().lower()).strip("-")
    return collapsed or "selfplay-run"


_PRIMARY_FIELDS: dict[str, set[str]] = {
    "root": {"experiment_name", "game", "seed"},
    "mcts": {"simulations", "c_puct"},
    "self_play": {"games_per_iteration", "max_moves_per_game", "workers", "device"},
    "training": {
        "iterations",
        "device",
        "learning_rate",
        "batch_size",
        "epochs_per_iteration",
        "steps_per_epoch",
    },
    "evaluation": {
        "enabled",
        "games_per_iteration",
        "reference_bot",
        "compare_with_random",
        "compare_with_bootstrap",
        "compare_with_checkpoint_lags",
    },
    "logging": {"root_dir", "checkpoint_dir", "tensorboard"},
    "model": {"channels", "residual_blocks"},
}

# Ordered by importance for the UI.
_SECTION_ORDER: list[str] = [
    "model",
    "training",
    "self_play",
    "mcts",
    "evaluation",
    "logging",
]

_SECTION_MAP: dict[str, type] = {
    "mcts": MCTSConfig,
    "self_play": SelfPlayConfig,
    "training": TrainingConfig,
    "evaluation": EvaluationConfig,
    "logging": LoggingConfig,
    "model": ModelConfig,
}

_SECTION_DESCRIPTIONS: dict[str, str] = {
    "general": "Core identifiers for this experiment.",
    "model": "Neural network size and capacity.",
    "training": "Optimiser loop, loss weights, and checkpointing.",
    "self_play": "Game generation and replay buffer.",
    "mcts": "Monte-Carlo tree search parameters.",
    "evaluation": (
        "Baseline checks against reference bots, random play, bootstrap, and lagged checkpoints."
    ),
    "logging": "Output directories and telemetry.",
}

_FIELD_CHOICES: dict[str, dict[str, list[str]]] = {
    "root": {
        "game": [],  # populated dynamically from registry
    },
    "self_play": {
        "device": ["auto", "cpu", "mps", "cuda"],
    },
    "training": {
        "device": ["auto", "cpu", "mps", "cuda"],
        "backend": ["torch"],
        "replay_sampling_strategy": ["uniform", "outcome_weighted"],
    },
    "evaluation": {
        "device": ["auto", "cpu", "mps", "cuda"],
    },
}


def _field_type_name(tp: type) -> str:
    origin = get_origin(tp)
    if origin is list or tp is list:
        return "array"
    if origin is not None:
        args = get_args(tp)
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _field_type_name(non_none[0])
        return "string"
    if tp is bool:
        return "boolean"
    if tp is int:
        return "integer"
    if tp is float:
        return "number"
    if tp is str:
        return "string"
    return "string"


def _describe_fields(cls: type, section: str) -> list[dict[str, Any]]:
    primary = _PRIMARY_FIELDS.get(section, set())
    choices_map = _FIELD_CHOICES.get(section, {})
    hints = get_type_hints(cls)
    instance = cls()
    result = []
    for f in fields(cls):
        default_val = getattr(instance, f.name)
        entry: dict[str, Any] = {
            "name": f.name,
            "type": _field_type_name(hints.get(f.name, f.type)),
            "default": default_val,
            "primary": f.name in primary,
        }
        if f.name in choices_map:
            entry["choices"] = choices_map[f.name]
        result.append(entry)
    return result


def build_config_schema() -> dict[str, Any]:
    from selfplay.games.registry import registered_games

    game_choices = list(registered_games())

    root_primary = _PRIMARY_FIELDS["root"]
    root_choices = {**_FIELD_CHOICES.get("root", {}), "game": game_choices}
    hints = get_type_hints(ExperimentConfig)
    root_instance = ExperimentConfig()
    root_fields = []
    for f in fields(ExperimentConfig):
        if f.name in _SECTION_MAP or f.name == "run_notes":
            continue
        entry: dict[str, Any] = {
            "name": f.name,
            "type": _field_type_name(hints.get(f.name, f.type)),
            "default": getattr(root_instance, f.name),
            "primary": f.name in root_primary,
        }
        if f.name in root_choices:
            entry["choices"] = root_choices[f.name]
        root_fields.append(entry)

    section_labels = {
        "mcts": "MCTS",
        "self_play": "Self-Play",
        "training": "Training",
        "evaluation": "Evaluation",
        "logging": "Logging",
        "model": "Model Architecture",
    }
    sections = [
        {
            "name": "general",
            "label": "General",
            "description": _SECTION_DESCRIPTIONS.get("general", ""),
            "fields": root_fields,
        }
    ]
    for key in _SECTION_ORDER:
        cls = _SECTION_MAP[key]
        sections.append(
            {
                "name": key,
                "label": section_labels.get(key, key),
                "description": _SECTION_DESCRIPTIONS.get(key, ""),
                "fields": _describe_fields(cls, key),
            }
        )
    return {"sections": sections}
