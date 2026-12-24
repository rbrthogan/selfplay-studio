from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console

from selfplay.config import load_experiment_config_from_mapping
from selfplay.evaluation.reference_bots import create_reference_bot
from selfplay.training.checkpoints import load_checkpoint
from selfplay.training.continuous import _checkpoint_history
from selfplay.training.pipeline import AlphaZeroPipeline

_REMOTE_RUNS_PREFIX = "/opt/selfplay/runs/"


@dataclass(slots=True)
class CurriculumEvaluationTarget:
    stage_index: int
    stage_tier: str
    chunk_index: int
    chunk_run_dir: Path
    checkpoint_path: Path
    iteration: int
    config_mapping: dict[str, Any]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _resolve_run_dir(path: str | Path) -> Path:
    raw = Path(path).resolve()
    return raw.parent if raw.is_file() else raw


def _remap_remote_run_path(local_run_dir: Path, value: str) -> str:
    if not isinstance(value, str) or not value.startswith(_REMOTE_RUNS_PREFIX):
        return value
    remote_path = Path(value)
    if remote_path.exists():
        return value
    relative_parts = remote_path.parts[5:]
    if not relative_parts:
        return str(local_run_dir)
    return str(local_run_dir.joinpath(*relative_parts))


def _localize_remote_payload_paths(local_run_dir: Path, payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            key: _localize_remote_payload_paths(local_run_dir, value)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_localize_remote_payload_paths(local_run_dir, value) for value in payload]
    if isinstance(payload, str):
        return _remap_remote_run_path(local_run_dir, payload)
    return payload


def _resolve_path(base_dir: Path, value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(_remap_remote_run_path(base_dir, str(value)))
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _state_path(run_dir: Path) -> Path:
    return run_dir / "external_evaluation_state.json"


def _read_state(run_dir: Path) -> dict[str, Any]:
    path = _state_path(run_dir)
    if not path.exists():
        return {}
    payload = _read_json(path)
    localized = _localize_remote_payload_paths(run_dir, payload)
    if localized != payload:
        _write_json(path, localized)
    return localized


def _write_state(run_dir: Path, payload: dict[str, Any]) -> None:
    _write_json(_state_path(run_dir), payload)


def _completed_checkpoints(state: dict[str, Any]) -> set[str]:
    completed = {
        str(value) for value in (state.get("completed_checkpoints") or []) if str(value).strip()
    }
    last_completed = str(state.get("last_completed_checkpoint") or "").strip()
    if last_completed:
        completed.add(last_completed)
    return completed


def _chunk_target(
    run_dir: Path,
    *,
    stage_index: int,
    stage_tier: str,
    chunk_index: int,
    chunk_run_dir: Path,
) -> CurriculumEvaluationTarget | None:
    child_manifest_path = chunk_run_dir / "run.json"
    if not child_manifest_path.exists():
        return None
    child_manifest = _read_json(child_manifest_path)
    checkpoint_path = _resolve_path(chunk_run_dir, child_manifest.get("latest_checkpoint"))
    if checkpoint_path is None or not checkpoint_path.exists():
        return None
    iteration = int(
        child_manifest.get(
            "latest_snapshot_iteration",
            child_manifest.get("latest_iteration", 0),
        )
    )
    if iteration <= 0 or checkpoint_path.name == "bootstrap.pt":
        return None
    config_mapping = dict(child_manifest.get("config") or {})
    if not config_mapping:
        return None
    return CurriculumEvaluationTarget(
        stage_index=stage_index,
        stage_tier=stage_tier,
        chunk_index=chunk_index,
        chunk_run_dir=chunk_run_dir,
        checkpoint_path=checkpoint_path,
        iteration=iteration,
        config_mapping=config_mapping,
    )


def _evaluation_targets(
    run_dir: Path,
    manifest: dict[str, Any],
    *,
    include_current_chunk: bool = False,
) -> list[CurriculumEvaluationTarget]:
    targets: list[CurriculumEvaluationTarget] = []
    seen_dirs: set[Path] = set()
    stages = list(manifest.get("stages") or [])
    for stage_index, stage in enumerate(stages):
        stage_tier = str(stage.get("tier") or f"stage-{stage_index + 1}")
        for default_chunk_index, chunk in enumerate(stage.get("chunks") or [], start=1):
            chunk_run_dir = _resolve_path(run_dir, chunk.get("run_dir"))
            if chunk_run_dir is None or chunk_run_dir in seen_dirs or not chunk_run_dir.exists():
                continue
            target = _chunk_target(
                run_dir,
                stage_index=stage_index,
                stage_tier=stage_tier,
                chunk_index=int(chunk.get("chunk_index", default_chunk_index)),
                chunk_run_dir=chunk_run_dir,
            )
            seen_dirs.add(chunk_run_dir)
            if target is not None:
                targets.append(target)

    if include_current_chunk:
        current_chunk = manifest.get("current_chunk") or {}
        current_run_dir = _resolve_path(run_dir, current_chunk.get("run_dir"))
        current_stage_index = int(
            current_chunk.get("stage_index", manifest.get("current_stage_index", 0))
        )
        if (
            current_run_dir is not None
            and current_run_dir.exists()
            and current_run_dir not in seen_dirs
        ):
            current_stage = (
                stages[current_stage_index] if 0 <= current_stage_index < len(stages) else {}
            )
            stage_tier = str(current_stage.get("tier") or current_chunk.get("tier") or "current")
            target = _chunk_target(
                run_dir,
                stage_index=current_stage_index,
                stage_tier=stage_tier,
                chunk_index=int(current_chunk.get("chunk_index", 0) or 0),
                chunk_run_dir=current_run_dir,
            )
            if target is not None:
                targets.append(target)

    targets.sort(
        key=lambda target: (
            target.stage_index,
            target.chunk_index,
            target.iteration,
            target.checkpoint_path.stat().st_mtime_ns,
        )
    )
    return targets


def _monitor_due(interval: int, iteration: int, *, force_full_monitors: bool) -> bool:
    if force_full_monitors:
        return True
    interval = int(interval)
    return interval > 0 and int(iteration) % interval == 0


def _has_due_checkpoint_lag_monitor(
    target: CurriculumEvaluationTarget,
    config: Any,
    *,
    force_full_monitors: bool,
) -> bool:
    if not _monitor_due(
        int(config.evaluation.compare_with_checkpoint_lag_interval),
        target.iteration,
        force_full_monitors=force_full_monitors,
    ):
        return False
    history_by_iteration = dict(_checkpoint_history(target.chunk_run_dir))
    for lag in config.evaluation.compare_with_checkpoint_lags:
        lag_value = int(lag)
        if lag_value <= 0:
            continue
        reference_iteration = int(target.iteration) - lag_value
        if reference_iteration >= 0 and reference_iteration in history_by_iteration:
            return True
    return False


def _target_has_due_monitor(
    target: CurriculumEvaluationTarget,
    *,
    force_full_monitors: bool,
) -> bool:
    config = load_experiment_config_from_mapping(target.config_mapping)
    if not config.evaluation.enabled:
        return False
    if create_reference_bot(
        config.game, config.evaluation.reference_bot
    ) is not None and _monitor_due(
        int(config.evaluation.reference_bot_interval),
        target.iteration,
        force_full_monitors=force_full_monitors,
    ):
        return True
    if config.evaluation.compare_with_random and _monitor_due(
        int(config.evaluation.compare_with_random_interval),
        target.iteration,
        force_full_monitors=force_full_monitors,
    ):
        return True
    if (
        config.evaluation.compare_with_bootstrap
        and (target.chunk_run_dir / "bootstrap.pt").exists()
        and _monitor_due(
            int(config.evaluation.compare_with_bootstrap_interval),
            target.iteration,
            force_full_monitors=force_full_monitors,
        )
    ):
        return True
    return _has_due_checkpoint_lag_monitor(
        target,
        config,
        force_full_monitors=force_full_monitors,
    )


def _latest_pending_target(
    run_dir: Path,
    manifest: dict[str, Any],
    state: dict[str, Any],
    *,
    force_full_monitors: bool = False,
    include_current_chunk: bool = False,
) -> CurriculumEvaluationTarget | None:
    completed_checkpoints = _completed_checkpoints(state)
    targets = _evaluation_targets(
        run_dir,
        manifest,
        include_current_chunk=include_current_chunk,
    )
    for target in reversed(targets):
        if str(target.checkpoint_path) not in completed_checkpoints and _target_has_due_monitor(
            target,
            force_full_monitors=force_full_monitors,
        ):
            return target
    return None


def _update_parent_evaluation_progress(
    run_dir: Path,
    *,
    chunk_run_dir: Path,
    iteration: int,
) -> None:
    manifest_path = run_dir / "run.json"
    manifest = _read_json(manifest_path)
    manifest["latest_evaluated_iteration"] = max(
        int(manifest.get("latest_evaluated_iteration", 0)),
        int(iteration),
    )
    current_chunk = manifest.get("current_chunk") or {}
    current_run_dir = _resolve_path(run_dir, current_chunk.get("run_dir"))
    if current_run_dir == chunk_run_dir.resolve():
        current_chunk["latest_evaluated_iteration"] = max(
            int(current_chunk.get("latest_evaluated_iteration", 0)),
            int(iteration),
        )
        manifest["current_chunk"] = current_chunk
    for stage in manifest.get("stages") or []:
        for chunk in stage.get("chunks") or []:
            listed_run_dir = _resolve_path(run_dir, chunk.get("run_dir"))
            if listed_run_dir != chunk_run_dir.resolve():
                continue
            chunk["latest_evaluated_iteration"] = max(
                int(chunk.get("latest_evaluated_iteration", 0)),
                int(iteration),
            )
    _write_json(manifest_path, manifest)


def _record_external_evaluation_completion(
    run_dir: Path,
    *,
    result: dict[str, Any],
    force_full_monitors: bool,
) -> None:
    chunk_run_dir = Path(str(result["chunk_run_dir"])).resolve()
    chunk_manifest_path = chunk_run_dir / "run.json"
    chunk_manifest = _read_json(chunk_manifest_path)
    iteration = int(result["iteration"])
    chunk_manifest["latest_evaluated_iteration"] = max(
        int(chunk_manifest.get("latest_evaluated_iteration", 0)),
        iteration,
    )
    chunk_manifest["evaluation_status"] = {
        "last_completed_iteration": iteration,
        "last_completed_at": _now_iso(),
        "checkpoint_path": str(result["checkpoint_path"]),
        "duration_seconds": float(result["duration_seconds"]),
        "force_full_monitors": bool(force_full_monitors),
        "metric_keys": sorted(result.get("metrics") or {}),
    }
    sidecar_status = dict(chunk_manifest.get("sidecar_status") or {})
    if sidecar_status:
        sidecar_status["running"] = False
        sidecar_status["latest_completed_iteration"] = max(
            int(sidecar_status.get("latest_completed_iteration", 0)),
            iteration,
        )
        sidecar_status["requested_iteration"] = max(
            int(sidecar_status.get("requested_iteration", 0)),
            iteration,
        )
        chunk_manifest["sidecar_status"] = sidecar_status
    _write_json(chunk_manifest_path, chunk_manifest)
    _update_parent_evaluation_progress(
        run_dir,
        chunk_run_dir=chunk_run_dir,
        iteration=iteration,
    )


def _external_eval_config(
    target: CurriculumEvaluationTarget,
    *,
    evaluation_device: str | None,
) -> Any:
    config = load_experiment_config_from_mapping(target.config_mapping)
    device = str(evaluation_device or config.evaluation.device or "cpu")
    config.training.mode = "sync"
    config.training.device = device
    config.self_play.device = device
    config.evaluation.device = device
    config.evaluation.enabled = True
    config.evaluation.managed_externally = False
    config.evaluation.keep_game_records = False
    config.evaluation.record_root_visits = False
    config.evaluation.game_record_budget = 0
    config.logging.root_dir = str(target.chunk_run_dir)
    config.logging.checkpoint_dir = str(target.chunk_run_dir / ".external-eval" / "checkpoints")
    config.logging.tensorboard = False
    config.logging.flush_every = 1
    return config


def run_external_evaluation(
    target: CurriculumEvaluationTarget,
    *,
    force_full_monitors: bool,
    evaluation_device: str | None = None,
) -> dict[str, Any]:
    config = _external_eval_config(target, evaluation_device=evaluation_device)
    harness = AlphaZeroPipeline(config)
    started_at = _now_iso()
    started = time.perf_counter()
    try:
        harness.logger.log_event(
            "external_evaluation_started",
            {
                "stage_index": target.stage_index,
                "stage_tier": target.stage_tier,
                "chunk_index": target.chunk_index,
                "checkpoint_path": str(target.checkpoint_path),
                "iteration": target.iteration,
                "force_full_monitors": force_full_monitors,
            },
        )
        harness._iteration_checkpoint_history = _checkpoint_history(target.chunk_run_dir)
        bootstrap_path = target.chunk_run_dir / "bootstrap.pt"
        if config.evaluation.compare_with_bootstrap and bootstrap_path.exists():
            harness._bootstrap_inference_model = harness._load_inference_model_from_checkpoint(
                bootstrap_path,
                harness.evaluation_device,
            )
        load_checkpoint(target.checkpoint_path, harness.model, map_location=harness.device)
        metrics = harness._run_evaluation(
            target.iteration,
            None,
            force_all_monitors=force_full_monitors,
        )
        duration_seconds = time.perf_counter() - started
        harness.logger.log_metrics("evaluation", target.iteration, metrics)
        harness.logger.log_event(
            "external_evaluation_completed",
            {
                "stage_index": target.stage_index,
                "stage_tier": target.stage_tier,
                "chunk_index": target.chunk_index,
                "checkpoint_path": str(target.checkpoint_path),
                "iteration": target.iteration,
                "force_full_monitors": force_full_monitors,
                "started_at": started_at,
                "completed_at": _now_iso(),
                "duration_seconds": duration_seconds,
                "metric_keys": sorted(metrics),
            },
        )
        return {
            "stage_index": target.stage_index,
            "stage_tier": target.stage_tier,
            "chunk_index": target.chunk_index,
            "chunk_run_dir": str(target.chunk_run_dir),
            "checkpoint_path": str(target.checkpoint_path),
            "iteration": target.iteration,
            "duration_seconds": duration_seconds,
            "metrics": metrics,
        }
    finally:
        harness.logger.close()


def watch_curriculum_evaluation(
    path: str | Path,
    *,
    poll_seconds: float = 30.0,
    once: bool = False,
    force_full_monitors: bool = False,
    include_current_chunk: bool = False,
    evaluation_device: str | None = None,
    console: Console | None = None,
) -> dict[str, Any]:
    run_dir = _resolve_run_dir(path)
    manifest_path = run_dir / "run.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No run.json found at {manifest_path}")

    def announce(message: str) -> None:
        if console is not None:
            console.print(message)

    while True:
        manifest = _read_json(manifest_path)
        if manifest.get("agent_family") != "alphazero_curriculum":
            raise ValueError(f"{run_dir} is not an auto-curriculum parent run.")
        state = _read_state(run_dir)
        target = _latest_pending_target(
            run_dir,
            manifest,
            state,
            force_full_monitors=force_full_monitors,
            include_current_chunk=include_current_chunk,
        )
        if target is None:
            status = str(manifest.get("status") or "unknown")
            if once or status in {"completed", "failed", "interrupted"}:
                result = {
                    "run_dir": str(run_dir),
                    "status": "idle" if status == "running" else status,
                    "last_completed_checkpoint": state.get("last_completed_checkpoint"),
                    "last_completed_iteration": state.get("last_completed_iteration"),
                }
                _write_state(
                    run_dir,
                    {
                        **state,
                        "status": result["status"],
                        "updated_at": _now_iso(),
                    },
                )
                return result
            time.sleep(float(poll_seconds))
            continue

        announce(
            f"[bold]External Eval[/bold] {target.stage_tier} chunk {target.chunk_index} "
            f"iter {target.iteration}"
        )
        _write_state(
            run_dir,
            {
                **state,
                "status": "running",
                "run_dir": str(run_dir),
                "active_stage_index": target.stage_index,
                "active_stage_tier": target.stage_tier,
                "active_chunk_index": target.chunk_index,
                "active_chunk_run_dir": str(target.chunk_run_dir),
                "active_checkpoint": str(target.checkpoint_path),
                "active_iteration": target.iteration,
                "force_full_monitors": force_full_monitors,
                "include_current_chunk": include_current_chunk,
                "poll_seconds": float(poll_seconds),
                "last_started_at": _now_iso(),
                "updated_at": _now_iso(),
            },
        )
        try:
            result = run_external_evaluation(
                target,
                force_full_monitors=force_full_monitors,
                evaluation_device=evaluation_device,
            )
        except BaseException as exc:
            _write_state(
                run_dir,
                {
                    **_read_state(run_dir),
                    "status": "failed",
                    "error": str(exc),
                    "updated_at": _now_iso(),
                },
            )
            raise

        _write_state(
            run_dir,
            {
                **_read_state(run_dir),
                "status": "idle",
                "error": None,
                "last_completed_at": _now_iso(),
                "last_completed_checkpoint": result["checkpoint_path"],
                "last_completed_iteration": result["iteration"],
                "last_completed_chunk_run_dir": result["chunk_run_dir"],
                "last_completed_stage_tier": result["stage_tier"],
                "last_completed_chunk_index": result["chunk_index"],
                "last_duration_seconds": result["duration_seconds"],
                "completed_checkpoints": sorted(
                    _completed_checkpoints(_read_state(run_dir)) | {str(result["checkpoint_path"])}
                ),
                "updated_at": _now_iso(),
            },
        )
        _record_external_evaluation_completion(
            run_dir,
            result=result,
            force_full_monitors=force_full_monitors,
        )
        if once:
            return {
                "run_dir": str(run_dir),
                "status": "completed",
                "checkpoint_path": result["checkpoint_path"],
                "iteration": result["iteration"],
                "chunk_run_dir": result["chunk_run_dir"],
                "metrics": result["metrics"],
            }
