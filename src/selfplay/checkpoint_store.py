from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

PUBLISHED_CHECKPOINTS_DIR = Path("checkpoints") / "published"


def _evaluation_score(metrics: dict[str, float]) -> float | None:
    promotion_scores = [
        float(value) for key, value in metrics.items() if key.endswith("_promotion_score")
    ]
    if promotion_scores:
        return float(sum(promotion_scores) / len(promotion_scores))
    expected_scores = [
        float(value) for key, value in metrics.items() if key.endswith("_expected_score")
    ]
    if expected_scores:
        return float(sum(expected_scores) / len(expected_scores))
    return None


def _load_manifest(run_path: Path) -> dict[str, Any] | None:
    manifest_path = run_path / "run.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _resolve_checkpoint_path(run_path: Path, raw_value: str) -> Path | None:
    candidate = Path(str(raw_value))
    if not candidate.is_absolute():
        resolved = (run_path / candidate).resolve()
        return resolved if resolved.exists() else None
    if candidate.exists():
        return candidate
    if run_path.name in candidate.parts:
        run_index = candidate.parts.index(run_path.name)
        localized = run_path.joinpath(*candidate.parts[run_index + 1 :]).resolve()
        if localized.exists():
            return localized
    return None


def _safe_path_segment(value: str, fallback: str) -> str:
    sanitized = value.strip().replace("\\", "__").replace("/", "__")
    return sanitized or fallback


def pick_best_checkpoint(run_dir: str | Path) -> Path | None:
    run_path = Path(run_dir).resolve()
    manifest = _load_manifest(run_path)
    if manifest is None:
        return None

    for key in ("latest_accepted_checkpoint", "latest_global_checkpoint", "latest_checkpoint"):
        value = manifest.get(key)
        if value:
            candidate = _resolve_checkpoint_path(run_path, str(value))
            if candidate is not None:
                best_fallback = candidate
                break
    else:
        best_fallback = None

    metrics_path = run_path / "metrics.jsonl"
    if not metrics_path.exists():
        return best_fallback

    best_step = -1
    best_score = float("-inf")
    experiment_name = str(manifest.get("experiment_name") or run_path.name)
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stream") != "evaluation":
            continue
        metrics = row.get("metrics") or {}
        score = _evaluation_score(metrics)
        if score is None:
            continue
        step = int(row.get("step", 0))
        if score > best_score or (score == best_score and step > best_step):
            checkpoint = run_path / "checkpoints" / f"{experiment_name}_iter_{step:03d}.pt"
            if checkpoint.exists():
                best_score = score
                best_step = step
                best_fallback = checkpoint
    return best_fallback


def default_published_checkpoint_path(
    run_dir: str | Path,
    *,
    workspace_dir: str | Path | None = None,
) -> Path:
    run_path = Path(run_dir).resolve()
    manifest = _load_manifest(run_path)
    game_name = _safe_path_segment(
        str((manifest or {}).get("game") or "unknown").lower(),
        "unknown",
    )
    run_id = _safe_path_segment(
        str((manifest or {}).get("run_id") or run_path.name),
        run_path.name,
    )
    workspace_root = Path.cwd() if workspace_dir is None else Path(workspace_dir)
    return workspace_root.resolve() / PUBLISHED_CHECKPOINTS_DIR / game_name / run_id / "latest.pt"


def publish_best_checkpoint(
    run_dir: str | Path,
    *,
    destination: str | Path | None = None,
    workspace_dir: str | Path | None = None,
) -> Path:
    checkpoint = pick_best_checkpoint(run_dir)
    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError(f"Unable to locate a checkpoint for run {Path(run_dir)!s}.")
    resolved_destination = (
        Path(destination).resolve()
        if destination is not None
        else default_published_checkpoint_path(run_dir, workspace_dir=workspace_dir)
    )
    resolved_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, resolved_destination)
    return resolved_destination
