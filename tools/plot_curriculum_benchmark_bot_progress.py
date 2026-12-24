#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")

ARM_COLORS = {
    "fixed_percent": "#2563eb",
    "tier_normalized_lag": "#dc2626",
    "wallclock_lag": "#059669",
    "hybrid_bounded_plateau": "#d97706",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot retrospective bot score vs wall-clock for curriculum benchmark arms.",
    )
    parser.add_argument(
        "summary",
        type=Path,
        nargs="?",
        default=Path(
            "runs/benchmarks/connect4_curriculum_benchmark_latest/retrospective_bot_eval/summary.json"
        ),
        help="Path to a retrospective eval summary.json file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <eval_summary_dir>/plots/bot_progress.png",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_eval_summary(path: Path) -> Path:
    candidate = path.resolve()
    payload = read_json(candidate)
    if payload.get("evaluation_kind") == "curriculum_retrospective_bot_eval":
        return candidate
    fallback = candidate.parent / "retrospective_bot_eval" / "summary.json"
    if fallback.exists():
        return fallback.resolve()
    raise FileNotFoundError(
        f"{candidate} is not a retrospective eval summary and {fallback} does not exist."
    )


def curve_points(arm_payload: dict[str, Any]) -> list[dict[str, Any]]:
    points_by_target: dict[float, dict[str, Any]] = {}
    for point in arm_payload.get("points", []):
        target = point.get("target_wall_minutes", point.get("target_train_minutes"))
        if target is None:
            continue
        points_by_target[float(target)] = point
    return [points_by_target[key] for key in sorted(points_by_target)]


def resolve_path(path_str: str, *, benchmark_root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    candidates = [
        (benchmark_root / path).resolve(),
        (Path.cwd() / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def checkpoint_wall_minutes_map(eval_summary: dict[str, Any]) -> dict[str, float]:
    benchmark_summary_path = eval_summary.get("benchmark_summary_path")
    if not benchmark_summary_path:
        return {}
    benchmark_summary = read_json(Path(str(benchmark_summary_path)))
    benchmark_root = Path(str(benchmark_summary_path)).resolve().parent
    mapping: dict[str, float] = {}

    for arm in benchmark_summary.get("arms", {}).values():
        chunks = [
            chunk
            for stage in arm.get("stages", [])
            for chunk in stage.get("chunks", [])
            if chunk.get("started_at")
        ]
        if not chunks:
            continue
        arm_started_at = min(datetime.fromisoformat(str(chunk["started_at"])) for chunk in chunks)

        for stage in arm.get("stages", []):
            for chunk in stage.get("chunks", []):
                run_dir = resolve_path(str(chunk["run_dir"]), benchmark_root=benchmark_root)
                chunk_started_at = datetime.fromisoformat(str(chunk["started_at"]))
                chunk_wall_offset = (
                    max(0.0, (chunk_started_at - arm_started_at).total_seconds()) / 60.0
                )
                timing_minutes: dict[int, float] = {0: 0.0}
                for row in read_jsonl(run_dir / "metrics.jsonl"):
                    if row.get("stream") != "timing":
                        continue
                    step = int(row.get("step", 0))
                    timestamp = datetime.fromisoformat(str(row["timestamp"]))
                    timing_minutes[step] = (
                        max(0.0, (timestamp - chunk_started_at).total_seconds()) / 60.0
                    )

                bootstrap = run_dir / "bootstrap.pt"
                if bootstrap.exists():
                    mapping[str(bootstrap.resolve())] = float(chunk_wall_offset)

                for checkpoint_path in sorted((run_dir / "checkpoints").glob("*.pt")):
                    stem = checkpoint_path.stem
                    if "_iter_" not in stem:
                        continue
                    try:
                        iteration = int(stem.rsplit("_iter_", 1)[1])
                    except ValueError:
                        continue
                    if iteration not in timing_minutes:
                        continue
                    mapping[str(checkpoint_path.resolve())] = float(chunk_wall_offset) + float(
                        timing_minutes[iteration]
                    )
    return mapping


def benchmark_horizon_minutes(eval_summary: dict[str, Any]) -> float:
    horizon = float(eval_summary.get("benchmark_duration_minutes", 0.0) or 0.0)
    if horizon > 0.0:
        return horizon
    benchmark_summary_path = eval_summary.get("benchmark_summary_path")
    if not benchmark_summary_path:
        return 0.0
    benchmark_summary = read_json(Path(str(benchmark_summary_path)))
    return float(benchmark_summary.get("duration_minutes", 0.0) or 0.0)


def arm_curve(
    arm_payload: dict[str, Any],
    *,
    checkpoint_wall_map: dict[str, float],
) -> list[dict[str, Any]]:
    points_by_checkpoint: dict[str, dict[str, Any]] = {}
    for point in arm_payload.get("points", []):
        checkpoint_path = str(point.get("checkpoint_path", ""))
        if not checkpoint_path:
            continue
        wall_min = point.get("checkpoint_wall_minutes")
        if wall_min is None:
            wall_min = checkpoint_wall_map.get(str(Path(checkpoint_path).resolve()))
        if wall_min is None:
            wall_min = point.get("target_wall_minutes", point.get("target_train_minutes"))
        if wall_min is None:
            continue
        candidate = dict(point)
        candidate["plot_wall_minutes"] = float(wall_min)
        existing = points_by_checkpoint.get(checkpoint_path)
        if existing is None or int(candidate.get("games", 0)) >= int(existing.get("games", 0)):
            points_by_checkpoint[checkpoint_path] = candidate
    ordered = sorted(
        points_by_checkpoint.values(),
        key=lambda point: (float(point["plot_wall_minutes"]), int(point.get("iteration", 0))),
    )
    return ordered


def normalized_step_auc(points: list[dict[str, Any]], horizon_minutes: float) -> float:
    if horizon_minutes <= 0.0 or not points:
        return 0.0
    ordered = sorted(points, key=lambda point: float(point["plot_wall_minutes"]))
    area = 0.0
    prev_x = max(0.0, float(ordered[0]["plot_wall_minutes"]))
    prev_y = float(ordered[0]["reference_score"])
    if prev_x > 0.0:
        area += prev_x * prev_y
    for point in ordered[1:]:
        x = min(horizon_minutes, max(0.0, float(point["plot_wall_minutes"])))
        if x > prev_x:
            area += (x - prev_x) * prev_y
            prev_x = x
        prev_y = float(point["reference_score"])
        if prev_x >= horizon_minutes:
            break
    if prev_x < horizon_minutes:
        area += (horizon_minutes - prev_x) * prev_y
    return area / float(horizon_minutes)


def render(output_path: Path, eval_summary: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    arms = eval_summary.get("arms", {})
    checkpoint_wall_map = checkpoint_wall_minutes_map(eval_summary)
    horizon = benchmark_horizon_minutes(eval_summary)
    for arm_key, arm_payload in arms.items():
        points = arm_curve(arm_payload, checkpoint_wall_map=checkpoint_wall_map)
        if not points:
            continue
        x = [float(point["plot_wall_minutes"]) for point in points]
        y = [float(point["reference_score"]) for point in points]
        color = ARM_COLORS.get(arm_key, "#4b5563")
        label = str(arm_payload.get("label", arm_key))
        auc = (
            normalized_step_auc(points, horizon)
            if horizon > 0.0
            else arm_payload.get("normalized_auc")
        )
        if auc is not None:
            label = f"{label} (AUC={float(auc):.3f})"
        ax.step(x, y, where="post", linewidth=2.4, color=color, label=label)
        ax.plot(x, y, "o", color=color, markersize=4)

    game = str(eval_summary.get("game", "game")).title()
    ax.set_title(f"{game} Curriculum Benchmark Bot Progress")
    ax.set_xlabel("Benchmark Wall-Clock Minutes")
    ax.set_ylabel("Bot Expected Score")
    ax.set_ylim(0.0, 1.0)
    if horizon > 0.0:
        ax.set_xlim(0.0, horizon)
    ax.legend(loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    eval_summary_path = resolve_eval_summary(args.summary)
    eval_summary = read_json(eval_summary_path)
    output_path = (
        args.output.resolve()
        if args.output is not None
        else (eval_summary_path.parent / "plots" / "bot_progress.png").resolve()
    )
    render(output_path, eval_summary)
    print(str(output_path))


if __name__ == "__main__":
    main()
