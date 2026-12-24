"""Rebuild the March 30 Connect 4 comparison from the two archived JSON logs.

Run tools/benchmark_march.py from the original checkout containing output/benchmarks.
The public distribution carries only the derived scores. Never publish raw job logs.
"""

import json
from datetime import datetime
from pathlib import Path

from selfplay.studio.strength import match_summary, normalized_step_auc


def wall_curve(arm, points):
    starts = {
        (stage["tier"], chunk["chunk_index"]): datetime.fromisoformat(chunk["started_at"])
        for stage in arm["stages"]
        for chunk in stage["chunks"]
    }
    origin = min(starts.values())
    # Match plot_curriculum_benchmark_bot_progress.arm_curve. Retain the larger
    # evaluation if an interval and the final tick share a single checkpoint.
    by_path = {}
    for point in sorted(points, key=lambda p: p["games"]):
        start = starts[point["stage_tier"], point["chunk_index"]]
        minute = (start - origin).total_seconds() / 60 + point["chunk_elapsed_minutes"]
        by_path[point["checkpoint_path"]] = {
            "wall_elapsed_minutes": minute,
            "reference_score": point["reference_score"],
            "stage_tier": point["stage_tier"],
            "iteration": point["iteration"],
            "games": point["games"],
        }
    return sorted(by_path.values(), key=lambda p: (p["wall_elapsed_minutes"], p["iteration"]))


def reproduce(directory=Path("output/benchmarks")):
    screen, evaluation = (
        json.loads((directory / f"curriculum_benchmark_{name}.log").read_text(encoding="utf-8"))
        for name in ("screen", "eval")
    )
    horizon = screen["duration_minutes"]
    arms = {}
    for name, result in evaluation["arms"].items():
        points = wall_curve(screen["arms"][name], result["points"])
        arms[name] = {
            "normalized_auc": normalized_step_auc(points, horizon),
            "final_expected_score": points[-1]["reference_score"],
            "checkpoints": len(points),
        }
        if name == "tier_normalized_lag":
            arms[name]["points"] = points
            final = next(p for p in result["points"] if p["kind"] == "final")
            arms[name]["final_match"] = match_summary(final["metrics"])
    return {"minutes": horizon, "arms": arms}


if __name__ == "__main__":
    report = reproduce()
    arm = report["arms"]["tier_normalized_lag"]
    print(
        json.dumps(
            dict(
                source="docs/research_log.md#2026-03-30",
                minutes=report["minutes"],
                games=arm["points"][-1]["games"],
                **arm,
            ),
            indent=2,
        )
    )
