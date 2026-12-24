"""Common wall-clock scoring for the historical plot and the Studio benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path


def baseline() -> dict:
    """The March 30 tier-normalized Connect Four arm, with no machine-specific paths."""
    path = Path(__file__).with_name("strength-baseline.json")
    return json.loads(path.read_text(encoding="utf-8"))


def unique_scores(points: list[dict]) -> list[dict]:
    """When two samples share a model, use its larger match (usually the final)."""
    by_checkpoint = {}
    for i, point in enumerate(points):
        key = point.get("checkpoint_path") or i
        previous = by_checkpoint.get(key)
        if previous is None or point.get("games", 0) >= previous.get("games", 0):
            by_checkpoint[key] = point
    return sorted(
        by_checkpoint.values(),
        key=lambda p: (p["wall_elapsed_minutes"], p.get("iteration", 0)),
    )


def normalized_step_auc(points: list[dict], horizon_minutes: float) -> float:
    """Hold the last score across controller gaps, out to the common wall-time budget."""
    if not points or horizon_minutes <= 0:
        return 0.0
    curve = unique_scores(points)
    if not math.isclose(curve[0]["wall_elapsed_minutes"], 0, abs_tol=1e-9):
        raise ValueError("A score at the start of training is required for wall-clock AUC.")
    cursor = area = 0.0
    score = float(curve[0]["reference_score"])
    for row in curve:
        end = min(horizon_minutes, max(0.0, float(row["wall_elapsed_minutes"])))
        area += (end - cursor) * score
        cursor, score = end, float(row["reference_score"])
        if cursor >= horizon_minutes:
            break
    return (area + (horizon_minutes - cursor) * score) / horizon_minutes


def match_summary(metrics: dict) -> dict | None:
    """Final match outcomes and sampling variability, conditional on this trained model."""
    keys = ["wins", "draws", "losses"]
    if any("vs_bot_" + key not in metrics for key in keys):
        return None
    counts = {key: int(metrics["vs_bot_" + key]) for key in keys}
    n = sum(counts.values())
    if not n:
        return None
    # Scores are 1, 0.5 and 0. This estimates only variation between games.
    mean = (counts["wins"] + counts["draws"] / 2) / n
    second = (counts["wins"] + counts["draws"] / 4) / n
    # Avoid a misleading zero when every game has the same outcome, especially
    # on smoke tests. A small or one-sided sample needs more trials.
    se = math.sqrt((second - mean**2) / (n - 1)) if n >= 30 and second > mean**2 else None
    return dict(counts, games=n, standard_error=se)


def public_report(report: dict) -> dict:
    """Only score measured, in-budget checkpoints. Keep filesystem paths private."""
    minutes = report["minutes"]
    measured = [p for p in report["points"] if "reference_score" in p]
    eligible = [
        dict(p, wall_elapsed_minutes=p.get("wall_elapsed_minutes", p["target_wall_minutes"]))
        for p in measured
        if p.get("wall_elapsed_minutes", p["target_wall_minutes"]) <= minutes + 1e-9
    ]
    curve = unique_scores(eligible)
    outside = len(measured) != len(eligible)
    complete = (
        report.get("normalized_auc") is not None
        and not outside
        and bool(measured)
        and len(measured) == len(report["points"])
    )
    reference = report["baseline"]
    if report["bot"] == "connect4_depth5" and reference.get("source") == baseline()["source"]:
        # Runs made before the archive was bundled contain just two rounded numbers.
        reference = baseline()
    auc = report.get("normalized_auc") if complete else None
    if (
        complete
        and report.get("integration") != "step"
        and all("wall_elapsed_minutes" in p for p in measured)
    ):
        if abs(curve[0]["wall_elapsed_minutes"]) <= 1e-9:
            auc = normalized_step_auc(curve, minutes)
        else:
            auc, complete = None, False
    notes = report.get("comparison_notes", [])
    if not notes and report.get("sampling") != "training":
        notes = ["These scores use a different or unrecorded checkpoint schedule."]
    return {
        "bot": report["bot"],
        "baseline": reference,
        "checked": report["checked"],
        "minutes": minutes,
        "comparison_notes": notes,
        "final_match": match_summary(measured[-1].get("metrics", {})) if complete else None,
        "total": len(report["points"]),
        "evaluated_games": report.get("evaluated_games"),
        "total_games": report.get("total_games"),
        "outside_horizon": outside,
        "normalized_auc": auc,
        "final_expected_score": report.get("final_expected_score") if complete else None,
        "points": [
            {
                key: p[key]
                for key in (
                    "target_wall_minutes",
                    "wall_elapsed_minutes",
                    "stage_tier",
                    "reference_score",
                    "games",
                    "iteration",
                )
                if key in p
            }
            for p in curve
        ],
    }
