"""Preserve the Bushnell plot's raw axes and pin the normalization used for each run."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

from selfplay.studio.jobs import load
from selfplay.studio.predictions import public_check


def _usable(ref: dict) -> bool:
    try:
        for key in ("decision_volume", "tension"):
            value = ref[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                return False
            if not math.isfinite(1.0 / value):
                return False
        return True
    except (KeyError, TypeError, OverflowError):
        return False


def reference_values(supplied: Path | None = None) -> dict:
    source = supplied or Path(__file__).with_name("human-games.json")
    try:
        data = load(source)
        if "normalization" in data:
            ref = data["normalization"].get("decision_tension", data["normalization"])
        else:
            ref = dict(
                decision_volume=data["Mean_Effective_Decision_Volume"],
                tension=data["Mean_Tension"],
                reference_game=data.get("game"),
                x_reference_game=data.get("game"),
                y_reference_game=data.get("game"),
                profile=data.get("profile"),
                reference_run=data.get("id"),
            )
        if not _usable(ref):
            raise ValueError
        # A supplied plot can contain unrelated run metadata, including private
        # paths. Only the denominators and their labels travel with the report.
        if supplied is not None:
            labels = (
                "reference_game",
                "x_reference_game",
                "y_reference_game",
                "profile",
                "reference_run",
            )
            return {
                "decision_volume": ref["decision_volume"],
                "tension": ref["tension"],
                **{k: ref[k] for k in labels if isinstance(ref.get(k), str)},
            }
        return ref
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Reference must be a summary or plot JSON with positive finite axes."
        ) from exc


@cache
def _bundled_axes():
    ref = reference_values()
    keys = ("decision_volume", "tension", "x_reference_game", "y_reference_game")
    return ref["reference_run"], tuple((key, ref[key]) for key in keys)


def public_scale(ref: dict) -> dict:
    """Keep the bundled scale label on a retest. Never copy a private run ID."""
    name, axes = _bundled_axes()
    # Older retests kept both labels and exact denominators but dropped the public name.
    if ref.get("reference_run") is None and not ref.get("reference_game"):
        if all(ref.get(key) == value for key, value in axes):
            return {"reference_run": name}
    elif ref.get("reference_run") == name:
        return {"reference_run": name}
    return {}


def coordinates(path: Path, summary: dict) -> dict:
    file = path / "reference.json"
    if not file.is_file():
        return {"bushnell_index": None, "reference": None}
    ref = load(file)
    if not _usable(ref):
        return {"bushnell_index": None, "reference": None}
    return _scale(summary["Mean_Effective_Decision_Volume"], summary["Mean_Tension"], ref)


def _scale(volume: float, tension: float, ref: dict) -> dict:
    x = volume / ref["decision_volume"]
    y = tension / ref["tension"]
    if not (math.isfinite(x) and math.isfinite(y)):
        return {"bushnell_index": None, "reference": None}
    index = 2 * x * y / (x + y) if min(x, y) > 0 else 0.0
    if min(x, y) > 0 and (not math.isfinite(index) or index == 0):
        # A user-supplied denominator can make the product overflow or underflow.
        index = min(x, y) * (2 / (1 + min(x, y) / max(x, y)))
    return {
        "bushnell_index": index,
        "normalized_decision_volume": x,
        "normalized_tension": y,
        "reference": ref,
    }


def _outcomes(metrics: dict) -> dict | None:
    """Recover exact counts from full-precision rates, leaving rounded archives alone."""
    games = metrics.get("games")
    if type(games) is not int or not 1 <= games <= 10_000:
        return None
    counts = {}
    for label, field in (
        ("first", "P0_Win_Percentage"),
        ("second", "P0_Loss_Percentage"),
        ("draws", "P0_Draw_Percentage"),
    ):
        rate = metrics.get(field)
        if type(rate) not in (int, float) or not 0 <= rate <= 100:
            return None
        count = rate * games / 100
        if abs(count - round(count)) > 1e-7:
            return None
        counts[label] = round(count)
    if "truncated" in metrics:
        truncated = metrics["truncated"]
        if type(truncated) is not int or not 0 <= truncated <= games:
            return None
        # Older summaries counted capped games in the draw rate.
        if "P0_Truncated_Percentage" not in metrics and sum(counts.values()) == games:
            if truncated > counts["draws"]:
                return None
            counts["draws"] -= truncated
        counts["truncated"] = truncated
    return counts if sum(counts.values()) == games else None


def _point(run: dict) -> dict | None:
    metrics = run.get("metrics") or {}
    if run.get("status") != "completed":
        return None
    try:
        volume = metrics["Mean_Effective_Decision_Volume"]
        tension = metrics["Mean_Tension"]
        if not all(type(x) in (float, int) and math.isfinite(x) for x in (volume, tension)):
            return None
        return {
            "id": run["id"],
            "label": run["title"],
            "game": metrics.get("game"),
            "profile": run.get("profile"),
            "created": run.get("created"),
            "custom_budget": run.get("custom_budget", False),
            "max_minutes": run.get("max_minutes"),
            "games": metrics["games"],
            "mcts_simulations": metrics.get("mcts_simulations"),
            "retest": bool(run.get("retest_of") or run.get("retest")),
            "seed": metrics.get("seed"),
            "training_seed": run.get(
                "training_seed", metrics.get("training_seed", metrics.get("seed"))
            ),
            "tier": metrics.get("tier") or run.get("tier"),
            "training_games": metrics.get("training_games"),
            "training_steps": metrics.get("training_steps"),
            "first_player_win_percent": metrics.get("P0_Win_Percentage"),
            "outcomes": _outcomes(metrics),
            "average_length": metrics.get("average_game_length"),
            "effective_length": metrics.get("Mean_Effective_Game_Length"),
            "prediction_check": public_check(metrics.get("prediction_check")),
            "decisive_threshold": metrics.get("decisive_threshold"),
            "opening": metrics.get("opening_moves"),
            "decision_volume": volume,
            "tension": tension,
        }
    except (KeyError, TypeError, OverflowError):
        return None


def comparable(run: dict) -> bool:
    """Only results that can appear in the comparison view can be paired."""
    return _point(run) is not None


def same_model(left: dict, right: dict) -> bool:
    """A direct re-evaluation reuses weights. A comparison link never implies this."""
    return bool(
        (left.get("id") and right.get("retest_of") == left["id"])
        or (right.get("id") and left.get("retest_of") == right["id"])
    )


def _matching_boards(left: dict, right: dict) -> bool:
    """Filter out obvious differences before loading two custom rule files."""
    if left.get("board_layout") != right.get("board_layout"):
        return False

    def shape(run):
        board = run.get("thumbnail")
        if isinstance(board, list) and board and isinstance(board[0], list):
            return len(board), len(board[0])
        return None

    a, b = shape(left), shape(right)
    return not a or not b or a == b


def comparison(selected: dict, runs: list[dict]) -> dict:
    """Compare raw measurements on one scale, even when saved scores use different axes."""
    current = _point(selected)
    if current is None:
        raise ValueError("This run has no final measurements to compare yet.")
    archive = load(Path(__file__).with_name("human-games.json"))["historical"]
    local = []
    for run in runs:
        if run["id"] == current["id"] or (item := _point(run)) is None:
            continue
        if same_model(selected, run):
            item["same_model"] = True
        elif (
            current["game"] == item["game"] == "designed"
            and selected.get("rules_sha256")
            and run.get("rules_sha256")
            and selected["rules_sha256"] != run["rules_sha256"]
            and _matching_boards(selected, run)
        ):
            # A matching layout is only a hint. The sandbox checks dimensions
            # and action mappings before it plays the first recorded move.
            item["can_replay_rules"] = True
        local.append(item)
    ref = selected["metrics"].get("reference")
    ref = {**ref, **public_scale(ref)} if _usable(ref) else None
    for point in (current, *archive["points"], *local):
        point["bushnell_index"] = None
        if ref:
            coords = _scale(point["decision_volume"], point["tension"], ref)
            point["bushnell_index"] = coords["bushnell_index"]
    result = {
        "selected": current,
        "reference": ref,
        "historical": archive,
        "classics": load(Path(__file__).with_name("classic-games.json")),
        "local": local,
    }
    peer = selected.get("compare_with")
    if peer and any(row["id"] == peer for row in local):
        result["compare_with"] = peer
    return result
