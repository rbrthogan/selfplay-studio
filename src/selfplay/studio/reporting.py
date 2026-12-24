"""Score the raw Bushnell axes against Go 9x9 XL or an explicit run reference."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

from selfplay.studio.predictions import public_check

_REFERENCES = Path(__file__).with_name("human-games.json")
_AUGUST = "human-games-20260813"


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
    source = supplied or _REFERENCES
    try:
        data = json.loads(source.read_bytes())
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
    versions = json.loads(_REFERENCES.read_bytes())["normalization"]
    keys = ("decision_volume", "tension", "x_reference_game", "y_reference_game")
    return tuple(
        (ref["reference_run"], tuple((key, ref[key]) for key in keys))
        for ref in (versions["decision_tension"], versions["legacy_decision_tension"])
    )


def public_scale(ref: dict) -> dict:
    """Keep the bundled scale label on a retest. Never copy a private run ID."""
    # Older retests kept both labels and exact denominators but dropped the public name.
    if ref.get("reference_game") and not (
        ref["reference_game"] == ref.get("x_reference_game") == ref.get("y_reference_game")
    ):
        return {}
    for name, axes in _bundled_axes():
        if ref.get("reference_run") in (None, name) and all(
            ref.get(key) == value for key, value in axes
        ):
            return {"reference_run": name}
    return {}


def current_reference(ref: dict) -> dict:
    """Upgrade only the exact old built-in scale, leaving custom runs alone."""
    if public_scale(ref).get("reference_run") == _AUGUST:
        return reference_values()
    return ref


def coordinates(path: Path, summary: dict) -> dict:
    file = path / "reference.json"
    if not file.is_file():
        return {"bushnell_index": None, "reference": None}
    ref = json.loads(file.read_bytes())
    if not _usable(ref):
        return {"bushnell_index": None, "reference": None}
    return rescore(summary, ref)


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


def rescore(summary: dict, ref: dict) -> dict:
    """Apply the reference to the original means, never to a previously rounded index."""
    return _scale(summary["Mean_Effective_Decision_Volume"], summary["Mean_Tension"], ref)


def display_summary(summary: dict) -> dict:
    """Present earlier Studio defaults on today's scale without changing the saved summary."""
    ref = summary.get("reference")
    if not isinstance(ref, dict) or (current := current_reference(ref)) is ref:
        return summary
    try:
        return {**summary, **rescore(summary, current)}
    except (KeyError, TypeError, OverflowError):
        # A partial archived result can still show its original measurements.
        return summary


def display_run(run: dict) -> dict:
    """Use one fixed reference across a result, its mastery curve and its opening check."""
    metrics = run.get("metrics")
    if not isinstance(metrics, dict) or (current := display_summary(metrics)) is metrics:
        return run
    ref = current["reference"]

    def curve(points):
        result = []
        for point in points:
            if not isinstance(point, dict):
                result.append(point)
                continue
            try:
                scaled = rescore(point, ref)
            except (KeyError, TypeError, OverflowError):
                scaled = {"bushnell_index": None}
            result.append(
                {
                    **point,
                    **{k: v for k, v in scaled.items() if k in point or k == "bushnell_index"},
                }
            )
        return result

    view = dict(run, metrics=current)
    if isinstance(run.get("mastery"), list):
        view["mastery"] = curve(run["mastery"])
    check = run.get("opening_check")
    if isinstance(check, dict) and isinstance(check.get("points"), list):
        view["opening_check"] = dict(check, points=curve(check["points"]))
    return view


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
    archive = json.loads(_REFERENCES.read_bytes())["historical"]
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
    ref = display_summary(selected["metrics"]).get("reference")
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
        "classics": json.loads(_REFERENCES.with_name("classic-games.json").read_bytes()),
        "local": local,
    }
    peer = selected.get("compare_with")
    if peer and any(row["id"] == peer for row in local):
        result["compare_with"] = peer
    return result
