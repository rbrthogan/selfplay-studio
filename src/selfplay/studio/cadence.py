"""Game-relative check intervals and rolling opponents for full Studio curricula."""

from __future__ import annotations

import math
from statistics import median

import numpy as np

from selfplay.config.tiers import TIER_SPECS, replay_capacity
from selfplay.probe import tier_for

ROLLING_CHECKS = "rolling_buffers"
UNITS = ("games", "decisions", "positions")


def buffer_targets(tier, capacity):
    spec = TIER_SPECS[tier]
    return spec.games_per_iteration * spec.replay_window_iterations, capacity


def decision_cap(games, decisions):
    return max(1, 2 * decisions // games)


def count_choices(examples, cap=None):
    choices = 0
    for example in examples:
        if np.count_nonzero(example.action_mask) > 1:
            choices += 1
            if choices == cap:
                break
    return choices


def estimated_games(targets, choices):
    games, decisions = targets["game_target"], targets["decision_target"]
    mean = sum(min(n, targets["decision_cap"]) for n in choices) / len(choices)
    return math.ceil(2 / (1 / games + mean / decisions))


def plan(tiers, length, choices):
    """Estimate completion of the same blended threshold as the learner.

    Each entry in choices is one entire probe game, including forced-only games.
    Clip before averaging, since a long tail can distort the estimate.
    """
    rows = {}
    for tier in tiers:
        capacity = replay_capacity(TIER_SPECS[tier], length)
        games, decisions = buffer_targets(tier, capacity)
        row = {
            "game_target": games,
            "decision_target": decisions,
            "decision_cap": decision_cap(games, decisions),
        }
        rows[tier] = dict(row, estimated_games=estimated_games(row, choices))
    return {"sample_games": len(choices), "tiers": rows}


def preview_plan(lines):
    """Reuse the local engine check's random games. No extra search or inference."""
    from selfplay.training.curriculum import AutoCurriculumSettings, resolve_start_tier, stage_tiers

    settings = AutoCurriculumSettings(game="")
    lines = [line[: settings.probe_max_moves] for line in lines]
    moves = sum(len(line) for line in lines)
    if not moves:
        return None
    length = moves / len(lines)
    branching = sum(map(sum, lines)) / moves
    recommended = tier_for(branching, length, length * math.log10(max(1, branching)))
    first = resolve_start_tier(recommended, settings.max_start_tier, settings.max_tier)
    return plan(
        stage_tiers(first, settings.max_tier),
        length,
        [sum(n > 1 for n in line) for line in lines],
    )


def next_interval(decisions):
    """Aim for at most a fifth of time in matches, bounded by the old cadence.

    Only completed pairs on this tier inform the next window. Never move a
    threshold during collection or trigger a comparison from elapsed time.
    """
    recent = [
        d
        for d in decisions
        if d.get("buffer_seconds", 0) > 0 and d.get("short_match") and d.get("long_match")
    ][-3:]
    if not recent:
        return 1
    ratio = median(d["controller_seconds"] / d["buffer_seconds"] for d in recent)
    return max(1, min(4, math.ceil(4 * ratio)))


def anchor(iteration, window):
    return {"iteration": iteration, **{k: window[k] for k in UNITS}}


def saved_iterations(window):
    keep = {window["start"]}
    if "middle" in window:
        keep.add(window["middle"])
    keep.update(a["iteration"] for a in window.get("anchors", ()))
    return keep


def advance_anchors(window, iteration, timing):
    """Keep opponents at buffer boundaries, even when skipping a comparison."""
    window["seconds"] += timing.get("iteration_seconds", 0)
    if not timing["reference_snapshot_saved"]:
        return
    if len(window["anchors"]) == 1 and window["buffers"] == 1:
        # First pair on this tier. No earlier history to draw from yet.
        if "middle" not in window and window["progress"] >= 0.5:
            window.update(middle=iteration, middle_positions=window["positions"])
            window.update(middle_games=window["games"], middle_decisions=window["decisions"])
        return
    boundary = window["saved_buffers"] + 1
    if boundary < window["buffers"] and window["progress"] * window["buffers"] >= boundary:
        window["anchors"].append(anchor(iteration, window))
        window["saved_buffers"] = boundary


def ready(window):
    if window["progress"] < 1 or window["saved_buffers"] + 1 < window["buffers"]:
        return False
    if len(window["anchors"]) == 1:
        return "middle" in window and window["positions"] > window["middle_positions"]
    return window["positions"] > window["anchors"][-1]["positions"]


def comparison(window, latest, decision):
    """Prefer two and four buffers ago, shortening only during initial growth."""
    anchors = window["anchors"]
    older = anchors[-4] if len(anchors) >= 4 else anchors[0]
    if len(anchors) == 1:
        recent = {"iteration": window["middle"], **{k: window["middle_" + k] for k in UNITS}}
    else:
        recent = anchors[-2] if len(anchors) >= 3 else anchors[-1]
    for key in UNITS:
        decision["short_" + key] = window[key] - recent[key]
        decision["long_" + key] = window[key] - older[key]
    decision["buffers"] = window["buffers"]
    decision["buffer_seconds"] = window["seconds"] / window["buffers"]
    return latest - recent["iteration"], latest - older["iteration"]


def carry(window):
    """Offsets relative to the next start. Its own bootstrap adds the fourth anchor."""
    return [
        {"iteration": a["iteration"], **{k: a[k] - window[k] for k in UNITS}}
        for a in window["anchors"][-3:]
    ]
