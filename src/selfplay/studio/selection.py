"""Reconstruct the draw behind a completed evaluation move for the replay viewer."""

from __future__ import annotations

import numpy as np


def explain_selections(tape, row, summary):
    """Add evidence only to the API/export frames. Never change the game log.

    A Bushnell game owns one PCG64 stream. With search noise off, its only
    random choice during the opening is one categorical draw per ply. Training
    games consume randomness differently and must never pass through here.
    """
    for frame in tape["frames"]:
        # A board encoder (or an old log) cannot supply a sampling explanation.
        frame.pop("opening_draw", None)
        frame.pop("leader_tie", None)

    if not isinstance(summary, dict):
        return
    seed = summary.get("seed")
    opening = summary.get("opening_moves")
    if (
        type(seed) is not int
        or not 0 <= seed <= 2**31 - 1
        or type(opening) is not int
        or opening < 0
        or type(row.get("game_seed")) is not int
        or type(row.get("game_index")) is not int
        or row["game_index"] != tape["game"] - 1
        or row["game_seed"] != seed + 193 * row["game_index"]
    ):
        return
    frames = tape["frames"][1:]
    draws = np.random.Generator(np.random.PCG64(row["game_seed"])).random(min(opening, len(frames)))
    # Withhold the explanation for the whole game on any disagreement. Even a
    # matching last action alone cannot establish that the stream is aligned.
    verified = []
    for index, frame in enumerate(frames):
        rows = frame.get("distribution")
        if not rows or not 0 < frame["total_visits"] <= 2**24:
            if index < opening:
                return
            continue
        if index < opening:
            # Search fills a dense vector indexed by *action ID*, even when
            # the rules emit moves in a different order. Omit the zero gaps.
            ordered = sorted(rows)
            visits = np.asarray([n for _, n, _ in ordered], dtype=np.float32)
            weights = visits / visits.sum()
            cumulative = np.cumsum(weights, dtype=np.float64)
            cumulative /= cumulative[-1]
            draw = float(draws[index])
            picked = int(np.searchsorted(cumulative, draw, side="right"))
            if ordered[picked][0] != frame["action_id"]:
                return
            verified.append((frame, "opening_draw", draw))
        else:
            peak = max(n for _, n, _ in rows)
            leaders = [move for move, n, _ in rows if n == peak]
            if min(leaders) != frame["action_id"]:
                return
            if len(leaders) > 1:
                verified.append((frame, "leader_tie", len(leaders)))
    for frame, key, value in verified:
        frame[key] = value
