"""Fixed openings for the main evaluation and an optional sensitivity check."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from selfplay.bushnell.metrics import DECISIVE_THRESHOLD

VALIDATION_SEED = 2026
VALIDATION_GAMES = 6
MAX_STANDARD_OPENING = 6


def standard_opening(limit: int, lengths: list[int]) -> int:
    """Bound the sampled prefix once per game, independently of model strength.

    Count individual decisions, including both players. Use completed, seeded
    rules checks, never the training move allowance or the number of actions.
    With no completed games use one opening move at most.
    """
    typical = median(lengths) if lengths else None
    if typical is not None and typical <= 1:
        return 0
    cap = max(1, round(0.12 * typical)) if typical else 1
    # Random legal play can last hundreds of decisions in games like chess.
    # A long random playout must not turn most of a real match into an opening.
    return min(max(0, limit), MAX_STANDARD_OPENING, cap)


@dataclass(frozen=True, slots=True)
class AdaptiveOpening:
    """Version 1 uses one fixed budget across all checkpoints in a comparison."""

    choices: int
    through_turn: int

    @classmethod
    def from_length(cls, median_turns: float) -> AdaptiveOpening:
        # Keep the original ~12% guidance, counting real player turns with
        # supported alternatives. Never chase variety into the late game.
        if not math.isfinite(median_turns) or median_turns <= 0:
            raise ValueError("A positive median game length is required.")
        return cls(max(1, round(0.12 * median_turns)), max(1, math.ceil(median_turns / 2)))


def contender_move(actions, visits, values, leader, draw):
    """Return a visit-weighted move, or None when there is no supported choice.

    One tenth of the leader's visits is a relative support heuristic, not a
    confidence interval. A wide game can have many viable low-share moves.
    Preserve the existing decisive-value boundary for predicted wins/losses.
    """
    top = actions.index(leader)
    minimum = max(2, (visits[top] + 9) // 10)
    if visits[top] < minimum:
        return None
    best = values[top]
    eligible = []
    for action, count, value in zip(actions, visits, values, strict=True):
        if count < minimum:
            continue
        if best >= DECISIVE_THRESHOLD > value or best > -DECISIVE_THRESHOLD >= value:
            continue
        eligible.append((action, count))
    if len(eligible) < 2:
        return None
    target = draw * sum(count for _, count in eligible)
    for action, count in eligible:
        target -= count
        if target < 0:
            return action
    return eligible[-1][0]
