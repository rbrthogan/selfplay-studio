from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np

DECISIVE_THRESHOLD = 0.85
_ENTROPY_BITS_KEY = "_bushnell_entropy_bits"
_EFFECTIVE_BRANCHING_FACTOR_KEY = "_bushnell_effective_branching_factor"
_STAKES_KEY = "_bushnell_stakes"


def _as_float_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def shannon_entropy_bits(mcts_visits: Sequence[float] | np.ndarray) -> float:
    """Return base-2 entropy for a raw MCTS visit-count vector."""
    visits = _as_float_array(mcts_visits)
    if visits.size == 0:
        return 0.0
    positive = visits[visits > 0.0]
    total = float(positive.sum())
    if total <= 0.0 or not np.isfinite(total):
        return 0.0
    probabilities = positive / total
    entropy = -float(np.sum(probabilities * np.log2(probabilities)))
    return entropy if np.isfinite(entropy) else 0.0


def effective_branching_factor(mcts_visits: Sequence[float] | np.ndarray) -> float:
    """Return the effective number of meaningful choices implied by raw MCTS visits."""
    visits = _as_float_array(mcts_visits)
    if visits.size == 0 or float(np.sum(visits[visits > 0.0])) <= 0.0:
        return 0.0
    return float(2.0 ** shannon_entropy_bits(visits))


def _as_visit_q_arrays(
    mcts_visits: Sequence[float] | np.ndarray,
    q_values: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    visits = _as_float_array(mcts_visits)
    values = _as_float_array(q_values)
    if visits.size != values.size:
        raise ValueError(
            f"mcts_visits and q_values must have the same length: {visits.size} != {values.size}"
        )
    return visits, values


def best_q_value(
    mcts_visits: Sequence[float] | np.ndarray,
    q_values: Sequence[float] | np.ndarray,
) -> float:
    """Return Q* for the move with the highest raw visit count."""
    visits, values = _as_visit_q_arrays(mcts_visits, q_values)
    if visits.size == 0 or float(np.sum(visits[visits > 0.0])) <= 0.0:
        return 0.0
    return float(values[int(np.argmax(visits))])


def root_search_value(
    mcts_visits: Sequence[float] | np.ndarray,
    q_values: Sequence[float] | np.ndarray,
) -> float:
    """Return the visit-weighted average root Q-value."""
    visits, values = _as_visit_q_arrays(mcts_visits, q_values)
    if visits.size == 0:
        return 0.0
    positive_visits = np.where(visits > 0.0, visits, 0.0)
    total = float(positive_visits.sum())
    if total <= 0.0 or not np.isfinite(total):
        return 0.0
    return float(np.sum((positive_visits / total) * values))


def turn_stakes(
    mcts_visits: Sequence[float] | np.ndarray,
    q_values: Sequence[float] | np.ndarray,
) -> float:
    """Return the value risk of playing the visit-weighted root policy instead of Q*."""
    return best_q_value(mcts_visits, q_values) - root_search_value(mcts_visits, q_values)


def turn_entropy_bits(turn: Mapping[str, Any]) -> float:
    """Return entropy for one Bushnell turn, including factored sub-decisions."""
    if _ENTROPY_BITS_KEY in turn:
        return float(turn[_ENTROPY_BITS_KEY])
    return shannon_entropy_bits(turn.get("mcts_visits", []))


def turn_effective_branching_factor(turn: Mapping[str, Any]) -> float:
    """Return effective width for one Bushnell turn."""
    if _EFFECTIVE_BRANCHING_FACTOR_KEY in turn:
        return float(turn[_EFFECTIVE_BRANCHING_FACTOR_KEY])
    return effective_branching_factor(turn.get("mcts_visits", []))


def turn_stakes_for_record(turn: Mapping[str, Any]) -> float:
    """Return stakes for one Bushnell turn, including factored sub-decisions."""
    if _STAKES_KEY in turn:
        return float(turn[_STAKES_KEY])
    q_values = turn.get("q_values")
    if q_values is None:
        return 0.0
    return turn_stakes(turn.get("mcts_visits", []), q_values)


def _real_turn_indices(
    game: Mapping[str, Any],
    turns: Sequence[Mapping[str, Any]],
) -> list[int]:
    if all("real_turn_index" in turn for turn in turns):
        return [int(turn["real_turn_index"]) for turn in turns]

    if str(game.get("game", "")).strip().lower() != "twin_flames":
        return list(range(len(turns)))
    if not all("player" in turn for turn in turns):
        return list(range(len(turns)))

    indices: list[int] = []
    real_turn_index = -1
    previous_player: int | None = None
    for turn in turns:
        player = int(turn["player"])
        if previous_player is None or player != previous_player:
            real_turn_index += 1
        indices.append(real_turn_index)
        previous_player = player
    return indices


def _combine_factored_turn(
    decisions: Sequence[Mapping[str, Any]],
    *,
    real_turn_index: int,
) -> dict[str, Any]:
    combined = dict(decisions[0])
    visits = [turn.get("mcts_visits", []) for turn in decisions]
    entropy_bits = sum(shannon_entropy_bits(v) for v in visits)
    # The product of per-decision widths is 2**sum(H), except for empty visits.
    effective_width = (
        float(np.exp2(entropy_bits)) if all(any(n > 0 for n in v) for v in visits) else 0.0
    )
    stakes = sum(turn_stakes_for_record(turn) for turn in decisions)
    combined.update(
        {
            "real_turn_index": int(real_turn_index),
            "decision_count": len(decisions),
            _ENTROPY_BITS_KEY: float(entropy_bits),
            _EFFECTIVE_BRANCHING_FACTOR_KEY: effective_width,
            _STAKES_KEY: float(stakes),
        }
    )
    return combined


def bushnell_turns(game: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collapse factored decision records into real player turns for Bushnell metrics."""
    raw_turns = list(game.get("turns", []))
    if not raw_turns:
        return []

    indices = _real_turn_indices(game, raw_turns)
    grouped: list[tuple[int, list[Mapping[str, Any]]]] = []
    for real_turn_index, turn in zip(indices, raw_turns, strict=True):
        if not grouped or grouped[-1][0] != real_turn_index:
            grouped.append((real_turn_index, [turn]))
        else:
            grouped[-1][1].append(turn)
    return [
        _combine_factored_turn(decisions, real_turn_index=real_turn_index)
        for real_turn_index, decisions in grouped
    ]


def bushnell_game_length(game: Mapping[str, Any]) -> int:
    """Return game length in real player turns rather than encoded decision plies."""
    turns = game.get("turns")
    if turns:
        indices = _real_turn_indices(game, turns)
        return 1 + sum(a != b for a, b in pairwise(indices))
    if "turn_count" in game:
        return max(0, int(game["turn_count"]))
    return max(0, int(game.get("move_count", 0)))


def value_volatility(values: Sequence[float] | np.ndarray) -> float:
    """Return the mean absolute value-network change across consecutive turns."""
    value_array = _as_float_array(values)
    if value_array.size < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(value_array))))


def decisiveness_percentage(
    values: Sequence[float] | np.ndarray,
    *,
    threshold: float = DECISIVE_THRESHOLD,
) -> float:
    """Return the first permanent decisive-value crossing as a fraction of game length."""
    value_array = np.abs(_as_float_array(values))
    if value_array.size == 0:
        return 1.0
    decisive = value_array >= float(threshold)
    if not np.any(decisive):
        return 1.0
    suffix_permanent = np.logical_and.accumulate(decisive[::-1])[::-1]
    permanent_indices = np.flatnonzero(suffix_permanent)
    if permanent_indices.size == 0:
        return 1.0
    return float(permanent_indices[0]) / float(value_array.size)


def _turn_best_q(turn: Mapping[str, Any]) -> float:
    q_values = turn.get("q_values")
    if q_values is None:
        return 0.0
    return best_q_value(turn.get("mcts_visits", []), q_values)


def effective_game_length(
    turns: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DECISIVE_THRESHOLD,
) -> float:
    """Return L_eff from the first permanent decisive best-move Q crossing."""
    turn_count = len(turns)
    if turn_count == 0:
        return 0.0
    best_abs_q = np.asarray([abs(_turn_best_q(turn)) for turn in turns], dtype=np.float64)
    decisive = best_abs_q >= float(threshold)
    if not np.any(decisive):
        return float(turn_count)
    suffix_permanent = np.logical_and.accumulate(decisive[::-1])[::-1]
    permanent_indices = np.flatnonzero(suffix_permanent)
    if permanent_indices.size == 0:
        return float(turn_count)
    return float(permanent_indices[0])


def effective_lengths_at(
    turns: Sequence[Mapping[str, Any]], thresholds: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Evaluate the same fixed game at a series of decisive thresholds.

    The minimum absolute best Q from each turn through the end is nondecreasing.
    Its first entry greater than or equal to each threshold is the permanent
    crossing. A missing crossing counts every turn. Ties count as decisive.
    """
    quality = np.fromiter((abs(_turn_best_q(t)) for t in turns), dtype=np.float64)
    if not np.all(np.isfinite(quality)):
        raise ValueError("Invalid best-move value.")
    remaining = np.minimum.accumulate(quality[::-1])[::-1]
    return np.searchsorted(remaining, thresholds, side="left")


def mean_entropy_bits(turns: Sequence[Mapping[str, Any]]) -> float:
    if not turns:
        return 0.0
    return float(np.mean([turn_entropy_bits(turn) for turn in turns]))


def mean_turn_stakes(turns: Sequence[Mapping[str, Any]]) -> float:
    if not turns:
        return 0.0
    return float(np.mean([turn_stakes_for_record(turn) for turn in turns]))


def effective_decision_volume(
    turns: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DECISIVE_THRESHOLD,
) -> float:
    """Return L_eff multiplied by average visit entropy for one game."""
    return effective_game_length(turns, threshold=threshold) * mean_entropy_bits(turns)


def tension(
    turns: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DECISIVE_THRESHOLD,
) -> float:
    """Return L_eff multiplied by average per-turn stakes for one game."""
    return effective_game_length(turns, threshold=threshold) * mean_turn_stakes(turns)


def accumulated_stakes(
    turns: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DECISIVE_THRESHOLD,
) -> float:
    """Compatibility alias for tension."""
    return tension(turns, threshold=threshold)


def _p0_result(game: Mapping[str, Any]) -> int | None:
    winner = game.get("winner")
    if winner in (0, 1):
        return int(winner)
    if "value_for_player_zero" in game:
        value = float(game.get("value_for_player_zero") or 0.0)
        if value > 0.0:
            return 0
        if value < 0.0:
            return 1
    return None


def aggregate_metrics(
    games: Iterable[Mapping[str, Any]],
    *,
    decisive_threshold: float = DECISIVE_THRESHOLD,
    on_game: Callable[[Mapping[str, Any], float, float, int], None] | None = None,
    on_turns: Callable[[Sequence[Mapping[str, Any]], float, float], None] | None = None,
) -> dict[str, float]:
    """Aggregate metrics and optionally emit each record, its axes and effective turns."""
    widths: list[float] = []
    volatilities: list[float] = []
    decisive_percentages: list[float] = []
    effective_lengths: list[float] = []
    decision_volumes: list[float] = []
    entropy_values: list[float] = []
    stake_values: list[float] = []
    tension_values: list[float] = []
    game_count = 0
    p0_wins = 0
    p0_draws = 0
    truncated = 0
    p0_losses = 0

    for game in games:
        game_count += 1
        result = _p0_result(game)
        if game.get("truncated"):
            truncated += 1
        elif result == 0:
            p0_wins += 1
        elif result == 1:
            p0_losses += 1
        else:
            p0_draws += 1

        turns = bushnell_turns(game)
        values = [float(turn["value"]) for turn in turns]
        widths.extend(turn_effective_branching_factor(turn) for turn in turns)
        volatilities.append(value_volatility(values))
        decisive_percentages.append(decisiveness_percentage(values, threshold=decisive_threshold))
        length = effective_game_length(turns, threshold=decisive_threshold)
        entropy = mean_entropy_bits(turns)
        stakes = mean_turn_stakes(turns)
        effective_lengths.append(length)
        decision_volumes.append(length * entropy)
        entropy_values.append(entropy)
        stake_values.append(stakes)
        tension_values.append(length * stakes)
        if on_turns:
            on_turns(turns, entropy, stakes)
        if on_game:
            on_game(game, decision_volumes[-1], tension_values[-1], int(length))

    mean_tension = float(np.mean(tension_values)) if tension_values else 0.0
    outcome_denominator = float(game_count) if game_count else 1.0

    return {
        "Average_Effective_Branching_Factor": float(np.mean(widths)) if widths else 0.0,
        "Average_Value_Volatility": (float(np.mean(volatilities)) if volatilities else 0.0),
        "Average_Decisiveness_Percentage": (
            float(np.mean(decisive_percentages)) if decisive_percentages else 1.0
        ),
        "Mean_Effective_Game_Length": (
            float(np.mean(effective_lengths)) if effective_lengths else 0.0
        ),
        "Mean_Effective_Decision_Volume": (
            float(np.mean(decision_volumes)) if decision_volumes else 0.0
        ),
        "Mean_Shannon_Entropy": float(np.mean(entropy_values)) if entropy_values else 0.0,
        "Mean_Stakes": float(np.mean(stake_values)) if stake_values else 0.0,
        "Mean_Tension": mean_tension,
        "Mean_Accumulated_Stakes": mean_tension,
        "P0_Win_Percentage": 100.0 * float(p0_wins) / outcome_denominator,
        "P0_Draw_Percentage": 100.0 * float(p0_draws) / outcome_denominator,
        "P0_Truncated_Percentage": 100.0 * truncated / outcome_denominator,
        "P0_Loss_Percentage": 100.0 * float(p0_losses) / outcome_denominator,
    }
