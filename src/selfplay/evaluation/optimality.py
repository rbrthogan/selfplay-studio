"""Exhaustive policy checks for small, deterministic, acyclic, zero-sum games."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields, is_dataclass
from itertools import islice
from numbers import Integral
from time import monotonic
from typing import Literal

from selfplay.core.game import Game, StateT


@dataclass(slots=True)
class OptimalityResult:
    """Root scores use player zero's perspective. Entry p fixes the policy as player p."""

    status: Literal["perfect", "imperfect", "inconclusive"] = "inconclusive"
    reason: str | None = None
    states: int = 0
    edges: int = 0
    decisions: int = 0
    checked: int = 0
    mistakes: int = 0
    root_value: float | None = None
    worst_case: tuple[float, float] | None = None
    guarantees: tuple[bool, bool] | None = None
    counterexample: dict | None = None


class _IncompleteError(Exception):
    pass


@dataclass(slots=True)
class _Node:
    value: float
    height: int
    worst: tuple[float, float]


def _state_bytes(state):
    """Charge direct fields in ordinary immutable states without walking shared history."""
    size = sys.getsizeof(state)
    if is_dataclass(state):
        for field in fields(state):
            value = getattr(state, field.name)
            size += sys.getsizeof(value)
            if isinstance(value, tuple):
                size += 32 * len(value)
    return size


def verify_policy(
    game: Game[StateT],
    choose: Callable[[tuple[StateT, ...]], Iterable[int]],
    *,
    max_states: int = 25_000,
    max_edges: int = 100_000,
    max_depth: int = 64,
    max_bytes: int = 64 * 1024**2,
    seconds: float = 5.0,
    batch_size: int = 256,
) -> OptimalityResult:
    """Test a fixed deterministic policy at every decision reachable by *any* play.

    The rules must have a single fixed start and immutable, hashable full states.
    Equality must preserve the rules, history and policy inputs. The caller must
    disable sampling and noise. Give one native action per state, independent of
    batch composition. Any action tied for the minimax value is optimal.

    Checks are cooperative between rule and inference calls. Unfinished work never
    certifies a policy. A root guarantee alone allows mistakes off the policy's path.
    Counterexample scores are from the decision maker's perspective.

    max_bytes estimates the retained graph, including each game's state estimate
    (e.g. private JSON and extra planes). Model, rule caches and temporary allocations
    are separate. Games retaining nested histories can define _search_state_bytes.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be finite and nonnegative")
    limits = max_states, max_edges, max_depth, max_bytes, batch_size
    if any(type(n) is not int or n < 0 for n in limits):
        raise ValueError("Counts must be nonnegative integers")
    if not batch_size:
        raise ValueError("batch_size must be positive")

    deadline = monotonic() + seconds
    result = OptimalityResult()
    memo: dict[StateT, _Node | None] = {}
    decisions: list[tuple[StateT, tuple[int, ...], int, dict[int, _Node]]] = []
    estimate = getattr(game, "_search_state_bytes", _state_bytes)
    remaining = max_bytes

    def charge(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise _IncompleteError("memory_limit")

    def check_time():
        if monotonic() >= deadline:
            raise _IncompleteError("time_limit")

    def visit(state: StateT, path: tuple[int, ...]) -> _Node:
        check_time()
        if len(path) > max_depth:
            raise _IncompleteError("depth_limit")
        if state in memo:
            cached = memo[state]
            if cached is None:
                raise _IncompleteError("cycle")
            if len(path) + cached.height > max_depth:
                raise _IncompleteError("depth_limit")
            return cached
        if result.states >= max_states:
            raise _IncompleteError("state_limit")
        # Node, memo and decision entries, child dictionary and action path.
        charge(1536 + 8 * len(path) + max(0, int(estimate(state))))
        result.states += 1
        memo[state] = None  # An unfinished ancestor indicates a cycle.
        if game.is_terminal(state):
            value = float(game.terminal_value(state, 0))
            if not math.isfinite(value) or game.terminal_value(state, 1) != -value:
                raise _IncompleteError("invalid_payoff")
            height = 0
        else:
            player = game.current_player(state)
            if player not in (0, 1):
                raise _IncompleteError("invalid_player")
            children = {}
            for action in game.legal_actions(state):
                if result.edges >= max_edges:
                    raise _IncompleteError("edge_limit")
                if not isinstance(action, Integral) or isinstance(action, bool):
                    raise _IncompleteError("invalid_action")
                action = int(action)
                if not 0 <= action < game.action_size or action in children:
                    raise _IncompleteError("invalid_action")
                charge(160)  # Native action, child reference and dictionary capacity.
                result.edges += 1
                child = game.next_state_unchecked(state, action)
                if child != game.next_state_unchecked(state, action):
                    raise _IncompleteError("variable_transition")
                children[action] = visit(child, (*path, action))
            if not children:
                raise _IncompleteError("no_legal_action")
            best = max if player == 0 else min
            value = best(child.value for child in children.values())
            height = 1 + max(child.height for child in children.values())
            # Postorder makes child guarantees available when processing a decision.
            decisions.append((state, path, player, children))
            result.decisions += 1
        node = _Node(value, height, (value, value))
        memo[state] = node
        return node

    try:
        check_time()
        start = game.initial_state()
        if type(game).seeded_initial_state is not Game.seeded_initial_state or (
            start != game.initial_state()
        ):
            raise _IncompleteError("variable_start")
        root = visit(start, ())
        if not decisions:
            raise _IncompleteError("no_decisions")
        result.root_value = root.value
        for offset in range(0, len(decisions), batch_size):
            check_time()
            batch = decisions[offset : offset + batch_size]
            actions = list(islice(choose(tuple(row[0] for row in batch)), len(batch) + 1))
            if len(actions) != len(batch):
                raise _IncompleteError("policy_count")
            for (state, path, player, children), action in zip(batch, actions, strict=True):
                if not isinstance(action, Integral) or isinstance(action, bool):
                    raise _IncompleteError("policy_action")
                if action not in children:
                    raise _IncompleteError("illegal_policy_action")
                node = memo[state]
                assert node is not None
                chosen = children[action]
                # Each opponent chooses their best reply at every decision, including
                # successive moves by the same player (e.g. a second jump).
                node.worst = (
                    chosen.worst[0] if player == 0 else min(c.worst[0] for c in children.values()),
                    chosen.worst[1] if player == 1 else max(c.worst[1] for c in children.values()),
                )
                result.checked += 1
                if chosen.value != node.value:
                    result.mistakes += 1
                    if not result.counterexample or len(path) < len(result.counterexample["moves"]):
                        sign = 1 if player == 0 else -1
                        result.counterexample = dict(
                            moves=path,
                            player=player,
                            action=int(action),
                            optimal_actions=tuple(
                                a for a, child in children.items() if child.value == node.value
                            ),
                            action_value=sign * chosen.value,
                            optimal_value=sign * node.value,
                        )
        check_time()
        result.worst_case = root.worst
        result.guarantees = (root.worst[0] == root.value, root.worst[1] == root.value)
        result.status = "imperfect" if result.mistakes else "perfect"
    except _IncompleteError as exc:
        result.reason = str(exc)
    except RecursionError:
        result.reason = "depth_limit"
    except (TypeError, ValueError, NotImplementedError):
        result.reason = "unsupported_rules_or_policy"
    finally:
        # Release the graph immediately, even while the recursive closure awaits GC.
        decisions.clear()
        memo.clear()
    return result
