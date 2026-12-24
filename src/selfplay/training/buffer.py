from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from selfplay.core.types import TrainingExample

_MAX_PENDING_BYTES = 32 * 1024**2
_COMPACT_MASK_MIN_ACTIONS = 512


def _replay_example(example: TrainingExample) -> TrainingExample:
    """Keep wide binary masks in one byte per action after canonicalization."""
    mask = example.action_mask
    if (
        type(mask) is not np.ndarray
        or mask.size < _COMPACT_MASK_MIN_ACTIONS
        or mask.ndim != 1
        or mask.dtype != np.float32
    ):
        return example
    # Check every bit, including the sign of zero. Temporary arrays only span
    # this example. Both training backends already build float32 batches.
    compact = mask.astype(np.bool_)
    if compact.astype(np.float32).tobytes() != mask.tobytes():
        return example
    # The caller can still fingerprint the original self-play result.
    return replace(example, action_mask=compact)


@dataclass(slots=True)
class ReplayBatch:
    states: torch.Tensor
    policy_targets: torch.Tensor
    value_targets: torch.Tensor
    action_masks: torch.Tensor
    outcome_counts: dict[str, int]
    game_count: int = 0


@dataclass(slots=True, frozen=True)
class ReplayGame:
    game_id: int
    policy_version: int
    completed_at: float
    example_count: int
    move_count: int
    outcome_kind: str
    examples: tuple[TrainingExample, ...]


@dataclass(slots=True, frozen=True)
class ReplayReserve:
    """Budget kept in circulation between updates of a continuous learner."""

    games: int
    draws_per_game: int

    @classmethod
    def for_iteration(cls, config, window: int) -> ReplayReserve | None:
        play, train = config.self_play, config.training
        passes = train.max_replay_passes_per_game
        if passes <= 0:
            return None
        # One tier-sized group of games at the probe's average length. Count
        # at most this many draws per game so one long game cannot fill it.
        games = play.games_per_iteration
        capacity = play.replay_buffer_size
        draws = max(train.batch_size, math.ceil(capacity * passes / (window * games)))
        # Leave space for a batch and for eviction of a whole game. A custom
        # game's move limit can be much larger than its average length.
        width = max(play.max_moves_per_game, math.ceil(draws / passes))
        games = min(games, capacity // width - 2)
        return cls(games, draws) if games > 0 else None


class ReplayBuffer:
    def __init__(self, capacity: int, max_replay_passes_per_game: float = 0.0) -> None:
        self.capacity = capacity
        self.max_replay_passes_per_game = float(max_replay_passes_per_game)
        self._games: deque[ReplayGame] = deque()
        self._example_count = 0
        self._next_game_id = 1
        self._version = 0
        self._lock = threading.RLock()
        self._remaining_sample_budget_by_game: dict[int, int] = {}
        self._storage_view_cache: tuple[int, tuple[TrainingExample, ...]] | None = None
        self._outcome_kinds_cache: tuple[int, tuple[str, ...]] | None = None
        self._outcome_counts_cache: tuple[int, dict[str, int]] | None = None
        self._sampling_probability_cache: dict[
            tuple[int, tuple[tuple[str, float], ...]],
            np.ndarray | None,
        ] = {}

    def __len__(self) -> int:
        with self._lock:
            return self._example_count

    def game_count(self) -> int:
        with self._lock:
            return len(self._games)

    def next_game_id(self) -> int:
        with self._lock:
            return self._next_game_id

    def replay_metadata(self) -> dict[str, float]:
        with self._lock:
            policy_versions = [game.policy_version for game in self._games]
            return {
                "replay_game_count": float(len(self._games)),
                "replay_example_count": float(self._example_count),
                "oldest_policy_version_in_replay": float(min(policy_versions, default=0)),
                "newest_policy_version_in_replay": float(max(policy_versions, default=0)),
                "replay_remaining_sample_budget": float(self._remaining_sample_budget_locked()),
                "replay_budgeted_game_count": float(self._budgeted_game_count_locked()),
            }

    def games(self) -> tuple[ReplayGame, ...]:
        with self._lock:
            return tuple(self._games)

    def extend(self, examples: Iterable[TrainingExample]) -> None:
        new_examples = tuple(examples)
        if not new_examples:
            return
        outcome_kind = self._outcome_kind(new_examples[-1])
        policy_version = int(new_examples[-1].metadata.get("policy_version", 0))
        self.extend_games(
            [
                ReplayGame(
                    game_id=0,
                    policy_version=policy_version,
                    completed_at=float(new_examples[-1].metadata.get("completed_at", time.time())),
                    example_count=len(new_examples),
                    move_count=int(new_examples[-1].metadata.get("move_count", len(new_examples))),
                    outcome_kind=outcome_kind,
                    examples=new_examples,
                )
            ]
        )

    def extend_games(self, games: Iterable[ReplayGame]) -> None:
        normalized_games = [self._normalize_game(game) for game in games]
        if not normalized_games:
            return
        with self._lock:
            for game in normalized_games:
                self._games.append(game)
                self._example_count += game.example_count
                self._next_game_id = max(self._next_game_id, game.game_id + 1)
                initial_budget = self._initial_sample_budget(game)
                if initial_budget is not None:
                    self._remaining_sample_budget_by_game[game.game_id] = initial_budget
            self._evict_games_locked()
            self._mark_dirty_locked()

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "capacity": self.capacity,
                "max_replay_passes_per_game": self.max_replay_passes_per_game,
                "next_game_id": self._next_game_id,
                "games": [
                    self._serialize_game(
                        game, self._remaining_sample_budget_by_game.get(game.game_id)
                    )
                    for game in self._games
                ],
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        games_payload = state.get("games")
        if isinstance(games_payload, list):
            self.max_replay_passes_per_game = float(
                state.get("max_replay_passes_per_game", self.max_replay_passes_per_game)
            )
            deserialized = [self._deserialize_game(payload) for payload in games_payload]
            games = [game for game, _ in deserialized]
            remaining_budget = {
                game.game_id: budget
                for game, budget in deserialized
                if budget is not None and budget > 0
            }
            next_game_id = int(state.get("next_game_id", 1))
        else:
            examples = tuple(map(_replay_example, state.get("examples", [])))
            games = []
            remaining_budget: dict[int, int] = {}
            if examples:
                game = ReplayGame(
                    game_id=1,
                    policy_version=0,
                    completed_at=time.time(),
                    example_count=len(examples),
                    move_count=len(examples),
                    outcome_kind=self._outcome_kind(examples[-1]),
                    examples=examples,
                )
                games = [game]
                initial_budget = self._initial_sample_budget(game)
                if initial_budget is not None:
                    remaining_budget[game.game_id] = initial_budget
            next_game_id = 2 if games else 1
        with self._lock:
            self._games = deque()
            self._example_count = 0
            self._remaining_sample_budget_by_game = {}
            for game in games:
                self._games.append(game)
                self._example_count += game.example_count
                budget = remaining_budget.get(game.game_id)
                if budget is None:
                    budget = self._initial_sample_budget(game)
                if budget is not None and budget > 0:
                    self._remaining_sample_budget_by_game[game.game_id] = int(budget)
            self._evict_games_locked()
            self._next_game_id = max(
                next_game_id, max((game.game_id for game in self._games), default=0) + 1
            )
            self._mark_dirty_locked()

    def sample_examples(
        self,
        count: int,
        rng: np.random.Generator,
        sampling_weights: dict[str, float] | None = None,
    ) -> list[TrainingExample]:
        if self.max_replay_passes_per_game > 0.0:
            with self._lock:
                return self._sample_examples_budgeted_locked(count, rng, sampling_weights)
        storage_view = self._storage_view()
        if not storage_view:
            raise ValueError("Cannot sample from an empty replay buffer.")
        storage_count = len(storage_view)
        replace = storage_count < count
        probabilities = self._sampling_probabilities(sampling_weights)
        indices = rng.choice(storage_count, size=count, replace=replace, p=probabilities)
        return [storage_view[int(index)] for index in indices]

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        sampling_weights: dict[str, float] | None = None,
        *,
        pending_sources: list[torch.Tensor] | None = None,
    ) -> ReplayBatch:
        examples = self.sample_examples(batch_size, rng, sampling_weights=sampling_weights)

        if not examples:
            raise ValueError("A training batch must contain at least one example.")
        states = np.asarray([example.state_tensor for example in examples], dtype=np.float32)
        policies = np.asarray([example.policy_target for example in examples], dtype=np.float32)
        values = np.asarray([example.value_target for example in examples], dtype=np.float32)
        masks = np.asarray([example.action_mask for example in examples], dtype=np.float32)
        arrays = (states, policies, values, masks)
        if torch.device(device).type == "cpu":
            tensors = tuple(map(torch.from_numpy, arrays))
        else:
            tensors = self._transfer_batch(arrays, device, pending_sources)
        ids = {e.metadata.get("game_id") for e in examples}
        return ReplayBatch(
            *tensors,
            outcome_counts=self.count_outcomes(examples),
            game_count=0 if None in ids else len(ids),
        )

    @staticmethod
    def _transfer_batch(
        arrays: tuple[np.ndarray, ...],
        device: torch.device,
        pending_sources: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        # A single host-to-device copy instead of four synchronization points.
        # Each field keeps its original order, dtype and contiguous strides.
        flat = np.concatenate([a.reshape(-1) for a in arrays])
        source = torch.from_numpy(flat)
        # One iteration uses fixed shapes. Keep its immutable inputs alive until
        # the final loss readback, or do a blocking copy when the next batch
        # would exceed our host staging budget. Standalone callers stay blocking.
        enqueue = (
            pending_sources is not None
            and (len(pending_sources) + 1) * flat.nbytes <= _MAX_PENDING_BYTES
        )
        packed = source.to(device, non_blocking=enqueue)
        if pending_sources is not None:
            if enqueue:
                pending_sources.append(source)
            else:
                pending_sources.clear()
        parts = packed.split([a.size for a in arrays])
        return tuple(part.view(a.shape) for part, a in zip(parts, arrays, strict=True))

    def outcome_statistics(self) -> dict[str, int]:
        with self._lock:
            cached = self._outcome_counts_cache
            if cached is not None and cached[0] == self._version:
                return dict(cached[1])
            counts = self.count_outcomes(self._storage_view_locked())
            self._outcome_counts_cache = (self._version, counts)
            return dict(counts)

    def remaining_sample_budget(
        self,
        sampling_weights: dict[str, float] | None = None,
        *,
        reserve: ReplayReserve | None = None,
    ) -> float:
        with self._lock:
            if reserve is None or self.max_replay_passes_per_game <= 0:
                return float(self._remaining_sample_budget_locked(sampling_weights))
            # Each sampled position can reduce this sum by at most one.
            # Even the last batch therefore starts with more than the
            # reserved number of eligible games, regardless of draw order.
            weights = self._sampling_weight_lookup(sampling_weights)
            budgets = self._remaining_sample_budget_by_game
            cap = reserve.draws_per_game
            available = sum(
                min(cap, budgets.get(game.game_id, 0))
                for game in self._games
                if weights.get(game.outcome_kind, 1.0) > 0
            )
            return float(max(0, available - reserve.games * cap))

    @classmethod
    def count_outcomes(cls, examples: Iterable[TrainingExample]) -> dict[str, int]:
        counts = {"decisive": 0, "draw": 0, "truncated": 0}
        for example in examples:
            counts[cls._outcome_kind(example)] += 1
        return counts

    def _sampling_probabilities(
        self,
        sampling_weights: dict[str, float] | None,
    ) -> np.ndarray | None:
        if self.max_replay_passes_per_game > 0.0:
            return None
        if not sampling_weights:
            return None
        normalized_weights = tuple(
            (
                outcome,
                max(0.0, float(sampling_weights.get(outcome, 1.0))),
            )
            for outcome in ("decisive", "draw", "truncated")
        )
        with self._lock:
            cache_key = (self._version, normalized_weights)
            if cache_key in self._sampling_probability_cache:
                return self._sampling_probability_cache[cache_key]
            weight_lookup = dict(normalized_weights)
            weights = np.asarray(
                [weight_lookup[kind] for kind in self._outcome_kinds_locked()],
                dtype=np.float64,
            )
            total = float(weights.sum())
            if total <= 0:
                self._sampling_probability_cache[cache_key] = None
                return None
            probabilities = weights / total
            self._sampling_probability_cache[cache_key] = probabilities
            return probabilities

    def _storage_view(self) -> tuple[TrainingExample, ...]:
        with self._lock:
            return self._storage_view_locked()

    def _storage_view_locked(self) -> tuple[TrainingExample, ...]:
        cached = self._storage_view_cache
        if cached is not None and cached[0] == self._version:
            return cached[1]
        storage_view = tuple(example for game in self._games for example in game.examples)
        self._storage_view_cache = (self._version, storage_view)
        return storage_view

    def _outcome_kinds_locked(self) -> tuple[str, ...]:
        cached = self._outcome_kinds_cache
        if cached is not None and cached[0] == self._version:
            return cached[1]
        kinds = tuple(self._outcome_kind(example) for example in self._storage_view_locked())
        self._outcome_kinds_cache = (self._version, kinds)
        return kinds

    def _normalize_game(self, game: ReplayGame) -> ReplayGame:
        examples = tuple(map(_replay_example, game.examples))
        if not examples:
            return game
        game_id = int(game.game_id)
        if game_id <= 0:
            with self._lock:
                game_id = self._next_game_id
                self._next_game_id += 1
        return ReplayGame(
            game_id=game_id,
            policy_version=int(game.policy_version),
            completed_at=float(game.completed_at),
            example_count=len(examples),
            move_count=int(game.move_count),
            outcome_kind=str(game.outcome_kind or self._outcome_kind(examples[-1])),
            examples=examples,
        )

    def _evict_games_locked(self) -> None:
        while self._example_count > self.capacity and self._games:
            evicted = self._games.popleft()
            self._example_count = max(0, self._example_count - evicted.example_count)
            self._remaining_sample_budget_by_game.pop(evicted.game_id, None)

    def _initial_sample_budget(self, game: ReplayGame) -> int | None:
        if self.max_replay_passes_per_game <= 0.0:
            return None
        return max(1, math.ceil(float(game.example_count) * self.max_replay_passes_per_game))

    def _sampling_weight_lookup(
        self,
        sampling_weights: dict[str, float] | None,
    ) -> dict[str, float]:
        if not sampling_weights:
            return {
                "decisive": 1.0,
                "draw": 1.0,
                "truncated": 1.0,
            }
        return {
            outcome: max(0.0, float(sampling_weights.get(outcome, 1.0)))
            for outcome in ("decisive", "draw", "truncated")
        }

    def _remaining_sample_budget_locked(
        self,
        sampling_weights: dict[str, float] | None = None,
    ) -> int:
        if self.max_replay_passes_per_game <= 0.0:
            return len(self)
        weight_lookup = self._sampling_weight_lookup(sampling_weights)
        budgets = self._remaining_sample_budget_by_game
        if all(value > 0 for value in weight_lookup.values()):
            return sum(budgets.values())
        return sum(
            budgets.get(game.game_id, 0)
            for game in self._games
            if weight_lookup.get(game.outcome_kind, 1.0) > 0.0
        )

    def _budgeted_game_count_locked(self) -> int:
        if self.max_replay_passes_per_game <= 0.0:
            return len(self._games)
        return len(self._remaining_sample_budget_by_game)

    def _drop_exhausted_games_locked(self, exhausted_game_ids: set[int]) -> None:
        if not exhausted_game_ids:
            return
        kept_games = [game for game in self._games if game.game_id not in exhausted_game_ids]
        self._games = deque(kept_games)
        self._example_count = sum(game.example_count for game in kept_games)
        for game_id in exhausted_game_ids:
            self._remaining_sample_budget_by_game.pop(game_id, None)
        self._mark_dirty_locked()

    def _sample_examples_budgeted_locked(
        self,
        count: int,
        rng: np.random.Generator,
        sampling_weights: dict[str, float] | None,
    ) -> list[TrainingExample]:
        if not self._games:
            raise ValueError("Cannot sample from an empty replay buffer.")
        weight_lookup = self._sampling_weight_lookup(sampling_weights)
        # Each remaining replay draw has the weight of its game's outcome.
        # Sample the weight class first, then uniformly draw distinct budget
        # positions within each class. This is the same sequential distribution
        # as updating every game's weight after every draw, without O(B * G)
        # probability arrays. Individual examples are still drawn with replacement.
        budgets = self._remaining_sample_budget_by_game
        groups: dict[float, list[ReplayGame]] = {}
        for game in self._games:
            weight = weight_lookup.get(game.outcome_kind, 1.0)
            if weight > 0 and budgets.get(game.game_id, 0):
                groups.setdefault(weight, []).append(game)
        if not groups:
            raise ValueError("Cannot sample from a replay buffer with no remaining sample budget.")
        cumulative = [
            np.cumsum([budgets[game.game_id] for game in games], dtype=np.int64)
            for games in groups.values()
        ]
        remaining = [int(values[-1]) for values in cumulative]
        if sum(remaining) < count:
            raise ValueError("Replay buffer does not have enough remaining sample budget.")

        if len(groups) == 1:
            slots = [range(count)]
        else:
            slots = [[] for _ in groups]
            weights = list(groups)
            for slot, uniform in enumerate(rng.random(count).tolist()):
                masses = [n * w for n, w in zip(remaining, weights, strict=True)]
                target = uniform * sum(masses)
                for index in range(len(masses)):
                    mass = masses[index]
                    if target < mass:
                        break
                    target -= mass
                remaining[index] -= 1
                slots[index].append(slot)

        samples = [self._games[0].examples[0]] * count
        exhausted_game_ids = set()
        for games, boundaries, selected in zip(groups.values(), cumulative, slots, strict=True):
            if not selected:
                continue
            draws = rng.choice(boundaries[-1], size=len(selected), replace=False)
            indices = np.searchsorted(boundaries, draws, side="right").tolist()
            positions = rng.integers([games[index].example_count for index in indices]).tolist()
            for slot, index, position in zip(selected, indices, positions, strict=True):
                game = games[index]
                samples[slot] = game.examples[position]
                budgets[game.game_id] -= 1
                if budgets[game.game_id] == 0:
                    exhausted_game_ids.add(game.game_id)
        self._drop_exhausted_games_locked(exhausted_game_ids)
        return samples

    def _mark_dirty_locked(self) -> None:
        self._version += 1
        self._storage_view_cache = None
        self._outcome_kinds_cache = None
        self._outcome_counts_cache = None
        self._sampling_probability_cache.clear()

    @classmethod
    def _serialize_game(
        cls, game: ReplayGame, remaining_sample_budget: int | None = None
    ) -> dict[str, Any]:
        payload = {
            "game_id": game.game_id,
            "policy_version": game.policy_version,
            "completed_at": game.completed_at,
            "example_count": game.example_count,
            "move_count": game.move_count,
            "outcome_kind": game.outcome_kind,
            "examples": list(game.examples),
        }
        if remaining_sample_budget is not None:
            payload["remaining_sample_budget"] = int(remaining_sample_budget)
        return payload

    @classmethod
    def _deserialize_game(cls, payload: dict[str, Any]) -> tuple[ReplayGame, int | None]:
        examples = tuple(map(_replay_example, payload.get("examples", [])))
        game = ReplayGame(
            game_id=int(payload.get("game_id", 0)),
            policy_version=int(payload.get("policy_version", 0)),
            completed_at=float(payload.get("completed_at", time.time())),
            example_count=int(payload.get("example_count", len(examples))),
            move_count=int(payload.get("move_count", len(examples))),
            outcome_kind=str(
                payload.get("outcome_kind", cls._outcome_kind(examples[-1]) if examples else "draw")
            ),
            examples=examples,
        )
        remaining_sample_budget = payload.get("remaining_sample_budget")
        if remaining_sample_budget is None:
            return game, None
        return game, max(0, int(remaining_sample_budget))

    @staticmethod
    def _outcome_kind(example: TrainingExample) -> str:
        metadata = example.metadata
        if metadata.get("truncated"):
            return "truncated"
        default = "decisive" if example.value_target != 0 else "draw"
        return str(metadata.get("outcome_kind", default))
