from __future__ import annotations

import threading
import time

import numpy as np
import torch

from selfplay.core.types import TrainingExample
from selfplay.training.buffer import ReplayBuffer, ReplayGame


def make_example(
    value_target: float,
    outcome_kind: str,
    truncated: bool = False,
) -> TrainingExample:
    return TrainingExample(
        state_tensor=np.zeros((2, 2, 2), dtype=np.float32),
        policy_target=np.asarray([1.0, 0.0], dtype=np.float32),
        value_target=value_target,
        player=0,
        action_mask=np.asarray([1.0, 1.0], dtype=np.float32),
        metadata={"outcome_kind": outcome_kind, "truncated": truncated},
    )


def make_game(game_id: int, count: int, *, outcome_kind: str = "draw") -> ReplayGame:
    examples = tuple(
        make_example(0.0 if outcome_kind != "decisive" else 1.0, outcome_kind) for _ in range(count)
    )
    return ReplayGame(
        game_id=game_id,
        policy_version=game_id,
        completed_at=time.time(),
        example_count=len(examples),
        move_count=len(examples),
        outcome_kind=outcome_kind,
        examples=examples,
    )


def test_replay_buffer_outcome_statistics() -> None:
    buffer = ReplayBuffer(capacity=16)
    buffer.extend(
        [
            make_example(1.0, "decisive"),
            make_example(0.0, "draw"),
            make_example(0.0, "truncated", truncated=True),
        ]
    )

    assert buffer.outcome_statistics() == {"decisive": 1, "draw": 1, "truncated": 1}


def test_outcome_weighted_sampling_can_exclude_draws_and_truncations() -> None:
    buffer = ReplayBuffer(capacity=16)
    buffer.extend(
        [
            make_example(1.0, "decisive"),
            make_example(-1.0, "decisive"),
            make_example(0.0, "draw"),
            make_example(0.0, "truncated", truncated=True),
        ]
    )

    rng = np.random.default_rng(7)
    examples = buffer.sample_examples(
        16,
        rng,
        sampling_weights={"decisive": 1.0, "draw": 0.0, "truncated": 0.0},
    )

    assert all(example.metadata["outcome_kind"] == "decisive" for example in examples)


def test_weighted_sample_batch_shapes() -> None:
    buffer = ReplayBuffer(capacity=16)
    buffer.extend(
        [
            make_example(1.0, "decisive"),
            make_example(0.0, "draw"),
            make_example(0.0, "truncated", truncated=True),
        ]
    )

    batch = buffer.sample_batch(
        4,
        np.random.default_rng(3),
        torch.device("cpu"),
        sampling_weights={"decisive": 1.0, "draw": 0.5, "truncated": 0.25},
    )

    assert tuple(batch.states.shape) == (4, 2, 2, 2)
    assert tuple(batch.policy_targets.shape) == (4, 2)
    assert tuple(batch.value_targets.shape) == (4,)
    assert tuple(batch.action_masks.shape) == (4, 2)
    assert sum(batch.outcome_counts.values()) == 4
    assert set(batch.outcome_counts) == {"decisive", "draw", "truncated"}


def test_sampling_probability_cache_reuses_distribution_until_buffer_changes() -> None:
    buffer = ReplayBuffer(capacity=16)
    buffer.extend(
        [
            make_example(1.0, "decisive"),
            make_example(0.0, "draw"),
        ]
    )
    sampling_weights = {"decisive": 1.0, "draw": 0.5, "truncated": 0.25}

    first = buffer._sampling_probabilities(sampling_weights)
    second = buffer._sampling_probabilities(sampling_weights)

    assert first is second

    buffer.extend([make_example(0.0, "truncated", truncated=True)])

    refreshed = buffer._sampling_probabilities(sampling_weights)
    assert refreshed is not first
    assert refreshed is buffer._sampling_probabilities(sampling_weights)


def test_sampling_probability_cache_invalidates_on_load_state_dict() -> None:
    buffer = ReplayBuffer(capacity=16)
    buffer.extend(
        [
            make_example(1.0, "decisive"),
            make_example(0.0, "draw"),
        ]
    )
    sampling_weights = {"decisive": 1.0, "draw": 0.5, "truncated": 0.25}
    cached = buffer._sampling_probabilities(sampling_weights)

    buffer.load_state_dict(
        {
            "examples": [
                make_example(1.0, "decisive"),
                make_example(-1.0, "decisive"),
                make_example(0.0, "truncated", truncated=True),
            ]
        }
    )

    refreshed = buffer._sampling_probabilities(sampling_weights)
    assert refreshed is not cached
    assert refreshed is buffer._sampling_probabilities(sampling_weights)


def test_extend_games_evicts_oldest_whole_games() -> None:
    buffer = ReplayBuffer(capacity=3)
    buffer.extend_games([make_game(1, 2), make_game(2, 2)])

    assert len(buffer) == 2
    assert buffer.game_count() == 1
    assert [game.game_id for game in buffer.games()] == [2]


def test_replay_buffer_supports_concurrent_extend_and_sample() -> None:
    buffer = ReplayBuffer(capacity=64)
    buffer.extend_games([make_game(1, 2)])
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for game_id in range(2, 20):
                buffer.extend_games([make_game(game_id, 2)])
                time.sleep(0.001)
        except BaseException as exc:  # pragma: no cover - diagnostic path
            errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        rng = np.random.default_rng(11)
        while thread.is_alive():
            batch = buffer.sample_batch(4, rng, torch.device("cpu"))
            assert tuple(batch.states.shape) == (4, 2, 2, 2)
    finally:
        thread.join()

    assert not errors
    assert buffer.game_count() >= 1


def test_budgeted_sampling_drops_games_after_sample_budget_is_exhausted() -> None:
    buffer = ReplayBuffer(capacity=16, max_replay_passes_per_game=1.0)
    buffer.extend_games([make_game(1, 3)])

    assert buffer.remaining_sample_budget() == 3.0

    first = buffer.sample_examples(2, np.random.default_rng(5))
    assert len(first) == 2
    assert buffer.remaining_sample_budget() == 1.0
    assert buffer.game_count() == 1

    second = buffer.sample_examples(1, np.random.default_rng(7))
    assert len(second) == 1
    assert buffer.remaining_sample_budget() == 0.0
    assert buffer.game_count() == 0
    assert len(buffer) == 0


def test_budgeted_sampling_state_dict_preserves_remaining_budget() -> None:
    source = ReplayBuffer(capacity=16, max_replay_passes_per_game=2.0)
    source.extend_games([make_game(1, 2)])
    source.sample_examples(1, np.random.default_rng(3))

    restored = ReplayBuffer(capacity=16, max_replay_passes_per_game=0.0)
    restored.load_state_dict(source.state_dict())

    assert restored.max_replay_passes_per_game == 2.0
    assert restored.remaining_sample_budget() == source.remaining_sample_budget()
    assert restored.game_count() == source.game_count()
    assert len(restored) == len(source)


def test_weighted_budget_respects_disabled_outcomes_and_draws_without_overspending():
    import pytest

    buffer = ReplayBuffer(capacity=300, max_replay_passes_per_game=1.5)
    buffer.extend_games(
        [
            make_game(1, 21, outcome_kind="decisive"),
            make_game(2, 15, outcome_kind="draw"),
            make_game(3, 5, outcome_kind="truncated"),
        ]
    )
    rng = np.random.default_rng(42)
    weights = {"decisive": 1.0, "draw": 0.25, "truncated": 0.0}
    assert buffer.remaining_sample_budget(weights) == 55
    assert buffer.remaining_sample_budget() == 63
    with pytest.raises(ValueError, match="enough"):
        buffer.sample_examples(56, rng, weights)
    assert buffer.remaining_sample_budget() == 63
    samples = buffer.sample_examples(55, rng, weights)
    assert buffer.count_outcomes(samples) == {"decisive": 32, "draw": 23, "truncated": 0}
    assert buffer.remaining_sample_budget(weights) == 0
    assert buffer.remaining_sample_budget() == 8
    assert [game.game_id for game in buffer.games()] == [3]
    assert len(buffer.sample_examples(8, rng)) == 8
    assert len(buffer) == 0


def test_replay_weights_apply_per_remaining_draw_not_per_game():
    buffer = ReplayBuffer(capacity=1500, max_replay_passes_per_game=400)
    buffer.extend_games(
        [
            make_game(1, 200, outcome_kind="decisive"),
            make_game(2, 400, outcome_kind="draw"),
            make_game(3, 800, outcome_kind="truncated"),
        ]
    )
    # The outcome weights exactly compensate for different game lengths.
    weights = {"decisive": 1.0, "draw": 0.5, "truncated": 0.25}
    samples = buffer.sample_examples(9000, np.random.default_rng(1024), weights)
    for count in buffer.count_outcomes(samples).values():
        assert abs(count - 3000) < 200
    assert buffer.remaining_sample_budget() == 1400 * 400 - 9000


def test_replay_state_restores_identical_next_batch_even_after_partial_exhaustion():
    buffer = ReplayBuffer(capacity=300, max_replay_passes_per_game=2)
    for i in range(1, 19):
        kind = ("decisive", "truncated", "draw")[i % 3]
        game = make_game(i, i, outcome_kind=kind)
        for index, example in enumerate(game.examples):
            example.metadata["id"] = (i, index)
        buffer.extend_games([game])
    weights = {"decisive": 1, "truncated": 0.02, "draw": 0.5}
    buffer.sample_examples(205, np.random.default_rng(567), weights)
    restored = ReplayBuffer(capacity=300)
    restored.load_state_dict(buffer.state_dict())
    for size in (1, 64, 72):
        batches = [
            b.sample_examples(size, np.random.default_rng(size), weights)
            for b in (buffer, restored)
        ]
        assert [x.metadata["id"] for x in batches[0]] == [x.metadata["id"] for x in batches[1]]
    assert restored.remaining_sample_budget() == buffer.remaining_sample_budget() == 0


def test_replay_batch_preserves_sample_order_budget_and_packed_layout() -> None:
    games = [
        make_game(i, i + 1, outcome_kind=kind)
        for i, kind in enumerate(("decisive", "draw", "truncated"), 1)
    ]
    for game in games:
        for i, example in enumerate(game.examples):
            example.state_tensor.fill(10 * game.game_id + i)
            example.policy_target[:] = [i / 4, 1 - i / 4]
            example.action_mask[:] = [1, i % 2]

    first = ReplayBuffer(capacity=16, max_replay_passes_per_game=4)
    first.extend_games(games)
    second = ReplayBuffer(capacity=16, max_replay_passes_per_game=4)
    second.load_state_dict(first.state_dict())
    a, b = np.random.default_rng(42), np.random.default_rng(42)
    weights = {"decisive": 1.0, "draw": 0.5, "truncated": 0.1}
    cpu = torch.device("cpu")
    for _ in range(3):
        examples = first.sample_examples(12, a, sampling_weights=weights)
        batch = second.sample_batch(12, b, cpu, sampling_weights=weights)
        arrays = tuple(
            np.stack([getattr(ex, key) for ex in examples], dtype=np.float32)
            for key in ("state_tensor", "policy_target", "value_target", "action_mask")
        )
        packed = second._transfer_batch(arrays, cpu)
        assert len({tensor.untyped_storage().data_ptr() for tensor in packed}) == 1
        targets = batch.states, batch.policy_targets, batch.value_targets, batch.action_masks
        for array, original, view in zip(arrays, targets, packed, strict=True):
            assert view.is_contiguous()
            assert view.dtype == original.dtype == torch.float32
            assert torch.equal(view, original)
            assert torch.equal(view, torch.from_numpy(array))
        assert first.count_outcomes(examples) == batch.outcome_counts
        assert first.replay_metadata() == second.replay_metadata()
        assert a.bit_generator.state == b.bit_generator.state


def test_packed_transfers_bound_retained_host_sources(monkeypatch) -> None:
    arrays = tuple(np.arange(n, dtype=np.float32) for n in (16, 8, 4, 8))
    batch_bytes = sum(array.nbytes for array in arrays)
    monkeypatch.setattr("selfplay.training.buffer._MAX_PENDING_BYTES", 2 * batch_bytes)
    copies = []
    original = torch.Tensor.to

    def track_copy(self, device, *, non_blocking):
        copies.append(non_blocking)
        return original(self, device, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "to", track_copy)
    pending = []
    for expected in [1, 2, 0, 1]:
        views = ReplayBuffer._transfer_batch(arrays, torch.device("cpu"), pending)
        assert len(pending) == expected
        for array, actual in zip(arrays, views, strict=True):
            np.testing.assert_array_equal(actual.numpy(), array)
    ReplayBuffer._transfer_batch(arrays, torch.device("cpu"))
    assert copies == [True, True, False, True, False]
