"""Small CPU probes for the opt-in CUDA and ROCm learner benchmark."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

CARD = torch.device("cuda:1")


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_learner

    return benchmark_learner


@pytest.fixture
def transfers(bench, monkeypatch):
    # Simulate the worst case. The accelerator reads the CPU data only at the fence.
    active, uploads, allocations = [], [], []
    allocate = torch.empty

    @contextmanager
    def select(card):
        assert card == CARD
        active.append(card)
        try:
            yield
        finally:
            active.pop()

    def empty(*args, **kwargs):
        if kwargs.pop("pin_memory", False):
            assert active == [CARD] and kwargs["device"] == "cpu"
            allocations.append(args[0])
        return allocate(*args, **kwargs)

    def transfer(src, device, *, non_blocking):
        assert device == CARD and non_blocking and src.device.type == "cpu"
        dest = torch.empty_like(src)
        uploads.append((src, dest))
        return dest

    def sync(device):
        assert device == CARD
        for src, dest in uploads:
            dest.copy_(src)
        uploads.clear()

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: active == [CARD])
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(bench, "synchronize_torch_device", sync)
    return allocations


def test_replay_transfers_match_through_two_windows(bench, transfers):
    games = bench.fixtures(bench.create_game("connect4"), 24, 7)
    baseline = bench.TrialReplay("async", games)
    candidate = bench.PinnedReplay(games, 3)
    rng, other = (np.random.default_rng(42) for _ in range(2))
    names = ("states", "policy_targets", "value_targets", "action_masks")
    for steps in (2, 3):
        old, new, pairs = [], [], []
        for _ in range(steps):
            a = baseline.sample_batch(4, rng, CARD, pending_sources=old)
            b = candidate.sample_batch(4, other, CARD, pending_sources=new)
            assert a.outcome_counts == b.outcome_counts
            pairs.extend((getattr(a, name), getattr(b, name)) for name in names)
        assert len({x.data_ptr() for x in new}) == steps
        candidate.finish_window(CARD, steps)
        for expected, result in pairs:
            assert result.shape == expected.shape and result.stride() == expected.stride()
            assert result.dtype == expected.dtype == torch.float32
            assert result.numpy().tobytes() == expected.numpy().tobytes()
        assert rng.bit_generator.state == other.bit_generator.state
        assert baseline.remaining_sample_budget() == candidate.remaining_sample_budget()
    assert transfers == [(3, 900)]


def test_failed_fence_blocks_reuse(bench, transfers, monkeypatch):
    replay = bench.PinnedReplay([], 2)
    batch = (np.arange(5, dtype=np.float32),)
    pending = []
    replay._transfer_batch(batch, CARD, pending)

    def fail(device):
        raise RuntimeError("Copy still pending")

    monkeypatch.setattr(bench, "synchronize_torch_device", fail)
    with pytest.raises(RuntimeError, match="still pending"):
        replay.finish_window(CARD, 1)
    with pytest.raises(RuntimeError, match="live"):
        replay._transfer_batch(batch, CARD, list(pending))
    with pytest.raises(RuntimeError, match="changed"):
        replay._transfer_batch(batch, torch.device("cuda:0"), pending)
    with pytest.raises(RuntimeError, match="changed"):
        replay._transfer_batch((batch[0].reshape(1, -1),), CARD, pending)
    pending.clear()
    with pytest.raises(RuntimeError, match="live"):
        replay._transfer_batch(batch, CARD, pending)


def test_refuse_invalid_or_pageable_windows(bench, transfers, monkeypatch):
    replay = bench.PinnedReplay([], 2)
    batch = (np.arange(5, dtype=np.float32),)
    for dev in ("cuda", "mps", "cpu"):
        with pytest.raises(RuntimeError, match="indexed"):
            replay._transfer_batch(batch, torch.device(dev), [])
    with pytest.raises(RuntimeError, match="queue"):
        replay._transfer_batch(batch, CARD, None)
    monkeypatch.setattr(bench, "_MAX_PENDING_BYTES", 39)
    with pytest.raises(RuntimeError, match="limit"):
        replay._transfer_batch(batch, CARD, [])
    assert not transfers
    monkeypatch.setattr(bench, "_MAX_PENDING_BYTES", 40)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    with pytest.raises(RuntimeError, match="pinned"):
        replay._transfer_batch(batch, CARD, [])
    assert transfers == [(2, 5)]


def test_strict_compare_checks_bytes_and_losses(bench):
    entry = dict(total_loss=1.0, policy_loss=0.25, value_loss=0.75)
    model = {"w": torch.tensor(0.0)}
    adam = {"step": torch.tensor(1.0)}
    ref = ([entry], {}, {}, model, adam)
    assert not any(bench.compare(ref, ref, strict=True).values())
    with pytest.raises(RuntimeError, match="state changed"):
        bench.compare(ref, (*ref[:3], {"w": torch.tensor(-0.0)}, adam), strict=True)
    with pytest.raises(RuntimeError, match="metrics changed"):
        bench.compare(ref, ([dict(entry, total_loss=2.0)], *ref[1:]), strict=True)


def test_trial_allows_spent_games(bench, transfers, monkeypatch):
    game = bench.create_game("connect4")
    games = bench.fixtures(game, 1, 7)
    # Exhaust exactly the full game budget, leaving len(replay) == 0.
    batch = games[0].example_count
    args = SimpleNamespace(warmup=2, steps=6, seed=7, profile=False)
    cfg = SimpleNamespace(model=None, training=SimpleNamespace(batch_size=batch))

    class Trainer:
        def __init__(self, model, cfg, device, rng):
            self.rng = rng
            self.optimizer = SimpleNamespace(state_dict=lambda: {"state": {}})

        def train_iteration(self, replay, steps_override):
            pending = []
            for _ in range(steps_override):
                replay.sample_batch(batch, self.rng, CARD, pending_sources=pending)
            return {"sampled_examples": steps_override * batch}

    model = SimpleNamespace(to=lambda device: model, state_dict=lambda: {})
    monkeypatch.setattr(bench, "BoardGameNetwork", lambda *args: model)
    monkeypatch.setattr(bench, "TorchTrainerBackend", Trainer)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    for variant in ("async", "cuda_pinned"):
        *_, size, result = bench.trial(args, cfg, CARD, game, games, variant)
        assert not result[1]
        assert size == (6 * batch * 225 * 4 if variant == "cuda_pinned" else 0)


def test_paired_trial_rejects_excess_memory_and_failure(bench, monkeypatch):
    cfg = SimpleNamespace(training=SimpleNamespace(batch_size=384))
    monkeypatch.setattr(bench, "build_tier_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(bench, "GameProbe", lambda *args, **kwargs: SimpleNamespace(run=dict))
    calls = []

    def trial(*args):
        calls.append(args[-1])
        if calls[-1] == "cuda_pinned":
            raise RuntimeError("Pinning failed")
        state = {"a": torch.tensor(0.0)}
        metrics = [dict(total_loss=1.0, policy_loss=0.25, value_loss=0.75)]
        return 1, 2, {}, 0, (metrics, {}, {}, state, state)

    monkeypatch.setattr(bench, "trial", trial)
    args = SimpleNamespace(seed=7, variants=["async", "cuda_pinned"], pairs=2, warmup=2, steps=98)
    with pytest.raises(ValueError, match="at most 97"):
        bench.measure(args, "Large", CARD)
    assert not calls
    args.steps = 1
    monkeypatch.setattr(bench, "fixtures", lambda *args: [])
    with pytest.raises(RuntimeError, match="Pinning failed"):
        bench.measure(args, "Large", CARD)
    assert calls == ["async", "cuda_pinned"]


@pytest.mark.parametrize(("pairs", "cleared"), [(2, False), (6, True)])
def test_pinned_trial_discloses_warmup_cost_and_requires_six_pairs(
    bench, monkeypatch, pairs, cleared
):
    cfg = SimpleNamespace(training=SimpleNamespace(batch_size=128))
    monkeypatch.setattr(bench, "build_tier_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(bench, "GameProbe", lambda *args, **kwargs: SimpleNamespace(run=dict))
    monkeypatch.setattr(bench, "fixtures", lambda *args: [])
    calls = []

    def trial(*args):
        calls.append(args[-1])
        state = {"a": torch.tensor(0.0)}
        metrics = [dict(total_loss=1.0, policy_loss=0.25, value_loss=0.75)]
        pinned = calls[-1] == "cuda_pinned"
        return (
            (1 if pinned else 2),
            (7 if pinned else 1),
            {},
            int(pinned),
            (metrics, {}, {}, state, state),
        )

    monkeypatch.setattr(bench, "trial", trial)
    args = SimpleNamespace(
        seed=7, variants=["async", "cuda_pinned"], pairs=pairs, warmup=1, steps=2
    )
    result = bench.measure(args, "Small", CARD)["summary"]["cuda_pinned"]
    assert calls == ["async", "cuda_pinned", "cuda_pinned", "async"] * (pairs // 2)
    assert result["cleared"] is cleared
    assert result["wins"] == pairs and result["paired_speedup"] == 2
    assert result["including_warmup"] == 5 / 9
