"""Preserve the exact actor sequence when two halves share a Metal queue."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.search import batch, metal


class _Policy:
    actions = 2
    during = None

    def __init__(self, mode, failure):
        self.queue_mode = mode
        self.failure = failure
        self.pending = deque()
        self.requests = []
        self.peak = 0

    def predict(self, rows):
        assert not self.pending
        self.requests.extend(rows[:, 0].tolist())
        return rows.repeat(3, axis=1)

    def submit(self, rows):
        if self.failure == "submit" and self.pending:
            raise RuntimeError("Device failure on the second buffer")
        self.requests.extend(rows[:, 0].tolist())
        self.pending.append(rows.copy())
        self.peak = max(self.peak, len(self.pending))
        assert self.peak <= 2

    def receive(self, count):
        rows = self.pending.popleft()
        if self.failure == "receive":
            raise RuntimeError("Device failure at readback")
        assert count == len(rows)
        return rows.repeat(3, axis=1)

    def drain(self):
        self.pending.clear()


def _example(mode, failure=None):
    engine = batch.InferenceBatch(torch.nn.Identity(), torch.device("cpu"), width=32)
    engine._metal = graph = _Policy(mode, failure)
    queue = batch._Frontier(engine)
    history = []

    def tree(slot, keys):
        for k in keys:
            if isinstance(k, BaseException):
                raise k
            history.append((slot, k))
            key = np.float32(k).tobytes()
            reply = engine.cache.get(key)
            if reply is None:
                reply = yield key, (1,)
            assert reply[1] == k
            assert tuple(reply[0]) == (k, k)
        return slot

    def add(slot, keys):
        queue.ready.append(((slot, None, tree(slot, keys)), None))

    return queue, graph, history, add


def _play(mode, failure=None, seed=82):
    q, graph, history, add = _example(mode, failure)
    # Tree 0 wants a pending score from the second half. Tree 26 finishes
    # after the next first half was submitted. Replacements can hit the cache.
    for i in range(32):
        add(i, [i] if i == 26 else [i, 30 if i == 0 else 32 + i, 64 + i])
    rng = np.random.default_rng(seed)
    left, next_game = 128, 32
    waves = []
    for step in range(1000):
        budget = [1, 0, 4, 8, 2][step % 5]
        start = q.batch.calls
        finished = list(q.advance(budget))
        assert q.batch.calls - start <= budget
        assert not graph.pending
        waves.append((finished, q.batch.calls, q.batch.unique, list(q.batch.cache)))
        left -= len(finished)
        if left == 0:
            break
        for _ in finished:
            if next_game == 128:
                break
            add(next_game, rng.integers(0, 1000, size=rng.integers(2, 20)).tolist())
            next_game += 1
    assert left == 0
    return (history, waves), graph.requests, graph.peak


@pytest.mark.parametrize("cache_limit", [32 * 1024**2, 32 * 268, 32 * 268 - 1])
@pytest.mark.parametrize("seed", [82, 491])
def test_ordered_matches_requests_replies_refills_and_cache(monkeypatch, cache_limit, seed):
    monkeypatch.setattr(batch, "_CACHE_LIMIT", cache_limit)
    expected, requests, _ = _play("off", seed=seed)
    actual, submissions, peak = _play("on", seed=seed)
    assert peak == 2
    assert actual == expected
    assert submissions == requests


@pytest.mark.parametrize("failure", ["submit", "receive"])
def test_failed_queue_retries_pending_boards_in_order(failure):
    with pytest.warns(UserWarning, match="Metal queue failed"):
        actual, _, _ = _play("on", failure)
    assert actual == _play("off")[0]


@pytest.mark.parametrize("error", [RuntimeError("rules"), KeyboardInterrupt()])
def test_rule_error_during_first_submission_drains_device(error):
    q, graph, _, add = _example("on")
    for slot in range(32):
        add(slot, [error] if slot == 23 else [slot])
    with pytest.raises(type(error)) as caught:
        q.advance(8)
    assert caught.value is error
    assert graph.peak == 1 and not graph.pending
    assert not q.batch.cache


def test_staged_prefix_survives_refill_and_new_peer():
    q, graph, _, add = _example("on")
    for i in range(32):
        add(i, [] if i == 20 else [i])
    assert list(q.advance(8)) == [20]
    assert len(q.staged) == 16 and not q.batch.cache
    assert not graph.pending
    assert not q.advance(0)
    add(32, [32])
    graph.during = lambda: None
    assert not q.advance(1)
    assert q.staged is None and q.batch.unique == 32 and q.batch.calls == 1
    assert graph.requests == [i for i in range(33) if i != 20]


def test_queue_respects_other_policy_and_unbounded_evaluation():
    for peer, budget in [(None, None), (lambda: None, 8)]:
        q, graph, _, add = _example("on")
        graph.during = peer
        for i in range(32):
            add(i, [i])
        assert len(q.advance(budget)) == 32
        assert graph.peak == 0


@pytest.mark.parametrize("unequal", [True, False])
def test_validation_requires_exact_outputs_on_both_buffers(monkeypatch, unequal):
    monkeypatch.setenv("SELFPLAY_MPS_QUEUE", "auto")
    monkeypatch.delenv("SELFPLAY_OVERLAP", raising=False)
    policy = object.__new__(metal.MetalPolicy)
    policy.handle = object()
    policy.actions = 1
    policy.input = np.empty((32, 1, 1, 2), dtype=np.float32)
    policy.planes = policy.input.transpose(0, 3, 1, 2)
    sample = np.arange(64, dtype=np.float32).reshape(32, 2, 1, 1)
    pending = deque()

    def queue(handle, *args):
        if not args:
            return pending.popleft()
        if args[0] is None:
            pending.clear()
        else:
            pending.append(args[0])

    monkeypatch.setattr(metal, "_metal", SimpleNamespace(_queue_winograd=queue))
    expected = sample.reshape(32, 2).copy()
    if unequal:
        expected[-1, -1] = np.nextafter(expected[-1, -1], np.float32(0))
    policy._check_queue(sample, expected)
    assert policy.queue_mode == ("off" if unequal else "auto")
    assert not pending


def test_time_per_board_switches_both_ways_and_ignores_small_differences():
    from selfplay.search._ordered import QueueTiming

    timing = QueueTiming()
    for single, split, expected in [(1, 1.3, False), (1, 0.99, False), (1.4, 1, True)]:
        for i in range(8):
            timing._record(split if i % 4 in (1, 2) else single, 1000)
        assert timing.split == expected
        assert timing.retry_at == 1512
        assert not timing.samples


def test_load_transition_with_two_wins_each_does_not_change_schedule():
    from selfplay.search._ordered import QueueTiming

    timing = QueueTiming()
    # Split costs more while the learner is busy, then wins two pairs. The
    # unpaired medians would classify it as slower after contention ended.
    for cost in [89, 98, 86, 56, 57, 34, 38, 58]:
        timing._record(cost, 64)
    assert timing.split


def test_sustained_change_in_load_triggers_an_early_recheck():
    from selfplay.search._ordered import QueueTiming

    timing = QueueTiming()
    for i in range(8):
        timing._record(3 if i % 4 in (1, 2) else 2, 64)
    assert not timing.split
    timing._watch(0.9, 72)
    timing._watch(2.1, 80)
    timing._watch(0.9, 88)
    assert timing.retry_at == 576
    timing._watch(1.0, 96)
    assert timing.retry_at == 96
    for i in range(8):
        timing._record(0.8 if i % 4 in (1, 2) else 1.1, 160)
    assert timing.split
    timing._watch(2.0, 168)
    timing._watch(2.2, 176)
    assert timing.retry_at == 176


def test_time_per_board_compares_normal_turns_without_repeating_work(monkeypatch):
    from selfplay.search import _ordered

    q, graph, history, add = _example("auto")
    for slot in range(32):
        add(slot, [32 * step + slot for step in range(65)])
    stamps = iter(t for i in range(9) for t in (0, 3 if i % 4 in (1, 2) else 1))
    monkeypatch.setattr(_ordered, "perf_counter", lambda: next(stamps))
    for _ in range(8):
        assert not q.advance(8)
    assert q.batch.calls == 64 and q.batch.split_calls == 32
    assert not q._timing.split
    assert list(q.advance(8)) == list(range(32))
    assert q.batch.calls == 65 and q.batch.split_calls == 32
    assert len(history) == len(graph.requests) == 32 * 65
    assert graph.requests == list(range(32 * 65))


def test_turn_with_other_policy_never_changes_schedule():
    q, graph, _, add = _example("auto")
    for slot in range(32):
        add(slot, [slot])
    graph.during = lambda: None
    assert len(q.advance(8)) == 32
    assert q._timing is None and not graph.peak


@pytest.mark.parametrize("shape, actions", [((6, 3, 12), 36), ((7, 9, 9), 82)])
@torch.inference_mode()
def test_native_two_slot_buffers(monkeypatch, shape, actions):
    if not torch.backends.mps.is_available() or not hasattr(metal._metal, "_queue_winograd"):
        pytest.skip("Needs the optional Metal submission queue")
    from selfplay.config.schema import ModelConfig
    from selfplay.models import BoardGameNetwork

    monkeypatch.setenv("SELFPLAY_MPS_QUEUE", "auto")
    monkeypatch.delenv("SELFPLAY_OVERLAP", raising=False)
    device = torch.device("mps")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        cfg = ModelConfig(channels=128, residual_blocks=8, value_hidden_size=256)
        model = BoardGameNetwork(shape, actions, cfg).frozen_snapshot(device)
    policy = metal.MetalPolicy(model, 32, shape, winograd=True)
    data = np.random.default_rng(42).random((32, *shape), dtype=np.float32)
    expected = policy.predict(data)
    policy._check_queue(data, expected)
    assert policy.queue_mode == "auto"
    policy.submit(data[:16])
    policy.submit(data[16:])
    with pytest.raises(ValueError, match="pending"):
        policy.submit(data[:2])
    with pytest.raises(ValueError, match="pending"):
        policy.predict(data)
    first = policy.receive(16)
    policy.submit(data[5:13])
    assert policy.receive(16).tobytes() == expected[16:].tobytes()
    assert policy.receive(8).tobytes() == expected[5:13].tobytes()
    assert first.tobytes() == expected[:16].tobytes()
    with pytest.raises(ValueError, match="No pending"):
        policy.receive(8)
    for invalid in (b"", b"bad", data.tobytes() * 2):
        with pytest.raises(ValueError, match="complete boards"):
            metal._metal._queue_winograd(policy.handle, invalid)
    with pytest.raises(TypeError):
        metal._metal._queue_winograd(policy.handle, 1)
    policy.submit(data[:7])
    policy.drain()
    assert policy.predict(data).tobytes() == expected.tobytes()

    def nested():
        with pytest.raises(ValueError, match="outside a callback"):
            policy.submit(data[:1])

    policy.during = nested
    assert policy.predict(data).tobytes() == expected.tobytes()


@pytest.mark.parametrize("switch", ["opt_out", "overlap_off", "old_binary"])
def test_disabled_and_older_queues_never_submit(monkeypatch, switch):
    policy = object.__new__(metal.MetalPolicy)
    sample = np.zeros((32, 1, 1, 1), dtype=np.float32)
    monkeypatch.setenv("SELFPLAY_MPS_QUEUE", "off" if switch == "opt_out" else "auto")
    monkeypatch.setenv("SELFPLAY_OVERLAP", "0" if switch == "overlap_off" else "1")
    backend = SimpleNamespace()
    if switch != "old_binary":
        backend._queue_winograd = lambda *args: pytest.fail("unexpected GPU command")
    monkeypatch.setattr(metal, "_metal", backend)
    policy._check_queue(sample, np.zeros((32, 2), dtype=np.float32))
    assert policy.queue_mode == "off"


def test_repeated_trees_need_no_second_command():
    q, graph, _, add = _example("on")
    for slot in range(32):
        add(slot, [1, 2, 1])
    assert len(q.advance(8)) == 32
    assert graph.peak == 0
    assert graph.requests == [1, 2]


def test_short_final_group_cannot_start_a_split():
    q, graph, _, add = _example("on")
    for slot in range(27):
        add(slot, [slot, slot + 100])
    assert len(q.advance(8)) == 27
    assert graph.peak == 0


def test_native_policy_queue_only_for_verified_actor(monkeypatch):
    if not torch.backends.mps.is_available() or not hasattr(metal._metal, "_queue_winograd"):
        pytest.skip("Needs the optional Metal submission queue")
    if torch.__version__.partition("+")[0] != "2.10.0":
        pytest.skip("Needs the supported Apple silicon runtime")
    from selfplay.config.schema import ModelConfig
    from selfplay.models import BoardGameNetwork

    monkeypatch.delenv("SELFPLAY_OVERLAP", raising=False)
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_WINOGRAD", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_QUEUE", raising=False)
    device = torch.device("mps")
    shape = 6, 3, 12
    cfg = ModelConfig(channels=128, residual_blocks=8, value_hidden_size=256)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(7)
        model = BoardGameNetwork(shape, 36, cfg).frozen_snapshot(device)
        evaluator = SimpleNamespace(model=model, device=device)
        actor = batch.ActorSearch(evaluator, 32)
        normal = batch.InferenceBatch(model, device, width=32)
        sample = np.zeros(shape, dtype=np.float32)
        for engine in actor.batch, normal:
            engine._infer({sample.tobytes(): sample})
        assert actor.batch._metal.queue_mode == "auto"
        assert normal._metal.queue_mode == "off"
