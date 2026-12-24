"""Queue two parts of one actor batch while preserving search order."""

from __future__ import annotations

import warnings
from itertools import islice
from statistics import median
from time import perf_counter

# Smaller groups left little work for the second half on the slower layouts.
MIN_ACTIVE = 28


class QueueTiming:
    """Compare throughput on normal actor turns, without repeating any work."""

    def __init__(self):
        self.split = True
        self.retry_at = 0
        self.reference = None
        self.shifted = 0
        self.samples = []

    def advance(self, frontier, limit):
        batch = frontier.batch
        calls = batch.calls
        # Compare adjacent, well-filled actor turns. Avoid partially prepared
        # batches and the actor's short final turn before a stop check.
        if limit - calls < 4 or frontier.missing or len(frontier.ready) < MIN_ACTIVE:
            return frontier._advance(limit, self.split)
        # Reverse the order in adjacent pairs so neither path always runs first.
        split = self.split if calls < self.retry_at else len(self.samples) % 4 in (1, 2)
        positions, divided = batch.unique, batch.split_calls
        start = perf_counter()
        ready = frontier._advance(limit, split)
        elapsed = perf_counter() - start
        batches, boards = batch.calls - calls, batch.unique - positions
        if (
            elapsed > 0
            and batches >= 4
            and boards >= 24 * batches
            and not frontier.staged
            and (not split or batch.split_calls - divided >= batches / 2)
        ):
            cost = elapsed / boards
            if calls < self.retry_at:
                self._watch(cost, batch.calls)
            else:
                self._record(cost, batch.calls)
        return ready

    def _watch(self, cost, calls):
        # Contention can reverse the result during a burst of learner updates.
        # Two large changes in a row justify rechecking the two schedules.
        if abs(cost - self.reference) > self.reference / 3:
            self.shifted += 1
            if self.shifted >= 2:
                self.retry_at = calls
        else:
            self.shifted = 0

    def _record(self, cost, calls):
        self.samples.append(cost)
        if len(self.samples) == 8:
            # Compare neighbouring turns. A learner update can finish halfway
            # through the window, changing the cost of both schedules.
            order = ((0, 1), (3, 2), (4, 5), (7, 6))
            pairs = [(self.samples[i], self.samples[j]) for i, j in order]
            ratios = [two / one for one, two in pairs]
            typical = median(ratios)
            if typical < 0.95 and sum(r < 1 for r in ratios) >= 3:
                self.split = True
            elif typical > 1.05 and sum(r > 1 for r in ratios) >= 3:
                self.split = False
            self.reference = median(two if self.split else one for one, two in pairs)
            self.shifted = 0
            self.samples.clear()
            self.retry_at = calls + 512


class OrderedTurn:
    """One bounded turn of 32 games sharing one immutable Metal policy.

    Only the *submission* of the first 16 distinct inputs moves earlier.
    Decisions, cache eviction and the actor's call budget still use whole
    batches. No GPU work survives a return to the actor.
    """

    def __init__(self, frontier, cache_limit):
        self.frontier = frontier
        self.batch = frontier.batch
        self.metal = self.batch._metal
        self.cache_limit = cache_limit
        self.tail = None

    def _disable(self):
        self.metal.drain()
        self.metal.queue_mode = "off"
        warnings.warn("Metal queue failed. Retrying with ordinary batches.", stacklevel=3)

    def _submit(self, boards):
        arrays = self.batch._arrays(boards)
        try:
            self.metal.submit(arrays)
        except RuntimeError:
            self._disable()

    def _read(self, boards):
        # A failed submission or read drains both buffers. Replay only the
        # outstanding positions through the existing device fallback.
        if self.metal.queue_mode != "off":
            try:
                heads = self.metal.receive(len(boards))
            except RuntimeError:
                self._disable()
            else:
                pairs = zip(heads[:, :-1], heads[:, -1].tolist(), strict=True)
                return dict(zip(boards, pairs, strict=True))
        rows, values = self.batch._predict(self.batch._arrays(boards), len(boards))
        return dict(zip(boards, zip(rows, values, strict=True), strict=True))

    def _publish(self, pairs, pending):
        self.batch.cache.update(pairs)
        for key, pair in pairs.items():
            for task in pending[key]:
                self.frontier.ready.append((task, pair))

    def _finish_tail(self):
        if self.tail is not None:
            boards, pending = self.tail
            self._publish(self._read(boards), pending)
            self.tail = None

    def _gather_first(self):
        q = self.frontier
        # Only ready trees can advance. Hitting a key still on the GPU is
        # equivalent to an ordinary cache hit, so resume that tree first.
        blocked = q._gather(self.tail[0] if self.tail else None, width=16)
        if self.tail and (blocked or len(q.missing) < 16):
            self._finish_tail()
            if blocked:
                task, key = blocked
                q.ready.appendleft((task, self.batch.cache[key]))
            q._gather(width=16)
        first = None
        if (
            not q.completed
            and len(q.missing) == 16
            and (self.tail or q.ready)
            and self.metal.queue_mode != "off"
        ):
            first = q.missing.copy()
            self._submit(first)
        self._finish_tail()
        return first

    def advance(self, limit):
        q, batch = self.frontier, self.batch
        try:
            while not q.completed and batch.calls < limit:
                if self.metal.queue_mode == "off":
                    break
                first = self._gather_first()
                q._gather()
                if q.completed:
                    # Replacement games join this same logical batch. Keep
                    # the prefix private until the ordinary gather completes.
                    if first:
                        q.staged = self._read(first)
                    break
                missing, pending = q.missing, q.pending
                if first is None:
                    # Few distinct requests, a dependency or a draining actor.
                    break
                if len(missing) > len(first):
                    rest = dict(islice(missing.items(), len(first), None))
                    if self.metal.queue_mode != "off":
                        self._submit(rest)
                    self.tail = rest, pending
                self._publish(self._read(first), pending)
                batch.calls += 1
                batch.split_calls += 1
                batch.unique += len(missing)
                q.missing, q.pending = {}, {}
                # All replies must own their own references before eviction.
                key = next(reversed(missing))
                cost = q._cache_cost(key, missing[key], self.metal.actions)
                size = len(batch.cache) + (len(self.tail[0]) if self.tail else 0)
                if size * cost > self.cache_limit:
                    self._finish_tail()
                    batch._evict_cache()
            self._finish_tail()
        except BaseException:
            # Leave host exceptions (including rules errors) intact.
            self.metal.drain()
            raise
