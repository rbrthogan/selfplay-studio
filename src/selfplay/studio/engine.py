"""Bounded local calibration of the rules engine. Never build or query a model."""

from __future__ import annotations

import time
from statistics import median

import numpy as np

from selfplay.config.schema import MCTSConfig
from selfplay.search.inputs import InputCache, configure_inputs, encoder, packed_encoder
from selfplay.search.mcts import MCTS

# Compare the same sequence in both directions. Small and inconsistent wins
# are usually timer noise or short-lived CPU frequency changes.
_PAIRS = 5
_MARGIN = 1.10


class _BudgetError(Exception):
    pass


def _trace(game, cap, simulations, check, *, first_seed=7, games=8):
    """Sample openings, interior turns and endings, including policy-free search leaves."""
    rng = np.random.default_rng(first_seed + 2019)
    leaves = []
    lines = []

    def uniform(state, legal):
        check()
        leaves.append(state)
        return np.zeros(len(legal), dtype=np.float32), 0.0

    search = MCTS(game, uniform, MCTSConfig(simulations=simulations), np.random.default_rng(7))
    searches = elapsed = 0
    for seed in range(first_seed, first_seed + games):
        state = game.seeded_initial_state(seed)
        line = []
        options = []
        for _ in range(cap):
            check()
            if game.is_terminal(state):
                break
            line.append(state)
            legal = game.legal_actions(state)
            options.append(len(legal))
            state = game.next_state_unchecked(state, int(rng.choice(legal)))
        lines.append(options)
        for index in np.linspace(0, len(line) - 1, min(6, len(line)), dtype=int):
            check()
            tick = time.perf_counter_ns()
            search.search(line[index])
            elapsed += time.perf_counter_ns() - tick
            searches += 1
    return leaves, searches, max(1, elapsed), lines


def _trial(encode, states):
    start = time.perf_counter_ns()
    rows = [encode(state) for state in states]
    return rows, max(1, time.perf_counter_ns() - start)


def _select(samples):
    ratios = [normal / cached for normal, cached in samples]
    return median(ratios) >= _MARGIN and sum(r > 1 for r in ratios) >= 4


def benchmark(game, cap, simulations=12, *, cancelled=None, seconds=0.75):
    """Run on a disposable game so probing never warms or mutates a training game."""
    from selfplay.studio.cadence import preview_plan

    forecast = None
    deadline = time.monotonic() + seconds

    def check():
        if time.monotonic() >= deadline:
            raise _BudgetError
        if cancelled is not None and cancelled():
            raise KeyboardInterrupt

    try:
        states, count, elapsed, lines = _trace(game, cap, simulations, check)
        forecast = preview_plan(lines)
        if not states:
            return {"reason": "empty", "mode": "standard", "check_plan": forecast}
        report = {
            "check_plan": forecast,
            "searches": count,
            "simulations": simulations,
            "positions": len(states),
            "searches_per_second": round(count * 1e9 / elapsed, 2),
            "mode": "standard",
        }
        # A Python-only rules trial cannot tune a native board kernel and
        # could split a GPU batch based on the cost of an unused encoder.
        from selfplay.search.batch import native_board_kernel

        if native_board_kernel(game) is not None:
            return dict(report, reason="native")

        standard = encoder(game)
        reference = [standard(state) for state in states]
        packed = packed_encoder(game) if game.name == "designed" else None
        modes = ["standard", "cached"]
        if packed:
            modes += ["packed", "packed_cached"]
        times = {key: [] for key in modes}
        hits = 0
        for i in range(_PAIRS):
            # Rotate order and start with empty caches for every sample.
            for key in modes[i % len(modes) :] + modes[: i % len(modes)]:
                check()
                encode = packed if key.startswith("packed") else standard
                if key.endswith("cached"):
                    encode = InputCache(game, encode)
                trial, duration = _trial(encode, states)
                if trial != reference:
                    return dict(report, reason="mismatch")
                if key == "cached":
                    hits = encode.hits
                times[key].append(duration)
        check()
        # Prefer the simpler encoder unless retaining states adds a material win.
        mode = "standard"
        for key in ("packed", "cached", "packed_cached"):
            if key not in times or (key.endswith("cached") and not hits):
                continue
            if all(
                _select(zip(times[base], times[key], strict=True)) for base in {"standard", mode}
            ):
                mode = key
        return dict(
            report,
            reason="standard" if mode == "standard" else "faster",
            mode=mode,
            hits=hits,
            samples=_PAIRS,
            timings_us={k: round(median(v) / len(states) / 1000, 3) for k, v in times.items()},
        )
    except _BudgetError:
        return {"reason": "budget", "mode": "standard", "check_plan": forecast}


def _isolated(name, source):
    from selfplay.studio.design import builtin_game
    from selfplay.studio.rules import DesignedGame

    return DesignedGame(source) if name == "designed" else builtin_game(name)


def _worker_trial(name, source, cap, seed, mode):
    """Run one independent CPU workload and fingerprint its complete input stream."""
    import hashlib

    game = _isolated(name, source)
    configure_inputs(game, mode)
    encode = encoder(game)
    deadline = time.monotonic() + 0.4

    def check():
        if time.monotonic() >= deadline:
            raise _BudgetError

    states, _, _, _ = _trace(game, cap, 12, check, first_seed=seed, games=3)
    digest = hashlib.sha256()
    for state in states:
        digest.update(encode(state))
    return digest.digest()


def _parallel(name, source, cap, mode, cancelled):
    """Measure equal work in one and two processes, excluding process startup."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    def args(seed):
        return name, source, cap, seed, mode

    # Spawn one CPU-only helper. Never fork a process with a GPU context.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        deadline = time.monotonic() + 6
        # Prime both processes on exactly the positions they will time.
        # Otherwise a built-in game's module caches favour the second trial.
        for seed in (31, 51, 71):
            pending = pool.submit(_worker_trial, *args(seed + 3))
            _worker_trial(*args(seed))
            if _worker_trial(*args(seed + 3)) != pending.result(timeout=5):
                raise ValueError("Inconsistent warm-up")
            if cancelled and cancelled():
                raise KeyboardInterrupt
            if time.monotonic() >= deadline:
                raise _BudgetError
        samples = []
        for seed in (31, 51, 71):
            if cancelled and cancelled():
                raise KeyboardInterrupt
            if time.monotonic() >= deadline:
                raise _BudgetError
            start = time.perf_counter_ns()
            left = _worker_trial(*args(seed))
            right = _worker_trial(*args(seed + 3))
            single = time.perf_counter_ns() - start
            start = time.perf_counter_ns()
            pending = pool.submit(_worker_trial, *args(seed + 3))
            local = _worker_trial(*args(seed))
            remote = pending.result(timeout=2)
            parallel = time.perf_counter_ns() - start
            if (left, right) != (local, remote):
                raise ValueError("Inconsistent parallel rules trial")
            samples.append(single / max(1, parallel))
    return round(median(samples), 3)


def split_widths(game, cap):
    """Recover capacity lost to rounding while retaining at least 24 games per actor."""
    from selfplay.config.tiers import TIER_SPECS
    from selfplay.studio.devices import search_capacity

    result = {}
    for tier in ("Small", "Medium"):
        simulations = TIER_SPECS[tier].simulations
        limit = min(search_capacity(game, cap, simulations, training=True))
        if 48 <= limit < 64:
            result[tier] = limit // 8 * 8
    return result


def calibrate(game, cap, simulations=12, *, cancelled=None, device=None):
    """Leave a validated design usable if optional profiling cannot finish."""
    source = game.source if game.name == "designed" else None
    try:
        isolated = _isolated(game.name, source)
        report = benchmark(isolated, cap, simulations, cancelled=cancelled)
    except Exception:
        # Some games have state/seed constraints outside the validation sample.
        # Fail closed without exposing any private state in the report.
        return {"reason": "unavailable", "mode": "standard"}
    if device == "mps" and report["reason"] in ("faster", "standard"):
        widths = split_widths(game, cap)
        if widths:
            try:
                ratio = _parallel(game.name, source, cap, report["mode"], cancelled)
            except Exception:
                report["parallel"] = {"widths": {}, "reason": "unavailable"}
            else:
                # Require headroom for the smaller accelerator batches. This
                # measures host search throughput only, never GPU throughput.
                report["parallel"] = {
                    "cpu_ratio": ratio,
                    "widths": widths if ratio >= 1.25 else {},
                }
    return report
