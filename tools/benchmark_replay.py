"""Compare one weighted replay budget check + sample against the pre-Studio implementation.

Requires the Git checkout with the baseline commit. No training or tensor transfer
is timed. The controls (restoring the buffer, seeding and assertions) are untimed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from selfplay.core.types import TrainingExample
from selfplay.training import buffer

BASE = "e689014b0480b58ba9152564107931c7bff3a7fe"
DIGEST = "fd811346dc93ca591fa4dec7bd5e239107b5fcea6c297f1db343247b200d1b11"
WEIGHTS = {"decisive": 1.0, "draw": 0.5, "truncated": 0.1}


def baseline():
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:src/selfplay/training/buffer.py"],
        cwd=Path(__file__).resolve().parents[1],
    )
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Unexpected baseline source")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "baseline_buffer.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("baseline_buffer", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def buffer_state(n):
    buf = buffer.ReplayBuffer(23 * n, max_replay_passes_per_game=16)
    for i in range(n):
        kind = tuple(WEIGHTS)[i % len(WEIGHTS)]
        sample = TrainingExample(
            np.zeros((4, 6, 7), np.float32),
            np.full(7, 1 / 7, np.float32),
            float(kind == "decisive"),
            0,
            np.ones(7, np.float32),
            {"outcome_kind": kind},
        )
        buf.extend_games([buffer.ReplayGame(i + 1, 1, 1.0, 23, 23, kind, (sample,) * 23)])
    return buf.state_dict()


def measure(base, games, draws, repeat):
    state = buffer_state(games)
    buffers = {
        "baseline": base.ReplayBuffer(23 * games),
        "current": buffer.ReplayBuffer(23 * games),
    }
    timings = {name: [] for name in buffers}
    for i in range(repeat + 1):
        for name in list(buffers) if i % 2 else reversed(buffers):
            buf = buffers[name]
            buf.load_state_dict(state)
            rng = np.random.default_rng(42 + i)
            start = time.perf_counter_ns()
            before = buf.remaining_sample_budget(WEIGHTS)
            samples = buf.sample_examples(draws, rng, WEIGHTS)
            elapsed = time.perf_counter_ns() - start
            if len(samples) != draws or buf.remaining_sample_budget(WEIGHTS) != before - draws:
                raise RuntimeError(f"Budget inconsistency for {name}")
            if i:
                timings[name].append(elapsed / 1e6)
    median = {key: statistics.median(values) for key, values in timings.items()}
    return {"games": games, "median_ms": median, "speedup": median["baseline"] / median["current"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, nargs="+", default=[4, 64, 512, 1024])
    parser.add_argument("--repeat", type=int, default=13)
    parser.add_argument("--draws", type=int, default=384)
    args = parser.parse_args()
    if min(args.repeat, args.draws, *args.games) < 1 or args.draws > min(args.games) * 23 * 16:
        parser.error("Choose positive counts and at most 368 draws per game.")
    old = baseline()
    print(
        json.dumps(
            {
                "baseline": BASE,
                "repeat": args.repeat,
                "draws": args.draws,
                "weights": WEIGHTS,
                "results": [measure(old, n, args.draws, args.repeat) for n in args.games],
            },
            indent=2,
        )
    )
