"""Time the checkout's actual offline Studio jobs in several Python environments.

Example:
    python tools/benchmark_python.py --repeat 3 venv310/bin/python venv312/bin/python

Each interpreter must have compatible runtime dependencies installed. Every sample
is a fresh process. Model setup, writes, validation and imports are included in
process time. A second timer sums self-play, optimizer and evaluation time only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
GAMES = ("four-in-a-row", "lanterns-offline")


def trial(game: str):
    sys.path.insert(0, str(ROOT / "src"))
    from importlib.metadata import version

    from selfplay.studio.jobs import create, load
    from selfplay.studio.worker import execute

    with tempfile.TemporaryDirectory() as output:
        design = (ROOT / "examples" / f"{game}.md").read_text(encoding="utf-8")
        path = create(Path(output), design, "preview", device="cpu")
        if execute(path):
            raise RuntimeError(load(path / "status.json")["detail"])
        report = load(path / "summary.json")
        digest = hashlib.sha256()
        with (path / "games.jsonl").open(encoding="utf-8") as games:
            for line in games:
                for turn in json.loads(line)["turns"]:
                    trace = [turn["action"], turn["mcts_visits"]]
                    digest.update(json.dumps(trace, sort_keys=True).encode())
        times = report["seconds"]
        print(
            json.dumps(
                {
                    "python": sys.version.split()[0],
                    "torch": version("torch"),
                    "numpy": version("numpy"),
                    "quickjs": version("quickjs-ng"),
                    "actions_visits": digest.hexdigest(),
                    "index": report["bushnell_index"],
                    "training_games": report["training_games"],
                    "steps": report["training_steps"],
                    "evaluation_games": report["games"],
                    "game": game,
                    "seconds": dict(
                        times,
                        compute=sum(times[k] for k in ("self_play", "training", "evaluation")),
                    ),
                }
            )
        )


def run(python: str, game: str):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    tick = time.perf_counter()
    # -I also keeps any parent PYTHONPATH out of the comparison.
    process = subprocess.run(
        [python, "-I", str(HERE), "--trial", game],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    elapsed = time.perf_counter() - tick
    if process.returncode:
        raise RuntimeError(process.stderr[-3000:])
    result = json.loads(process.stdout)
    result["seconds"]["process"] = elapsed
    return result


def summarize(rows):
    results = []
    for game in sorted({r["game"] for r in rows}):
        group = [r for r in rows if r["game"] == game]
        key = ("python", "torch", "numpy", "quickjs", "game")
        configurations = {tuple(r[k] for k in key) for r in group}
        for configuration in sorted(configurations):
            samples = [r for r in group if tuple(r[k] for k in key) == configuration]
            first = samples[0]
            results.append(
                {
                    **{k: first[k] for k in key},
                    "repeat": len(samples),
                    "matched_visits": all(
                        sample["actions_visits"] == group[0]["actions_visits"] for sample in samples
                    ),
                    "median_seconds": {
                        k: statistics.median(sample["seconds"][k] for sample in samples)
                        for k in first["seconds"]
                        if first["seconds"][k] is not None
                    },
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interpreters", nargs="*", default=[sys.executable])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--game", choices=GAMES)
    parser.add_argument(
        "--warmup", action="store_true", help="Discard one initial preview per interpreter."
    )
    parser.add_argument("--trial", choices=GAMES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trial:
        return trial(args.trial)
    if args.repeat < 1:
        parser.error("Use a positive repeat count.")
    if args.warmup:
        for python in args.interpreters:
            run(python, args.game or GAMES[0])
    rows = []
    for game in [args.game] if args.game else GAMES:
        for i in range(args.repeat):
            shift = i % len(args.interpreters)
            for python in args.interpreters[shift:] + args.interpreters[:shift]:
                row = run(python, game)
                rows.append(row)
                print(
                    f"{game} {i + 1}/{args.repeat} Python {row['python']} "
                    f"Torch {row['torch']} NumPy {row['numpy']} {row['seconds']['process']:.3f}s",
                    file=sys.stderr,
                    flush=True,
                )
    print(json.dumps({"summary": summarize(rows), "samples": rows}, indent=2))
    return None


if __name__ == "__main__":
    main()
