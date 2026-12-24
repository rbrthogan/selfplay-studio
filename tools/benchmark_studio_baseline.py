"""Compare the committed pre-Studio loop and today's batched loop in isolated processes.

Use only the pinned local Git tree for the control. Never switch branches or
modify working files. The two processes share one Python environment and one
benchmark harness. Only the original code and config are imported in the control.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

BASE = "e689014b0480b58ba9152564107931c7bff3a7fe"
ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/connect4_small.toml"


def extract_baseline(folder: Path) -> Path:
    archive = folder / "base.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", "-o", str(archive), BASE, "src/selfplay", CONFIG],
        cwd=ROOT,
        check=True,
    )
    with zipfile.ZipFile(archive) as source:
        for name in source.namelist():
            if name.endswith(".py") or name == CONFIG:
                source.extract(name, folder)
    if (folder / CONFIG).read_bytes() != (ROOT / CONFIG).read_bytes():
        raise ValueError(f"{CONFIG} has changed since the reference. Select an unchanged config.")
    return folder / "src"


def preview_workload():
    """Freeze the actual Studio preview schedule for both implementations."""
    from selfplay.games import create_game
    from selfplay.studio.design import validate_game
    from selfplay.studio.jobs import PROFILES
    from selfplay.studio.worker import config_for

    game = create_game("connect4")
    lengths = validate_game(game, 42)
    opening = max(1, round(float(statistics.median(lengths)) * 0.12))
    options = dict(
        title="Four in a Row", max_moves=42, opening=opening, device="cpu", search_device="cpu"
    )
    budget = PROFILES["preview"]
    config = asdict(config_for(game, Path("."), options, budget))
    # Neither field is part of the old schema or needed for a single actor.
    config.pop("rules_js", None)
    config["self_play"].pop("inference_batch_size", None)
    return dict(config=config, evaluation_simulations=budget.evaluation_simulations)


def worker(src, device, search_device, games, steps, historical, preview):
    sys.path[:0] = [str(src), str(ROOT / "tools")]
    import torch
    from benchmark_studio import benchmark

    import selfplay

    assert Path(selfplay.__file__).resolve().parent == Path(src).resolve() / "selfplay"
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as output:
        timings, measured, stats = benchmark(
            not historical,
            output,
            ROOT / CONFIG,
            games,
            steps,
            4,
            device=device,
            search_device=search_device,
            historical=historical,
            preview=preview,
        )
    return dict(seconds=timings, results=measured, inference=stats, torch=str(torch.__version__))


def compare(left, right):
    mismatches = []
    for key in left.keys() | right.keys():
        a, b = left.get(key), right.get(key)
        if a == b:
            continue
        if (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
        ):
            continue
        mismatches.append(key)
    return sorted(mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Run every round of the Studio preview instead of one fixed update block.",
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="Explicit torch device, e.g. mps or cuda:0")
    parser.add_argument("--search-device", default="same")
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    if min(args.repeat, args.games, args.steps) < 1:
        parser.error("Pass positive repeat, games and steps.")
    search = args.device if args.search_device == "same" else args.search_device
    preview = preview_workload() if args.preview else None
    workload = dict(games_per_phase=args.games, updates=args.steps, opening=4)
    if preview:
        recipe = preview["config"]
        rounds = recipe["training"]["iterations"]
        workload = dict(
            selfplay_games=rounds * recipe["self_play"]["games_per_iteration"],
            training_simulations=recipe["mcts"]["simulations"],
            updates=rounds * recipe["training"]["steps_per_epoch"],
            evaluation_games=recipe["evaluation"]["games_per_iteration"],
            evaluation_simulations=preview["evaluation_simulations"],
            opening=recipe["mcts"]["temperature_drop_move"],
        )
    responses = []
    with tempfile.TemporaryDirectory() as tmp:
        base = extract_baseline(Path(tmp))
        for index in range(args.repeat):
            pair = {}
            for historical in (True, False) if index % 2 == 0 else (False, True):
                src = base if historical else ROOT / "src"
                side = "baseline" if historical else "studio"
                cmd = (
                    "import sys, json; sys.path.insert(0,sys.argv[1]); "
                    "from benchmark_studio_baseline import worker; "
                    "print(json.dumps(worker(*json.loads(sys.argv[2]))))"
                )
                params = [
                    str(src),
                    args.device,
                    search,
                    args.games,
                    args.steps,
                    historical,
                    preview,
                ]
                started = time.perf_counter()
                raw = subprocess.check_output(
                    [sys.executable, "-I", "-c", cmd, str(ROOT / "tools"), json.dumps(params)],
                    cwd=tmp,
                    text=True,
                )
                pair[side] = json.loads(raw)
                pair[side]["seconds"]["process"] = time.perf_counter() - started
                elapsed = pair[side]["seconds"]["total"]
                print(
                    f"{index + 1}/{args.repeat} {side} {elapsed:.3f}s", file=sys.stderr, flush=True
                )
            pair["differences"] = compare(pair["baseline"]["results"], pair["studio"]["results"])
            responses.append(pair)
    phases = ("selfplay", "training", "bushnell", "total", "process")
    median = {
        side: {
            phase: statistics.median(row[side]["seconds"][phase] for row in responses)
            for phase in phases
        }
        for side in ("baseline", "studio")
    }
    ratio = {phase: median["baseline"][phase] / median["studio"][phase] for phase in phases}
    parity = all(not row["differences"] for row in responses)
    print(
        json.dumps(
            dict(
                baseline=BASE,
                config="Studio preview" if preview else CONFIG,
                **workload,
                device=args.device,
                search_device=search,
                torch=responses[0]["studio"]["torch"],
                comparable=parity,
                median_seconds=median,
                speedup=ratio if parity else None,
                pairs=responses,
            ),
            indent=2,
        )
    )
    if args.require_parity and not parity:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
