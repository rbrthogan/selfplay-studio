#!/usr/bin/env python3
r"""Compare trusted local Connect Four snapshots on a fixed CPU panel.

From a source checkout, predeclare a wall budget, inputs, and opening sample:

    python tools/benchmark_studio_paired.py --run first=runs/.studio/A --run new=runs/.studio/B \
        --minutes 120 --games 128 --seed 19 --output comparison --plan-only

Repeat without --plan-only to score. Optionally add --workers 4 --fast-reference.
Alternatively use --checkpoint old=a.pt --checkpoint new=b.pt without --minutes.
Use only your own completed native Studio runs or lightweight .pt snapshots.

Each model plays the same depth-five bot from each sampled three-ply opening in
both seats. A common search budget removes differences in tier search settings.
The first input is the comparison baseline. This separate experiment cannot
recover missing historical models or infer a training speedup. Intervals describe
opening variation for frozen models, excluding training variance and selection
across checkpoints. Reserve a fresh seed for independent confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import multiprocessing
import pickle
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch

from selfplay.config import MCTSConfig, ModelConfig
from selfplay.evaluation.reference_bots import Connect4BaselineBot
from selfplay.games.connect4.game import COLUMNS, Connect4Game
from selfplay.models import BoardGameNetwork, TorchPolicyValueEvaluator, load_model_state_dict
from selfplay.search import MCTS

GAME = Connect4Game()
PROTOCOL = "connect4-paired-v1"
C_PUCT = 1.25
TEMPERATURE = 0.0


@dataclass(frozen=True)
class Snapshot:
    label: str
    path: Path
    sha256: str
    elapsed: float | None = None
    iteration: int | None = None
    tier: str | None = None


def snapshot(spec: str, minutes: float | None) -> Snapshot:
    label, _, filename = spec.partition("=")
    if not label.strip() or not filename:
        raise ValueError("Supply each input as LABEL=PATH.")
    path = Path(filename)
    elapsed = iteration = tier = None
    if minutes is not None:
        folder = path / "strength"
        manifest = folder / "snapshots.json"
        if folder.is_symlink() or manifest.is_symlink() or not manifest.is_file():
            raise ValueError("Expected a local Studio strength folder and manifest.")
        data = json.loads(manifest.read_bytes())
        eligible = [row for row in data["records"] if 0 <= row["wall_elapsed_minutes"] <= minutes]
        if not eligible:
            raise ValueError(f"{label} has no in-budget snapshot.")
        record = max(eligible, key=lambda row: (row["wall_elapsed_minutes"], row["iteration"]))
        # A copied run can contain an old absolute root. Never follow it.
        name = Path(record["checkpoint_path"]).name
        if not re.fullmatch(r"point-[0-9]+\.pt", name):
            raise ValueError("Unexpected Studio snapshot name.")
        path = folder / name
        elapsed = record["wall_elapsed_minutes"]
        iteration = record["iteration"]
        tier = record.get("stage_tier")
    if path.suffix != ".pt" or path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local .pt file for {label}.")
    return Snapshot(
        label, path, hashlib.sha256(path.read_bytes()).hexdigest(), elapsed, iteration, tier
    )


def panel(seed: int, games: int) -> list[dict]:
    """Sample ordered opening sequences without replacement, then swap sides."""
    if games % 2 or not 4 <= games <= 2 * COLUMNS**3:
        raise ValueError("Use an even game count from 4 to 686 per checkpoint.")

    def digest(opening, role):
        key = f"{PROTOCOL}/{seed}/{opening}/{role}"
        return hashlib.sha256(key.encode()).digest()

    openings = sorted(product(range(COLUMNS), repeat=3), key=lambda o: digest(o, "rank"))
    return [
        {
            "opening": list(opening),
            "seat": seat,
            "tie_seed": int.from_bytes(digest(opening, seat)[:4], "big"),
        }
        for opening in openings[: games // 2]
        for seat in (0, 1)
    ]


def plan_for(snapshots, minutes, games, seed, simulations):
    if len(snapshots) < 2 or len({s.label for s in snapshots}) != len(snapshots):
        raise ValueError("Supply at least two checkpoints with distinct labels.")
    return {
        "protocol": PROTOCOL,
        "bot": "connect4_depth5",
        "seed": seed,
        "wall_budget_minutes": minutes,
        "simulations": simulations,
        "c_puct": C_PUCT,
        "temperature": TEMPERATURE,
        "snapshots": [
            {
                "label": s.label,
                "sha256": s.sha256,
                "filename": s.path.name,
                "wall_elapsed_minutes": s.elapsed,
                "manifest_iteration": s.iteration,
                "stage_tier": s.tier,
            }
            for s in snapshots
        ],
        "games": panel(seed, games),
    }


def load_snapshot(source: Snapshot):
    raw = source.path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise ValueError(f"{source.label} changed after the plan was frozen.")
    # Training loaders support arbitrary pickled replay state. Never fall back to them.
    try:
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"{source.label} requires a weights-only compatible snapshot.") from error
    config = payload["config"]
    if config["game"] != GAME.name or config.get("rules_js"):
        raise ValueError("Use native Connect Four snapshots only.")
    iteration = int(payload["iteration"])
    if source.iteration is not None and iteration != source.iteration:
        raise ValueError(f"{source.label} differs from its manifest iteration.")
    model = BoardGameNetwork(
        GAME.observation_shape, GAME.action_size, ModelConfig(**config["model"])
    )
    load_model_state_dict(model, payload["model_state_dict"])
    with torch.inference_mode():
        sample = torch.zeros((1, *GAME.observation_shape))
        frozen = torch.jit.freeze(torch.jit.trace(model.eval(), sample))
    return frozen, iteration


def play(case, evaluator, bot, search):
    state = GAME.initial_state()
    moves = list(case["opening"])
    for action in moves:
        state = GAME.next_state(state, action)
    while not GAME.is_terminal(state):
        # Anchor the RNG at each absolute ply. A previous tie on a divergent line
        # must not shift later tie-breaks or share state with search sampling.
        rng = np.random.default_rng([case["tie_seed"], len(moves)])
        if state.current_player == case["seat"]:
            action = (
                MCTS(GAME, evaluator, search, rng)
                .search(state, temperature=TEMPERATURE, add_exploration_noise=False)
                .action
            )
        else:
            action = bot.select_action(state, rng).action
        moves.append(int(action))
        state = GAME.next_state(state, int(action))
    value = GAME.terminal_value(state, case["seat"])
    return {
        **case,
        "moves": moves,
        "result": {1: "W", 0: "D", -1: "L"}[value],
        "score": (value + 1) / 2,
    }


def score_range(source, cases, simulations, fast_reference):
    torch.set_num_threads(1)
    model, iteration = load_snapshot(source)
    evaluator = TorchPolicyValueEvaluator(GAME, model, torch.device("cpu"))
    bot = Connect4BaselineBot()
    if fast_reference:
        from selfplay.evaluation import connect4_cpu

        evaluator.model = connect4_cpu.specialize(evaluator.model)
        evaluator = connect4_cpu._Memo(evaluator)
        if connect4_cpu._connect4 is not None:
            bot = connect4_cpu._DepthFive()
    search = MCTSConfig(simulations=simulations, c_puct=C_PUCT)
    try:
        return iteration, [play(case, evaluator, bot, search) for case in cases]
    finally:
        evaluator.close()


def paired_difference(first, other):
    """One equally weighted paired difference per opening, averaging both seats."""
    clusters = []
    for i in range(0, len(first), 2):
        clusters.append(statistics.mean(other[j]["score"] - first[j]["score"] for j in (i, i + 1)))
    delta = statistics.mean(clusters)
    se = statistics.stdev(clusters) / math.sqrt(len(clusters))
    return {
        "openings": len(clusters),
        "delta": delta,
        "opening_cluster_se": se,
        # No observed spread cannot establish a zero-width confidence interval.
        "approximate_95_interval": [delta - 1.96 * se, delta + 1.96 * se] if se else None,
    }


def record(games):
    return {
        "wins": sum(row["result"] == "W" for row in games),
        "draws": sum(row["result"] == "D" for row in games),
        "losses": sum(row["result"] == "L" for row in games),
        "expected_score": statistics.mean(row["score"] for row in games),
    }


def summarize(plan, results):
    labels = [s["label"] for s in plan["snapshots"]]
    for label in labels:
        games = results[label]["games"]
        for case, row in zip(plan["games"], games, strict=True):
            if row is None or any(row[k] != v for k, v in case.items()):
                raise ValueError(f"Missing or mismatched panel game for {label}.")
        results[label].update(record(games))
        results[label]["by_seat"] = {
            str(seat): record([row for row in games if row["seat"] == seat]) for seat in (0, 1)
        }
    return {
        "plan": plan,
        "results": results,
        "baseline": labels[0],
        "difference_from_baseline": {
            name: paired_difference(results[labels[0]]["games"], results[name]["games"])
            for name in labels[1:]
        },
        "move_format": "Zero-based columns, including the three opening plies. Seat 0 starts.",
        "uncertainty": (
            "Unadjusted normal intervals across opening pairs for these fixed models only. "
            "Small panels can mislead. A null interval means zero observed spread. "
            "No training or checkpoint-selection uncertainty is included."
        ),
    }


def shards(snapshots, cases, workers):
    # Keep both seats together and cap each task at 32 games, as in the Studio scorer.
    size = 2 * min(16, math.ceil(len(snapshots) * len(cases) / (2 * workers)))
    for source in snapshots:
        for i in range(0, len(cases), size):
            yield source, i, cases[i : i + size]


def score(snapshots, plan, workers, fast_reference):
    cases = plan["games"]
    results = {s.label: {"games": [None] * len(cases)} for s in snapshots}
    tasks = list(shards(snapshots, cases, workers))
    completed = 0
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pending = {
            pool.submit(score_range, s, part, plan["simulations"], fast_reference): (
                s.label,
                start,
                len(part),
            )
            for s, start, part in tasks
        }
        for future in as_completed(pending):
            label, start, count = pending[future]
            iteration, rows = future.result()
            if len(rows) != count:
                raise RuntimeError("Incomplete panel shard.")
            results[label]["iteration"] = iteration
            results[label]["games"][start : start + count] = rows
            completed += count
            print(f"{completed}/{len(cases) * len(snapshots)} games", file=sys.stderr, flush=True)
    return {
        "workers": workers,
        "fast_reference_requested": fast_reference,
        **summarize(plan, results),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run", action="append", metavar="LABEL=DIR")
    inputs.add_argument("--checkpoint", action="append", metavar="LABEL=PATH")
    parser.add_argument("--minutes", type=float, help="Common wall cutoff for --run.")
    parser.add_argument("--games", type=int, default=128, help="Even count per model, 4 to 686.")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--simulations", type=int, default=384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fast-reference", action="store_true")
    parser.add_argument("--output", required=True, type=Path, help="Dedicated experiment folder.")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.run) != (args.minutes is not None):
        parser.error("--minutes is required with --run and unavailable with --checkpoint.")
    if args.run and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("Choose a positive finite wall budget.")
    if min(args.simulations, args.workers) <= 0:
        parser.error("Choose positive simulations and workers.")
    try:
        sources = [snapshot(spec, args.minutes) for spec in (args.run or args.checkpoint)]
        plan = plan_for(sources, args.minutes, args.games, args.seed, args.simulations)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "plan.json"
        if path.exists():
            if json.loads(path.read_bytes()) != plan:
                parser.error("Plan changed. Use the original inputs or a fresh experiment folder.")
        else:
            with path.open("x") as stream:
                json.dump(plan, stream, indent=2, allow_nan=False)
        for source in sources:
            when = "" if source.elapsed is None else f" at {source.elapsed:.3f} wall minutes"
            stage = f" ({source.tier} {source.iteration})" if source.tier else ""
            print(f"{source.label} uses {source.path.name}{stage}{when}")
        print(f"Frozen panel at {path}", flush=True)
        if args.plan_only:
            return
        output = args.output / "result.json"
        if output.exists():
            parser.error("This experiment has a result. Choose a new output folder.")
        report = score(sources, plan, args.workers, args.fast_reference)
        with output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        for label, item in report["results"].items():
            counts = f"{item['wins']}W {item['draws']}D {item['losses']}L"
            seats = item["by_seat"]
            split = f"P1 {seats['0']['expected_score']:.4f}, P2 {seats['1']['expected_score']:.4f}"
            print(f"{label} scored {item['expected_score']:.4f} ({counts}, {split})")
        for label, item in report["difference_from_baseline"].items():
            print(
                f"{label} minus {report['baseline']} = {item['delta']:+.4f} "
                f"(SE across openings {item['opening_cluster_se']:.4f})"
            )
        print(f"Saved {output}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
