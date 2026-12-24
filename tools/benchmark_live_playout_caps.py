"""Measure playout caps with Studio's continuous actors at two wall-clock budgets.

Only the benchmark's spawned actors change search depth. The learner, replay
reserve, policy publication and evaluation searches retain their usual settings.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from benchmark_playout_caps import capped_game, learner, match, openings, score, summary

from selfplay.training import continuous
from selfplay.utils.device import synchronize_torch_device


def actor(*args, probability, record_choices=False):
    """Run in the child only. A single actor can have both depths in flight."""
    base_steps = continuous.AlphaZeroPipeline.self_play_steps
    counts = {}

    def count_before_filter(stream, index):
        from selfplay.studio.cadence import count_choices

        outcome = yield from stream
        counts[index] = count_choices(outcome.examples)
        return outcome

    if record_choices:
        # The controller credits every real choice even when the learner
        # only sees a subset. Empty training games still carry this count.
        config, control, queue, *rest = args

        class Results:
            def put(self, result):
                if "game_index" in result:
                    result["choices_before_filter"] = counts.pop(result["game_index"])
                queue.put(result)

        args = (config, control, Results(), *rest)

    def steps(self, iteration, game_index, evaluator, replay_config, game_seed, game):
        original = base_steps(
            self, iteration, game_index, evaluator, replay_config, game_seed, game
        )
        if record_choices:
            original = count_before_filter(original, game_index)
        rng = np.random.default_rng([game_seed, 83729])
        return capped_game(original, rng, max(2, self.config.mcts.simulations // 5), probability)

    class MixedSearch(continuous.ActorSearch):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            if self.simulations is not None or self._tree_limit:
                raise ValueError("This trial needs fixed actor slots and no startup cap")
            self.frontier._allow_mixed_budgets = True

    with (
        patch.object(continuous.AlphaZeroPipeline, "self_play_steps", steps),
        patch.object(continuous, "ActorSearch", MixedSearch),
    ):
        continuous._continuous_actor_main(*args)


def train(pipe, arm, args, progress):
    cfg = pipe.config
    folder = args.out / f"{cfg.seed}-{arm}"
    cfg.training.wall_clock_limit_minutes = (args.seconds + 30) / 60
    cfg.evaluation.enabled = False  # Only the independent paired matches below.
    probability = args.probability if arm == "caps" else 1.0
    totals = Counter()
    backends = Counter()
    snapshots = {}
    next_log = 0

    def count_games(results):
        for result in results:
            totals["games"] += 1
            targets = len(result["examples"])
            totals["empty"] += int(targets == 0)
            totals["targets"] += targets
            totals["moves"] += result["move_count"]
            totals["truncated"] += int(result["truncated"])
            backends[result["search_backend"]] += 1
        return {}

    def record(iteration, train_metrics, timing):
        nonlocal next_log
        elapsed = time.perf_counter() - pipe.chunk_start_counter
        if not np.isfinite(train_metrics["total_loss"]):
            raise ArithmeticError("Non-finite training loss")
        totals["updates"] += int(timing["training_steps_executed"])
        totals["learner_s"] += timing["training_seconds"]
        totals["wait_s"] += timing["learner_idle_seconds"]
        totals["lag_sum"] += timing["actor_policy_lag_sum"]
        row = dict(
            totals,
            iteration=iteration,
            total_s=elapsed,
            backends=dict(backends),
            replay_games=pipe.replay_buffer.game_count(),
            replay_examples=len(pipe.replay_buffer),
            policy_version=int(timing["published_policy_version"]),
        )
        with (folder / "progress.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        for label, budget in (("early", args.early), ("late", args.seconds)):
            if label not in snapshots and elapsed >= budget:
                snapshots[label] = row
                torch.save(
                    dict(
                        model_state_dict=pipe.model.state_dict(),
                        iteration=iteration,
                        config=asdict(cfg),
                        probability=probability,
                    ),
                    folder / f"{label}.pt",
                )
                (folder / "snapshots.json").write_text(json.dumps(snapshots, indent=2))
        if elapsed >= next_log or elapsed >= args.seconds:
            progress(
                f"Seed {cfg.seed} · {arm} · {elapsed:.1f}/{args.seconds:g} s",
                f"{totals['games']} games · {totals['targets']} targets · "
                f"{totals['updates']} updates",
            )
            next_log = elapsed + 15
        return elapsed >= args.seconds

    pipe.on_iteration = record
    pipe.collection_metrics = count_games
    synchronize_torch_device(pipe.device)
    pipe.chunk_start_counter = time.perf_counter()
    with patch.object(
        continuous, "_continuous_actor_main", partial(actor, probability=probability)
    ):
        result = pipe.run()
    if result["stop_reason"] != "requested_stop" or len(snapshots) != 2:
        raise RuntimeError(f"Missed a benchmark checkpoint in {folder}")
    if snapshots["early"]["iteration"] >= snapshots["late"]["iteration"]:
        raise RuntimeError("The time budgets need at least two separate training updates.")
    return snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="mps", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 71])
    parser.add_argument("--probability", type=float, default=0.5)
    parser.add_argument("--early", type=float, default=70)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--eval-sims", type=int, default=384)
    parser.add_argument("--opening", type=int, default=6)
    parser.add_argument("--monitor", type=Path)
    args = parser.parse_args()
    if not 0 < args.probability < 1 or not 0 < args.early < args.seconds < float("inf"):
        parser.error("Use a probability inside (0, 1) and two positive increasing time budgets")
    if (
        len(set(args.seeds)) != len(args.seeds)
        or args.pairs < 1
        or args.eval_sims < 2
        or args.opening < 0
    ):
        parser.error("Check the distinct seeds, opening length, match count and search budget")
    raw = json.loads(args.config.read_text())
    if raw["self_play"]["inference_batch_size"] <= 1:
        parser.error("The benchmark requires batched actors")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(
        json.dumps(dict(config=raw, args=vars(args)), default=str, indent=2)
    )
    torch.set_num_threads(1)
    monitor = None
    if args.monitor:
        for path in Path.cwd().glob(".codex-jobs/*/status.json"):
            if json.loads(path.read_text())["supervisor_pid"] == os.getppid():
                monitor = path.parent
                break

    def progress(phase, detail):
        print(time.strftime("%T"), phase, detail, flush=True)
        if monitor:
            subprocess.run(
                [
                    sys.executable,
                    str(args.monitor),
                    "update",
                    str(monitor),
                    "--phase",
                    phase,
                    "--message",
                    detail,
                ],
                stdout=subprocess.DEVNULL,
                check=False,
            )

    matches = {"early": {}, "late": {}}
    runs = {}
    for index, seed in enumerate(args.seeds):
        models = {
            k: learner(raw, seed, args.out / f"{seed}-{k}", args.device) for k in ("full", "caps")
        }
        if not all(
            torch.equal(a, b)
            for a, b in zip(
                models["full"].model.parameters(), models["caps"].model.parameters(), strict=True
            )
        ):
            raise RuntimeError("Initial weights differ")
        runs[seed] = {}
        for arm in ("full", "caps") if index % 2 == 0 else ("caps", "full"):
            progress(f"Seed {seed} · {arm}", "Starting self-play actors and learner")
            runs[seed][arm] = train(models[arm], arm, args, progress)
        lines = openings(models["full"].game, args.pairs, args.opening, seed)
        for label in matches:
            trial = torch.load(
                args.out / f"{seed}-caps" / f"{label}.pt", weights_only=True, map_location="cpu"
            )
            models["caps"].model.load_state_dict(trial["model_state_dict"])
            pairs = matches[label][seed] = []
            for start in range(0, args.pairs, 32):
                block = match(models, lines[start : start + 32], args.eval_sims, seed + start)
                pairs.extend(block)
                with (args.out / f"{label}-matches.jsonl").open("a") as f:
                    for pair in block:
                        print(json.dumps(dict(seed=seed, **pair)), file=f)
                progress(
                    f"Seed {seed} · {label} · {len(pairs)}/{args.pairs} opening pairs",
                    f"Random caps {score(pairs)['score']:.1%} · {args.eval_sims} simulations each",
                )
            rows = [
                dict(arm=k, **s[k]["late" if k == "full" else label])
                for s in runs.values()
                for k in ("full", "caps")
            ]
            fields = (
                "games",
                "moves",
                "targets",
                "updates",
                "empty",
                "truncated",
                "wait_s",
                "learner_s",
                "total_s",
            )
            result = summary(rows, matches[label], fields=fields)
            (args.out / f"{label}-summary.json").write_text(
                json.dumps(result, indent=2, allow_nan=False)
            )
            progress(
                f"{index + 1}/{len(args.seeds)} seeds · {label}",
                f"Score {result['score']:.1%} · games/s {result['games_per_second_ratio']:.2f}x",
            )


if __name__ == "__main__":
    main()
