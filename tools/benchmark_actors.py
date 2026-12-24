"""Run a real Studio learner and actors for a short training window.

The game, tier, simulation count, replay passes and seed stay fixed. Different
concurrency changes which games finish and when new weights become available.
This measures throughput. Use benchmark_studio_strength.py to measure strength.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

from selfplay.config.tiers import TIER_ORDER
from selfplay.studio.curriculum import StudioRunner
from selfplay.studio.jobs import create
from selfplay.studio.worker import Run
from selfplay.training.curriculum import empty_stage_manifest


class TrainingOnly(Run):
    """No final Bushnell evaluation. Keep normal data collection and checkpoint writes."""

    def evaluate(self, game, pipeline):
        pass


def trial(design: str, tier: str, device: str, seconds: float, width: int, batch_width: int):
    class FixedTier(StudioRunner):
        @classmethod
        def create(cls, settings, **kwargs):
            runner = super().create(settings, **kwargs)
            runner.manifest.update(
                stages=[empty_stage_manifest(tier)], stage_tiers=[tier], current_stage_tier=tier
            )
            runner.manifest["probe"]["start_tier"] = tier
            return runner

        def build_chunk_config(self, **kwargs):
            config = super().build_chunk_config(**kwargs)
            config.self_play.workers = width
            config.self_play.inference_batch_size = batch_width
            # Include the exact lag snapshots for tiers which normally promote.
            if tier in ("Small", "Medium"):
                config.evaluation.compare_with_checkpoint_lag_interval = 1
            return config

    with tempfile.TemporaryDirectory() as root:
        path = create(
            Path(root), design, "extended", device=device, max_tier=tier, max_minutes=seconds / 60
        )
        run = TrainingOnly(path)
        run.runner_class = FixedTier
        start = time.perf_counter()
        try:
            run.run()
        except ValueError as exc:
            if "before the first training update" not in str(exc):
                raise
        wall = time.perf_counter() - start
        data = run.data
        duration = data["elapsed_training"]
        timing = [
            row["metrics"]
            for log in path.glob("curriculum/*/stages/*/chunk_*/metrics.jsonl")
            for line in log.read_text(encoding="utf-8").splitlines()
            if (row := json.loads(line))["stream"] == "timing"
        ]
        return dict(
            game=data["game"],
            device=data["device"],
            tier=data["tier"],
            simulations=data["simulations"],
            width=width,
            batch_width=batch_width,
            actor_processes=width // batch_width,
            seconds_requested=seconds,
            training_wall_seconds=duration,
            total_wall_seconds=wall,
            games=data["games"],
            iterations=len(timing),
            training_steps=data["training_steps"],
            examples_fed_to_learner=sum(int(t["examples_added_since_last_step"]) for t in timing),
            optimizer_seconds=run.timing["training"],
            waiting_for_games_seconds=run.timing.get("learner_idle", 0.0),
            checkpoint_seconds=sum(t["checkpoint_seconds"] for t in timing),
            mean_policy_versions_behind=sum(t["actor_policy_lag_sum"] for t in timing)
            / max(1, sum(t["games_completed_since_last_step"] for t in timing)),
            max_policy_versions_behind=max((t["actor_policy_lag_max"] for t in timing), default=0),
            games_per_second=data["games"] / duration,
            updates_per_second=data["training_steps"] / duration,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--tier", choices=TIER_ORDER, default="Small")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--widths", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument(
        "--batch-width", type=int, help="Games per process. Defaults to all active games."
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--design", type=Path, help="Local built-in or embedded rules only")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.repeat < 1:
        parser.error("Choose positive seconds and repeats.")
    if min(args.widths) < 1 or max(args.widths) > 128:
        parser.error("Choose between 1 and 128 active games.")
    if args.batch_width is not None and (
        args.batch_width <= 0 or any(w % args.batch_width != 0 for w in args.widths)
    ):
        parser.error("Choose a positive batch width that divides every active game count.")
    design = (
        args.design.read_text(encoding="utf-8")
        if args.design
        else "# Four in a Row\n\n<!-- selfplay: connect4 -->"
    )
    results = []
    for i in range(args.repeat):
        for width in args.widths[:: -1 if i % 2 else 1]:
            row = trial(
                design, args.tier, args.device, args.seconds, width, args.batch_width or width
            )
            results.append(row)
            print(
                f"{args.tier} · {width} slots · {row['actor_processes']} actors · "
                f"{row['games']} games · "
                f"{row['training_steps']} updates · {row['updates_per_second']:.2f} updates/s",
                file=sys.stderr,
                flush=True,
            )
    print(json.dumps({"torch": str(torch.__version__), "trials": results}, indent=2))


if __name__ == "__main__":
    main()
