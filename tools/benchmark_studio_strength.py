#!/usr/bin/env python3
"""Measure the staged Studio recipe against the March 30 Connect Four benchmark.

Example: python tools/benchmark_studio_strength.py --device gpu --root runs
Use --evaluate RUN_DIRECTORY to repeat only the retrospective CPU bot matches.
The reference bot never contributes to training or promotion.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from evaluate_curriculum_benchmark_retrospective import (
    ReferenceBotEvaluator,
    checkpoint_at_or_before,
    evaluation_targets,
    normalized_auc,
    reference_score,
)
from filelock import FileLock

from selfplay.config.tiers import tier_normalized_checkpoint_lags
from selfplay.studio.curriculum import StudioRunner
from selfplay.studio.jobs import MAX_SEED, create, finish, load, save
from selfplay.studio.strength import baseline, normalized_step_auc, unique_scores
from selfplay.studio.worker import Run
from selfplay.training.checkpoints import save_checkpoint, update_latest_alias
from selfplay.training.pipeline import AlphaZeroPipeline

BASELINE = baseline()
HERE = Path(__file__).resolve().parents[1]


class Progress:
    """Optional monitor integration, outside the installed application."""

    def __init__(self, monitor: Path | None, state_root: Path):
        self.monitor = monitor
        self.job = None
        if monitor:
            self.job = next(
                p.parent
                for p in state_root.glob("*/status.json")
                if load(p).get("process_pid") == os.getpid()
            )

    def __call__(self, phase, message):
        print(f"{phase} | {message}", file=sys.stderr, flush=True)
        if self.job:
            subprocess.run(
                [
                    sys.executable,
                    str(self.monitor),
                    "update",
                    str(self.job),
                    "--phase",
                    phase,
                    "--message",
                    message,
                ],
                stdout=subprocess.DEVNULL,
                check=False,
            )


class MeasuredRunner(StudioRunner):
    """Archive only lightweight snapshots used by the retrospective evaluator."""

    # Keep the original write schedule for timed measurements. capture()
    # reuses each periodic reference and charges other saves to both clocks.
    archive_final_tier_references = True
    pipeline = None
    started = None

    def make_pipeline(self, config):
        if self.started is None:
            self.started = time.monotonic()
            self.records = {}
        self.chunk_start = time.monotonic()
        self.training_offset = sum(float(s["wall_seconds"]) for s in self.manifest["stages"])
        self.pipeline = super().make_pipeline(config)
        if not self.records:
            self.capture(0, 0)
        return self.pipeline

    def training_seconds(self):
        return self.training_offset + time.monotonic() - self.chunk_start

    def capture(self, iteration, seconds, training=None):
        path = self.studio.path / "strength"
        # Overwrite the most recent candidate for the next measurement boundary.
        # This keeps only one set of weights per requested point on disk.
        if training is None:
            training = self.training_seconds() if seconds else 0
        deadline = self.studio.data["max_minutes"] * 60
        if seconds > deadline:
            return
        source = self.pipeline._reference_snapshot_path(iteration)
        if iteration and not source.is_file():
            # The final tier saves fewer lag opponents. Charge its extra save to
            # both clocks before choosing a slot so a late model cannot replace
            # the last eligible one. save_checkpoint replaces the inode atomically.
            source = path / ".candidate.pt"
            start = time.monotonic()
            save_checkpoint(source, self.pipeline.model, self.pipeline.config, iteration)
            duration = time.monotonic() - start
            seconds += duration
            training += duration
            if seconds > deadline:
                source.unlink(missing_ok=True)
                return
        slot = math.ceil(training / self.studio.interval_seconds)
        checkpoint = path / f"point-{slot:04}.pt"
        if iteration:
            update_latest_alias(source, checkpoint)
            if source.name == ".candidate.pt":
                source.unlink(missing_ok=True)
        else:
            save_checkpoint(checkpoint, self.pipeline.model, self.pipeline.config, iteration)
        self.records[slot] = dict(
            checkpoint_path=str(checkpoint),
            wall_elapsed_minutes=seconds / 60,
            training_elapsed_minutes=training / 60,
            iteration=iteration,
            stage_tier=self.current_stage()["tier"],
        )
        save(
            path / "snapshots.json",
            {
                "interval_minutes": self.studio.interval_seconds / 60,
                "records": list(self.records.values()),
            },
        )

    def on_iteration(self, iteration, training, timing):
        stop = super().on_iteration(iteration, training, timing)
        seconds = time.monotonic() - self.started
        # A long update can straddle the next sample. Keep the latest candidate
        # on every update and never re-stamp it after chunk teardown.
        self.capture(iteration, seconds, self.training_seconds())
        return stop

    def run_chunk(self, **kwargs):
        try:
            return super().run_chunk(**kwargs)
        finally:
            self.pipeline = None


class MeasuredRun(Run):
    runner_class = MeasuredRunner

    def __init__(self, path, progress, interval):
        super().__init__(path)
        self.progress = progress
        self.interval_seconds = 60 * interval
        self.last_report = 0.0
        self.last_phase = None

    def update(self, **fields):
        super().update(**fields)
        data = self.data
        now = time.monotonic()
        match = data.get("controller")
        phase = match["phase"] if match else data["stage"]
        if now - self.last_report < 45 and self.last_phase == phase:
            return
        self.last_report = now
        self.last_phase = phase
        if phase == "Training" and data.get("tier"):
            message = (
                f"{data['tier']} · {data['games']} games · {data['training_steps']} updates · "
                f"{data.get('elapsed_training', 0) / 60:.1f} of {data['max_minutes']:g} budget min"
            )
        else:
            message = data["detail"]
        self.progress(phase, message)


def score(record, games, path):
    torch.set_num_threads(1)
    evaluator = ReferenceBotEvaluator(
        path / "strength" / f"eval-{os.getpid()}", eval_games=games, eval_workers=1, seed=7
    )
    try:
        return evaluator.evaluate(Path(record["checkpoint_path"]))
    finally:
        evaluator.close()


def score_range(record, first, count, path, fast_cpu=False):
    torch.set_num_threads(1)
    evaluator = ReferenceBotEvaluator(
        path / "strength" / f"eval-{os.getpid()}",
        eval_games=count,
        eval_workers=1,
        seed=7,
        fast_cpu=fast_cpu,
    )
    try:
        started = time.monotonic()
        rows = evaluator.play_range(Path(record["checkpoint_path"]), first)
        return rows, time.monotonic() - started
    finally:
        evaluator.close()


def scoring_tasks(points, workers):
    """Split long matches so the final snapshot doesn't leave most CPU cores idle."""
    total = sum(point["games"] for point in points)
    size = max(1, min(32, math.ceil(total / workers)))
    for point in reversed(points):
        for first in range(0, point["games"], size):
            yield point, first, min(size, point["games"] - first)


def select_points(records, duration, args):
    """Use the last eligible snapshot for every tick, including the final one.

    A chunk can finish slightly after its limit, e.g. while saving a checkpoint.
    The final Bushnell model may therefore be newer than the comparison horizon.
    """
    eligible = [r for r in records if r["wall_elapsed_minutes"] <= duration + 1e-9]
    if not eligible or min(r["wall_elapsed_minutes"] for r in eligible) > 1e-9:
        raise ValueError("No checkpoint was ready at the requested benchmark time.")
    # Older Studio records logged wall time only. Keep their sampling cadence
    # instead of inventing training times across gaps between chunks.
    training_ticks = all("training_elapsed_minutes" in r for r in eligible)
    clock = "training_elapsed_minutes" if training_ticks else "wall_elapsed_minutes"
    horizon = max(r[clock] for r in eligible) if training_ticks else duration
    points = evaluation_targets(
        total_minutes=horizon,
        interval_minutes=args.interval,
        eval_games=args.games,
        final_eval_games=args.final_games,
    )
    for point in points:
        tick = point["target_wall_minutes"]
        if training_ticks:
            chosen = max(
                (r for r in eligible if r[clock] <= tick + 1e-9),
                key=lambda r: (r[clock], r["iteration"]),
            )
            point["target_training_minutes"] = tick
            point["target_wall_minutes"] = (
                duration if point["kind"] == "final" else chosen["wall_elapsed_minutes"]
            )
        else:
            chosen = checkpoint_at_or_before(eligible, tick)
        point.update(chosen)
    return points


def reuse_scores(previous, result):
    """Resume only matching completed games already scored for this exact run."""
    if result.get("reference_seed") is not None:
        effective = previous.get("reference_seed", result.get("training_seed"))
        if effective != result["reference_seed"]:
            raise ValueError("The archived scores used a different reference seed.")
    for field in ("id", "bot", "minutes"):
        if previous[field] != result[field]:
            raise ValueError("The archived scores refer to a different experiment.")
    fields = (
        "target_wall_minutes",
        "games",
        "stage_tier",
        "iteration",
        "checkpoint_path",
        "wall_elapsed_minutes",
    )
    completed = {
        tuple(old[field] for field in fields): old
        for old in previous["points"]
        if "reference_score" in old and "metrics" in old
    }
    for point in result["points"]:
        old = completed.get(tuple(point[field] for field in fields))
        if old is not None:
            for field in ("reference_score", "metrics", "evaluation_seconds", "worker_seconds"):
                if field in old:
                    point[field] = old[field]
            point["fast_reference_requested"] = old.get(
                "fast_reference_requested", previous.get("fast_reference_requested", False)
            )
            result["checked"] += 1


def validate_archive(data, archive, interval):
    """Only rank a finished, time-limited benchmark with a real training trace."""
    if data.get("profile") != "extended" or data.get("game") != "connect4":
        raise ValueError("This benchmark requires an extended Four in a Row run.")
    duration = data.get("max_minutes") or 0
    if (
        data.get("status") != "completed"
        or data.get("stop_reason") != "max_wall_clock_limit"
        or duration <= 0
        or not math.isfinite(duration)
        or not data.get("elapsed_training", 0) >= 60 * duration - 1e-6
        or data.get("training_steps", 0) <= 0
    ):
        raise ValueError("Training must finish its full time budget before comparison.")
    if not any(
        p["iteration"] > 0 and 0 < p["wall_elapsed_minutes"] <= duration + 1e-9
        for p in archive["records"]
    ):
        raise ValueError("No trained checkpoint was recorded inside the time budget.")
    cadence = archive.get("interval_minutes")
    if cadence is not None:
        ratio = interval / cadence
        if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-9):
            raise ValueError(f"Choose a multiple of the saved {cadence:g}-minute interval.")


def comparison_notes(data, args, sampling):
    notes = []
    if data["max_minutes"] != 120:
        notes.append("The March run used a 120-minute budget.")
    elif (args.interval, args.games, args.final_games) != (5, 32, 128):
        notes.append("The March run used 32 games every five training minutes and 128 at the end.")
    if sampling != "training":
        notes.append("This run sampled by wall time. March sampled by training time.")
    recipe = data.get("recipe") or {}
    if recipe.get("seed") != 7:
        notes.append("The training seed differs from the March settings.")
    expected = dict(
        chunk_minutes=10,
        probe_rollouts=32,
        lag_games=32,
        minimum_dwell_minutes=20,
        plateau_expected_score_threshold=0.6,
        plateau_confirmations_required=2,
    )
    if data.get("tiers") != ["Small", "Medium", "Large"] or any(
        recipe.get(k) != v for k, v in expected.items()
    ):
        notes.append("The training schedule differs from the March settings.")
    for check in data.get("checks", []):
        if check.get("short") is None:
            continue
        actual = (check.get("short_lag"), check.get("long_lag"))
        if actual != tuple(tier_normalized_checkpoint_lags(check["tier"])):
            notes.append("Some promotion checks used older snapshots than the March schedule.")
            break
    return notes


def evaluate(path, args, progress):
    data = load(path / "status.json")
    duration = data["max_minutes"]
    archive = load(path / "strength" / "snapshots.json")
    validate_archive(data, archive, args.interval)
    points = select_points(archive["records"], duration, args)
    result = dict(
        baseline=BASELINE,
        minutes=duration,
        bot="connect4_depth5",
        reference_seed=7,
        training_seed=data.get("recipe", {}).get("seed", 7),
        id=path.name,
        points=points,
        selection="latest eligible snapshot, bounded by the wall-clock horizon",
        sampling="training" if "target_training_minutes" in points[0] else "wall",
        integration="step",
        fast_reference_requested=getattr(args, "fast_reference", False),
        checked=0,
    )
    result["comparison_notes"] = comparison_notes(data, args, result["sampling"])
    out = path / "strength.json"
    if args.reuse_scores and out.exists():
        previous = load(out)
        reuse_scores(previous, result)
        if previous.get("selection") != result["selection"]:
            # Keep separately the measurements using the later end-of-run model.
            save(path / "strength" / "end-of-run-scores.json", previous)
    save(out, result)
    pending = [point for point in points if "reference_score" not in point]
    total = sum(point["games"] for point in points)
    finished = total - sum(point["games"] for point in pending)
    progress("Strength", f"Scoring {len(pending)} snapshots against the depth-five bot")
    # Keep one worker per match for ordinary samples. For longer matches, game
    # indices are global to the sample, independent of how workers are scheduled.
    partial = {id(point): [None] * point["games"] for point in pending}
    fast_cpu = getattr(args, "fast_reference", False)
    scoring_start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(score_range, point, first, count, path, fast_cpu): (point, first, count)
            for point, first, count in scoring_tasks(pending, args.workers)
        }
        for future in concurrent.futures.as_completed(futures):
            point, first, count = futures[future]
            batch, elapsed = future.result()
            if len(batch) != count:
                raise RuntimeError("The reference bot did not finish its assigned games.")
            rows = partial[id(point)]
            rows[first : first + count] = batch
            point["worker_seconds"] = point.get("worker_seconds", 0.0) + elapsed
            point["fast_reference_requested"] = fast_cpu
            finished += count
            result.update(evaluated_games=finished, total_games=total)
            detail = f"{finished}/{total} games"
            if None not in rows:
                metrics = AlphaZeroPipeline._summarize_match_results("vs_bot", rows)
                point.update(metrics=metrics, reference_score=reference_score(metrics))
                result["checked"] += 1
                detail += (
                    f" · minute {point['target_wall_minutes']:.2f}"
                    f" · score {point['reference_score']:.4f}"
                )
            save(out, result)
            progress("Strength", f"{result['checked']}/{len(points)} snapshots · {detail}")
    result.update(
        evaluated_games=finished,
        total_games=total,
        scoring_wall_seconds=time.monotonic() - scoring_start,
        final_expected_score=points[-1]["reference_score"],
        normalized_auc=normalized_step_auc(points, duration),
        distinct_checkpoints=len(unique_scores(points)),
        target_trapezoid_auc=normalized_auc(points, duration),
    )
    if not result["comparison_notes"]:
        result["difference_from_march"] = {
            key: result[key] - BASELINE[key] for key in ("final_expected_score", "normalized_auc")
        }
    save(out, result)
    print(
        f"Final score {result['final_expected_score']:.4f}, normalized AUC "
        f"{result['normalized_auc']:.4f}. Saved {out}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--search-device", default="same")
    parser.add_argument("--minutes", type=float, default=120.0)
    parser.add_argument(
        "--seed",
        type=int,
        help="Training, probe and Bushnell seed (default 7). Bot seed stays 7.",
    )
    parser.add_argument("--evaluation-games", type=int, default=500)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--final-games", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--fast-reference",
        action="store_true",
        help="Use exact CPU position reuse and optional Connect 4 reference accelerators.",
    )
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument(
        "--reuse-scores",
        action="store_true",
        help="With --evaluate, keep scores for matching checkpoints and budgets.",
    )
    parser.add_argument("--monitor", type=Path)
    args = parser.parse_args()
    if (
        not math.isfinite(args.interval)
        or min(args.interval, args.games, args.final_games, args.workers) <= 0
    ):
        parser.error("Choose positive sample sizes, interval and workers.")
    if args.seed is not None:
        if not 0 <= args.seed <= MAX_SEED:
            parser.error(f"Choose a seed between 0 and {MAX_SEED}.")
        if args.evaluate:
            parser.error("--seed applies to new training only.")
    if args.reuse_scores and not args.evaluate:
        parser.error("--reuse-scores requires --evaluate.")
    progress = Progress(args.monitor, args.root / ".monitors")
    path = args.evaluate
    if path is None:
        text = (HERE / "examples" / "four-in-a-row.md").read_text(encoding="utf-8")
        path = create(
            args.root,
            text,
            "extended",
            device=args.device,
            search_device=args.search_device,
            max_minutes=args.minutes,
            evaluation_games=args.evaluation_games,
            seed=args.seed if args.seed is not None else 7,
        )
        print(f"Run directory: {path}", flush=True)
        with FileLock(str(path / "worker.lock"), timeout=0):
            try:
                MeasuredRun(path, progress, args.interval).run()
            except BaseException as exc:
                finish(
                    path,
                    "stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
                    str(exc) or type(exc).__name__,
                )
                raise
    # Publishing the Bushnell result frees the GPU. Keep a separate ownership
    # signal so Studio can display CPU scoring and detect an interrupted run.
    with FileLock(str(path / "strength" / "score.lock"), timeout=0):
        evaluate(path, args, progress)


if __name__ == "__main__":
    main()
