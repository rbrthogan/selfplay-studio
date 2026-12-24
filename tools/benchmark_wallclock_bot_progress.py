#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.tiers import build_tier_config, save_tier_config
from selfplay.games import create_game
from selfplay.probe import GameProbe
from selfplay.training.checkpoints import load_checkpoint, load_checkpoint_payload
from selfplay.training.pipeline import AlphaZeroPipeline

plt.style.use("seaborn-v0_8-whitegrid")

COLORS = {
    "synchronous": "#2563eb",
    "continuous": "#dc2626",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed wall-clock training benchmarks and compare progress vs the reference bot."
        ),
    )
    parser.add_argument("--game", default="checkers", help="Game to benchmark.")
    parser.add_argument("--tier", default="Small", help="Tier config to benchmark.")
    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=30.0,
        help="Training wall-clock budget for each mode.",
    )
    parser.add_argument(
        "--eval-every-minutes",
        type=float,
        default=5.0,
        help="Wall-clock interval between external bot evaluations.",
    )
    parser.add_argument(
        "--eval-games",
        type=int,
        default=16,
        help="Games per bot evaluation snapshot.",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=4,
        help="CPU workers for bot evaluations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Base RNG seed.",
    )
    parser.add_argument(
        "--run-root",
        default="runs/benchmarks",
        help="Root directory for benchmark outputs.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100_000,
        help="Upper bound on training iterations. Runs are still stopped by wall clock.",
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def snapshot_tree(root: psutil.Process) -> tuple[dict[int, float], int, int]:
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        processes = [root]
    snapshot: dict[int, float] = {}
    rss_bytes = 0
    process_count = 0
    for process in processes:
        try:
            if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                continue
            cpu_times = process.cpu_times()
            snapshot[process.pid] = float(cpu_times.user + cpu_times.system)
            rss_bytes += int(process.memory_info().rss)
            process_count += 1
        except psutil.Error:
            continue
    return snapshot, rss_bytes, process_count


class ProcessSampler:
    def __init__(self, proc: subprocess.Popen[str], output_path: Path) -> None:
        self.proc = proc
        self.output_path = output_path
        self.samples: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="benchmark-sampler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)
        self.output_path.write_text(json.dumps(self.samples, indent=2), encoding="utf-8")

    def _run(self) -> None:
        try:
            root = psutil.Process(self.proc.pid)
        except psutil.Error:
            return
        started = time.perf_counter()
        prev_t = time.perf_counter()
        prev_snapshot, _, _ = snapshot_tree(root)
        psutil.cpu_percent(None)
        while not self._stop_event.is_set():
            if self.proc.poll() is not None:
                break
            time.sleep(1.0)
            now_t = time.perf_counter()
            snapshot, rss_bytes, process_count = snapshot_tree(root)
            delta_cpu = 0.0
            for pid, cpu_time in snapshot.items():
                delta_cpu += max(0.0, cpu_time - prev_snapshot.get(pid, 0.0))
            cpu_total = (delta_cpu / max(1e-9, now_t - prev_t)) * 100.0
            sample = {
                "timestamp": now_iso(),
                "elapsed_seconds": now_t - started,
                "cpu_percent_total": cpu_total,
                "rss_bytes": rss_bytes,
                "rss_mb": rss_bytes / (1024.0 * 1024.0),
                "process_count": process_count,
                "system_cpu_percent": psutil.cpu_percent(None),
            }
            self.samples.append(sample)
            prev_t = now_t
            prev_snapshot = snapshot


class BotEvaluator:
    def __init__(
        self,
        eval_root: Path,
        *,
        eval_games: int,
        eval_workers: int,
        seed: int,
    ) -> None:
        self.eval_root = eval_root
        self.eval_games = int(eval_games)
        self.eval_workers = int(eval_workers)
        self.seed = int(seed)
        self._pipeline: AlphaZeroPipeline | None = None

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.logger.close()
            self._pipeline = None

    def evaluate(self, checkpoint_path: Path) -> dict[str, Any]:
        payload = load_checkpoint_payload(checkpoint_path, map_location="cpu")
        iteration = int(payload.get("iteration", 0))
        if self._pipeline is None:
            config = load_experiment_config_from_mapping(payload["config"])
            config.training.device = "cpu"
            config.self_play.device = "cpu"
            config.evaluation.device = "cpu"
            config.self_play.workers = self.eval_workers
            config.evaluation.enabled = True
            config.evaluation.games_per_iteration = self.eval_games
            config.evaluation.reference_bot = "auto"
            config.evaluation.reference_bot_interval = 1
            config.evaluation.compare_with_random = False
            config.evaluation.compare_with_bootstrap = False
            config.evaluation.compare_with_checkpoint_lags = []
            config.logging.tensorboard = False
            config.self_play.keep_game_records = False
            config.self_play.record_root_visits = False
            config.self_play.game_record_budget = 0
            config.evaluation.keep_game_records = False
            config.evaluation.record_root_visits = False
            config.evaluation.game_record_budget = 0
            config.logging.root_dir = str(self.eval_root / "run")
            config.logging.checkpoint_dir = str(self.eval_root / "checkpoints")
            self._pipeline = AlphaZeroPipeline(config)
            self._pipeline.logger.close()
        assert self._pipeline is not None
        load_checkpoint(checkpoint_path, self._pipeline.model, map_location=self._pipeline.device)
        started = time.perf_counter()
        metrics = self._pipeline._run_evaluation(iteration, None)
        return {
            "checkpoint_path": str(checkpoint_path),
            "iteration": iteration,
            "metrics": metrics,
            "evaluation_seconds": time.perf_counter() - started,
        }


def build_training_config(
    *,
    bench_root: Path,
    game: str,
    tier: str,
    probe: Any,
    mode: str,
    iterations: int,
    seed: int,
) -> Any:
    config = build_tier_config(
        game,
        tier,
        probe,
        iterations=iterations,
        device="cpu",
        run_root=str(bench_root / "runs_base"),
        checkpoint_root=str(bench_root / "checkpoints_base"),
        seed=seed,
    )
    config.training.device = "mps"
    config.self_play.device = "cpu"
    config.evaluation.device = "cpu"
    config.training.mode = mode
    config.evaluation.enabled = False
    config.logging.tensorboard = False
    config.logging.flush_every = 1
    config.self_play.keep_game_records = False
    config.self_play.record_root_visits = False
    config.self_play.game_record_budget = 0
    config.evaluation.keep_game_records = False
    config.evaluation.record_root_visits = False
    config.evaluation.game_record_budget = 0
    config.experiment_name = f"{game.lower()}-{tier.lower()}-{mode}-wallclock"
    config.logging.root_dir = str(bench_root / "runs" / mode)
    config.logging.checkpoint_dir = str(bench_root / "checkpoints" / mode)
    if mode == "continuous":
        config.evaluation.mode = "async_sidecar"
        config.training.replay_warmup_examples = config.training.batch_size
        config.training.checkpoint_every = 20
    else:
        config.evaluation.mode = "sync"
        config.training.checkpoint_every = 1
    return config


def graceful_stop(proc: subprocess.Popen[str], timeout_seconds: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10.0)
        return
    except subprocess.TimeoutExpired:
        pass
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def rolling_mean(values: list[float], window: int) -> list[float]:
    if not values:
        return []
    window = max(1, int(window))
    result: list[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start : index + 1]
        result.append(float(sum(chunk) / len(chunk)))
    return result


def reference_score(metrics: dict[str, Any]) -> float:
    win_rate = float(metrics.get("vs_bot_win_rate", 0.0))
    draw_rate = float(metrics.get("vs_bot_draw_rate", 0.0))
    return win_rate + 0.5 * draw_rate


def latest_checkpoint_path(global_checkpoint_dir: Path) -> Path | None:
    candidate = global_checkpoint_dir / "latest.pt"
    return candidate if candidate.exists() else None


def freeze_checkpoint(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        import shutil

        shutil.copyfile(source, destination)
    return destination


def parse_run_start(run_summary: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(run_summary["started_at"]))


def compute_timing_series(run_summary: dict[str, Any]) -> dict[str, list[float]]:
    metrics_path = Path(run_summary["run_dir"]) / "metrics.jsonl"
    rows = [row for row in read_jsonl(metrics_path) if row["stream"] == "timing"]
    if not rows:
        return {
            "elapsed_minutes": [],
            "mps_duty": [],
            "iteration": [],
        }
    started = parse_run_start(run_summary)
    elapsed_minutes: list[float] = []
    mps_duty: list[float] = []
    iteration: list[float] = []
    for row in rows:
        row_time = datetime.fromisoformat(str(row["timestamp"]))
        elapsed_minutes.append((row_time - started).total_seconds() / 60.0)
        metrics = row["metrics"]
        train_seconds = float(metrics.get("training_seconds", 0.0))
        iteration_seconds = max(1e-9, float(metrics.get("iteration_seconds", 0.0)))
        mps_duty.append(train_seconds / iteration_seconds)
        iteration.append(float(row["step"]))
    return {
        "elapsed_minutes": elapsed_minutes,
        "mps_duty": mps_duty,
        "iteration": iteration,
    }


def write_plot_bot_progress(output_dir: Path, benchmark: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    for mode in ("synchronous", "continuous"):
        run = benchmark["runs"][mode]
        samples = run["evaluation_samples"]
        x = [float(sample["elapsed_minutes"]) for sample in samples]
        score = [float(sample["reference_score"]) for sample in samples]
        win = [float(sample["metrics"]["vs_bot_win_rate"]) for sample in samples]
        draw = [float(sample["metrics"]["vs_bot_draw_rate"]) for sample in samples]
        loss = [float(sample["metrics"]["vs_bot_loss_rate"]) for sample in samples]
        color = COLORS[mode]
        axes[0].step(x, score, where="post", color=color, linewidth=2.4, label=mode)
        axes[1].step(x, win, where="post", color=color, linewidth=2.0, label=f"{mode} win")
        axes[1].step(
            x, draw, where="post", color=color, linewidth=1.6, linestyle="--", label=f"{mode} draw"
        )
        axes[1].step(
            x, loss, where="post", color=color, linewidth=1.2, linestyle=":", label=f"{mode} loss"
        )
    axes[0].set_title("Checkers Progress Vs Reference Bot")
    axes[0].set_ylabel("Expected Score")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].legend()
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlabel("Elapsed Minutes")
    axes[1].legend(ncol=2)
    fig.tight_layout()
    output_path = output_dir / "bot_progress_vs_time.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def write_plot_utilization(output_dir: Path, benchmark: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    for mode in ("synchronous", "continuous"):
        run = benchmark["runs"][mode]
        util_samples = run["utilization_samples"]
        x = [float(sample["elapsed_seconds"]) / 60.0 for sample in util_samples]
        cpu_cores = [float(sample["cpu_percent_total"]) / 100.0 for sample in util_samples]
        cpu_smoothed = rolling_mean(cpu_cores, window=30)
        timing_series = run["timing_series"]
        duty_smoothed = rolling_mean(timing_series["mps_duty"], window=5)
        color = COLORS[mode]
        axes[0].plot(x, cpu_smoothed, color=color, linewidth=2.2, label=mode)
        axes[1].plot(
            timing_series["elapsed_minutes"],
            duty_smoothed,
            color=color,
            linewidth=2.2,
            label=mode,
        )
    axes[0].set_title("Training Utilization")
    axes[0].set_ylabel("CPU Cores Used")
    if axes[0].lines:
        axes[0].legend()
    axes[1].set_ylabel("MPS Duty Proxy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("Elapsed Minutes")
    if axes[1].lines:
        axes[1].legend()
    fig.tight_layout()
    output_path = output_dir / "utilization_vs_time.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def write_plot_iteration(output_dir: Path, benchmark: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    for mode in ("synchronous", "continuous"):
        run = benchmark["runs"][mode]
        color = COLORS[mode]
        samples = run["evaluation_samples"]
        axes[0].step(
            [float(sample["elapsed_minutes"]) for sample in samples],
            [float(sample["iteration"]) for sample in samples],
            where="post",
            color=color,
            linewidth=2.2,
            label=mode,
        )
        timing_rows = [
            row
            for row in read_jsonl(Path(run["run_dir"]) / "metrics.jsonl")
            if row["stream"] == "timing"
        ]
        times: list[float] = []
        replay_examples: list[float] = []
        for row in timing_rows:
            row_time = datetime.fromisoformat(str(row["timestamp"]))
            elapsed_minutes = (row_time - parse_run_start(run)).total_seconds() / 60.0
            times.append(elapsed_minutes)
            replay_examples.append(float(row["metrics"].get("replay_example_count", 0.0)))
        if replay_examples:
            axes[1].plot(times, replay_examples, color=color, linewidth=2.0, label=mode)
    axes[0].set_title("Checkpoint And Replay Growth")
    axes[0].set_ylabel("Latest Iteration")
    if axes[0].lines:
        axes[0].legend()
    axes[1].set_ylabel("Replay Examples")
    axes[1].set_xlabel("Elapsed Minutes")
    if axes[1].lines:
        axes[1].legend()
    fig.tight_layout()
    output_path = output_dir / "training_progress_vs_time.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    samples = run["evaluation_samples"]
    final_sample = samples[-1] if samples else None
    return {
        "mode": run["mode"],
        "duration_minutes": run["duration_minutes"],
        "wall_seconds": run["wall_seconds"],
        "latest_iteration": run["latest_iteration"],
        "reference_score_final": None if final_sample is None else final_sample["reference_score"],
        "vs_bot_win_rate_final": None
        if final_sample is None
        else final_sample["metrics"]["vs_bot_win_rate"],
        "vs_bot_draw_rate_final": None
        if final_sample is None
        else final_sample["metrics"]["vs_bot_draw_rate"],
        "vs_bot_loss_rate_final": None
        if final_sample is None
        else final_sample["metrics"]["vs_bot_loss_rate"],
        "cpu_cores_avg": float(
            np.mean([s["cpu_percent_total"] / 100.0 for s in run["utilization_samples"]])
        )
        if run["utilization_samples"]
        else None,
        "cpu_cores_peak": float(
            np.max([s["cpu_percent_total"] / 100.0 for s in run["utilization_samples"]])
        )
        if run["utilization_samples"]
        else None,
        "mps_duty_avg": float(np.mean(run["timing_series"]["mps_duty"]))
        if run["timing_series"]["mps_duty"]
        else None,
    }


def benchmark_mode(
    *,
    bench_root: Path,
    mode: str,
    config: Any,
    duration_minutes: float,
    eval_every_minutes: float,
    eval_games: int,
    eval_workers: int,
    seed: int,
) -> dict[str, Any]:
    mode_root = bench_root / mode
    mode_root.mkdir(parents=True, exist_ok=True)
    config_path = mode_root / f"{mode}.toml"
    save_tier_config(config, config_path)

    train_log_path = mode_root / "train.log"
    sampler_path = mode_root / "utilization_samples.json"
    eval_path = mode_root / "evaluation_samples.json"
    eval_snapshot_dir = mode_root / "eval_snapshots"

    cmd = [sys.executable, "-m", "selfplay.cli.main", "train", "--config", str(config_path)]
    env = dict(**os.environ)
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    with train_log_path.open("w", encoding="utf-8") as log_file:
        started = time.perf_counter()
        started_at = now_iso()
        proc = subprocess.Popen(
            cmd,
            cwd=Path.cwd(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        sampler = ProcessSampler(proc, sampler_path)
        sampler.start()
        evaluator = BotEvaluator(
            mode_root / "eval_scratch",
            eval_games=eval_games,
            eval_workers=eval_workers,
            seed=seed,
        )
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"eval-{mode}")
        evaluation_samples: list[dict[str, Any]] = []
        last_evaluated_iteration: int | None = None
        last_evaluation_metrics: dict[str, Any] | None = None
        last_requested_iteration: int | None = None
        pending_futures: list[Future[dict[str, Any]]] = []
        latest_alias = Path(config.logging.checkpoint_dir) / "latest.pt"
        next_eval_seconds = 0.0

        def drain_completed_futures() -> None:
            nonlocal last_evaluated_iteration, last_evaluation_metrics
            remaining: list[Future[dict[str, Any]]] = []
            for future in pending_futures:
                if not future.done():
                    remaining.append(future)
                    continue
                sample = future.result()
                evaluation_samples.append(sample)
                evaluation_samples.sort(key=lambda item: float(item["elapsed_seconds"]))
                eval_path.write_text(json.dumps(evaluation_samples, indent=2), encoding="utf-8")
                last_evaluated_iteration = int(sample["iteration"])
                last_evaluation_metrics = copy.deepcopy(sample)
                print(
                    f"[{mode}] t={sample['elapsed_minutes']:.1f}m iter={sample['iteration']} "
                    f"score={sample['reference_score']:.3f} carried={sample['carried_forward']}",
                    flush=True,
                )
            pending_futures[:] = remaining

        def schedule_evaluation(elapsed_seconds: float) -> None:
            nonlocal last_evaluated_iteration, last_evaluation_metrics, last_requested_iteration
            if not latest_alias.exists():
                return
            checkpoint_payload = load_checkpoint_payload(latest_alias, map_location="cpu")
            checkpoint_iteration = int(checkpoint_payload.get("iteration", 0))
            if (
                last_requested_iteration is not None
                and checkpoint_iteration == last_requested_iteration
            ):
                return
            if (
                last_evaluation_metrics is not None
                and last_evaluated_iteration is not None
                and checkpoint_iteration == last_evaluated_iteration
            ):
                sample = copy.deepcopy(last_evaluation_metrics)
                sample["elapsed_seconds"] = elapsed_seconds
                sample["elapsed_minutes"] = elapsed_seconds / 60.0
                sample["timestamp"] = now_iso()
                sample["carried_forward"] = True
                evaluation_samples.append(sample)
                evaluation_samples.sort(key=lambda item: float(item["elapsed_seconds"]))
                eval_path.write_text(json.dumps(evaluation_samples, indent=2), encoding="utf-8")
                print(
                    f"[{mode}] t={sample['elapsed_minutes']:.1f}m iter={sample['iteration']} "
                    f"score={sample['reference_score']:.3f} carried={sample['carried_forward']}",
                    flush=True,
                )
                last_requested_iteration = checkpoint_iteration
                return
            snapshot_path = freeze_checkpoint(
                latest_alias,
                eval_snapshot_dir
                / f"{mode}_t{round(elapsed_seconds):05d}_iter_{checkpoint_iteration:06d}.pt",
            )
            last_requested_iteration = checkpoint_iteration
            pending_futures.append(
                executor.submit(
                    _evaluate_snapshot,
                    evaluator,
                    snapshot_path,
                    elapsed_seconds,
                )
            )

        try:
            while True:
                drain_completed_futures()
                elapsed_seconds = time.perf_counter() - started
                if elapsed_seconds >= duration_minutes * 60.0:
                    break
                if proc.poll() is not None:
                    break
                if elapsed_seconds >= next_eval_seconds and latest_alias.exists():
                    schedule_evaluation(elapsed_seconds)
                    next_eval_seconds += eval_every_minutes * 60.0
                time.sleep(1.0)
        finally:
            graceful_stop(proc)
            sampler.stop()
            final_elapsed_seconds = time.perf_counter() - started
            drain_completed_futures()
            if latest_alias.exists():
                checkpoint_payload = load_checkpoint_payload(latest_alias, map_location="cpu")
                checkpoint_iteration = int(checkpoint_payload.get("iteration", 0))
                if checkpoint_iteration != last_requested_iteration:
                    snapshot_path = freeze_checkpoint(
                        latest_alias,
                        eval_snapshot_dir / f"{mode}_final_iter_{checkpoint_iteration:06d}.pt",
                    )
                    last_requested_iteration = checkpoint_iteration
                    pending_futures.append(
                        executor.submit(
                            _evaluate_snapshot,
                            evaluator,
                            snapshot_path,
                            final_elapsed_seconds,
                        )
                    )
                    for future in pending_futures:
                        sample = future.result()
                        evaluation_samples.append(sample)
                    evaluation_samples.sort(key=lambda item: float(item["elapsed_seconds"]))
                    eval_path.write_text(json.dumps(evaluation_samples, indent=2), encoding="utf-8")
                    if evaluation_samples:
                        last_evaluated_iteration = int(evaluation_samples[-1]["iteration"])
                elif last_evaluation_metrics is not None and (
                    not evaluation_samples
                    or evaluation_samples[-1]["elapsed_seconds"] < final_elapsed_seconds
                ):
                    final_sample = copy.deepcopy(last_evaluation_metrics)
                    final_sample["elapsed_seconds"] = final_elapsed_seconds
                    final_sample["elapsed_minutes"] = final_elapsed_seconds / 60.0
                    final_sample["timestamp"] = now_iso()
                    final_sample["carried_forward"] = True
                    evaluation_samples.append(final_sample)
                    eval_path.write_text(json.dumps(evaluation_samples, indent=2), encoding="utf-8")
            executor.shutdown(wait=True, cancel_futures=False)
            evaluator.close()

    run_dir = Path(config.logging.root_dir)
    timing_series = compute_timing_series(
        {
            "run_dir": str(run_dir),
            "started_at": started_at,
        }
    )
    latest_iteration = 0
    manifest_path = run_dir / "run.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        latest_iteration = int(manifest.get("latest_iteration", 0))
    utilization_samples = json.loads(sampler_path.read_text(encoding="utf-8"))
    return {
        "mode": mode,
        "config_path": str(config_path),
        "run_dir": str(run_dir),
        "log_path": str(train_log_path),
        "started_at": started_at,
        "duration_minutes": duration_minutes,
        "wall_seconds": final_elapsed_seconds,
        "latest_iteration": latest_iteration,
        "evaluation_samples": evaluation_samples,
        "utilization_samples": utilization_samples,
        "timing_series": timing_series,
    }


def _evaluate_snapshot(
    evaluator: BotEvaluator,
    snapshot_path: Path,
    elapsed_seconds: float,
) -> dict[str, Any]:
    result = evaluator.evaluate(snapshot_path)
    return {
        "timestamp": now_iso(),
        "elapsed_seconds": elapsed_seconds,
        "elapsed_minutes": elapsed_seconds / 60.0,
        "iteration": int(result["iteration"]),
        "checkpoint_path": result["checkpoint_path"],
        "metrics": result["metrics"],
        "reference_score": reference_score(result["metrics"]),
        "evaluation_seconds": float(result["evaluation_seconds"]),
        "carried_forward": False,
    }


def main() -> None:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bench_root = (
        Path(args.run_root) / f"{args.game}_{args.tier.lower()}_wallclock_bot_progress_{stamp}"
    )
    bench_root.mkdir(parents=True, exist_ok=True)

    probe = GameProbe(
        create_game(args.game),
        rollouts=32,
        max_moves=200,
        seed=args.seed,
    ).run()

    benchmark: dict[str, Any] = {
        "benchmark_root": str(bench_root),
        "created_at": now_iso(),
        "game": args.game,
        "tier": args.tier,
        "duration_minutes": args.duration_minutes,
        "eval_every_minutes": args.eval_every_minutes,
        "eval_games": args.eval_games,
        "eval_workers": args.eval_workers,
        "seed": args.seed,
        "probe": {
            "recommended_tier": probe.recommended_tier,
            "avg_branching_factor": probe.avg_branching_factor,
            "avg_game_length": probe.avg_game_length,
            "log10_state_space": probe.log10_state_space,
            "recommended_dirichlet_alpha": probe.recommended_dirichlet_alpha,
        },
        "runs": {},
        "plots": {},
    }

    summary_path = bench_root / "summary.json"
    summary_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    for mode in ("synchronous", "continuous"):
        config = build_training_config(
            bench_root=bench_root,
            game=args.game,
            tier=args.tier,
            probe=probe,
            mode=mode,
            iterations=args.iterations,
            seed=args.seed,
        )
        result = benchmark_mode(
            bench_root=bench_root,
            mode=mode,
            config=config,
            duration_minutes=args.duration_minutes,
            eval_every_minutes=args.eval_every_minutes,
            eval_games=args.eval_games,
            eval_workers=args.eval_workers,
            seed=args.seed,
        )
        benchmark["runs"][mode] = result
        benchmark[f"{mode}_summary"] = summarize_run(result)
        summary_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    plots_dir = bench_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    benchmark["plots"]["bot_progress"] = str(write_plot_bot_progress(plots_dir, benchmark))
    benchmark["plots"]["utilization"] = str(write_plot_utilization(plots_dir, benchmark))
    benchmark["plots"]["training_progress"] = str(write_plot_iteration(plots_dir, benchmark))

    summary_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    print(json.dumps(benchmark, indent=2))


if __name__ == "__main__":
    main()
