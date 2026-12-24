#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from selfplay.config.tiers import build_tier_config, save_tier_config
from selfplay.games import create_game
from selfplay.probe import GameProbe

ITERATIONS = 100_000
SEED = 7
EVAL_INTERVAL_MINUTES = 5.0
EVAL_GAMES = 16
CHECKPOINT_EVERY = 1


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def graceful_stop(proc: subprocess.Popen[str], timeout_seconds: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=timeout_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)


def benchmark_config(
    *,
    probe: Any,
    tier: str,
    experiment_name: str,
    run_dir: Path,
    checkpoint_dir: Path,
) -> Any:
    config = build_tier_config(
        "connect4",
        tier,
        probe,
        iterations=ITERATIONS,
        device="cpu",
        run_root=str(run_dir.parent.parent),
        checkpoint_root=str(checkpoint_dir.parent.parent),
        seed=SEED,
    )
    config.experiment_name = experiment_name
    config.logging.root_dir = str(run_dir)
    config.logging.checkpoint_dir = str(checkpoint_dir)
    config.logging.tensorboard = False
    config.logging.flush_every = 1

    config.training.mode = "continuous"
    config.training.device = "mps"
    config.training.checkpoint_every = CHECKPOINT_EVERY
    config.training.replay_warmup_examples = config.training.batch_size

    config.self_play.device = "cpu"
    config.self_play.keep_game_records = False
    config.self_play.record_root_visits = False
    config.self_play.game_record_budget = 0

    config.evaluation.enabled = True
    config.evaluation.mode = "async_sidecar"
    config.evaluation.device = "cpu"
    config.evaluation.games_per_iteration = EVAL_GAMES
    config.evaluation.wall_clock_interval_minutes = EVAL_INTERVAL_MINUTES
    config.evaluation.reference_bot = "auto"
    config.evaluation.reference_bot_interval = 0
    config.evaluation.compare_with_random = False
    config.evaluation.compare_with_bootstrap = False
    config.evaluation.compare_with_checkpoint_lags = []
    config.evaluation.keep_game_records = False
    config.evaluation.record_root_visits = False
    config.evaluation.game_record_budget = 0
    return config


def read_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "run.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_segment(
    *,
    config_path: Path,
    duration_minutes: float,
    log_path: Path,
    transfer_checkpoint: Path | None = None,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "selfplay.cli.main",
        "train",
        "--config",
        str(config_path),
    ]
    if transfer_checkpoint is not None:
        command.extend(["--transfer-checkpoint", str(transfer_checkpoint)])

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd() / "src")

    start_wall = time.perf_counter()
    started_at = now_iso()
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=Path.cwd(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        deadline = start_wall + (duration_minutes * 60.0)
        while process.poll() is None and time.perf_counter() < deadline:
            time.sleep(1.0)
        graceful_stop(process)

    return {
        "started_at": started_at,
        "completed_at": now_iso(),
        "wall_seconds": time.perf_counter() - start_wall,
        "exit_code": process.returncode,
        "command": command,
        "transfer_checkpoint": None if transfer_checkpoint is None else str(transfer_checkpoint),
        "log_path": str(log_path),
    }


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    benchmark_root = Path("runs/benchmarks") / f"connect4_hour_matrix_{stamp}"
    configs_root = benchmark_root / "configs"
    runs_root = benchmark_root / "runs"
    checkpoints_root = benchmark_root / "checkpoints"
    summary_path = benchmark_root / "summary.json"
    benchmark_root.mkdir(parents=True, exist_ok=True)

    probe = GameProbe(
        create_game("connect4"),
        rollouts=32,
        max_moves=200,
        seed=SEED,
    ).run()

    summary: dict[str, Any] = {
        "created_at": now_iso(),
        "benchmark_root": str(benchmark_root),
        "game": "connect4",
        "seed": SEED,
        "eval_interval_minutes": EVAL_INTERVAL_MINUTES,
        "eval_games": EVAL_GAMES,
        "checkpoint_every": CHECKPOINT_EVERY,
        "probe": {
            "avg_branching_factor": probe.avg_branching_factor,
            "avg_game_length": probe.avg_game_length,
            "log10_state_space": probe.log10_state_space,
            "recommended_tier": probe.recommended_tier,
            "recommended_dirichlet_alpha": probe.recommended_dirichlet_alpha,
        },
        "arms": {},
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    arm_specs = {
        "medium_60m": [
            ("medium", "Medium", 60.0),
        ],
        "staged_small10_medium20_large30": [
            ("small", "Small", 10.0),
            ("medium", "Medium", 20.0),
            ("large", "Large", 30.0),
        ],
        "large_60m": [
            ("large", "Large", 60.0),
        ],
    }

    for arm_name, segments in arm_specs.items():
        print(f"[benchmark] starting arm {arm_name}", flush=True)
        arm_dir = benchmark_root / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        transfer_checkpoint: Path | None = None
        segment_results: list[dict[str, Any]] = []

        for slug, tier, duration_minutes in segments:
            run_dir = runs_root / arm_name / slug
            checkpoint_dir = checkpoints_root / arm_name / slug
            config_dir = configs_root / arm_name
            config_dir.mkdir(parents=True, exist_ok=True)
            config_path = config_dir / f"{slug}.toml"
            log_path = arm_dir / f"{slug}.log"
            config = benchmark_config(
                probe=probe,
                tier=tier,
                experiment_name=f"connect4-{arm_name}-{slug}",
                run_dir=run_dir,
                checkpoint_dir=checkpoint_dir,
            )
            save_tier_config(config, config_path)
            print(
                f"[benchmark]   segment {slug} ({tier}) for {duration_minutes:.1f}m"
                + ("" if transfer_checkpoint is None else f" transfer={transfer_checkpoint}"),
                flush=True,
            )
            segment_result = run_segment(
                config_path=config_path,
                duration_minutes=duration_minutes,
                log_path=log_path,
                transfer_checkpoint=transfer_checkpoint,
            )
            manifest = read_manifest(run_dir)
            latest_global_checkpoint = manifest.get("latest_global_checkpoint")
            if not latest_global_checkpoint:
                candidate = checkpoint_dir / "latest.pt"
                if candidate.exists():
                    latest_global_checkpoint = str(candidate)
            transfer_checkpoint = (
                None if not latest_global_checkpoint else Path(str(latest_global_checkpoint))
            )
            segment_result.update(
                {
                    "slug": slug,
                    "tier": tier,
                    "duration_minutes": duration_minutes,
                    "config_path": str(config_path),
                    "run_dir": str(run_dir),
                    "checkpoint_dir": str(checkpoint_dir),
                    "manifest": manifest,
                }
            )
            segment_results.append(segment_result)
            summary["arms"][arm_name] = {
                "segments": segment_results,
                "status": "running",
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            if transfer_checkpoint is None or not transfer_checkpoint.exists():
                raise RuntimeError(
                    f"Arm {arm_name} segment {slug} did not produce a usable checkpoint."
                )

        summary["arms"][arm_name] = {
            "segments": segment_results,
            "status": "completed",
            "final_checkpoint": str(transfer_checkpoint)
            if transfer_checkpoint is not None
            else None,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[benchmark] completed arm {arm_name}", flush=True)

    summary["completed_at"] = now_iso()
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
