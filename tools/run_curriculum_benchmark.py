#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from selfplay.config.tiers import (
    DEFAULT_NO_BOT_CURRICULUM_CONTROLLER,
    TIER_ORDER,
    build_tier_config,
    save_tier_config,
    tier_normalized_checkpoint_lags,
)
from selfplay.evaluation import ArenaSettings, load_checkpoint_bundle, run_checkpoint_match
from selfplay.games import create_game
from selfplay.probe import GameProbe
from selfplay.training.checkpoints import load_checkpoint_payload

_ITERATION_PATTERN = re.compile(r"(?:^|_)iter_(\d+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a sequential staged-curriculum benchmark with multiple transition policies."
        ),
    )
    parser.add_argument("--game", default="connect4", help="Game to benchmark.")
    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=120.0,
        help="Total wall-clock budget per arm, including controller overhead.",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=float,
        default=10.0,
        help="Training chunk duration between controller decisions.",
    )
    parser.add_argument(
        "--bot-eval-every-minutes",
        type=float,
        default=5.0,
        help="Default retrospective bot-eval interval written into the benchmark summary.",
    )
    parser.add_argument(
        "--bot-eval-games",
        type=int,
        default=32,
        help="Default retrospective bot-eval game count written into the benchmark summary.",
    )
    parser.add_argument(
        "--final-bot-eval-games",
        type=int,
        default=128,
        help="Default retrospective final bot-eval game count written into the benchmark summary.",
    )
    parser.add_argument(
        "--lag-games",
        type=int,
        default=32,
        help="Games per internal lag-vs-current arena check.",
    )
    parser.add_argument(
        "--lag-workers",
        type=int,
        default=4,
        help="CPU workers for internal lag-vs-current arena checks.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100_000,
        help="Upper bound on training iterations for each chunk.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Base RNG seed for probe, training, and evaluation.",
    )
    parser.add_argument(
        "--training-device",
        default="mps",
        help="Learner device for chunk training.",
    )
    parser.add_argument(
        "--search-device",
        default="cpu",
        help="Device for self-play and sidecar evaluation during chunk training.",
    )
    parser.add_argument(
        "--run-root",
        default="runs/benchmarks",
        help="Root directory for benchmark outputs.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Write the benchmark plan and exit without running training.",
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def graceful_stop(proc: subprocess.Popen[str], timeout_seconds: float = 20.0) -> None:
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "run.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def update_latest_link(run_root: Path, benchmark_root: Path) -> None:
    latest = run_root / f"{benchmark_root.name.split('_20', 1)[0]}_latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(benchmark_root.resolve())


def resolve_checkpoint_iteration(path: Path) -> int | None:
    if path.name == "bootstrap.pt":
        payload = load_checkpoint_payload(path, map_location="cpu")
        return int(payload.get("iteration", 0))
    match = _ITERATION_PATTERN.search(path.stem)
    if not match:
        return None
    return int(match.group(1))


def reference_score(metrics: dict[str, Any], prefix: str = "vs_bot") -> float:
    win_rate = float(metrics.get(f"{prefix}_win_rate", 0.0))
    draw_rate = float(metrics.get(f"{prefix}_draw_rate", 0.0))
    return win_rate + (0.5 * draw_rate)


def stage_tiers(recommended_tier: str) -> list[str]:
    start_index = TIER_ORDER.index(recommended_tier)
    end_index = min(len(TIER_ORDER), start_index + 3)
    return list(TIER_ORDER[start_index:end_index])


def fixed_stage_budgets(total_minutes: float, tiers: list[str]) -> list[float]:
    if len(tiers) == 1:
        return [float(total_minutes)]
    if len(tiers) == 2:
        return [float(total_minutes) * 0.4, float(total_minutes) * 0.6]
    if len(tiers) >= 3:
        return [
            float(total_minutes) / 6.0,
            float(total_minutes) / 3.0,
            float(total_minutes) / 2.0,
        ][: len(tiers)]
    return []


def chunk_run_summary(run_dir: Path) -> dict[str, Any]:
    rows = read_jsonl(run_dir / "metrics.jsonl")

    def latest_row(stream: str) -> dict[str, Any] | None:
        filtered = [row for row in rows if row.get("stream") == stream]
        return filtered[-1] if filtered else None

    def stream_average(stream: str, key: str) -> float | None:
        values = [
            float(row["metrics"][key])
            for row in rows
            if row.get("stream") == stream and key in (row.get("metrics") or {})
        ]
        if not values:
            return None
        return float(sum(values) / len(values))

    latest_self_play = latest_row("self_play")
    latest_training = latest_row("training")
    evaluation_rows = [
        row
        for row in rows
        if row.get("stream") == "evaluation" and "vs_bot_games" in (row.get("metrics") or {})
    ]
    latest_eval = evaluation_rows[-1] if evaluation_rows else None

    return {
        "latest_self_play": None if latest_self_play is None else latest_self_play["metrics"],
        "latest_training": None if latest_training is None else latest_training["metrics"],
        "latest_bot_eval": None if latest_eval is None else latest_eval["metrics"],
        "avg_policy_entropy": stream_average("self_play", "avg_policy_entropy"),
        "avg_truncated_rate": stream_average("self_play", "truncated_rate"),
        "avg_decisive_rate": stream_average("self_play", "decisive_rate"),
    }


def scan_new_stage_checkpoints(run_dir: Path, *, include_bootstrap: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if include_bootstrap:
        bootstrap = run_dir / "bootstrap.pt"
        if bootstrap.exists():
            iteration = resolve_checkpoint_iteration(bootstrap)
            if iteration is not None:
                records.append(
                    {"iteration": iteration, "path": str(bootstrap), "kind": "bootstrap"}
                )
    for path in sorted((run_dir / "checkpoints").glob("*.pt")):
        iteration = resolve_checkpoint_iteration(path)
        if iteration is None:
            continue
        records.append({"iteration": iteration, "path": str(path), "kind": "resume"})
    records.sort(key=lambda item: (int(item["iteration"]), str(item["path"])))
    return records


def checkpoint_at_or_before(
    history: list[dict[str, Any]], target_iteration: int
) -> dict[str, Any] | None:
    eligible = [record for record in history if int(record["iteration"]) <= int(target_iteration)]
    if not eligible:
        return None
    return max(eligible, key=lambda item: int(item["iteration"]))


def boundary_checkpoint_at_or_before(
    boundaries: list[dict[str, Any]], target_minutes: float
) -> dict[str, Any] | None:
    eligible = [
        record
        for record in boundaries
        if float(record["stage_elapsed_minutes"]) <= float(target_minutes)
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda item: float(item["stage_elapsed_minutes"]))


def arena_expected_score(
    checkpoint_a: Path,
    checkpoint_b: Path,
    *,
    games: int,
    workers: int,
    seed: int,
    device: str = "cpu",
) -> dict[str, Any]:
    loaded_a = load_checkpoint_bundle(checkpoint_a)
    loaded_b = load_checkpoint_bundle(checkpoint_b)
    payload = run_checkpoint_match(
        loaded_a,
        loaded_b,
        ArenaSettings(
            games=games,
            workers=workers,
            seed=seed,
            device=device,
        ),
        prefix="lag_check",
    )
    metrics = payload["metrics"]
    payload["expected_score"] = reference_score(metrics, prefix="lag_check")
    return payload


def build_chunk_config(
    *,
    game: str,
    tier: str,
    probe: Any,
    experiment_name: str,
    run_dir: Path,
    checkpoint_dir: Path,
    iterations: int,
    seed: int,
    training_device: str,
    search_device: str,
    bot_eval_every_minutes: float,
    bot_eval_games: int,
) -> Any:
    config = build_tier_config(
        game,
        tier,
        probe,
        iterations=iterations,
        device=search_device,
        run_root=str(run_dir.parent.parent.parent),
        checkpoint_root=str(checkpoint_dir.parent.parent.parent),
        seed=seed,
    )
    config.experiment_name = experiment_name
    config.logging.root_dir = str(run_dir)
    config.logging.checkpoint_dir = str(checkpoint_dir)
    config.logging.tensorboard = False
    config.logging.flush_every = 1

    config.training.mode = "continuous"
    config.training.device = training_device
    config.training.checkpoint_every = 1
    config.training.replay_warmup_examples = config.training.batch_size

    config.self_play.device = search_device
    config.self_play.keep_game_records = False
    config.self_play.record_root_visits = False
    config.self_play.game_record_budget = 0

    # Keep the training chunk free of async sidecars. The benchmark runner
    # performs bot eval externally against saved checkpoints.
    config.evaluation.enabled = False
    config.evaluation.mode = "sync"
    config.evaluation.device = search_device
    config.evaluation.games_per_iteration = int(bot_eval_games)
    config.evaluation.wall_clock_interval_minutes = float(bot_eval_every_minutes)
    config.evaluation.reference_bot = "auto"
    config.evaluation.reference_bot_interval = 0
    config.evaluation.compare_with_random = False
    config.evaluation.compare_with_bootstrap = False
    config.evaluation.compare_with_checkpoint_lags = []
    config.evaluation.keep_game_records = False
    config.evaluation.record_root_visits = False
    config.evaluation.game_record_budget = 0
    return config


def run_training_chunk(
    *,
    config_path: Path,
    duration_minutes: float,
    log_path: Path,
    checkpoint: Path | None = None,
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
    if checkpoint is not None:
        command.extend(["--checkpoint", str(checkpoint)])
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
        exit_code = process.returncode

    return {
        "started_at": started_at,
        "completed_at": now_iso(),
        "wall_seconds": time.perf_counter() - start_wall,
        "exit_code": exit_code,
        "command": command,
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "transfer_checkpoint": None if transfer_checkpoint is None else str(transfer_checkpoint),
        "log_path": str(log_path),
    }


def arm_elapsed_minutes(arm: dict[str, Any]) -> float:
    training_seconds = sum(
        float(chunk.get("wall_seconds", 0.0))
        for stage in arm.get("stages", [])
        for chunk in stage.get("chunks", [])
    )
    controller_seconds = sum(
        float(item.get("controller_seconds", 0.0)) for item in arm.get("decisions", [])
    )
    return (training_seconds + controller_seconds) / 60.0


def make_arms() -> list[dict[str, Any]]:
    return [
        {
            "key": "fixed_percent",
            "label": "Fixed % wall-clock",
            "controller": "fixed_percent",
        },
        {
            "key": "tier_normalized_lag",
            "label": "Tier-normalized lag",
            "controller": "tier_normalized_lag",
        },
        {
            "key": "wallclock_lag",
            "label": "Wall-clock lag",
            "controller": "wallclock_lag",
        },
        {
            "key": "hybrid_bounded_plateau",
            "label": "Hybrid bounded plateau",
            "controller": "hybrid_bounded_plateau",
        },
    ]


def latest_chunk_checkpoint(stage: dict[str, Any]) -> Path | None:
    if not stage.get("chunks"):
        return None
    checkpoint = stage["chunks"][-1].get("latest_checkpoint")
    return None if checkpoint is None else Path(str(checkpoint))


def decide_transition(
    *,
    controller: str,
    stage: dict[str, Any],
    tier: str,
    has_next_stage: bool,
    total_duration_minutes: float,
    lag_games: int,
    lag_workers: int,
    seed: int,
) -> dict[str, Any]:
    stage_elapsed = float(stage.get("wall_seconds", 0.0)) / 60.0
    current_checkpoint = latest_chunk_checkpoint(stage)
    decision: dict[str, Any] = {
        "checked_at": now_iso(),
        "controller": controller,
        "tier": tier,
        "stage_elapsed_minutes": stage_elapsed,
        "promote": False,
        "reason": "continue",
        "controller_seconds": 0.0,
    }
    if not has_next_stage:
        decision["reason"] = "final_stage"
        return decision
    if current_checkpoint is None:
        decision["reason"] = "missing_checkpoint"
        return decision
    if stage_elapsed < 20.0:
        decision["reason"] = "minimum_dwell"
        return decision

    if controller == "fixed_percent":
        decision["reason"] = "schedule_control"
        return decision

    started = time.perf_counter()
    plateau = False

    if controller == "tier_normalized_lag":
        short_lag, long_lag = tier_normalized_checkpoint_lags(tier)
        latest_iteration = int(stage["chunks"][-1].get("latest_iteration", 0))
        decision["short_lag_iterations"] = short_lag
        decision["long_lag_iterations"] = long_lag
        if latest_iteration < long_lag:
            decision["reason"] = "insufficient_iteration_history"
        else:
            short_ref = checkpoint_at_or_before(
                stage.get("checkpoint_history", []), latest_iteration - short_lag
            )
            long_ref = checkpoint_at_or_before(
                stage.get("checkpoint_history", []), latest_iteration - long_lag
            )
            if short_ref is None or long_ref is None:
                decision["reason"] = "missing_iteration_lag_checkpoint"
            else:
                short_match = arena_expected_score(
                    current_checkpoint,
                    Path(str(short_ref["path"])),
                    games=lag_games,
                    workers=lag_workers,
                    seed=seed,
                )
                long_match = arena_expected_score(
                    current_checkpoint,
                    Path(str(long_ref["path"])),
                    games=lag_games,
                    workers=lag_workers,
                    seed=seed + 1,
                )
                plateau = (
                    float(short_match["expected_score"]) <= 0.60
                    and float(long_match["expected_score"]) <= 0.60
                )
                decision["short_match"] = short_match
                decision["long_match"] = long_match
                decision["reason"] = "lag_plateau" if plateau else "lag_improving"

    elif controller in {"wallclock_lag", "hybrid_bounded_plateau"}:
        short_ref = boundary_checkpoint_at_or_before(
            stage.get("boundary_checkpoints", []),
            stage_elapsed - 10.0,
        )
        long_ref = boundary_checkpoint_at_or_before(
            stage.get("boundary_checkpoints", []),
            stage_elapsed - 20.0,
        )
        if short_ref is None or long_ref is None:
            decision["reason"] = "insufficient_wallclock_history"
        else:
            short_match = arena_expected_score(
                current_checkpoint,
                Path(str(short_ref["path"])),
                games=lag_games,
                workers=lag_workers,
                seed=seed,
            )
            long_match = arena_expected_score(
                current_checkpoint,
                Path(str(long_ref["path"])),
                games=lag_games,
                workers=lag_workers,
                seed=seed + 1,
            )
            plateau = (
                float(short_match["expected_score"]) <= 0.60
                and float(long_match["expected_score"]) <= 0.60
            )
            decision["short_match"] = short_match
            decision["long_match"] = long_match
            decision["reason"] = "lag_plateau" if plateau else "lag_improving"

            if controller == "hybrid_bounded_plateau":
                long_metrics = long_ref.get("self_play_summary") or {}
                current_metrics = stage["chunks"][-1].get("self_play_summary") or {}
                entropy_delta = None
                truncated_delta = None
                entropy_flat = False
                truncation_ok = False
                decisive_ok = False
                current_entropy = current_metrics.get("avg_policy_entropy")
                long_entropy = long_metrics.get("avg_policy_entropy")
                current_truncated = current_metrics.get("avg_truncated_rate")
                long_truncated = long_metrics.get("avg_truncated_rate")
                current_decisive = current_metrics.get("avg_decisive_rate")
                if current_entropy is not None and long_entropy is not None:
                    entropy_delta = float(current_entropy) - float(long_entropy)
                    entropy_flat = float(entropy_delta) >= -0.05
                if current_truncated is not None:
                    truncated_delta = (
                        None
                        if long_truncated is None
                        else float(current_truncated) - float(long_truncated)
                    )
                    truncation_ok = float(current_truncated) <= 0.10 and (
                        truncated_delta is None or float(truncated_delta) <= 0.05
                    )
                if current_decisive is not None:
                    decisive_ok = float(current_decisive) >= 0.70
                hard_cap_minutes = float(total_duration_minutes) * 0.40
                decision["entropy_delta_20m"] = entropy_delta
                decision["truncated_delta_20m"] = truncated_delta
                decision["entropy_flat"] = entropy_flat
                decision["truncation_ok"] = truncation_ok
                decision["decisive_ok"] = decisive_ok
                decision["hard_cap_minutes"] = hard_cap_minutes
                decision["hard_cap_reached"] = stage_elapsed >= hard_cap_minutes
                if stage_elapsed >= hard_cap_minutes:
                    decision["promote"] = True
                    decision["reason"] = "hard_cap"
                elif not (entropy_flat and truncation_ok and decisive_ok):
                    plateau = False
                    decision["reason"] = "lag_plateau_but_signal_not_flat"

    if controller != "hybrid_bounded_plateau" or not bool(decision.get("promote", False)):
        if plateau:
            stage["consecutive_plateau_checks"] = (
                int(stage.get("consecutive_plateau_checks", 0)) + 1
            )
        else:
            stage["consecutive_plateau_checks"] = 0
        decision["consecutive_plateau_checks"] = int(stage.get("consecutive_plateau_checks", 0))
        if stage["consecutive_plateau_checks"] >= 2 and plateau:
            decision["promote"] = True
            decision["reason"] = "plateau_confirmed"
    decision["controller_seconds"] = time.perf_counter() - started
    return decision


def active_chunk_status(
    *,
    arm_key: str,
    arm_label: str,
    stage_tier: str,
    chunk_index: int,
    planned_minutes: float,
    run_dir: Path,
    log_path: Path,
    config_path: Path,
    checkpoint: Path | None,
    transfer_checkpoint: Path | None,
    pid: int,
) -> dict[str, Any]:
    return {
        "arm_key": arm_key,
        "arm_label": arm_label,
        "stage_tier": stage_tier,
        "chunk_index": chunk_index,
        "planned_minutes": float(planned_minutes),
        "run_dir": str(run_dir),
        "log_path": str(log_path),
        "config_path": str(config_path),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "transfer_checkpoint": None if transfer_checkpoint is None else str(transfer_checkpoint),
        "pid": int(pid),
        "started_at": now_iso(),
    }


def main() -> None:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    benchmark_root = Path(args.run_root) / f"{args.game}_curriculum_benchmark_{stamp}"
    configs_root = benchmark_root / "configs"
    runs_root = benchmark_root / "runs"
    checkpoints_root = benchmark_root / "checkpoints"
    summary_path = benchmark_root / "summary.json"
    benchmark_root.mkdir(parents=True, exist_ok=True)
    update_latest_link(Path(args.run_root), benchmark_root)

    probe = GameProbe(
        create_game(args.game),
        rollouts=32,
        max_moves=200,
        seed=args.seed,
    ).run()
    tiers = stage_tiers(probe.recommended_tier)
    fixed_budgets = fixed_stage_budgets(args.duration_minutes, tiers)
    arms = make_arms()

    summary: dict[str, Any] = {
        "created_at": now_iso(),
        "benchmark_root": str(benchmark_root),
        "game": args.game,
        "seed": int(args.seed),
        "duration_minutes": float(args.duration_minutes),
        "chunk_minutes": float(args.chunk_minutes),
        "bot_eval_mode": "retrospective_only",
        "retrospective_eval_defaults": {
            "interval_minutes": float(args.bot_eval_every_minutes),
            "games": int(args.bot_eval_games),
            "final_games": int(args.final_bot_eval_games),
        },
        "lag_games": int(args.lag_games),
        "lag_workers": int(args.lag_workers),
        "training_device": str(args.training_device),
        "search_device": str(args.search_device),
        "iterations": int(args.iterations),
        "probe": {
            "avg_branching_factor": probe.avg_branching_factor,
            "avg_game_length": probe.avg_game_length,
            "log10_state_space": probe.log10_state_space,
            "recommended_tier": probe.recommended_tier,
            "recommended_dirichlet_alpha": probe.recommended_dirichlet_alpha,
        },
        "stage_tiers": tiers,
        "default_no_bot_curriculum_controller": DEFAULT_NO_BOT_CURRICULUM_CONTROLLER,
        "controllers": {
            "fixed_percent": {
                "type": "fixed_percent",
                "stage_budgets_minutes": fixed_budgets,
            },
            "tier_normalized_lag": {
                "type": "tier_normalized_lag",
                "minimum_dwell_minutes": 20.0,
                "lag_short_multiplier": 2,
                "lag_long_multiplier": 4,
                "plateau_expected_score_threshold": 0.60,
                "plateau_confirmations_required": 2,
            },
            "wallclock_lag": {
                "type": "wallclock_lag",
                "minimum_dwell_minutes": 20.0,
                "short_lag_minutes": 10.0,
                "long_lag_minutes": 20.0,
                "plateau_expected_score_threshold": 0.60,
                "plateau_confirmations_required": 2,
            },
            "hybrid_bounded_plateau": {
                "type": "hybrid_bounded_plateau",
                "minimum_dwell_minutes": 20.0,
                "short_lag_minutes": 10.0,
                "long_lag_minutes": 20.0,
                "plateau_expected_score_threshold": 0.60,
                "plateau_confirmations_required": 2,
                "entropy_flat_delta_floor": -0.05,
                "truncated_rate_max": 0.10,
                "truncated_delta_max": 0.05,
                "decisive_rate_min": 0.70,
                "hard_cap_fraction_per_nonfinal_stage": 0.40,
            },
        },
        "arms": {},
        "current_arm": None,
        "current_chunk": None,
        "status": "planned" if args.plan_only else "running",
    }

    for arm in arms:
        summary["arms"][arm["key"]] = {
            "key": arm["key"],
            "label": arm["label"],
            "controller": arm["controller"],
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "stages": [],
            "decisions": [],
            "final_checkpoint": None,
            "final_bot_eval": None,
        }

    write_json(summary_path, summary)
    if args.plan_only:
        print(json.dumps(summary, indent=2))
        return

    for arm_index, arm_spec in enumerate(arms, start=1):
        arm = summary["arms"][arm_spec["key"]]
        arm["status"] = "running"
        arm["started_at"] = now_iso()
        arm["arm_index"] = arm_index
        arm["arm_count"] = len(arms)
        summary["current_arm"] = arm_spec["key"]
        write_json(summary_path, summary)

        current_stage_index = 0
        current_checkpoint: Path | None = None
        transfer_checkpoint: Path | None = None

        while arm_elapsed_minutes(arm) < float(args.duration_minutes) and current_stage_index < len(
            tiers
        ):
            tier = tiers[current_stage_index]
            if len(arm["stages"]) <= current_stage_index:
                arm["stages"].append(
                    {
                        "tier": tier,
                        "status": "running",
                        "started_at": now_iso(),
                        "completed_at": None,
                        "wall_seconds": 0.0,
                        "chunks": [],
                        "checkpoint_history": [],
                        "boundary_checkpoints": [],
                        "consecutive_plateau_checks": 0,
                    }
                )
            stage = arm["stages"][current_stage_index]
            stage_elapsed = float(stage.get("wall_seconds", 0.0)) / 60.0
            remaining_total = max(0.0, float(args.duration_minutes) - arm_elapsed_minutes(arm))
            if remaining_total <= 0.0:
                break

            if arm_spec["controller"] == "fixed_percent":
                stage_budget = float(fixed_budgets[current_stage_index])
                remaining_stage = max(0.0, stage_budget - stage_elapsed)
                if remaining_stage <= 0.0:
                    stage["status"] = "completed"
                    stage["completed_at"] = now_iso()
                    current_stage_index += 1
                    transfer_checkpoint = current_checkpoint
                    current_checkpoint = None
                    continue
                chunk_minutes = min(float(args.chunk_minutes), remaining_stage, remaining_total)
            else:
                chunk_minutes = min(float(args.chunk_minutes), remaining_total)

            stage_slug = tier.lower()
            chunk_index = len(stage["chunks"]) + 1
            run_dir = runs_root / arm_spec["key"] / stage_slug / f"chunk_{chunk_index:03d}"
            checkpoint_dir = (
                checkpoints_root / arm_spec["key"] / stage_slug / f"chunk_{chunk_index:03d}"
            )
            config_dir = configs_root / arm_spec["key"] / stage_slug
            config_dir.mkdir(parents=True, exist_ok=True)
            config_path = config_dir / f"chunk_{chunk_index:03d}.toml"
            log_path = (
                benchmark_root / arm_spec["key"] / f"{stage_slug}_chunk_{chunk_index:03d}.log"
            )
            config = build_chunk_config(
                game=args.game,
                tier=tier,
                probe=probe,
                experiment_name=f"{args.game}-{arm_spec['key']}-{stage_slug}-c{chunk_index:03d}",
                run_dir=run_dir,
                checkpoint_dir=checkpoint_dir,
                iterations=args.iterations,
                seed=args.seed,
                training_device=args.training_device,
                search_device=args.search_device,
                bot_eval_every_minutes=args.bot_eval_every_minutes,
                bot_eval_games=args.bot_eval_games,
            )
            save_tier_config(config, config_path)

            command = [
                sys.executable,
                "-m",
                "selfplay.cli.main",
                "train",
                "--config",
                str(config_path),
            ]
            if current_checkpoint is not None:
                command.extend(["--checkpoint", str(current_checkpoint)])
            elif transfer_checkpoint is not None:
                command.extend(["--transfer-checkpoint", str(transfer_checkpoint)])

            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path.cwd() / "src")
            start_wall = time.perf_counter()
            started_at = now_iso()
            log_path.parent.mkdir(parents=True, exist_ok=True)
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
                summary["current_chunk"] = active_chunk_status(
                    arm_key=arm_spec["key"],
                    arm_label=arm_spec["label"],
                    stage_tier=tier,
                    chunk_index=chunk_index,
                    planned_minutes=chunk_minutes,
                    run_dir=run_dir,
                    log_path=log_path,
                    config_path=config_path,
                    checkpoint=current_checkpoint,
                    transfer_checkpoint=transfer_checkpoint,
                    pid=process.pid,
                )
                write_json(summary_path, summary)
                deadline = start_wall + (chunk_minutes * 60.0)
                while process.poll() is None and time.perf_counter() < deadline:
                    time.sleep(1.0)
                graceful_stop(process)
                exit_code = process.returncode

            chunk_payload = {
                "chunk_index": chunk_index,
                "tier": tier,
                "started_at": started_at,
                "completed_at": now_iso(),
                "wall_seconds": time.perf_counter() - start_wall,
                "exit_code": exit_code,
                "run_dir": str(run_dir),
                "checkpoint_dir": str(checkpoint_dir),
                "config_path": str(config_path),
                "log_path": str(log_path),
                "checkpoint": None if current_checkpoint is None else str(current_checkpoint),
                "transfer_checkpoint": None
                if transfer_checkpoint is None
                else str(transfer_checkpoint),
            }

            manifest = read_manifest(run_dir)
            latest_global_checkpoint = manifest.get("latest_global_checkpoint")
            if not latest_global_checkpoint:
                candidate = checkpoint_dir / "latest.pt"
                if candidate.exists():
                    latest_global_checkpoint = str(candidate)
            current_checkpoint = (
                None if not latest_global_checkpoint else Path(str(latest_global_checkpoint))
            )
            transfer_checkpoint = None
            if current_checkpoint is None or not current_checkpoint.exists():
                raise RuntimeError(
                    f"Arm {arm_spec['key']} stage {tier} chunk "
                    f"{chunk_index} produced no checkpoint."
                )

            metrics_summary = chunk_run_summary(run_dir)
            chunk_payload.update(
                {
                    "manifest": manifest,
                    "latest_checkpoint": str(current_checkpoint),
                    "latest_iteration": int(manifest.get("latest_iteration", 0)),
                    "latest_evaluated_iteration": int(
                        manifest.get("latest_evaluated_iteration", 0)
                    ),
                    "self_play_summary": {
                        "avg_policy_entropy": metrics_summary["avg_policy_entropy"],
                        "avg_truncated_rate": metrics_summary["avg_truncated_rate"],
                        "avg_decisive_rate": metrics_summary["avg_decisive_rate"],
                    },
                    "latest_self_play": metrics_summary["latest_self_play"],
                    "latest_training": metrics_summary["latest_training"],
                }
            )
            stage["chunks"].append(chunk_payload)
            stage["wall_seconds"] = float(stage.get("wall_seconds", 0.0)) + float(
                chunk_payload["wall_seconds"]
            )

            include_bootstrap = len(stage["checkpoint_history"]) == 0
            for record in scan_new_stage_checkpoints(run_dir, include_bootstrap=include_bootstrap):
                stage["checkpoint_history"].append(record)
            stage["checkpoint_history"].sort(
                key=lambda item: (int(item["iteration"]), str(item["path"]))
            )
            stage["boundary_checkpoints"].append(
                {
                    "path": str(current_checkpoint),
                    "iteration": int(chunk_payload["latest_iteration"]),
                    "stage_elapsed_minutes": float(stage["wall_seconds"]) / 60.0,
                    "arm_elapsed_minutes": arm_elapsed_minutes(arm),
                    "self_play_summary": chunk_payload["self_play_summary"],
                }
            )

            summary["current_chunk"] = None
            write_json(summary_path, summary)

            has_next_stage = current_stage_index < (len(tiers) - 1)
            promote = False
            decision: dict[str, Any] | None = None

            if arm_spec["controller"] == "fixed_percent":
                stage_budget = float(fixed_budgets[current_stage_index])
                if (float(stage["wall_seconds"]) / 60.0) >= (
                    stage_budget - 1e-9
                ) and has_next_stage:
                    promote = True
                    decision = {
                        "checked_at": now_iso(),
                        "controller": arm_spec["controller"],
                        "tier": tier,
                        "stage_elapsed_minutes": float(stage["wall_seconds"]) / 60.0,
                        "promote": True,
                        "reason": "fixed_schedule_boundary",
                        "controller_seconds": 0.0,
                    }
            elif has_next_stage and arm_elapsed_minutes(arm) < float(args.duration_minutes):
                decision = decide_transition(
                    controller=arm_spec["controller"],
                    stage=stage,
                    tier=tier,
                    has_next_stage=has_next_stage,
                    total_duration_minutes=float(args.duration_minutes),
                    lag_games=int(args.lag_games),
                    lag_workers=int(args.lag_workers),
                    seed=int(args.seed) + int(chunk_index) + (current_stage_index * 100),
                )
                promote = bool(decision.get("promote", False))
                arm["decisions"].append(decision)

            if decision is not None and arm_spec["controller"] == "fixed_percent":
                arm["decisions"].append(decision)

            if promote and has_next_stage:
                stage["status"] = "completed"
                stage["completed_at"] = now_iso()
                transfer_checkpoint = current_checkpoint
                current_checkpoint = None
                current_stage_index += 1
            elif not has_next_stage and arm_elapsed_minutes(arm) >= float(args.duration_minutes):
                stage["status"] = "completed"
                stage["completed_at"] = now_iso()
            write_json(summary_path, summary)

        for stage in arm["stages"]:
            if stage["status"] == "running":
                stage["status"] = "completed"
                stage["completed_at"] = now_iso()

        final_checkpoint = None
        for stage in reversed(arm["stages"]):
            checkpoint_path = latest_chunk_checkpoint(stage)
            if checkpoint_path is not None and checkpoint_path.exists():
                final_checkpoint = checkpoint_path
                break
        if final_checkpoint is None:
            raise RuntimeError(f"Arm {arm_spec['key']} finished without a final checkpoint.")

        arm["final_checkpoint"] = str(final_checkpoint)
        arm["status"] = "completed"
        arm["completed_at"] = now_iso()
        write_json(summary_path, summary)

    summary["status"] = "completed"
    summary["completed_at"] = now_iso()
    summary["current_arm"] = None
    summary["current_chunk"] = None
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
