#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show live status for a curriculum benchmark run.",
    )
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=Path("runs/benchmarks/connect4_curriculum_benchmark_latest/summary.json"),
        help="Path to the benchmark summary.json file.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def latest_row(rows: list[dict[str, Any]], stream: str) -> dict[str, Any] | None:
    filtered = [row for row in rows if row.get("stream") == stream]
    return filtered[-1] if filtered else None


def latest_bot_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    filtered = [
        row
        for row in rows
        if row.get("stream") == "evaluation" and "vs_bot_games" in (row.get("metrics") or {})
    ]
    return filtered[-1] if filtered else None


def latest_external_bot_eval(run_dir: Path) -> dict[str, Any] | None:
    rows = read_jsonl(run_dir / "external_bot_evals.jsonl")
    return rows[-1] if rows else None


def latest_mtime(paths: list[Path]) -> str | None:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    latest = max(path.stat().st_mtime for path in existing)
    return datetime.fromtimestamp(latest).astimezone().isoformat()


def reference_score(metrics: dict[str, Any]) -> float:
    win = float(metrics.get("vs_bot_win_rate", 0.0))
    draw = float(metrics.get("vs_bot_draw_rate", 0.0))
    return win + (0.5 * draw)


def process_alive(pid: Any) -> bool | None:
    if pid in (None, "", 0):
        return None
    try:
        os.kill(int(pid), 0)
    except (OSError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def summarize_arm(arm: dict[str, Any], *, live_bot_sample: dict[str, Any] | None = None) -> str:
    final_eval = arm.get("final_bot_eval") or {}
    final_score = final_eval.get("reference_score")
    arm_score = "-" if final_score is None else f"{float(final_score):.3f}"
    stages = arm.get("stages", [])
    stage_label = "-" if not stages else str(stages[-1].get("tier", "-"))
    decisions = arm.get("decisions", [])
    last_reason = "-" if not decisions else str(decisions[-1].get("reason", "-"))
    latest_arm_bot = live_bot_sample if live_bot_sample is not None else latest_arm_bot_eval(arm)
    live_score = (
        "-" if latest_arm_bot is None else f"{float(latest_arm_bot['reference_score']):.3f}"
    )
    return (
        f"{arm['key']:<24} status={arm['status']:<10} "
        f"stage={stage_label:<8} bot={live_score:<5} "
        f"final_bot={arm_score:<5} last_decision={last_reason}"
    )


def latest_arm_bot_eval(arm: dict[str, Any]) -> dict[str, Any] | None:
    samples: list[dict[str, Any]] = []
    for stage in arm.get("stages", []):
        for chunk in stage.get("chunks", []):
            payload = chunk.get("bot_eval")
            if payload is None:
                continue
            sample = dict(payload)
            sample["tier"] = stage.get("tier")
            sample["chunk_index"] = chunk.get("chunk_index")
            samples.append(sample)
    final_eval = arm.get("final_bot_eval")
    if final_eval is not None:
        sample = dict(final_eval)
        sample["tier"] = "final"
        sample["chunk_index"] = None
        samples.append(sample)
    if not samples:
        return None
    return samples[-1]


def print_active_chunk(summary: dict[str, Any]) -> None:
    current = summary.get("current_chunk")
    if not current:
        print("No active chunk.")
        return
    run_dir = Path(str(current["run_dir"]))
    metrics_rows = read_jsonl(run_dir / "metrics.jsonl")
    manifest_path = run_dir / "run.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    chunk_last_updated = latest_mtime(
        [
            manifest_path,
            run_dir / "metrics.jsonl",
            run_dir / "external_bot_evals.jsonl",
        ]
    )
    latest_self = latest_row(metrics_rows, "self_play")
    latest_train = latest_row(metrics_rows, "training")
    latest_bot = latest_external_bot_eval(run_dir)
    if latest_bot is None:
        latest_bot = latest_bot_row(metrics_rows)
    arm = summary.get("arms", {}).get(str(current["arm_key"]), {})
    latest_arm_bot = latest_arm_bot_eval(arm) if arm else None

    print("Active Chunk")
    print(f"  arm: {current['arm_key']} ({current['arm_label']})")
    print(f"  tier: {current['stage_tier']}")
    print(f"  chunk: {current['chunk_index']}")
    print(f"  started: {current['started_at']}")
    pid = current.get("pid")
    alive = process_alive(pid)
    pid_state = "unknown" if alive is None else ("alive" if alive else "dead")
    print(f"  pid: {pid} ({pid_state})")
    print(f"  run_dir: {current['run_dir']}")
    print(f"  log_path: {current['log_path']}")
    if chunk_last_updated is not None:
        print(f"  active_chunk_last_updated: {chunk_last_updated}")
    print(f"  latest_iteration: {manifest.get('latest_iteration', '-')}")
    print(f"  latest_evaluated_iteration: {manifest.get('latest_evaluated_iteration', '-')}")
    if latest_self is not None:
        metrics = latest_self["metrics"]
        print(
            "  self_play:"
            f" entropy={float(metrics.get('avg_policy_entropy', 0.0)):.3f}"
            f" decisive={float(metrics.get('decisive_rate', 0.0)):.3f}"
            f" trunc={float(metrics.get('truncated_rate', 0.0)):.3f}"
        )
    if latest_train is not None:
        metrics = latest_train["metrics"]
        print(
            "  training:"
            f" value_loss={float(metrics.get('value_loss', 0.0)):.3f}"
            f" policy_loss={float(metrics.get('policy_loss', 0.0)):.3f}"
            f" steps={float(metrics.get('training_steps', 0.0)):.0f}"
        )
    if latest_bot is not None:
        metrics = latest_bot["metrics"]
        print(
            "  latest_bot_eval:"
            f" score={float(latest_bot.get('reference_score', reference_score(metrics))):.3f}"
            f" win={float(metrics.get('vs_bot_win_rate', 0.0)):.3f}"
            f" draw={float(metrics.get('vs_bot_draw_rate', 0.0)):.3f}"
            f" loss={float(metrics.get('vs_bot_loss_rate', 0.0)):.3f}"
            f" games={int(latest_bot.get('games', metrics.get('vs_bot_games', 0.0)))}"
            f" iter={int(latest_bot.get('iteration', manifest.get('latest_iteration', 0) or 0))}"
        )
    elif latest_arm_bot is not None:
        metrics = latest_arm_bot["metrics"]
        print(
            "  latest_arm_bot_eval:"
            f" score={float(latest_arm_bot['reference_score']):.3f}"
            f" win={float(metrics.get('vs_bot_win_rate', 0.0)):.3f}"
            f" draw={float(metrics.get('vs_bot_draw_rate', 0.0)):.3f}"
            f" loss={float(metrics.get('vs_bot_loss_rate', 0.0)):.3f}"
            f" games={int(latest_arm_bot.get('games', metrics.get('vs_bot_games', 0.0)))}"
            f" tier={latest_arm_bot.get('tier')}"
            f" chunk={latest_arm_bot.get('chunk_index')}"
        )


def current_chunk_live_bot(summary: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    current = summary.get("current_chunk")
    if not current:
        return None, None
    run_dir = Path(str(current["run_dir"]))
    latest_bot = latest_external_bot_eval(run_dir)
    if latest_bot is None:
        metrics_rows = read_jsonl(run_dir / "metrics.jsonl")
        latest_bot = latest_bot_row(metrics_rows)
    if latest_bot is None:
        return str(current["arm_key"]), None
    metrics = latest_bot["metrics"]
    return str(current["arm_key"]), {
        "reference_score": float(latest_bot.get("reference_score", reference_score(metrics))),
        "metrics": metrics,
        "tier": current.get("stage_tier"),
        "chunk_index": current.get("chunk_index"),
        "games": int(latest_bot.get("games", metrics.get("vs_bot_games", 0.0))),
    }


def main() -> None:
    args = parse_args()
    summary_path = args.summary.resolve()
    summary = read_json(summary_path)
    last_updated = datetime.fromtimestamp(summary_path.stat().st_mtime).astimezone().isoformat()

    print(f"Summary: {summary_path}")
    print(f"Benchmark Root: {summary['benchmark_root']}")
    print(f"Status: {summary['status']}")
    print(f"Created: {summary['created_at']}")
    print(f"Summary Last Updated: {last_updated}")
    print(f"Current Arm: {summary.get('current_arm')}")
    print(
        f"Budget: {float(summary['duration_minutes']):.1f}m total, "
        f"{float(summary['chunk_minutes']):.1f}m chunks"
    )
    if summary.get("bot_eval_mode") == "retrospective_only":
        defaults = summary.get("retrospective_eval_defaults") or {}
        interval_minutes = float(defaults.get("interval_minutes", 10.0))
        eval_games = int(defaults.get("games", 32))
        final_games = int(defaults.get("final_games", 128))
        print(
            f"Bot Eval: retrospective only, defaults={eval_games} games every "
            f"{interval_minutes:.1f}m, final={final_games}"
        )
    else:
        print(
            f"Bot Eval: live, {int(summary['bot_eval_games'])} games every "
            f"{float(summary['bot_eval_every_minutes']):.1f}m"
        )
    print()

    print("Arms")
    live_arm_key, live_bot_sample = current_chunk_live_bot(summary)
    for arm in summary.get("arms", {}).values():
        sample = live_bot_sample if live_arm_key == arm.get("key") else None
        print(f"  {summarize_arm(arm, live_bot_sample=sample)}")
    print()

    print_active_chunk(summary)


if __name__ == "__main__":
    main()
