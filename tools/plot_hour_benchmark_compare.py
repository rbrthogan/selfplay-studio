#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-whitegrid")

ARM_COLORS = {
    "medium_60m": "#2563eb",
    "staged_small10_medium20_large30": "#dc2626",
    "large_60m": "#059669",
}

ARM_LABELS = {
    "medium_60m": "Medium 60m",
    "staged_small10_medium20_large30": "Small 10m -> Medium 20m -> Large 30m",
    "large_60m": "Large 60m",
}


@dataclass
class SegmentSeries:
    tier: str
    started_at: datetime
    wall_seconds: float
    run_dir: Path


@dataclass
class ArmSeries:
    key: str
    label: str
    color: str
    boundary_minutes: list[float]
    eval_minutes: list[float]
    expected_score: list[float]
    win_rate: list[float]
    draw_rate: list[float]
    loss_rate: list[float]
    train_minutes: list[float]
    value_loss: list[float]
    policy_loss: list[float]
    iteration_minutes: list[float]
    cumulative_iterations: list[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot wall-clock comparisons for the connect4 hour benchmark summary.",
    )
    parser.add_argument("summary", type=Path, help="Path to benchmark summary.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for rendered plots. Defaults to <benchmark_root>/plots",
    )
    parser.add_argument(
        "--filename-suffix",
        default="",
        help="Optional suffix appended to output filenames, e.g. latest",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def rolling_mean(values: list[float], window: int = 9) -> np.ndarray:
    if not values:
        return np.array([])
    if window <= 1 or len(values) == 1:
        return np.asarray(values, dtype=float)
    radius = window // 2
    padded = np.pad(np.asarray(values, dtype=float), (radius, radius), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def summary_root(summary_path: Path, summary: dict[str, Any]) -> Path:
    del summary
    return summary_path.parent.resolve()


def resolve_path(path_str: str, *, bench_root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    candidates = [
        (bench_root / path).resolve(),
        (Path.cwd() / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def parse_segments(arm: dict[str, Any], bench_root: Path) -> list[SegmentSeries]:
    segments: list[SegmentSeries] = []
    for segment in arm.get("segments", []):
        run_dir = resolve_path(str(segment["run_dir"]), bench_root=bench_root)
        segments.append(
            SegmentSeries(
                tier=str(segment["tier"]),
                started_at=datetime.fromisoformat(str(segment["started_at"])),
                wall_seconds=float(segment["wall_seconds"]),
                run_dir=run_dir,
            )
        )
    return segments


def build_arm_series(arm_key: str, arm: dict[str, Any], bench_root: Path) -> ArmSeries:
    segments = parse_segments(arm, bench_root)
    elapsed_offset_seconds = 0.0
    step_offset = 0.0
    boundary_minutes: list[float] = []
    eval_minutes: list[float] = []
    expected_score: list[float] = []
    win_rate: list[float] = []
    draw_rate: list[float] = []
    loss_rate: list[float] = []
    train_minutes: list[float] = []
    value_loss: list[float] = []
    policy_loss: list[float] = []
    iteration_minutes: list[float] = []
    cumulative_iterations: list[float] = []

    for index, segment in enumerate(segments):
        metrics_rows = read_jsonl(segment.run_dir / "metrics.jsonl")
        max_step = 0.0
        for row in metrics_rows:
            row_time = datetime.fromisoformat(str(row["timestamp"]))
            elapsed_minutes = (
                elapsed_offset_seconds + max(0.0, (row_time - segment.started_at).total_seconds())
            ) / 60.0
            step = float(row.get("step", 0.0))
            stream = row.get("stream")
            metrics = row.get("metrics", {})
            if stream == "training":
                train_minutes.append(elapsed_minutes)
                value_loss.append(float(metrics.get("value_loss", 0.0)))
                policy_loss.append(float(metrics.get("policy_loss", 0.0)))
                iteration_minutes.append(elapsed_minutes)
                cumulative_iterations.append(step_offset + step)
                max_step = max(max_step, step)
            elif stream == "evaluation" and "vs_bot_games" in metrics:
                win = float(metrics.get("vs_bot_win_rate", 0.0))
                draw = float(metrics.get("vs_bot_draw_rate", 0.0))
                loss = float(metrics.get("vs_bot_loss_rate", 0.0))
                eval_minutes.append(elapsed_minutes)
                win_rate.append(win)
                draw_rate.append(draw)
                loss_rate.append(loss)
                expected_score.append(win + 0.5 * draw)
                max_step = max(max_step, step)
        elapsed_offset_seconds += segment.wall_seconds
        step_offset += max_step
        if index < len(segments) - 1:
            boundary_minutes.append(elapsed_offset_seconds / 60.0)

    return ArmSeries(
        key=arm_key,
        label=ARM_LABELS.get(arm_key, arm_key),
        color=ARM_COLORS.get(arm_key, "#4b5563"),
        boundary_minutes=boundary_minutes,
        eval_minutes=eval_minutes,
        expected_score=expected_score,
        win_rate=win_rate,
        draw_rate=draw_rate,
        loss_rate=loss_rate,
        train_minutes=train_minutes,
        value_loss=value_loss,
        policy_loss=policy_loss,
        iteration_minutes=iteration_minutes,
        cumulative_iterations=cumulative_iterations,
    )


def render_main_plot(output_path: Path, game: str, arms: list[ArmSeries]) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(12, 15), sharex=True)
    for arm in arms:
        axes[0].step(
            arm.eval_minutes,
            arm.expected_score,
            where="post",
            color=arm.color,
            linewidth=2.4,
            label=arm.label,
        )
        axes[0].plot(arm.eval_minutes, arm.expected_score, "o", color=arm.color, markersize=4)
        axes[1].plot(
            arm.iteration_minutes,
            arm.cumulative_iterations,
            color=arm.color,
            linewidth=2.0,
            label=arm.label,
        )
        axes[2].plot(
            arm.train_minutes,
            rolling_mean(arm.value_loss),
            color=arm.color,
            linewidth=2.0,
            label=arm.label,
        )
        axes[3].plot(
            arm.train_minutes,
            rolling_mean(arm.policy_loss),
            color=arm.color,
            linewidth=2.0,
            label=arm.label,
        )
        if arm.key == "staged_small10_medium20_large30":
            for boundary in arm.boundary_minutes:
                for axis in axes:
                    axis.axvline(
                        boundary, color="#9ca3af", linestyle="--", linewidth=1.0, alpha=0.85
                    )

    axes[0].set_title(f"{game.title()} 1-Hour Benchmark Comparison")
    axes[0].set_ylabel("Bot Expected Score")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].legend(loc="best")
    axes[1].set_ylabel("Cumulative Iterations")
    axes[2].set_ylabel("Value Loss")
    axes[3].set_ylabel("Policy Loss")
    axes[3].set_xlabel("Elapsed Minutes")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def render_bot_rate_plot(output_path: Path, game: str, arms: list[ArmSeries]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    rate_specs = [
        ("win_rate", "Win Rate", "-"),
        ("draw_rate", "Draw Rate", "--"),
        ("loss_rate", "Loss Rate", ":"),
    ]
    for axis, (field, title, linestyle) in zip(axes, rate_specs, strict=True):
        for arm in arms:
            values = getattr(arm, field)
            axis.step(
                arm.eval_minutes,
                values,
                where="post",
                color=arm.color,
                linewidth=2.2,
                linestyle=linestyle,
                label=arm.label,
            )
            axis.plot(arm.eval_minutes, values, "o", color=arm.color, markersize=4)
            if arm.key == "staged_small10_medium20_large30":
                for boundary in arm.boundary_minutes:
                    axis.axvline(
                        boundary, color="#9ca3af", linestyle="--", linewidth=1.0, alpha=0.85
                    )
        axis.set_title(title)
        axis.set_ylim(0.0, 1.0)
        axis.legend(loc="best")
    axes[2].set_xlabel("Elapsed Minutes")
    fig.suptitle(f"{game.title()} Bot Rates Vs Wall Clock", y=0.995)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    summary_path = args.summary.resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    bench_root = summary_root(summary_path, summary)
    output_dir = args.output_dir.resolve() if args.output_dir else (bench_root / "plots")
    suffix = f"_{args.filename_suffix}" if args.filename_suffix else ""
    arms = [
        build_arm_series(arm_key, arm, bench_root)
        for arm_key, arm in summary.get("arms", {}).items()
    ]
    game = str(summary.get("game", "benchmark"))
    render_main_plot(output_dir / f"{game}_hour_benchmark_compare{suffix}.png", game, arms)
    render_bot_rate_plot(output_dir / f"{game}_hour_benchmark_bot_rates{suffix}.png", game, arms)


if __name__ == "__main__":
    main()
