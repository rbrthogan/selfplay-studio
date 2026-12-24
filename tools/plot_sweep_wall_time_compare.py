#!/usr/bin/env python3
"""Compare stitched sweep lineages on cumulative wall time."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-whitegrid")

DEFAULT_TIERS = ["nano", "micro", "small", "medium", "large", "xlarge", "xxlarge"]
DEFAULT_GAMES = ["tictactoe", "connect4"]
LINEAGE_COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#8c564b",
    "#ff7f0e",
]
REFERENCE_MONITOR_PRIORITY = [
    "vs_bot",
    "vs_reference",
    "vs_lag_010",
    "vs_lag_005",
    "vs_accepted_lag_010",
    "vs_accepted_lag_005",
    "vs_bootstrap",
    "vs_previous",
]


class TierSeries(NamedTuple):
    tier: str
    source_root: Path
    metrics_path: Path
    data: dict[str, list[tuple[int, dict]]]
    max_step: int
    cumulative_seconds_by_step: dict[int, float]
    total_seconds: float


class LineageSpec(NamedTuple):
    label: str
    roots: list[Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lineage",
        action="append",
        required=True,
        help=(
            "Lineage spec as label=run_root1,run_root2. "
            "Later roots override earlier roots per tier."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write plots into.",
    )
    parser.add_argument(
        "--games",
        nargs="+",
        default=DEFAULT_GAMES,
        help="Games to plot.",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=DEFAULT_TIERS,
        help="Tier order to stitch.",
    )
    parser.add_argument(
        "--filename-suffix",
        default="",
        help="Optional suffix added before .png, e.g. 'latest'.",
    )
    parser.add_argument(
        "--title-prefix",
        default="",
        help="Optional prefix added to plot titles.",
    )
    return parser.parse_args()


def parse_lineage_specs(raw_specs: list[str]) -> list[LineageSpec]:
    specs: list[LineageSpec] = []
    for raw in raw_specs:
        if "=" not in raw:
            raise ValueError(f"Invalid --lineage '{raw}'. Expected label=path1,path2.")
        label, roots_blob = raw.split("=", 1)
        roots = [Path(part).resolve() for part in roots_blob.split(",") if part]
        if not label or not roots:
            raise ValueError(f"Invalid --lineage '{raw}'. Expected non-empty label and roots.")
        specs.append(LineageSpec(label=label, roots=roots))
    return specs


def load_metrics(path: Path) -> dict[str, list[tuple[int, dict]]]:
    streams: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            streams[row["stream"]].append((row["step"], row["metrics"]))
    for stream in streams:
        streams[stream].sort(key=lambda item: item[0])
    return dict(streams)


def extract(stream_data: Iterable[tuple[int, dict]], key: str) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    values: list[float] = []
    for step, metrics in stream_data:
        value = metrics.get(key)
        if value is None:
            continue
        steps.append(step)
        values.append(float(value))
    return steps, values


def extract_match_score_series(
    tier_data: dict[str, list[tuple[int, dict]]],
    prefixes: Iterable[str],
) -> tuple[list[int], list[float]]:
    for prefix in prefixes:
        steps: list[int] = []
        values: list[float] = []
        for step, metrics in tier_data.get("evaluation", []):
            games = float(metrics.get(f"{prefix}_games", 0.0))
            if games <= 0:
                continue
            wins = float(metrics.get(f"{prefix}_wins", 0.0))
            draws = float(metrics.get(f"{prefix}_draws", 0.0))
            steps.append(step)
            values.append((wins + 0.5 * draws) / games)
        if steps:
            return steps, values
    return [], []


def reference_monitor_prefix(tier_data: dict[str, list[tuple[int, dict]]]) -> str | None:
    for prefix in REFERENCE_MONITOR_PRIORITY:
        steps, _ = extract_match_score_series(tier_data, (prefix,))
        if steps:
            return prefix
    return None


def extract_reference_monitor_series(
    tier_data: dict[str, list[tuple[int, dict]]],
) -> tuple[list[int], list[float]]:
    prefix = reference_monitor_prefix(tier_data)
    if prefix is None:
        return [], []
    return extract_match_score_series(tier_data, (prefix,))


def extract_lag_10_series(
    tier_data: dict[str, list[tuple[int, dict]]],
) -> tuple[list[int], list[float]]:
    return extract_match_score_series(tier_data, ("vs_lag_010", "vs_accepted_lag_010"))


def smooth(values: list[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_tier_series(metrics_path: Path, tier: str, root: Path) -> TierSeries:
    data = load_metrics(metrics_path)
    cumulative_seconds = 0.0
    cumulative_seconds_by_step: dict[int, float] = {}
    for step, metrics in data.get("timing", []):
        cumulative_seconds += float(metrics.get("iteration_seconds", 0.0))
        cumulative_seconds_by_step[step] = cumulative_seconds
    max_step = max((step for stream in data.values() for step, _ in stream), default=0)
    return TierSeries(
        tier=tier,
        source_root=root,
        metrics_path=metrics_path,
        data=data,
        max_step=max_step,
        cumulative_seconds_by_step=cumulative_seconds_by_step,
        total_seconds=cumulative_seconds,
    )


def select_tier_series(game: str, tiers: list[str], roots: list[Path]) -> list[TierSeries]:
    selected: dict[str, TierSeries] = {}
    for root in roots:
        for tier in tiers:
            metrics_path = root / game / tier / "metrics.jsonl"
            if not metrics_path.exists():
                continue
            selected[tier] = load_tier_series(metrics_path, tier=tier, root=root)
    return [selected[tier] for tier in tiers if tier in selected]


def stitch_series(
    tiers: list[TierSeries],
    stream: str,
    metric_key: str,
) -> tuple[list[float], list[float]]:
    stitched_seconds: list[float] = []
    stitched_values: list[float] = []
    offset_seconds = 0.0
    for tier in tiers:
        if metric_key == "__reference_monitor_score__":
            steps, values = extract_reference_monitor_series(tier.data)
        elif metric_key == "__lag_10_score__":
            steps, values = extract_lag_10_series(tier.data)
        else:
            steps, values = extract(tier.data.get(stream, []), metric_key)
        for step, value in zip(steps, values, strict=True):
            seconds = tier.cumulative_seconds_by_step.get(step)
            if seconds is None:
                continue
            stitched_seconds.append(offset_seconds + seconds)
            stitched_values.append(value)
        offset_seconds += tier.total_seconds
    return stitched_seconds, stitched_values


def plot_metric(
    ax: plt.Axes,
    lineage_series: list[tuple[LineageSpec, list[TierSeries]]],
    stream: str,
    metric_key: str,
    label: str,
    smooth_window: int,
) -> None:
    for index, (lineage, tiers) in enumerate(lineage_series):
        seconds, values = stitch_series(tiers, stream, metric_key)
        if not seconds:
            continue
        hours = [value / 3600.0 for value in seconds]
        smoothed = smooth(values, smooth_window)
        color = LINEAGE_COLORS[index % len(LINEAGE_COLORS)]
        ax.plot(hours, smoothed, color=color, linewidth=2.4, label=lineage.label)
        ax.plot(hours, values, color=color, alpha=0.18, linewidth=0.9)
    ax.set_ylabel(label)


def make_plot(
    game: str,
    lineage_series: list[tuple[LineageSpec, list[TierSeries]]],
    output_dir: Path,
    title_prefix: str,
    filename_suffix: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
    title = f"{game.capitalize()} — Wall-Time Sweep Comparison"
    if title_prefix:
        title = f"{title_prefix} {title}"
    fig.suptitle(title, fontsize=16, fontweight="bold")

    plot_metric(axes[0], lineage_series, "training", "value_loss", "Value Loss", smooth_window=3)
    axes[0].set_title("Value Loss")

    plot_metric(axes[1], lineage_series, "training", "policy_loss", "Policy Loss", smooth_window=3)
    axes[1].set_title("Policy Loss")

    plot_metric(
        axes[2],
        lineage_series,
        "self_play",
        "avg_policy_entropy",
        "Avg Policy Entropy",
        smooth_window=3,
    )
    axes[2].set_title("Policy Entropy")

    plot_metric(
        axes[3],
        lineage_series,
        "evaluation",
        "__reference_monitor_score__",
        "Reference Score",
        smooth_window=5,
    )
    axes[3].set_title("Reference Evaluation")
    axes[3].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[3].set_xlabel("Cumulative Wall Time (hours)")

    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", title="Lineage", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 0.88, 1])
    suffix = f"_{filename_suffix}" if filename_suffix else ""
    output_path = output_dir / f"{game}_wall_time_compare{suffix}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> int:
    args = parse_args()
    lineage_specs = parse_lineage_specs(args.lineage)
    output_dir = args.output_dir.resolve()

    saved: list[Path] = []
    for game in args.games:
        lineage_series: list[tuple[LineageSpec, list[TierSeries]]] = []
        for lineage in lineage_specs:
            tiers = select_tier_series(game=game, tiers=list(args.tiers), roots=lineage.roots)
            if tiers:
                lineage_series.append((lineage, tiers))
        if not lineage_series:
            print(f"Skipping {game}: no data found.")
            continue
        output_path = make_plot(
            game=game,
            lineage_series=lineage_series,
            output_dir=output_dir,
            title_prefix=args.title_prefix,
            filename_suffix=args.filename_suffix,
        )
        sources = "; ".join(
            f"{lineage.label}=" + ",".join(root.name for root in lineage.roots)
            for lineage, _ in lineage_series
        )
        print(f"Saved {output_path} from {sources}")
        saved.append(output_path)
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
