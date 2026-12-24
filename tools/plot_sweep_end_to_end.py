#!/usr/bin/env python3
"""Plot stitched end-to-end sweep metrics across one or more run roots."""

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
COLORS = {
    "nano": "#1f77b4",
    "micro": "#ff7f0e",
    "small": "#2ca02c",
    "medium": "#d62728",
    "large": "#9467bd",
    "xlarge": "#8c564b",
    "xxlarge": "#e377c2",
}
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_roots",
        nargs="+",
        type=Path,
        help=(
            "Run roots to search, in increasing precedence. "
            "Later roots override earlier ones per tier."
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


def select_tier_series(game: str, tiers: list[str], run_roots: list[Path]) -> list[TierSeries]:
    selected: dict[str, TierSeries] = {}
    for root in run_roots:
        for tier in tiers:
            metrics_path = root / game / tier / "metrics.jsonl"
            if not metrics_path.exists():
                continue
            data = load_metrics(metrics_path)
            max_step = max((step for stream in data.values() for step, _ in stream), default=0)
            selected[tier] = TierSeries(
                tier=tier,
                source_root=root,
                metrics_path=metrics_path,
                data=data,
                max_step=max_step,
            )
    return [selected[tier] for tier in tiers if tier in selected]


def stitch_series(
    tiers: list[TierSeries],
    stream: str,
    metric_key: str,
) -> list[tuple[TierSeries, list[int], list[float]]]:
    stitched: list[tuple[TierSeries, list[int], list[float]]] = []
    offset = 0
    for tier in tiers:
        if metric_key == "__reference_monitor_score__":
            steps, values = extract_reference_monitor_series(tier.data)
        elif metric_key == "__lag_10_score__":
            steps, values = extract_lag_10_series(tier.data)
        else:
            steps, values = extract(tier.data.get(stream, []), metric_key)
        stitched_steps = [offset + step for step in steps]
        stitched.append((tier, stitched_steps, values))
        offset += tier.max_step
    return stitched


def boundary_positions(tiers: list[TierSeries]) -> list[tuple[int, str]]:
    boundaries: list[tuple[int, str]] = []
    offset = 0
    for tier in tiers:
        offset += tier.max_step
        boundaries.append((offset, tier.tier))
    return boundaries


def plot_metric(
    ax: plt.Axes,
    tiers: list[TierSeries],
    stream: str,
    metric_key: str,
    label: str,
    smooth_window: int,
) -> None:
    for tier, steps, values in stitch_series(tiers, stream, metric_key):
        if not steps:
            continue
        smoothed = smooth(values, smooth_window)
        legend = f"{tier.tier} ({tier.max_step})"
        ax.plot(steps, smoothed, color=COLORS.get(tier.tier, "#333333"), linewidth=2, label=legend)
        ax.plot(steps, values, color=COLORS.get(tier.tier, "#333333"), alpha=0.2, linewidth=0.8)
    ax.set_ylabel(label)


def add_boundaries(ax: plt.Axes, tiers: list[TierSeries]) -> None:
    boundaries = boundary_positions(tiers)
    for boundary, tier in boundaries[:-1]:
        ax.axvline(boundary, color="#999999", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.text(
            boundary,
            1.01,
            tier,
            transform=ax.get_xaxis_transform(),
            rotation=90,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#666666",
        )


def make_plot(
    game: str, tiers: list[TierSeries], output_dir: Path, title_prefix: str, filename_suffix: str
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
    title = f"{game.capitalize()} — End-to-End Sweep"
    if title_prefix:
        title = f"{title_prefix} {title}"
    fig.suptitle(title, fontsize=16, fontweight="bold")

    plot_metric(axes[0], tiers, "training", "value_loss", "Value Loss", smooth_window=3)
    axes[0].set_title("Value Loss")

    plot_metric(axes[1], tiers, "training", "policy_loss", "Policy Loss", smooth_window=3)
    axes[1].set_title("Policy Loss")

    plot_metric(
        axes[2], tiers, "self_play", "avg_policy_entropy", "Avg Policy Entropy", smooth_window=3
    )
    axes[2].set_title("Policy Entropy")

    plot_metric(
        axes[3],
        tiers,
        "evaluation",
        "__reference_monitor_score__",
        "Reference Score",
        smooth_window=5,
    )
    axes[3].set_title("Reference Evaluation")
    axes[3].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[3].set_xlabel("Cumulative Iteration")

    for ax in axes:
        add_boundaries(ax, tiers)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", title="Tier", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 0.88, 1])
    suffix = f"_{filename_suffix}" if filename_suffix else ""
    output_path = output_dir / f"{game}_combined_end_to_end{suffix}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> int:
    args = parse_args()
    run_roots = [root.resolve() for root in args.run_roots]
    output_dir = args.output_dir.resolve()

    saved_paths: list[Path] = []
    for game in args.games:
        tiers = select_tier_series(game=game, tiers=list(args.tiers), run_roots=run_roots)
        if not tiers:
            print(
                f"Skipping {game}: no tiers found in {', '.join(str(root) for root in run_roots)}"
            )
            continue
        path = make_plot(
            game=game,
            tiers=tiers,
            output_dir=output_dir,
            title_prefix=args.title_prefix,
            filename_suffix=args.filename_suffix,
        )
        sources = ", ".join(f"{tier.tier}:{tier.source_root.name}" for tier in tiers)
        print(f"Saved {path} from {sources}")
        saved_paths.append(path)

    if not saved_paths:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
