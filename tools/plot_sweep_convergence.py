#!/usr/bin/env python3
"""Plot convergence metrics from tier sweep training runs."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-whitegrid")

SWEEP_ROOT = Path("runs/sweeps")
OUTPUT_DIR = Path("output/sweep_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIERS = ["nano", "micro", "small", "medium", "large", "xlarge", "xxlarge"]
GAMES = ["tictactoe", "connect4"]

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


def load_metrics(path: Path) -> dict:
    """Load a metrics.jsonl file and split by stream."""
    streams = defaultdict(list)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            streams[row["stream"]].append((row["step"], row["metrics"]))
    # Sort by step
    for k in streams:
        streams[k].sort(key=lambda x: x[0])
    return dict(streams)


def extract(stream_data, key):
    steps = [s for s, _ in stream_data]
    vals = [m.get(key) for _, m in stream_data]
    # Drop None
    pairs = [(s, v) for s, v in zip(steps, vals, strict=True) if v is not None]
    if not pairs:
        return [], []
    return zip(*pairs, strict=True)


def reference_monitor_prefix(tier_data: dict) -> str | None:
    evaluation = tier_data.get("evaluation", [])
    if not evaluation:
        return None
    for prefix in REFERENCE_MONITOR_PRIORITY:
        for entry in evaluation:
            _, metrics = entry if isinstance(entry, tuple) else (entry["step"], entry["metrics"])
            games = float(metrics.get(f"{prefix}_games", 0.0))
            if games > 0:
                return prefix
    return None


def extract_match_score_series(tier_data: dict, prefix: str):
    steps, values = [], []
    for entry in tier_data.get("evaluation", []):
        step, metrics = entry if isinstance(entry, tuple) else (entry["step"], entry["metrics"])
        games = float(metrics.get(f"{prefix}_games", 0.0))
        if games <= 0:
            continue
        wins = float(metrics.get(f"{prefix}_wins", 0.0))
        draws = float(metrics.get(f"{prefix}_draws", 0.0))
        steps.append(step)
        values.append((wins + (0.5 * draws)) / games)
    return steps, values


def extract_reference_monitor_series(tier_data: dict):
    prefix = reference_monitor_prefix(tier_data)
    if prefix is None:
        return [], []
    return extract_match_score_series(tier_data, prefix)


def extract_lag_10_series(tier_data: dict):
    for prefix in ("vs_lag_010", "vs_accepted_lag_010"):
        steps, values = extract_match_score_series(tier_data, prefix)
        if steps:
            return steps, values
    return [], []


def smooth(vals, w=3):
    arr = np.array(list(vals), dtype=float)
    if len(arr) < w:
        return arr
    kernel = np.ones(w) / w
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    arr_padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(arr_padded, kernel, mode="valid")


def plot_metric(ax, game_data, metric_key, stream, label, smooth_w=3):
    for tier in TIERS:
        data = game_data.get(tier)
        if data is None or stream not in data:
            continue
        if metric_key == "__reference_monitor_score__":
            steps, vals = extract_reference_monitor_series(data)
        elif metric_key == "__lag_10_score__":
            steps, vals = extract_lag_10_series(data)
        else:
            steps, vals = extract(data[stream], metric_key)
            steps, vals = list(steps), list(vals)
        if not steps:
            continue
        smoothed = smooth(vals, smooth_w)
        ax.plot(steps, smoothed, color=COLORS[tier], label=tier, linewidth=2)
        ax.plot(steps, vals, color=COLORS[tier], alpha=0.2, linewidth=0.8)
    ax.set_ylabel(label)
    ax.set_xlabel("Iteration")


def make_plots(game: str):
    game_data = {}
    for tier in TIERS:
        p = SWEEP_ROOT / game / tier / "metrics.jsonl"
        if p.exists():
            game_data[tier] = load_metrics(p)
            print(f"  Loaded {game}/{tier}: {sum(len(v) for v in game_data[tier].values())} rows")
        else:
            print(f"  Missing: {p}")

    if not game_data:
        print(f"  No data for {game}, skipping.")
        return

    fig, axes = plt.subplots(4, 1, figsize=(11, 15), sharex=True)
    fig.suptitle(f"{game.capitalize()} — Tier Sweep Convergence", fontsize=16, fontweight="bold")

    # 1) Value loss (training stream)
    plot_metric(axes[0], game_data, "value_loss", "training", "Value Loss")
    axes[0].set_title("Value Loss over Iterations")

    # 2) Policy loss (training stream)
    plot_metric(axes[1], game_data, "policy_loss", "training", "Policy Loss")
    axes[1].set_title("Policy Loss over Iterations")

    # 3) Policy entropy (self_play stream)
    plot_metric(axes[2], game_data, "avg_policy_entropy", "self_play", "Avg Policy Entropy")
    axes[2].set_title("Policy Entropy over Iterations")

    # 4) External reference monitor score (evaluation stream)
    plot_metric(
        axes[3],
        game_data,
        "__reference_monitor_score__",
        "evaluation",
        "Reference Score",
        smooth_w=5,
    )
    axes[3].set_title("Reference Evaluation")
    axes[3].axhline(0.5, color="gray", linestyle="--", linewidth=1)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[2].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[3].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", title="Tier", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 0.88, 1])
    out = OUTPUT_DIR / f"{game}_convergence.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


def make_summary_table():
    """Print and save a summary table of final-iteration metrics."""
    rows = []
    for game in GAMES:
        for tier in TIERS:
            p = SWEEP_ROOT / game / tier / "metrics.jsonl"
            if not p.exists():
                continue
            data = load_metrics(p)
            n_iters = (
                max(s for s, _ in data.get("training", [(0, {})])) if "training" in data else 0
            )

            def last_val(stream, key, data=data):
                sd = data.get(stream, [])
                if not sd:
                    return None
                return sd[-1][1].get(key)

            rows.append(
                {
                    "game": game,
                    "tier": tier,
                    "iterations": n_iters,
                    "final_value_loss": last_val("training", "value_loss"),
                    "final_policy_entropy": last_val("self_play", "avg_policy_entropy"),
                    "final_monitor_score": (
                        extract_reference_monitor_series(data)[1][-1]
                        if extract_reference_monitor_series(data)[1]
                        else None
                    ),
                }
            )

    print("\n" + "=" * 80)
    print(
        f"{'Game':<12} {'Tier':<8} {'Iters':>6} {'Val Loss':>10} {'Entropy':>10} {'Ref Score':>12}"
    )
    print("-" * 80)
    for r in rows:
        vl = f"{r['final_value_loss']:.4f}" if r["final_value_loss"] is not None else "N/A"
        en = f"{r['final_policy_entropy']:.4f}" if r["final_policy_entropy"] is not None else "N/A"
        el = f"{r['final_monitor_score']:.3f}" if r["final_monitor_score"] is not None else "N/A"
        print(f"{r['game']:<12} {r['tier']:<8} {r['iterations']:>6} {vl:>10} {en:>10} {el:>12}")
    print("=" * 80)

    # Also save as a simple PNG table
    fig, ax = plt.subplots(figsize=(11, max(3, len(rows) * 0.5 + 1.5)))
    ax.axis("off")
    col_labels = [
        "Game",
        "Tier",
        "Iterations",
        "Final Val Loss",
        "Final Entropy",
        "Final Ref Score",
    ]
    table_data = []
    for r in rows:
        vl = f"{r['final_value_loss']:.4f}" if r["final_value_loss"] is not None else "N/A"
        en = f"{r['final_policy_entropy']:.4f}" if r["final_policy_entropy"] is not None else "N/A"
        el = f"{r['final_monitor_score']:.3f}" if r["final_monitor_score"] is not None else "N/A"
        table_data.append([r["game"], r["tier"], str(r["iterations"]), vl, en, el])

    tbl = ax.table(cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 1.8)
    fig.suptitle("Tier Sweep Summary — Final Metrics", fontsize=14, fontweight="bold", y=0.98)
    out = OUTPUT_DIR / "summary_table.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


if __name__ == "__main__":
    for game in GAMES:
        print(f"\nProcessing {game}...")
        make_plots(game)

    print("\nBuilding summary table...")
    make_summary_table()
    print("\nDone. Plots saved to:", OUTPUT_DIR.resolve())
