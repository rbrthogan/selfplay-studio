#!/usr/bin/env python3
"""Analyze convergence data from tier sweep training runs."""

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SWEEP_DIR = Path(__file__).parent.parent / "runs" / "sweeps"
OUTPUT_DIR = Path(__file__).parent.parent / "output" / "sweep_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIER_ORDER = ["nano", "micro", "small", "medium", "large", "xlarge", "xxlarge"]
TIER_COLORS = {
    "nano": "#ff6b6b",
    "micro": "#ffa94d",
    "small": "#ffe066",
    "medium": "#69db7c",
    "large": "#4dabf7",
    "xlarge": "#cc5de8",
    "xxlarge": "#f783ac",
}

DARK_BG = "#1a1a2e"
PANEL_BG = "#16213e"
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#2a2a4a"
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

plt.rcParams.update(
    {
        "figure.facecolor": DARK_BG,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "legend.facecolor": "#0f0f23",
        "legend.edgecolor": GRID_COLOR,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.4,
        "font.family": "monospace",
        "font.size": 10,
    }
)


def load_metrics(game: str) -> dict[str, dict]:
    """Load metrics from all tiers for a game. Returns {tier: {stream: [{step, metrics}]}}"""
    game_dir = SWEEP_DIR / game
    if not game_dir.exists():
        print(f"  [!] No directory for game: {game}")
        return {}

    result = {}
    for tier in sorted(game_dir.iterdir()):
        if not tier.is_dir():
            continue
        metrics_file = tier / "metrics.jsonl"
        if not metrics_file.exists():
            print(f"  [!] No metrics.jsonl for {game}/{tier.name}")
            continue

        streams = defaultdict(list)
        with open(metrics_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    streams[obj["stream"]].append(
                        {
                            "step": obj["step"],
                            "metrics": obj["metrics"],
                        }
                    )
                except (json.JSONDecodeError, KeyError):
                    pass

        result[tier.name] = dict(streams)
        n_iters = max((e["step"] for s in streams.values() for e in s), default=0)
        print(f"  {game}/{tier.name}: {n_iters} iterations, streams={list(streams.keys())}")
    return result


def extract_series(tier_data: dict, stream: str, metric: str):
    """Return (steps, values) arrays for a given stream/metric."""
    entries = tier_data.get(stream, [])
    steps, values = [], []
    for e in entries:
        v = e["metrics"].get(metric)
        if v is not None and not math.isnan(v):
            steps.append(e["step"])
            values.append(v)
    return np.array(steps), np.array(values)


def _reference_score(metrics: dict, prefix: str) -> float | None:
    games = float(metrics.get(f"{prefix}_games", 0.0))
    if games <= 0:
        return None
    wins = float(metrics.get(f"{prefix}_wins", 0.0))
    draws = float(metrics.get(f"{prefix}_draws", 0.0))
    return (wins + (0.5 * draws)) / games


def reference_monitor_prefix(tier_data: dict) -> str | None:
    entries = tier_data.get("evaluation", [])
    if not entries:
        return None
    for prefix in REFERENCE_MONITOR_PRIORITY:
        if any(_reference_score(entry["metrics"], prefix) is not None for entry in entries):
            return prefix
    return None


def extract_reference_monitor_series(tier_data: dict):
    prefix = reference_monitor_prefix(tier_data)
    if prefix is None:
        return np.array([]), np.array([])
    steps, values = [], []
    for entry in tier_data.get("evaluation", []):
        score = _reference_score(entry["metrics"], prefix)
        if score is None:
            continue
        steps.append(entry["step"])
        values.append(score)
    return np.array(steps), np.array(values)


def smooth(y, window=5):
    """Simple moving-average smoothing."""
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(y_pad, kernel, mode="valid")[: len(y)]


def plot_metric_overlay(
    game: str,
    all_tiers: dict,
    stream: str,
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
    smoothing=5,
    invert_better=False,
):
    """Overlay all tiers on one plot for a given metric."""
    tiers_present = [t for t in TIER_ORDER if t in all_tiers]
    if not tiers_present:
        print(f"  [skip] no tiers for {game} {metric}")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(f"{game.upper()} — {title}", fontsize=13, fontweight="bold", y=0.98)

    plotted = 0
    for tier in tiers_present:
        if metric == "__reference_monitor_score__":
            steps, vals = extract_reference_monitor_series(all_tiers[tier])
        else:
            steps, vals = extract_series(all_tiers[tier], stream, metric)
        if len(steps) == 0:
            continue
        color = TIER_COLORS.get(tier, "#aaaaaa")
        # raw faint line
        ax.plot(steps, vals, color=color, alpha=0.2, linewidth=0.8)
        # smoothed bold line
        s = smooth(vals, smoothing)
        ax.plot(steps, s, color=color, linewidth=2.2, label=tier)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return

    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major")
    ax.legend(title="Tier", loc="upper right")
    plt.tight_layout()
    out = OUTPUT_DIR / f"{game}_{filename}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out.name}")


def compute_summary_row(tier_data: dict, tier: str) -> dict:
    """Compute summary stats for one tier."""
    steps_vl, vals_vl = extract_series(tier_data, "training", "value_loss")
    steps_pe, vals_pe = extract_series(tier_data, "self_play", "avg_policy_entropy")
    _, vals_dr = extract_series(tier_data, "self_play", "draw_rate")
    _, vals_monitor = extract_reference_monitor_series(tier_data)

    n_iter = max(
        (steps_vl[-1] if len(steps_vl) else 0),
        (steps_pe[-1] if len(steps_pe) else 0),
    )

    def tail_mean(vals, frac=0.1):
        if len(vals) == 0:
            return float("nan")
        n = max(1, int(len(vals) * frac))
        return float(np.mean(vals[-n:]))

    def iters_to_pct(steps, vals, pct=0.90, lower_is_better=True):
        """Iterations until metric reaches pct of its best value."""
        if len(vals) == 0:
            return "—"
        best = np.min(vals) if lower_is_better else np.max(vals)
        target = best * (1 / pct) if lower_is_better else best * pct
        for s, v in zip(steps, vals, strict=True):
            if (lower_is_better and v <= target) or (not lower_is_better and v >= target):
                return int(s)
        return "—"

    final_vl = tail_mean(vals_vl)
    final_pe = tail_mean(vals_pe)
    final_dr = tail_mean(vals_dr)
    final_monitor = tail_mean(vals_monitor)

    # Convergence heuristic: is the last 10% still improving by >5%?
    def still_improving(vals, lower_is_better=True, threshold=0.05):
        if len(vals) < 10:
            return "insufficient data"
        first_half = np.mean(vals[: len(vals) // 2])
        second_half = np.mean(vals[len(vals) // 2 :])
        if lower_is_better:
            improvement = (first_half - second_half) / (first_half + 1e-9)
        else:
            improvement = (second_half - first_half) / (first_half + 1e-9)
        return "improving" if improvement > threshold else "converged"

    converged = still_improving(vals_vl, lower_is_better=True)

    return {
        "tier": tier,
        "n_iter": n_iter,
        "final_value_loss": f"{final_vl:.4f}" if not math.isnan(final_vl) else "—",
        "final_policy_entropy": f"{final_pe:.4f}" if not math.isnan(final_pe) else "—",
        "final_draw_rate": f"{final_dr:.3f}" if not math.isnan(final_dr) else "—",
        "final_monitor_score": f"{final_monitor:.3f}" if not math.isnan(final_monitor) else "—",
        "iters_to_90pct_vl": iters_to_pct(steps_vl, vals_vl, pct=0.90, lower_is_better=True),
        "convergence": converged,
    }


def plot_reference_monitor(game: str, all_tiers: dict):
    """Reference monitor score across iterations."""
    tiers_present = [t for t in TIER_ORDER if t in all_tiers]
    if not tiers_present:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(f"{game.upper()} — Reference Monitor Score", fontsize=13, fontweight="bold")

    for tier in tiers_present:
        steps, vals = extract_reference_monitor_series(all_tiers[tier])
        if len(steps) == 0:
            continue
        color = TIER_COLORS.get(tier, "#aaaaaa")
        s = smooth(vals, window=5)
        ax.plot(steps, s, color=color, linewidth=2.2, label=tier)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Reference Score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True)
    ax.legend(title="Tier")
    plt.tight_layout()
    out = OUTPUT_DIR / f"{game}_reference_monitor.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out.name}")


def plot_promotion_rate(game: str, all_tiers: dict):
    """Rolling promotion rate (promoted / total) across iterations."""
    tiers_present = [t for t in TIER_ORDER if t in all_tiers]
    if not tiers_present:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        f"{game.upper()} — Rolling Promotion Rate (window=20)", fontsize=13, fontweight="bold"
    )

    for tier in tiers_present:
        steps, vals = extract_series(all_tiers[tier], "evaluation", "promoted")
        if len(steps) == 0:
            continue
        color = TIER_COLORS.get(tier, "#aaaaaa")
        s = smooth(vals, window=20)
        ax.plot(steps, s, color=color, linewidth=2.2, label=tier)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Promotion Rate (rolling avg)")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True)
    ax.legend(title="Tier")
    plt.tight_layout()
    out = OUTPUT_DIR / f"{game}_promotion_rate.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out.name}")


def plot_multi_panel(game: str, all_tiers: dict):
    """2x2 panel: value loss, policy entropy, draw rate, reference score."""
    tiers_present = [t for t in TIER_ORDER if t in all_tiers]
    if not tiers_present:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{game.upper()} — Convergence Dashboard", fontsize=14, fontweight="bold")

    panels = [
        (axes[0, 0], "training", "value_loss", "Value Loss", False),
        (axes[0, 1], "self_play", "avg_policy_entropy", "Policy Entropy", False),
        (axes[1, 0], "self_play", "draw_rate", "Draw Rate", False),
    ]

    for ax, stream, metric, label, _ in panels:
        for tier in tiers_present:
            steps, vals = extract_series(all_tiers[tier], stream, metric)
            if len(steps) == 0:
                continue
            color = TIER_COLORS.get(tier, "#aaaaaa")
            ax.plot(steps, vals, color=color, alpha=0.15, linewidth=0.7)
            s = smooth(vals, 7)
            ax.plot(steps, s, color=color, linewidth=2, label=tier)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Iteration", fontsize=9)
        ax.grid(True)

    for tier in tiers_present:
        steps, vals = extract_reference_monitor_series(all_tiers[tier])
        if len(steps) == 0:
            continue
        color = TIER_COLORS.get(tier, "#aaaaaa")
        axes[1, 1].plot(steps, vals, color=color, alpha=0.15, linewidth=0.7)
        s = smooth(vals, 7)
        axes[1, 1].plot(steps, s, color=color, linewidth=2, label=tier)
    axes[1, 1].set_title("Reference Monitor Score", fontsize=11)
    axes[1, 1].set_xlabel("Iteration", fontsize=9)
    axes[1, 1].set_ylim(-0.05, 1.05)
    axes[1, 1].grid(True)

    # single legend at top right
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, title="Tier", loc="upper right", bbox_to_anchor=(1.0, 0.98), fontsize=9
    )

    plt.tight_layout(rect=[0, 0, 0.92, 1.0])
    out = OUTPUT_DIR / f"{game}_dashboard.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out.name}")


def build_markdown(summaries: dict) -> str:
    """Build a markdown summary report."""
    lines = [
        "# Tier Sweep Convergence Analysis",
        "",
        "Generated from: `runs/sweeps/`",
        "",
    ]

    for game, rows in summaries.items():
        lines += [
            f"## {game.upper()}",
            "",
            "### Summary Table",
            "",
            "| Tier | Iterations | Final Value Loss | Final Policy "
            "Entropy | Final Draw Rate | Iters→90% VL | Convergence |",
            "|------|-----------|-----------------|----------------------|-----------------|--------------|-------------|",
        ]
        for r in rows:
            lines.append(
                f"| {r['tier']} | {r['n_iter']} | {r['final_value_loss']} | "
                f"{r['final_policy_entropy']} | {r['final_draw_rate']} | "
                f"{r['iters_to_90pct_vl']} | {r['convergence']} |"
            )
        lines.append("")

        # Observations
        lines += ["### Key Observations", ""]
        converged = [r["tier"] for r in rows if r["convergence"] == "converged"]
        improving = [r["tier"] for r in rows if r["convergence"] == "improving"]
        insuff = [r["tier"] for r in rows if r["convergence"] == "insufficient data"]

        if converged:
            lines.append(f"- **Converged tiers**: {', '.join(converged)}")
        if improving:
            lines.append(f"- **Still improving at end of run**: {', '.join(improving)}")
        if insuff:
            lines.append(f"- **Insufficient data**: {', '.join(insuff)}")

        # Find lowest final value loss
        valid = [
            (r["tier"], float(r["final_value_loss"])) for r in rows if r["final_value_loss"] != "—"
        ]
        if valid:
            best_tier, best_vl = min(valid, key=lambda x: x[1])
            lines.append(f"- **Lowest final value loss**: `{best_tier}` ({best_vl:.4f})")

        # False convergence check: does escalating tier break a plateau?
        if len(valid) >= 2:
            vl_vals = [v for _, v in valid]
            drops = []
            for i in range(1, len(vl_vals)):
                drop = (vl_vals[i - 1] - vl_vals[i]) / (vl_vals[i - 1] + 1e-9)
                if drop > 0.1:
                    drops.append((valid[i - 1][0], valid[i][0], drop))
            if drops:
                for prev_t, curr_t, d in drops:
                    lines.append(
                        f"- **False convergence signal**: escalating from `{prev_t}` → `{curr_t}` "
                        f"reduced value loss by {d * 100:.1f}%, "
                        f"suggesting `{prev_t}` was capacity-limited"
                    )

        lines.append("")

    lines += [
        "## Convergence Signals — Interpretation Guide",
        "",
        "| Signal | True mastery | Capacity-limited plateau |",
        "|--------|-------------|--------------------------|",
        "| Value loss | Reaches theoretical minimum (≈ Bayes error) "
        "| Stalls above minimum; drops when capacity increases |",
        "| Policy entropy | Drops to near-zero for forced lines, stays moderate for "
        "free positions | Stays high — model uncertain even in decisive positions |",
        "| Draw rate | Stabilizes at game-theoretic "
        "equilibrium | Oscillates or stays off equilibrium |",
        "| Reference monitor score | Stabilizes near game strength "
        "ceiling | Keeps rising as strength continues to improve |",
        "",
    ]

    return "\n".join(lines)


def main():
    games = []
    for d in sorted(SWEEP_DIR.iterdir()):
        if d.is_dir():
            games.append(d.name)

    print(f"Games found: {games}")

    summaries = {}

    for game in games:
        print(f"\n=== {game.upper()} ===")
        all_tiers = load_metrics(game)

        if not all_tiers:
            continue

        # Value loss overlay
        plot_metric_overlay(
            game,
            all_tiers,
            stream="training",
            metric="value_loss",
            ylabel="Value Loss (MSE)",
            title="Value Loss Across Tiers",
            filename="value_loss",
            smoothing=5,
        )

        # Policy entropy overlay
        plot_metric_overlay(
            game,
            all_tiers,
            stream="self_play",
            metric="avg_policy_entropy",
            ylabel="Avg Policy Entropy (nats)",
            title="Policy Entropy Across Tiers",
            filename="policy_entropy",
            smoothing=5,
        )

        # Draw rate (proxy for win rate vs random / game mastery)
        plot_metric_overlay(
            game,
            all_tiers,
            stream="self_play",
            metric="draw_rate",
            ylabel="Draw Rate",
            title="Self-Play Draw Rate Across Tiers",
            filename="draw_rate",
            smoothing=5,
        )

        # Total loss
        plot_metric_overlay(
            game,
            all_tiers,
            stream="training",
            metric="total_loss",
            ylabel="Total Loss",
            title="Total Loss Across Tiers",
            filename="total_loss",
            smoothing=5,
        )

        # Reference monitor score
        plot_metric_overlay(
            game,
            all_tiers,
            stream="evaluation",
            metric="__reference_monitor_score__",
            ylabel="Reference Monitor Score",
            title="Reference Monitor Score Across Tiers",
            filename="reference_monitor_score",
            smoothing=5,
        )

        plot_reference_monitor(game, all_tiers)

        # Multi-panel dashboard
        plot_multi_panel(game, all_tiers)

        # Summary rows
        rows = []
        for tier in TIER_ORDER:
            if tier in all_tiers:
                rows.append(compute_summary_row(all_tiers[tier], tier))
        summaries[game] = rows

    # Print tables
    for game, rows in summaries.items():
        print(f"\n--- {game.upper()} SUMMARY ---")
        header = (
            f"{'Tier':<8} {'Iters':<6} {'Val Loss':<10} "
            f"{'Entropy':<10} {'DrawRate':<10} {'90%VL':<8} {'Status'}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            print(
                f"{r['tier']:<8} {r['n_iter']!s:<6} {r['final_value_loss']:<10} "
                f"{r['final_policy_entropy']:<10} {r['final_draw_rate']:<10} "
                f"{r['iters_to_90pct_vl']!s:<8} {r['convergence']}"
            )

    # Save markdown
    md = build_markdown(summaries)
    md_out = OUTPUT_DIR / "convergence_analysis.md"
    md_out.write_text(md)
    print(f"\nMarkdown saved: {md_out}")
    print(f"All outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
