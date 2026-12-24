#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

from selfplay.bushnell.metrics import (
    bushnell_game_length,
    bushnell_turns,
    turn_entropy_bits,
    turn_stakes_for_record,
)

plt.style.use("default")

DEFAULT_ROOT = Path("output/bushnell")
DEFAULT_OUTPUT = DEFAULT_ROOT / "dynamics_aggregate_ribbons_normalized_presentation.png"
DEFAULT_SUMMARY = DEFAULT_ROOT / "dynamics_aggregate_ribbons_normalized_presentation.json"
DEFAULT_BINS = 40
MAX_METRIC_GAMES = 500
NORMALIZED_Y_LIMIT = 1.15

GYRE_GAMES = [
    "gyre",
    "gyre_variant1",
    "gyre_variant2",
    "gyre_variant3",
]
GAME_ORDER = [
    "tictactoe",
    "connect4",
    "checkers",
    "othello",
    "go9x9",
    *GYRE_GAMES,
    "vector5",
    "ecliptic",
]

GAME_DISPLAY_NAMES = {
    "tictactoe": "Tic-tac-toe",
    "connect4": "Connect Four",
    "checkers": "Checkers",
    "othello": "Othello",
    # "chess": "Chess",
    "go9x9": "Go 9x9",
    "gyre": "Gyre",
    "gyre_variant1": "Gyre v2",
    "gyre_variant2": "Gyre v3",
    "gyre_variant3": "Gyre v4",
    "vector5": "Vector5",
    "ecliptic": "Ecliptic",
}

RUN_NAME_ALIASES = {
    "gyre_var1": "gyre_variant1",
    "gyre_var2": "gyre_variant2",
}


@dataclass(slots=True)
class BushnellDynamicsProfile:
    game: str
    run_name: str
    games: int
    length_min: int
    length_median: float
    length_max: int
    entropy: np.ndarray
    stakes: np.ndarray
    factored: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot normalized Bushnell playthrough dynamics as median/IQR ribbons "
            "over per-playthrough progress percentiles."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Directory containing Bushnell run subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output PNG path.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS,
        help="Number of normalized progress bins per playthrough.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=MAX_METRIC_GAMES,
        help="Use only the first N games from each games.jsonl. Defaults to 500.",
    )
    parser.add_argument(
        "--min-games",
        type=int,
        default=1,
        help="Skip run directories with fewer than this many usable games.",
    )
    parser.add_argument("--gyre-only", action="store_true", help="Plot the four Gyre iterations.")
    return parser.parse_args()


def read_games_jsonl(path: Path, *, max_games: int = MAX_METRIC_GAMES) -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            games.append(json.loads(line))
            if len(games) >= max(0, int(max_games)):
                break
    return games


def infer_game_name(run_name: str, games: list[dict[str, Any]] | None = None) -> str:
    if games:
        game = games[0].get("game")
        if game:
            return str(game)
    for suffix in ("-published-standard", "_published_standard"):
        if run_name.endswith(suffix):
            return run_name[: -len(suffix)]
    return RUN_NAME_ALIASES.get(run_name, run_name.split("-")[0].split("_")[0])


def display_game_name(game: str) -> str:
    normalized = str(game).strip().lower()
    return GAME_DISPLAY_NAMES.get(normalized, normalized.replace("_", " ").title())


def format_length_stats(profile: BushnellDynamicsProfile) -> str:
    unit = "Turns" if profile.factored else "Plies"
    return (
        f"{unit} min/med/max: {profile.length_min}/{profile.length_median:.0f}/{profile.length_max}"
    )


def turn_stakes_or_zero(turn: dict[str, Any]) -> float:
    try:
        value = turn_stakes_for_record(turn)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) else 0.0


def resample_turn_values(values: list[float], *, bins: int = DEFAULT_BINS) -> np.ndarray | None:
    value_array = np.asarray(values, dtype=np.float64)
    if value_array.size == 0:
        return None
    if value_array.size == 1:
        return np.repeat(float(value_array[0]), int(bins))
    source_x = (np.arange(value_array.size, dtype=np.float64) + 0.5) / float(value_array.size)
    target_x = (np.arange(int(bins), dtype=np.float64) + 0.5) / float(bins)
    return np.interp(
        target_x,
        source_x,
        value_array,
        left=float(value_array[0]),
        right=float(value_array[-1]),
    )


def game_metric_rows(
    game_record: dict[str, Any],
    *,
    bins: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    turns = bushnell_turns(game_record)
    if not turns:
        return None
    entropy_row = resample_turn_values(
        [turn_entropy_bits(turn) for turn in turns],
        bins=bins,
    )
    stakes_row = resample_turn_values([turn_stakes_for_record(turn) for turn in turns], bins=bins)
    if entropy_row is None or stakes_row is None:
        return None
    return entropy_row, stakes_row


def profile_from_games(
    run_name: str,
    games: list[dict[str, Any]],
    *,
    bins: int = DEFAULT_BINS,
) -> BushnellDynamicsProfile | None:
    entropy_rows: list[np.ndarray] = []
    stakes_rows: list[np.ndarray] = []
    lengths: list[int] = []
    factored = False
    for game_record in games:
        rows = game_metric_rows(game_record, bins=bins)
        if rows is None:
            continue
        entropy_row, stakes_row = rows
        entropy_rows.append(entropy_row)
        stakes_rows.append(stakes_row)
        lengths.append(bushnell_game_length(game_record))
        factored |= lengths[-1] < len(game_record["turns"])

    if not entropy_rows or not lengths:
        return None

    return BushnellDynamicsProfile(
        game=infer_game_name(run_name, games),
        run_name=run_name,
        games=len(entropy_rows),
        length_min=int(np.min(lengths)),
        length_median=float(np.median(lengths)),
        length_max=int(np.max(lengths)),
        entropy=np.vstack(entropy_rows),
        stakes=np.vstack(stakes_rows),
        factored=factored,
    )


def collect_profiles(
    root: Path,
    *,
    bins: int = DEFAULT_BINS,
    max_games: int = MAX_METRIC_GAMES,
    min_games: int = 1,
) -> list[BushnellDynamicsProfile]:
    if not root.exists():
        return []
    profiles: list[BushnellDynamicsProfile] = []
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        games_path = run_dir / "games.jsonl"
        if not games_path.exists():
            continue

        profile = profile_from_games(
            run_dir.name,
            read_games_jsonl(games_path, max_games=max_games),
            bins=bins,
        )
        if profile is not None and profile.games >= int(min_games):
            profiles.append(profile)

    order = {game: index for index, game in enumerate(GAME_ORDER)}
    return sorted(profiles, key=lambda profile: (order.get(profile.game, 999), profile.game))


def percentile_summary(rows: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "p25": np.nanpercentile(rows, 25, axis=0),
        "median": np.nanpercentile(rows, 50, axis=0),
        "p75": np.nanpercentile(rows, 75, axis=0),
    }


def normalized_rows(rows: np.ndarray) -> tuple[np.ndarray, float]:
    denominator = float(np.nanpercentile(rows, 95))
    if denominator <= 0.0 or not math.isfinite(denominator):
        return np.zeros_like(rows, dtype=np.float64), 0.0
    return rows / denominator, denominator


def render_dynamics_plot(
    profiles: list[BushnellDynamicsProfile],
    output: Path,
    *,
    bins: int = DEFAULT_BINS,
) -> dict[str, Any]:
    if not profiles:
        raise ValueError("No Bushnell dynamics profiles found to plot.")

    rows = len(profiles)
    x_values = np.linspace(0, 100, int(bins))
    fig_height = max(7.0, rows * 1.52)
    fig = plt.figure(figsize=(13.5, fig_height), facecolor="white")
    grid = GridSpec(
        rows,
        3,
        figure=fig,
        width_ratios=[1.55, 4.8, 4.8],
        wspace=0.16,
        hspace=0.23,
    )
    bottom_axes: list[Any] = []
    summary_profiles: list[dict[str, Any]] = []

    for row_index, profile in enumerate(profiles):
        label_ax = fig.add_subplot(grid[row_index, 0])
        label_ax.axis("off")
        label_ax.text(
            0.98,
            0.62,
            display_game_name(profile.game),
            ha="right",
            va="center",
            fontsize=12.8,
            fontweight="semibold",
            color="#111827",
        )
        label_ax.text(
            0.98,
            0.34,
            format_length_stats(profile),
            ha="right",
            va="center",
            fontsize=8.4,
            color="#475569",
            wrap=False,
        )

        metric_payloads: dict[str, Any] = {}
        for column_index, (key, title, color) in enumerate(
            [
                ("entropy", "Effective entropy", "#2f6f73"),
                ("stakes", "Stakes", "#c96b3c"),
            ]
        ):
            ax = fig.add_subplot(grid[row_index, column_index + 1])
            rows_for_metric = getattr(profile, key)
            normalized, denominator = normalized_rows(rows_for_metric)
            quantiles = percentile_summary(normalized)
            p25 = np.clip(quantiles["p25"], 0.0, NORMALIZED_Y_LIMIT)
            median = np.clip(quantiles["median"], 0.0, NORMALIZED_Y_LIMIT)
            p75 = np.clip(quantiles["p75"], 0.0, NORMALIZED_Y_LIMIT)

            ax.fill_between(x_values, p25, p75, color=color, alpha=0.17, linewidth=0)
            ax.plot(x_values, median, color=color, linewidth=1.9, solid_capstyle="round")
            ax.set_xlim(0, 100)
            ax.set_ylim(0, NORMALIZED_Y_LIMIT)
            ax.grid(False)
            ax.axhline(0, color="#111827", linewidth=1.35, alpha=0.98, zorder=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))
            ax.tick_params(axis="y", colors="#64748b", labelsize=8, length=0, pad=5)
            ax.tick_params(
                axis="x",
                colors="#334155",
                labelsize=8,
                length=3,
                width=1.0,
                color="#111827",
                pad=5,
            )
            for side, spine in ax.spines.items():
                spine.set_visible(side == "bottom")
                if side == "bottom":
                    spine.set_color("#111827")
                    spine.set_linewidth(1.35)
            if row_index == 0:
                ax.set_title(title, fontsize=12.5, fontweight="semibold", color="#111827", pad=10)
            if row_index != rows - 1:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                bottom_axes.append(ax)

            metric_payloads[key] = {
                "normalizer_p95": denominator,
                "median_peak_normalized": float(np.nanmax(median)),
                "midgame_median_normalized": float(
                    np.nanmean(median[int(bins) // 3 : (2 * int(bins)) // 3])
                ),
            }

        summary_profiles.append(
            {
                "game": profile.game,
                "run": profile.run_name,
                "games": profile.games,
                "length_min": profile.length_min,
                "length_median": profile.length_median,
                "length_max": profile.length_max,
                **metric_payloads,
            }
        )

    for ax in bottom_axes:
        ax.set_xlabel("Playthrough progress percentile", fontsize=10, color="#334155", labelpad=8)

    fig.subplots_adjust(left=0.02, right=0.995, top=0.985, bottom=0.035)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return {
        "plot": str(output),
        "bins": int(bins),
        "profiles": summary_profiles,
    }


def write_summary(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    profiles = collect_profiles(
        args.root,
        bins=args.bins,
        max_games=args.max_games,
        min_games=args.min_games,
    )
    if args.gyre_only:
        profiles = [profile for profile in profiles if profile.game in GYRE_GAMES]
    if not profiles:
        raise SystemExit(
            f"No Bushnell run directories with at least {args.min_games} usable game(s) found in "
            f"{args.root}"
        )
    payload = render_dynamics_plot(profiles, args.output, bins=args.bins)
    write_summary(payload, args.summary)
    print(f"Saved Bushnell dynamics plot: {args.output}")
    print(f"Saved summary: {args.summary}")


if __name__ == "__main__":
    main()
