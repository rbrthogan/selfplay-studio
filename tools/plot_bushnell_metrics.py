#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from selfplay.bushnell.metrics import aggregate_metrics, bushnell_game_length
from selfplay.studio.reporting import reference_values

plt.style.use("default")

DEFAULT_ROOT = Path("output/bushnell")
DEFAULT_OUTPUT = DEFAULT_ROOT / "game_tension_vs_decision_volume.png"
DEFAULT_HUMAN_OUTPUT = DEFAULT_ROOT / "game_tension_vs_decision_volume_human.png"
DEFAULT_STAKES_OUTPUT = DEFAULT_ROOT / "stakes_vs_shannon_entropy.png"
DEFAULT_GYRE_OUTPUT = DEFAULT_ROOT / "gyre_iteration_tension_vs_decision_volume.png"
DEFAULT_SUMMARY = DEFAULT_ROOT / "game_tension_vs_decision_volume.json"
MAX_METRIC_GAMES = 500
AXIS_LIMITS = (0.0, 1.0)
VOLUME_LABEL = "Decision Volume (Go 9x9 XL = 1.0)"
TENSION_LABEL = "Game Tension (Go 9x9 XL = 1.0)"

GROUP_OTHER = "other"
GROUP_HUMAN = "human"
GROUP_GEMINI_HIGH = "gemini_3_1_pro_high"
GROUP_TWIN_FLAMES = "twin_flames"

GAME_GROUPS = {
    "tictactoe": GROUP_HUMAN,
    "connect4": GROUP_HUMAN,
    "checkers": GROUP_HUMAN,
    "othello": GROUP_HUMAN,
    "chess": GROUP_HUMAN,
    "go9x9": GROUP_HUMAN,
    "gyre": GROUP_GEMINI_HIGH,
    "vector5": GROUP_GEMINI_HIGH,
    "ecliptic": GROUP_GEMINI_HIGH,
    "twin_flames": GROUP_TWIN_FLAMES,
}

GROUP_LABELS = {
    GROUP_HUMAN: "Human",
    GROUP_GEMINI_HIGH: "IdeaEvolve (Gemini 3.1 Pro)",
    GROUP_TWIN_FLAMES: "Twin Flames",
    GROUP_OTHER: "Other",
}

GROUP_COLORS = {
    GROUP_HUMAN: "#2f6f73",
    GROUP_GEMINI_HIGH: "#c96b3c",
    GROUP_TWIN_FLAMES: "#8b5cf6",
    GROUP_OTHER: "#94a3b8",
}

GAME_DISPLAY_NAMES = {
    "tictactoe": "Tic-tac-toe",
    "connect4": "Connect Four",
    "checkers": "Checkers",
    "othello": "Othello",
    "chess": "Chess",
    "go9x9": "Go 9x9",
    "gyre": "gyre",
    "gyre_variant1": "gyre_v2",
    "gyre_variant2": "gyre_v3",
    "gyre_variant3": "gyre_v4",
    "vector5": "Vector5",
    "ecliptic": "Ecliptic",
    "twin_flames": "Twin Flames",
}

LABEL_OFFSETS = {
    "gyre": (8, -13),
    "tictactoe": (8, 9),
    "gyre_variant1": (-58, 11),
    "gyre_variant2": (10, 12),
    "gyre_variant3": (8, 10),
    "vector5": (8, 8),
    "ecliptic": (8, 8),
    "go9x9": (-6, 11),
}

LABEL_HORIZONTAL_ALIGNMENTS = {
    "go9x9": "right",
}

GYRE_COLORS = {
    "gyre": "#2f6f73",
    "gyre_variant1": "#8f5f9f",
    "gyre_variant2": "#c96b3c",
    "gyre_variant3": "#8aa14a",
}

PLOT_EXCLUDED_GAMES = {
    "gyre_rob",
    "gyre_variant4",
}


@dataclass(slots=True)
class BushnellPoint:
    game: str
    run_name: str
    games: int
    entropy: float
    decision_volume: float
    tension: float
    stakes: float
    effective_game_length: float
    average_length: float
    source: str
    p0_win_percentage: float = 0.0
    p0_draw_percentage: float = 0.0
    p0_loss_percentage: float = 0.0
    available_games: int = 0
    group: str = GROUP_OTHER
    group_label: str = GROUP_LABELS[GROUP_OTHER]
    group_color: str = GROUP_COLORS[GROUP_OTHER]
    decision_volume_normalized: float = 0.0
    tension_normalized: float = 0.0
    entropy_normalized: float = 0.0
    stakes_normalized: float = 0.0
    decision_tension_harmonic_mean: float = 0.0
    entropy_stakes_harmonic_mean: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Bushnell Game Tension vs Decision Volume from completed or partial runs.",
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
        help="Output PNG path for tension vs decision volume with evolved games included.",
    )
    parser.add_argument(
        "--human-output",
        type=Path,
        default=DEFAULT_HUMAN_OUTPUT,
        help="Output PNG path for human-only tension vs decision volume.",
    )
    parser.add_argument(
        "--stakes-output",
        type=Path,
        default=DEFAULT_STAKES_OUTPUT,
        help="Output PNG path for stakes vs Shannon entropy.",
    )
    parser.add_argument(
        "--gyre-output",
        type=Path,
        default=DEFAULT_GYRE_OUTPUT,
        help="Output PNG path for the dedicated Gyre iteration plot.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--min-games",
        type=int,
        default=1,
        help="Skip run directories with fewer than this many games.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=MAX_METRIC_GAMES,
        help="Calculate metrics from only the first N games in games.jsonl. Defaults to 500.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_games_jsonl(path: Path) -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            games.append(json.loads(line))
    return games


def infer_game_name(run_name: str, games: list[dict[str, Any]] | None = None) -> str:
    if games:
        game = games[0].get("game")
        if game:
            return str(game)
    for suffix in ("-published-standard", "_published_standard"):
        if run_name.endswith(suffix):
            return run_name[: -len(suffix)]
    return run_name.split("-")[0].split("_")[0]


def point_from_games(
    run_dir: Path,
    games: list[dict[str, Any]],
    *,
    available_games: int | None = None,
) -> BushnellPoint | None:
    if not games:
        return None
    summary = aggregate_metrics(games)
    game = infer_game_name(run_dir.name, games)
    game_count = len(games)
    return BushnellPoint(
        game=game,
        run_name=run_dir.name,
        games=game_count,
        entropy=float(summary.get("Mean_Shannon_Entropy", 0.0)),
        decision_volume=float(summary.get("Mean_Effective_Decision_Volume", 0.0)),
        tension=float(summary.get("Mean_Tension", summary.get("Mean_Accumulated_Stakes", 0.0))),
        stakes=float(summary.get("Mean_Stakes", 0.0)),
        effective_game_length=float(summary.get("Mean_Effective_Game_Length", 0.0)),
        average_length=float(
            sum(float(bushnell_game_length(game_record)) for game_record in games)
            / float(len(games))
        ),
        source=str(run_dir / "games.jsonl"),
        p0_win_percentage=float(summary.get("P0_Win_Percentage", 0.0)),
        p0_draw_percentage=float(summary.get("P0_Draw_Percentage", 0.0)),
        p0_loss_percentage=float(summary.get("P0_Loss_Percentage", 0.0)),
        available_games=available_games if available_games is not None else game_count,
    )


def point_from_summary(run_dir: Path, summary: dict[str, Any]) -> BushnellPoint | None:
    decision_volume = float(summary.get("Mean_Effective_Decision_Volume", 0.0))
    tension = float(summary.get("Mean_Tension", summary.get("Mean_Accumulated_Stakes", 0.0)))
    if decision_volume == 0.0 and tension == 0.0:
        return None
    return BushnellPoint(
        game=infer_game_name(run_dir.name),
        run_name=run_dir.name,
        games=int(summary.get("games", 0)),
        entropy=float(summary.get("Mean_Shannon_Entropy", 0.0)),
        decision_volume=decision_volume,
        tension=tension,
        stakes=float(summary.get("Mean_Stakes", 0.0)),
        effective_game_length=float(summary.get("Mean_Effective_Game_Length", 0.0)),
        average_length=float(summary.get("average_game_length", 0.0)),
        source=str(run_dir / "summary.json"),
        p0_win_percentage=float(summary.get("P0_Win_Percentage", 0.0)),
        p0_draw_percentage=float(summary.get("P0_Draw_Percentage", 0.0)),
        p0_loss_percentage=float(summary.get("P0_Loss_Percentage", 0.0)),
        available_games=int(summary.get("games", 0)),
    )


def collect_points(
    root: Path,
    *,
    min_games: int = 1,
    max_games: int = MAX_METRIC_GAMES,
) -> list[BushnellPoint]:
    points: list[BushnellPoint] = []
    if not root.exists():
        return points
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        point: BushnellPoint | None = None
        games_path = run_dir / "games.jsonl"
        summary_path = run_dir / "summary.json"
        if games_path.exists():
            all_games = read_games_jsonl(games_path)
            metric_games = all_games[: max(0, int(max_games))]
            point = point_from_games(run_dir, metric_games, available_games=len(all_games))
        elif summary_path.exists():
            point = point_from_summary(run_dir, read_json(summary_path))
        if point is not None and not is_excluded_game(point.game) and point.games >= int(min_games):
            points.append(point)
    return points


def harmonic_mean(x_value: float, y_value: float) -> float:
    x = float(x_value)
    y = float(y_value)
    if x <= 0.0 or y <= 0.0 or not np_isfinite(x) or not np_isfinite(y):
        return 0.0
    return 2.0 * x * y / (x + y)


def np_isfinite(value: float) -> bool:
    return math.isfinite(float(value))


def group_for_game(game: str) -> str:
    return GAME_GROUPS.get(str(game).strip().lower(), GROUP_OTHER)


def is_excluded_game(game: str) -> bool:
    return str(game).strip().lower() in PLOT_EXCLUDED_GAMES


def display_game_name(game: str) -> str:
    normalized = str(game).strip().lower()
    if normalized in GAME_DISPLAY_NAMES:
        return GAME_DISPLAY_NAMES[normalized]
    return normalized.replace("_", " ").title()


def display_point_name(point: BushnellPoint) -> str:
    """Use tier-specific labels for the three Twin Flames checkpoints."""
    if point.game == "twin_flames":
        for tier in ("medium", "large", "xlarge"):
            if f"twin_flames_{tier}_latest" in point.run_name:
                return f"Twin Flames {tier.title()}"
    return display_game_name(point.game)


def is_gyre_family(game: str) -> bool:
    normalized = str(game).strip().lower()
    return normalized == "gyre" or normalized.startswith("gyre_variant")


def is_gyre_iteration_game(game: str) -> bool:
    normalized = str(game).strip().lower()
    return not is_excluded_game(normalized) and is_gyre_family(normalized)


def gyre_iteration_rank(game: str) -> int:
    normalized = str(game).strip().lower()
    if normalized == "gyre":
        return 0
    prefix = "gyre_variant"
    if normalized.startswith(prefix):
        suffix = normalized[len(prefix) :]
        if suffix.isdigit():
            return int(suffix)
    return 999


def comparison_plot_points(points: list[BushnellPoint]) -> list[BushnellPoint]:
    return [point for point in points if point.group != GROUP_OTHER]


def human_plot_points(points: list[BushnellPoint]) -> list[BushnellPoint]:
    return [point for point in points if point.group == GROUP_HUMAN]


def gyre_iteration_points(points: list[BushnellPoint]) -> list[BushnellPoint]:
    gyre_points = [point for point in points if is_gyre_iteration_game(point.game)]
    return sorted(gyre_points, key=lambda point: (gyre_iteration_rank(point.game), point.game))


def human_context_points(points: list[BushnellPoint]) -> list[BushnellPoint]:
    human_points = [point for point in points if point.group == GROUP_HUMAN]
    return sorted(
        human_points,
        key=lambda point: (
            harmonic_mean(point.decision_volume_normalized, point.tension_normalized),
            point.game,
        ),
    )


def point_payload(point: BushnellPoint) -> dict[str, Any]:
    payload = asdict(point)
    payload["display_game"] = display_game_name(point.game)
    return payload


def _safe_ratio(value: float, baseline: float) -> float:
    denom = float(baseline)
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    ratio = float(value) / denom
    return ratio if math.isfinite(ratio) else 0.0


def _max_reference(
    points: list[BushnellPoint],
    getter: Any,
) -> tuple[BushnellPoint | None, float]:
    candidates = [
        point
        for point in points
        if float(getter(point)) > 0.0 and np_isfinite(float(getter(point)))
    ]
    if not candidates:
        return None, 0.0
    reference = max(candidates, key=lambda point: (float(getter(point)), point.game))
    return reference, float(getter(reference))


def _axis_normalization_payload(
    points: list[BushnellPoint],
    *,
    x_key: str,
    y_key: str,
    x_getter: Any,
    y_getter: Any,
) -> dict[str, Any]:
    x_reference, x_value = _max_reference(points, x_getter)
    y_reference, y_value = _max_reference(points, y_getter)
    if x_reference is None or y_reference is None:
        return {
            "reference_game": None,
            "reference_run": None,
            "x_reference_game": None,
            "y_reference_game": None,
            x_key: 0.0,
            y_key: 0.0,
            "harmonic_mean": 0.0,
        }

    normalized_reference = max(
        points,
        key=lambda point: (
            harmonic_mean(
                _safe_ratio(x_getter(point), x_value),
                _safe_ratio(y_getter(point), y_value),
            ),
            point.game,
        ),
    )
    return {
        "reference_game": normalized_reference.game,
        "reference_run": normalized_reference.run_name,
        "x_reference_game": x_reference.game,
        "y_reference_game": y_reference.game,
        x_key: x_value,
        y_key: y_value,
        "harmonic_mean": harmonic_mean(
            _safe_ratio(x_getter(normalized_reference), x_value),
            _safe_ratio(y_getter(normalized_reference), y_value),
        ),
    }


def prepare_plot_points(
    points: list[BushnellPoint],
    *,
    normalization_points: list[BushnellPoint] | None = None,
) -> dict[str, Any]:
    # A plot can contain no Go runs, or a Go model trained on a different budget.
    # Use the same frozen checkpoint as Studio even when the plotted set changes.
    ref = reference_values()
    decision_tension_payload = dict(ref, reference_game=ref["x_reference_game"], harmonic_mean=1.0)
    reference_points = normalization_points if normalization_points is not None else points
    entropy_stakes_payload = _axis_normalization_payload(
        reference_points,
        x_key="entropy",
        y_key="stakes",
        x_getter=lambda point: point.entropy,
        y_getter=lambda point: point.stakes,
    )

    for point in points:
        group = group_for_game(point.game)
        point.group = group
        point.group_label = GROUP_LABELS.get(group, GROUP_LABELS[GROUP_OTHER])
        point.group_color = GROUP_COLORS.get(group, GROUP_COLORS[GROUP_OTHER])
        point.decision_volume_normalized = _safe_ratio(
            point.decision_volume,
            decision_tension_payload["decision_volume"],
        )
        point.tension_normalized = _safe_ratio(
            point.tension,
            decision_tension_payload["tension"],
        )
        point.entropy_normalized = _safe_ratio(
            point.entropy,
            entropy_stakes_payload["entropy"],
        )
        point.stakes_normalized = _safe_ratio(
            point.stakes,
            entropy_stakes_payload["stakes"],
        )
        point.decision_tension_harmonic_mean = harmonic_mean(
            point.decision_volume_normalized,
            point.tension_normalized,
        )
        point.entropy_stakes_harmonic_mean = harmonic_mean(
            point.entropy_normalized,
            point.stakes_normalized,
        )

    return {
        "decision_tension": decision_tension_payload,
        "entropy_stakes": entropy_stakes_payload,
    }


def group_line_sequences(
    points: list[BushnellPoint],
    *,
    x_getter: Any,
    y_getter: Any,
) -> dict[str, list[BushnellPoint]]:
    grouped: dict[str, list[BushnellPoint]] = {}
    for point in points:
        grouped.setdefault(point.group, []).append(point)
    return {
        group: sorted(
            group_points,
            key=lambda point: (harmonic_mean(x_getter(point), y_getter(point)), point.game),
        )
        for group, group_points in grouped.items()
        if len(group_points) >= 2
    }


def _annotate_points(
    ax: Any,
    points: list[BushnellPoint],
    *,
    x_getter: Any,
    y_getter: Any,
    alpha: float = 1.0,
    clip_on: bool = False,
    color: str = "#111827",
    fontsize: float = 9.5,
    weight: str = "semibold",
    zorder: float = 3,
) -> None:
    for point in points:
        offset = LABEL_OFFSETS.get(point.game, (7, 6))
        ax.annotate(
            display_point_name(point),
            (x_getter(point), y_getter(point)),
            xytext=offset,
            textcoords="offset points",
            fontsize=fontsize,
            weight=weight,
            color=color,
            alpha=alpha,
            clip_on=clip_on,
            ha=LABEL_HORIZONTAL_ALIGNMENTS.get(point.game, "left"),
            zorder=zorder,
        )


def _style_axes(
    ax: Any,
    *,
    x_label: str,
    y_label: str,
    title: str | None = None,
    x_limits: tuple[float, float] = AXIS_LIMITS,
    y_limits: tuple[float, float] = AXIS_LIMITS,
) -> None:
    if title:
        ax.set_title(title, fontsize=17, fontweight="semibold", color="#111827", pad=16)
    ax.set_xlabel(x_label, fontsize=12.5, color="#334155", labelpad=10)
    ax.set_ylabel(y_label, fontsize=12.5, color="#334155", labelpad=10)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.grid(False)
    ax.set_facecolor("white")
    ax.tick_params(axis="both", colors="#64748b", labelsize=11, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def render_scatter(
    points: list[BushnellPoint],
    output: Path,
    *,
    x_label: str,
    y_label: str,
    x_getter: Any,
    y_getter: Any,
    title: str | None = None,
) -> None:
    if not points:
        raise ValueError("No Bushnell points found to plot.")

    fig, ax = plt.subplots(figsize=(9.4, 6.4), facecolor="white")
    line_sequences = group_line_sequences(points, x_getter=x_getter, y_getter=y_getter)
    for group, sequence in line_sequences.items():
        color = GROUP_COLORS.get(group, GROUP_COLORS[GROUP_OTHER])
        ax.plot(
            [x_getter(point) for point in sequence],
            [y_getter(point) for point in sequence],
            color=color,
            alpha=0.35,
            linewidth=1.8,
            linestyle="-",
            zorder=1,
            label=f"_{group}_line",
        )

    for point in points:
        ax.scatter(
            x_getter(point),
            y_getter(point),
            s=112,
            color=point.group_color,
            alpha=0.94,
            edgecolor="white",
            linewidth=1.35,
            label=point.group_label,
            clip_on=False,
            zorder=2,
        )
    _annotate_points(ax, points, x_getter=x_getter, y_getter=y_getter)

    _style_axes(
        ax,
        title=title,
        x_label=x_label,
        y_label=y_label,
        x_limits=(0.0, max(1.0, _max_positive([x_getter(p) for p in points]) * 1.08)),
        y_limits=(0.0, max(1.0, _max_positive([y_getter(p) for p in points]) * 1.08)),
    )

    legend_handles, legend_labels = ax.get_legend_handles_labels()
    deduped = dict(zip(legend_labels, legend_handles, strict=False))
    ax.legend(
        deduped.values(),
        deduped.keys(),
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=False,
        fontsize=10,
        handletextpad=0.45,
    )
    fig.tight_layout(pad=1.4)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _max_positive(values: list[float]) -> float:
    finite_values = [float(value) for value in values if float(value) > 0.0 and np_isfinite(value)]
    return max(finite_values, default=0.0)


def render_gyre_iteration_plot(
    points: list[BushnellPoint],
    output: Path,
    normalization: dict[str, Any],
) -> dict[str, Any] | None:
    sequence = gyre_iteration_points(points)
    if not sequence:
        return None

    x_reference = float(normalization["decision_tension"]["decision_volume"])
    y_reference = float(normalization["decision_tension"]["tension"])

    def x_getter(point: BushnellPoint) -> float:
        return point.decision_volume_normalized

    def y_getter(point: BushnellPoint) -> float:
        return point.tension_normalized

    x_upper = max(1.0, _max_positive([x_getter(point) for point in sequence]) * 1.08)
    y_upper = max(0.1, _max_positive([y_getter(point) for point in sequence]) * 1.25)

    fig, ax = plt.subplots(figsize=(7.4, 6.2), facecolor="white")
    human_sequence = human_context_points(points)
    if len(human_sequence) >= 2:
        ax.plot(
            [x_getter(point) for point in human_sequence],
            [y_getter(point) for point in human_sequence],
            color=GROUP_COLORS[GROUP_HUMAN],
            alpha=0.2,
            linewidth=2.0,
            linestyle="-",
            zorder=0,
        )
    for point in human_sequence:
        ax.scatter(
            x_getter(point),
            y_getter(point),
            s=84,
            color=GROUP_COLORS[GROUP_HUMAN],
            alpha=0.24,
            edgecolor="white",
            linewidth=1.0,
            zorder=0,
        )
    _annotate_points(
        ax,
        human_sequence,
        x_getter=x_getter,
        y_getter=y_getter,
        alpha=0.26,
        clip_on=True,
        color=GROUP_COLORS[GROUP_HUMAN],
        fontsize=8.3,
        zorder=0.5,
    )

    for previous, current in pairwise(sequence):
        ax.annotate(
            "",
            xy=(x_getter(current), y_getter(current)),
            xytext=(x_getter(previous), y_getter(previous)),
            arrowprops={
                "arrowstyle": "->",
                "color": "#64748b",
                "linewidth": 1.6,
                "shrinkA": 9,
                "shrinkB": 9,
                "connectionstyle": "arc3,rad=0.06",
            },
            clip_on=False,
            zorder=1,
        )

    for point in sequence:
        color = GYRE_COLORS.get(point.game, "#475569")
        ax.scatter(
            x_getter(point),
            y_getter(point),
            s=122,
            color=color,
            alpha=0.95,
            edgecolor="white",
            linewidth=1.4,
            clip_on=False,
            zorder=2,
        )
    _annotate_points(ax, sequence, x_getter=x_getter, y_getter=y_getter)

    _style_axes(
        ax,
        x_label=VOLUME_LABEL,
        y_label=TENSION_LABEL,
        x_limits=(0.0, x_upper),
        y_limits=(0.0, y_upper),
    )
    fig.tight_layout(pad=1.4)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    reference_point = max(
        sequence,
        key=lambda point: (
            harmonic_mean(x_getter(point), y_getter(point)),
            gyre_iteration_rank(point.game),
        ),
    )
    return {
        "reference_game": normalization["decision_tension"]["reference_game"],
        "reference_run": normalization["decision_tension"]["reference_run"],
        "decision_volume": x_reference,
        "tension": y_reference,
        "harmonic_mean": harmonic_mean(
            x_getter(reference_point),
            y_getter(reference_point),
        ),
        "order": [point.game for point in sequence],
        "human_context_order": [point.game for point in human_sequence],
    }


def render_plots(
    points: list[BushnellPoint],
    tension_output: Path,
    stakes_output: Path,
    summary_path: Path,
    gyre_output: Path | None = None,
    human_output: Path | None = None,
) -> dict[str, Any]:
    points = [point for point in points if not is_excluded_game(point.game)]
    comparison_candidates = [point for point in points if group_for_game(point.game) != GROUP_OTHER]
    normalization = prepare_plot_points(points, normalization_points=comparison_candidates)
    comparison_points = comparison_plot_points(points)
    gyre_output = gyre_output or DEFAULT_GYRE_OUTPUT
    human_output = human_output or DEFAULT_HUMAN_OUTPUT
    human_points = human_plot_points(comparison_points)
    human_plot_path: str | None = None
    if human_points:
        render_scatter(
            human_points,
            human_output,
            x_label=VOLUME_LABEL,
            y_label=TENSION_LABEL,
            x_getter=lambda point: point.decision_volume_normalized,
            y_getter=lambda point: point.tension_normalized,
        )
        human_plot_path = str(human_output)
    render_scatter(
        comparison_points,
        tension_output,
        x_label=VOLUME_LABEL,
        y_label=TENSION_LABEL,
        x_getter=lambda point: point.decision_volume_normalized,
        y_getter=lambda point: point.tension_normalized,
    )
    render_scatter(
        comparison_points,
        stakes_output,
        x_label="Shannon Entropy (group maximum = 1.0)",
        y_label="Stakes (group maximum = 1.0)",
        x_getter=lambda point: point.entropy_normalized,
        y_getter=lambda point: point.stakes_normalized,
    )
    gyre_normalization = render_gyre_iteration_plot(points, gyre_output, normalization)
    payload = {
        "plots": {
            "tension_vs_decision_volume": str(tension_output),
            "tension_vs_decision_volume_human": human_plot_path,
            "tension_vs_decision_volume_with_evolved": str(tension_output),
            "stakes_vs_entropy": str(stakes_output),
            "gyre_iteration": str(gyre_output) if gyre_normalization else None,
        },
        "normalization": {
            **normalization,
            "gyre_iteration": gyre_normalization,
        },
        "points": [point_payload(point) for point in points],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def print_table(points: list[BushnellPoint]) -> None:
    print(
        f"{'Game':<12} {'Group':<22} {'Games':>7} {'Avail':>7} {'DecisionVol':>12} "
        f"{'Tension':>10} {'P0 W%':>7} {'D%':>7} {'L%':>7} {'NormX':>7} {'NormY':>7} {'Harm':>7}"
    )
    print("-" * 144)
    for point in sorted(points, key=lambda row: row.game):
        print(
            f"{display_point_name(point):<19} {point.group_label:<22} {point.games:>7} "
            f"{point.available_games:>7} {point.decision_volume:>12.3f} "
            f"{point.tension:>10.4f} {point.p0_win_percentage:>7.1f} "
            f"{point.p0_draw_percentage:>7.1f} {point.p0_loss_percentage:>7.1f} "
            f"{point.decision_volume_normalized:>7.3f} "
            f"{point.tension_normalized:>7.3f} {point.decision_tension_harmonic_mean:>7.3f}"
        )


def main() -> None:
    args = parse_args()
    points = collect_points(args.root, min_games=args.min_games, max_games=args.max_games)
    if not points:
        raise SystemExit(
            f"No Bushnell runs with at least {args.min_games} game(s) found in {args.root}"
        )
    payload = render_plots(
        points,
        args.output,
        args.stakes_output,
        args.summary,
        args.gyre_output,
        args.human_output,
    )
    print_table(points)
    if payload["plots"]["tension_vs_decision_volume_human"]:
        print(f"\nSaved human-only plot: {args.human_output}")
    else:
        print("\nSkipped human-only plot: no human games found")
    print(f"Saved plot with evolved games: {args.output}")
    print(f"Saved stakes plot: {args.stakes_output}")
    if payload["plots"]["gyre_iteration"]:
        print(f"Saved Gyre iteration plot: {args.gyre_output}")
    print(f"Saved summary: {args.summary}")


if __name__ == "__main__":
    main()
