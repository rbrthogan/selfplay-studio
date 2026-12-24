"""Tier definitions and config builder for the adaptive training pipeline.

Seven capacity tiers from Nano (trivial games) to XXLarge (Go-scale games).
Use ``build_tier_config`` to get a complete ``ExperimentConfig`` for a
(game, tier) pair; the probe-derived metrics fill in the game-specific fields.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import toml

from selfplay.config.schema import (
    EvaluationConfig,
    ExperimentConfig,
    LoggingConfig,
    MCTSConfig,
    ModelConfig,
    SelfPlayConfig,
    TrainingConfig,
)
from selfplay.evaluation.reference_bots import has_reference_bot

if TYPE_CHECKING:
    from selfplay.probe import ProbeResult


@dataclass(frozen=True, slots=True)
class TierSpec:
    """Training hyperparameters for one capacity tier.

    These are the tier-controlled knobs.  Game-specific settings (max_moves,
    dirichlet_alpha, random_opening_moves, …) are derived from the GameProbe
    result in ``build_tier_config``.
    """

    residual_blocks: int
    channels: int
    value_hidden_size: int  # policy head uses the same size
    simulations: int
    batch_size: int
    games_per_iteration: int
    replay_window_iterations: int
    target_replay_passes: float
    learning_rate: float


# ---------------------------------------------------------------------------
# The 7-tier ladder
# ---------------------------------------------------------------------------

TIER_SPECS: dict[str, TierSpec] = {
    "Nano": TierSpec(
        residual_blocks=2,
        channels=32,
        value_hidden_size=64,
        simulations=64,
        batch_size=64,
        games_per_iteration=8,
        replay_window_iterations=24,
        target_replay_passes=1.0,
        learning_rate=2e-3,
    ),
    "Micro": TierSpec(
        residual_blocks=3,
        channels=48,
        value_hidden_size=96,
        simulations=96,
        batch_size=96,
        games_per_iteration=12,
        replay_window_iterations=24,
        target_replay_passes=1.0,
        learning_rate=2e-3,
    ),
    "Small": TierSpec(
        residual_blocks=4,
        channels=64,
        value_hidden_size=128,
        simulations=160,
        batch_size=128,
        games_per_iteration=16,
        replay_window_iterations=24,
        target_replay_passes=1.25,
        learning_rate=2e-3,
    ),
    "Medium": TierSpec(
        residual_blocks=8,
        channels=128,
        value_hidden_size=256,
        simulations=256,
        batch_size=256,
        games_per_iteration=24,
        replay_window_iterations=20,
        target_replay_passes=1.5,
        learning_rate=1e-3,
    ),
    "Large": TierSpec(
        residual_blocks=12,
        channels=192,
        value_hidden_size=384,
        simulations=384,
        batch_size=384,
        games_per_iteration=28,
        replay_window_iterations=20,
        target_replay_passes=1.5,
        learning_rate=7.5e-4,
    ),
    "XLarge": TierSpec(
        residual_blocks=16,
        channels=256,
        value_hidden_size=512,
        # Keep XLarge search/sample collection at Large levels so this tier
        # isolates model-capacity scaling on local hardware.
        simulations=384,
        batch_size=512,
        games_per_iteration=28,
        replay_window_iterations=18,
        target_replay_passes=1.75,
        learning_rate=5e-4,
    ),
    "XXLarge": TierSpec(
        residual_blocks=24,
        channels=384,
        value_hidden_size=768,
        simulations=768,
        batch_size=512,
        games_per_iteration=40,
        replay_window_iterations=18,
        target_replay_passes=1.75,
        learning_rate=3e-4,
    ),
}

TIER_ORDER: tuple[str, ...] = tuple(TIER_SPECS)  # insertion order = ascending
DEFAULT_NO_BOT_CURRICULUM_CONTROLLER = "tier_normalized_lag"
DEFAULT_NO_BOT_LAG_MULTIPLIERS: tuple[int, int] = (2, 4)


def _round_up_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return max(1, value)
    return max(multiple, ((max(1, value) + multiple - 1) // multiple) * multiple)


def replay_capacity(spec: TierSpec, avg_game_length: float) -> int:
    estimated_examples_per_iteration = max(
        spec.batch_size,
        round(spec.games_per_iteration * max(avg_game_length, 1.0)),
    )
    target_examples = estimated_examples_per_iteration * spec.replay_window_iterations
    minimum_examples = spec.batch_size * 16
    return _round_up_to_multiple(
        max(target_examples, minimum_examples),
        spec.batch_size,
    )


def _calibrated_training_steps(spec: TierSpec, replay_buffer_size: int) -> int:
    target_samples = max(
        spec.batch_size,
        math.ceil(replay_buffer_size * spec.target_replay_passes),
    )
    return max(1, math.ceil(target_samples / spec.batch_size))


def _default_search_workers(games_per_iteration: int) -> int:
    half_cores = max(1, (os.cpu_count() or 1) // 2)
    return max(1, min(4, half_cores, max(1, games_per_iteration)))


def tiers_up_to(tier: str) -> list[str]:
    """Return all tiers from Nano up to and including ``tier``."""
    idx = TIER_ORDER.index(tier)
    return list(TIER_ORDER[: idx + 1])


def parse_tier(name: str) -> str:
    """Return the canonical tier name for a case-insensitive input, or raise."""
    canonical = {t.lower(): t for t in TIER_ORDER}
    key = name.strip().lower()
    if key not in canonical:
        raise ValueError(f"Unknown tier '{name}'. Options: {', '.join(TIER_ORDER)}")
    return canonical[key]


def tier_normalized_checkpoint_lags(tier: str) -> list[int]:
    """Return the default tier-relative lag horizons for no-bot monitoring."""
    canonical_tier = parse_tier(tier)
    spec = TIER_SPECS[canonical_tier]
    return [
        max(1, int(spec.replay_window_iterations) * multiplier)
        for multiplier in DEFAULT_NO_BOT_LAG_MULTIPLIERS
    ]


def default_checkpoint_lags(game: str, tier: str) -> list[int]:
    """Return the default lag-monitor schedule for a game/tier pair."""
    return tier_normalized_checkpoint_lags(tier)


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def build_tier_config(
    game: str,
    tier: str,
    probe: ProbeResult,
    *,
    iterations: int = 100,
    device: str = "auto",
    run_root: str = "runs/sweeps",
    checkpoint_root: str = "checkpoints/sweeps",
    seed: int = 7,
) -> ExperimentConfig:
    """Construct a complete ExperimentConfig for *game* at *tier* capacity.

    Tier-controlled knobs come from ``TIER_SPECS[tier]``.  Game-specific
    settings (max_moves, dirichlet_alpha, explore schedule, …) are derived
    from the ``ProbeResult``.
    """
    spec = TIER_SPECS[tier]
    tier_lower = tier.lower()

    # --- game-specific settings derived from the probe ---
    # max_moves: 2.5 times the average random-play length, rounded to nearest 5, min 20
    max_moves = max(int(probe.avg_game_length * 2.5), 20)
    max_moves = round(max_moves / 5) * 5

    # exploration / temperature schedule: first ~30 % of max game length
    explore_moves = max(5, int(max_moves * 0.30))

    # Skilled Checkers endgames last much longer than random rollouts.
    # Leave the opening and exploration schedules tied to the probe.
    if game == "checkers":
        max_moves = max(max_moves, 512)

    # a few random opening plies breaks symmetry without swamping the buffer
    random_opening = max(1, min(4, int(probe.avg_game_length * 0.15)))
    replay_buffer_size = replay_capacity(spec, probe.avg_game_length)
    training_steps = _calibrated_training_steps(spec, replay_buffer_size)
    search_workers = _default_search_workers(spec.games_per_iteration)
    estimated_examples_per_iteration = round(
        spec.games_per_iteration * max(probe.avg_game_length, 1.0)
    )
    checkpoint_lags = default_checkpoint_lags(game, tier)
    monitoring_note = (
        "Monitoring: reference bot auto plus tier-normalized lag checkpoints "
        f"{', '.join(str(lag) for lag in checkpoint_lags)}."
        if has_reference_bot(game)
        else (
            "Monitoring: tier-normalized lag checkpoints "
            f"{', '.join(str(lag) for lag in checkpoint_lags)}."
        )
    )

    return ExperimentConfig(
        experiment_name=f"{game}-{tier_lower}",
        seed=seed,
        game=game,
        run_notes=[
            f"Tier sweep: {game} @ {tier}.",
            (
                f"Probe: BF={probe.avg_branching_factor:.1f}  "
                f"GL={probe.avg_game_length:.1f}  "
                f"log10SS={probe.log10_state_space:.1f}"
            ),
            (
                f"Replay: ~{spec.replay_window_iterations} iterations  "
                f"({replay_buffer_size:,} positions), "
                f"{spec.target_replay_passes:.2f} passes/iter"
            ),
            (
                f"Estimated positions/iteration: ~{estimated_examples_per_iteration:,}  "
                f"with {training_steps} training steps/iter"
            ),
            f"Search workers: {search_workers}.",
            monitoring_note,
        ],
        mcts=MCTSConfig(
            simulations=spec.simulations,
            c_puct=1.25,
            dirichlet_alpha=round(probe.recommended_dirichlet_alpha, 4),
            dirichlet_epsilon=0.25,
            root_temperature=1.0,
            temperature_drop_move=explore_moves,
        ),
        self_play=SelfPlayConfig(
            games_per_iteration=spec.games_per_iteration,
            max_moves_per_game=max_moves,
            explore_until_move=explore_moves,
            sample_move_cutoff=explore_moves,
            workers=search_workers,
            device=device,
            replay_buffer_size=replay_buffer_size,
            keep_game_records=True,
            # record_root_visits enables the policy-agreement convergence metric
            record_root_visits=True,
        ),
        training=TrainingConfig(
            iterations=iterations,
            epochs_per_iteration=1,
            batch_size=spec.batch_size,
            learning_rate=spec.learning_rate,
            weight_decay=1e-4,
            gradient_clip_norm=1.0,
            checkpoint_every=100,
            steps_per_epoch=training_steps,
            device=device,
            backend="torch",
            replay_sampling_strategy="outcome_weighted",
            replay_decisive_sampling_weight=1.0,
            replay_draw_sampling_weight=0.5,
            replay_truncated_sampling_weight=0.1,
            overlap_self_play=True,
        ),
        evaluation=EvaluationConfig(
            enabled=True,
            games_per_iteration=spec.games_per_iteration,
            device=device,
            temperature=0.0,
            max_moves_per_game=max_moves,
            random_opening_moves=random_opening,
            reference_bot="auto",
            reference_bot_interval=10,
            compare_with_random=False,
            compare_with_bootstrap=False,
            compare_with_bootstrap_interval=20,
            compare_with_checkpoint_lags=checkpoint_lags,
            compare_with_checkpoint_lag_interval=10,
        ),
        logging=LoggingConfig(
            root_dir=f"{run_root}/{game}/{tier_lower}",
            jsonl_dir="logs",
            checkpoint_dir=f"{checkpoint_root}/{game}/{tier_lower}",
            tensorboard=True,
            flush_every=1,
        ),
        model=ModelConfig(
            channels=spec.channels,
            residual_blocks=spec.residual_blocks,
            value_hidden_size=spec.value_hidden_size,
            policy_hidden_size=spec.value_hidden_size,
            dropout=0.0,
        ),
    )


# ---------------------------------------------------------------------------
# TOML serialisation
# ---------------------------------------------------------------------------


def _strip_none(obj: object) -> object:
    """Recursively remove None values (TOML has no null type)."""
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


def save_tier_config(config: ExperimentConfig, path: Path) -> None:
    """Serialise *config* to TOML at *path*, omitting None-valued fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _strip_none(asdict(config))
    path.write_text(toml.dumps(data), encoding="utf-8")  # type: ignore[arg-type]
