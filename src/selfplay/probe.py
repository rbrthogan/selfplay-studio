"""Game probe: run random rollouts to characterise a game's complexity."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from selfplay.core.game import Game

Tier = Literal["Nano", "Micro", "Small", "Medium", "Large", "XLarge", "XXLarge"]

_TIER_ORDER: tuple[Tier, ...] = ("Nano", "Micro", "Small", "Medium", "Large", "XLarge", "XXLarge")


def _tier_index(tier: Tier) -> int:
    return _TIER_ORDER.index(tier)


def _max_tier(*tiers: Tier) -> Tier:
    return _TIER_ORDER[max(_tier_index(t) for t in tiers)]


# ---------------------------------------------------------------------------
# Tiering strategies
# ---------------------------------------------------------------------------


def _original(bf: float, gl: float, log10_ss: float) -> Tier:
    """Original 4-tier approach (baseline for comparison)."""

    def _ss(x: float) -> str:
        if x < 4:
            return "Nano"
        if x < 8:
            return "Small"
        if x < 15:
            return "Medium"
        return "Large"

    def _bf(x: float) -> str:
        if x < 10:
            return "Nano"
        if x < 30:
            return "Small"
        if x < 100:
            return "Medium"
        return "Large"

    def _gl(x: float) -> str:
        if x < 15:
            return "Nano"
        if x < 50:
            return "Small"
        if x < 150:
            return "Medium"
        return "Large"

    _orig_order = ("Nano", "Small", "Medium", "Large")
    tiers = (_ss(log10_ss), _bf(bf), _gl(gl))
    return _orig_order[max(_orig_order.index(t) for t in tiers)]  # type: ignore[return-value]


def _ss_only(log10_ss: float) -> Tier:
    """7-tier approach using only log10(state-space estimate).

    Avoids double-counting BF and GL since SS = BF^GL already encodes both.
    Thresholds are spread to cover tictactoe→go9x9 range with headroom.
    """
    if log10_ss < 8:
        return "Nano"
    if log10_ss < 15:
        return "Micro"
    if log10_ss < 30:
        return "Small"
    if log10_ss < 50:
        return "Medium"
    if log10_ss < 80:
        return "Large"
    if log10_ss < 140:
        return "XLarge"
    return "XXLarge"


def _bf_seven(bf: float) -> Tier:
    if bf < 5:
        return "Nano"
    if bf < 8:
        return "Micro"
    if bf < 15:
        return "Small"
    if bf < 30:
        return "Medium"
    if bf < 60:
        return "Large"
    if bf < 100:
        return "XLarge"
    return "XXLarge"


def _gl_seven(gl: float) -> Tier:
    if gl < 10:
        return "Nano"
    if gl < 20:
        return "Micro"
    if gl < 40:
        return "Small"
    if gl < 80:
        return "Medium"
    if gl < 150:
        return "Large"
    if gl < 250:
        return "XLarge"
    return "XXLarge"


def _max_seven(bf: float, gl: float, log10_ss: float) -> Tier:
    """7-tier max across all three metrics.

    Each metric uses independently calibrated 7-tier thresholds; the worst-case
    (highest) tier wins.  BF and GL carry orthogonal information (network width
    vs search depth), so neither is redundant even though SS = BF^GL.
    """
    return _max_tier(_bf_seven(bf), _gl_seven(gl), _ss_only(log10_ss))


def _weighted(bf: float, gl: float) -> Tier:
    """7-tier weighted composite of normalised log(BF) and log(GL).

    Uses only the two independent metrics (no SS, which is their product) to
    avoid double-counting.  GL is weighted more heavily (0.8) because game
    length is a stronger predictor of search depth requirements.
    Normalised over BF ∈ [1, 100] and GL ∈ [1, 300].
    """
    norm_bf = math.log10(max(bf, 1.0)) / math.log10(100)  # 0-1 for BF ≤ 100
    norm_gl = math.log10(max(gl, 1.0)) / math.log10(300)  # 0-1 for GL ≤ 300
    score = 0.2 * norm_bf + 0.8 * norm_gl
    if score < 0.25:
        return "Nano"
    if score < 0.42:
        return "Micro"
    if score < 0.56:
        return "Small"
    if score < 0.66:
        return "Medium"
    if score < 0.74:
        return "Large"
    if score < 0.82:
        return "XLarge"
    return "XXLarge"


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

STRATEGIES: dict[str, str] = {
    "original": "4-tier max (old baseline)",
    "ss_only": "7-tier log10(SS) only",
    "max_seven": "7-tier max across BF+GL+SS  [default]",
    "weighted": "7-tier weighted 0.2·logBF + 0.8·logGL",
}


def tier_for(bf: float, gl: float, log10_ss: float, strategy: str = "max_seven") -> Tier:
    if strategy == "original":
        return _original(bf, gl, log10_ss)
    if strategy == "ss_only":
        return _ss_only(log10_ss)
    if strategy == "max_seven":
        return _max_seven(bf, gl, log10_ss)
    if strategy == "weighted":
        return _weighted(bf, gl)
    raise ValueError(f"Unknown tiering strategy '{strategy}'. Options: {list(STRATEGIES)}")


@dataclass(slots=True)
class ProbeResult:
    game_name: str
    num_rollouts: int
    avg_branching_factor: float
    avg_game_length: float
    draw_rate: float
    truncation_rate: float
    log10_state_space: float
    recommended_tier: Tier
    recommended_dirichlet_alpha: float
    decision_counts: tuple[int, ...] = ()


class GameProbe:
    """Run uniform-random rollouts to characterise a game's complexity."""

    def __init__(
        self,
        game: Game,
        rollouts: int = 2000,
        max_moves: int = 1000,
        seed: int = 42,
        strategy: str = "max_seven",
    ):
        self.game = game
        self.rollouts = rollouts
        self.max_moves = max_moves
        self.rng = np.random.default_rng(seed)
        self.strategy = strategy

    def run(self) -> ProbeResult:
        game = self.game
        total_branching_samples = 0.0
        branching_count = 0
        game_lengths: list[int] = []
        decision_counts = []
        draws = 0
        truncations = 0

        for _ in range(self.rollouts):
            state = game.initial_state()
            moves = choices = 0
            while not game.is_terminal(state) and moves < self.max_moves:
                actions = game.legal_actions(state)
                total_branching_samples += len(actions)
                choices += int(len(actions) > 1)
                branching_count += 1
                action = int(self.rng.choice(actions))
                state = game.next_state(state, action)
                moves += 1

            game_lengths.append(moves)
            decision_counts.append(choices)

            if game.is_terminal(state):
                v = game.terminal_value(state, 0)
                if v == 0.0:
                    draws += 1
            else:
                truncations += 1

        avg_bf = total_branching_samples / branching_count if branching_count > 0 else 1.0
        avg_gl = float(np.mean(game_lengths))
        draw_rate = draws / self.rollouts
        truncation_rate = truncations / self.rollouts
        log10_ss = avg_gl * math.log10(max(avg_bf, 1.0))

        return ProbeResult(
            game_name=game.name,
            num_rollouts=self.rollouts,
            decision_counts=tuple(decision_counts),
            avg_branching_factor=avg_bf,
            avg_game_length=avg_gl,
            draw_rate=draw_rate,
            truncation_rate=truncation_rate,
            log10_state_space=log10_ss,
            recommended_tier=tier_for(avg_bf, avg_gl, log10_ss, self.strategy),
            recommended_dirichlet_alpha=10.0 / max(avg_bf, 1.0),
        )
