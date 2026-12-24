from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from selfplay.core.game import Game
from selfplay.probe import GameProbe


@dataclass(frozen=True)
class ProbeState:
    moves: int


class FixedProbeGame(Game[ProbeState]):
    name = "fixed-probe"

    def __init__(self, *, terminal_after: int | None, terminal_value: float) -> None:
        self.terminal_after = terminal_after
        self._terminal_value = terminal_value

    @property
    def action_size(self) -> int:
        return 1

    @property
    def observation_shape(self) -> tuple[int, int, int]:
        return (1, 1, 1)

    def initial_state(self) -> ProbeState:
        return ProbeState(moves=0)

    def current_player(self, state: ProbeState) -> int:
        return state.moves % 2

    def legal_actions(self, state: ProbeState) -> list[int]:
        del state
        return [0]

    def next_state(self, state: ProbeState, action: int) -> ProbeState:
        del action
        return ProbeState(moves=state.moves + 1)

    def is_terminal(self, state: ProbeState) -> bool:
        return self.terminal_after is not None and state.moves >= self.terminal_after

    def terminal_value(self, state: ProbeState, player: int) -> float:
        del state, player
        return self._terminal_value

    def encode_state(self, state: ProbeState) -> np.ndarray:
        del state
        return np.zeros((1, 1, 1), dtype=np.float32)

    def render(self, state: ProbeState) -> str:
        return str(state.moves)

    def action_to_string(self, state: ProbeState, action: int) -> str:
        del state, action
        return "0"

    def parse_action(self, state: ProbeState, action_text: str) -> int:
        del state, action_text
        return 0

    def serialize_state(self, state: ProbeState) -> dict[str, Any]:
        return {"moves": state.moves}

    def deserialize_state(self, payload: dict[str, Any]) -> ProbeState:
        return ProbeState(moves=int(payload["moves"]))


def test_probe_separates_true_draws_from_truncation() -> None:
    game = FixedProbeGame(terminal_after=None, terminal_value=0.0)

    result = GameProbe(game, rollouts=4, max_moves=5, seed=7).run()

    assert result.avg_branching_factor == 1.0
    assert result.avg_game_length == 5.0
    assert result.decision_counts == (0, 0, 0, 0)
    assert result.draw_rate == 0.0
    assert result.truncation_rate == 1.0


def test_probe_reports_true_draws_without_truncation() -> None:
    game = FixedProbeGame(terminal_after=1, terminal_value=0.0)

    result = GameProbe(game, rollouts=4, max_moves=5, seed=7).run()

    assert result.avg_branching_factor == 1.0
    assert result.avg_game_length == 1.0
    assert result.draw_rate == 1.0
    assert result.truncation_rate == 0.0
