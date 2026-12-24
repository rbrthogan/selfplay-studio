from __future__ import annotations

import numpy as np

from selfplay.config.schema import MCTSConfig
from selfplay.core.game import Game
from selfplay.games.checkers import CheckersGame
from selfplay.search import MCTS


def test_mcts_returns_legal_action_and_normalized_policy() -> None:
    game = CheckersGame()
    state = game.initial_state()
    legal_actions = set(game.legal_actions(state))

    def evaluator(_state: object) -> tuple[np.ndarray, float]:
        return np.zeros(game.action_size, dtype=np.float32), 0.0

    mcts = MCTS(game, evaluator, MCTSConfig(simulations=8), np.random.default_rng(0))
    result = mcts.search(state, temperature=1.0, add_exploration_noise=False)

    assert result.action in legal_actions
    assert np.isclose(result.improved_policy.sum(), 1.0)
    assert np.isclose(result.visit_distribution.sum(), 1.0)
    assert np.all(result.improved_policy[np.array(sorted(legal_actions))] >= 0.0)
    assert set(result.legal_actions) == legal_actions


class FastPathGame(Game[int]):
    name = "fast-path"

    def __init__(self) -> None:
        self.unchecked_calls = 0

    @property
    def action_size(self) -> int:
        return 1

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (1, 1, 1)

    def initial_state(self) -> int:
        return 0

    def current_player(self, state: int) -> int:
        del state
        return 0

    def legal_actions(self, state: int) -> list[int]:
        return [] if self.is_terminal(state) else [0]

    def next_state(self, state: int, action: int) -> int:
        del state, action
        raise AssertionError("MCTS should use the unchecked transition fast path")

    def next_state_unchecked(self, state: int, action: int) -> int:
        del action
        self.unchecked_calls += 1
        return state + 1

    def is_terminal(self, state: int) -> bool:
        return state >= 1

    def terminal_value(self, state: int, player: int) -> float:
        del state, player
        return 0.0

    def encode_state(self, state: int) -> np.ndarray:
        del state
        return np.zeros(self.observation_shape, dtype=np.float32)

    def render(self, state: int) -> str:
        return str(state)

    def action_to_string(self, state: int, action: int) -> str:
        del state
        return str(action)

    def parse_action(self, state: int, action_text: str) -> int:
        del state, action_text
        return 0

    def serialize_state(self, state: int) -> dict[str, int]:
        return {"state": state}

    def deserialize_state(self, payload: dict[str, int]) -> int:
        return int(payload["state"])


def test_mcts_uses_unchecked_transition_for_known_legal_actions() -> None:
    game = FastPathGame()

    def evaluator(
        _state: int,
        legal_actions: list[int] | None = None,
    ) -> tuple[np.ndarray, float]:
        assert legal_actions == [0]
        return np.zeros(len(legal_actions), dtype=np.float32), 0.0

    mcts = MCTS(game, evaluator, MCTSConfig(simulations=2), np.random.default_rng(0))

    result = mcts.search(game.initial_state())

    assert result.action == 0
    assert game.unchecked_calls > 0
