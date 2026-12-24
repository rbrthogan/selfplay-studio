from __future__ import annotations

from selfplay.games import create_game, registered_games
from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre_variant3 import GyreVariant3Game


def play_sequence(game: GyreGame, moves: tuple[str, ...]) -> GyreState:
    state = game.initial_state()
    for move in moves:
        state = game.next_state(state, game.parse_action(state, move))
    return state


def play_actions(game: GyreGame, actions: tuple[int, ...]) -> GyreState:
    state = game.initial_state()
    for action in actions:
        state = game.next_state(state, action)
    return state


def test_registry_discovers_gyre_variant3_with_gyre_renderer() -> None:
    game = create_game("gyre_variant3")

    assert isinstance(game, GyreVariant3Game)
    assert "gyre_variant3" in registered_games()
    assert game.name == "gyre_variant3"
    assert game.player_names == ("onyx", "alabaster")
    assert game.replay_renderer == "gyre"
    assert game.metadata()["default_human_side"] == "onyx"
    assert game.metadata()["win_condition"] == "created_kinetic_trilink"
    assert game.action_size == GyreGame().action_size
    assert game.observation_shape == GyreGame().observation_shape


def test_existing_trilink_cannot_be_cashed_by_unrelated_pivot() -> None:
    game = GyreVariant3Game()
    base = GyreGame()
    state = play_actions(
        game,
        (388, 324, 407, 233, 390, 438, 216, 311, 1838),
    )

    assert base.has_trilink(state, 0)
    assert not game.has_trilink(state, 0)
    assert not game.is_terminal(state)


def test_pivot_that_creates_trilink_wins_for_last_mover() -> None:
    game = GyreVariant3Game()
    before = play_actions(game, (395, 226, 388, 203, 407, 352))
    state = game.next_state(before, 3237)

    assert not GyreGame().has_trilink(before, 0)
    assert game.has_trilink(state, 0)
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == 1.0
    assert game.terminal_value(state, 1) == -1.0
