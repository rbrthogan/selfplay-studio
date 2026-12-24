from __future__ import annotations

import numpy as np

from selfplay.games import registered_games
from selfplay.games.connect4 import Connect4Game, Connect4State


def play_sequence(game: Connect4Game, moves: list[int]) -> Connect4State:
    state = game.initial_state()
    for move in moves:
        state = game.next_state(state, move)
    return state


def test_registry_discovers_connect4() -> None:
    assert "connect4" in registered_games()


def test_initial_position_has_seven_legal_moves() -> None:
    game = Connect4Game()
    state = game.initial_state()

    assert game.legal_actions(state) == list(range(7))
    assert game.parse_action(state, "d") == 3
    assert game.parse_action(state, "4") == 3


def test_vertical_win_is_terminal() -> None:
    game = Connect4Game()
    state = play_sequence(game, [0, 1, 0, 1, 0, 1, 0])

    assert game.is_terminal(state)
    assert state.winner == 0
    assert state.last_action == 0
    assert set(state.winning_cells) == {14, 21, 28, 35}
    assert game.terminal_value(state, 0) == 1.0
    assert game.terminal_value(state, 1) == -1.0


def test_diagonal_win_is_terminal() -> None:
    game = Connect4Game()
    state = play_sequence(game, [0, 1, 1, 2, 4, 2, 2, 3, 5, 3, 6, 3, 3])

    assert game.is_terminal(state)
    assert state.winner == 0
    assert set(state.winning_cells) == {35, 29, 23, 17}


def test_canonical_encoding_matches_swapped_players() -> None:
    game = Connect4Game()
    state = play_sequence(game, [3, 3, 2, 4, 2, 4])
    mirrored_state = Connect4State(
        board=tuple(-value for value in state.board),
        current_player=1,
        column_heights=state.column_heights,
        winner=state.winner,
        winning_cells=state.winning_cells,
        last_action=state.last_action,
        ply_count=state.ply_count,
    )

    assert np.array_equal(game.encode_state(state), game.encode_state(mirrored_state))
    assert np.array_equal(
        game.canonicalize_policy(state, game.legal_action_mask(state)),
        game.canonicalize_policy(mirrored_state, game.legal_action_mask(mirrored_state)),
    )

    payload = game.serialize_state(state)
    assert game.deserialize_state(payload) == state
