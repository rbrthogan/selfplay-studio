from __future__ import annotations

import random

import numpy as np

from selfplay.games import registered_games
from selfplay.games.othello.game import (
    BLACK,
    BOARD_SIZE,
    EMPTY,
    PASS_ACTION,
    WHITE,
    OthelloGame,
    OthelloState,
    _action_flips,
)


def square(name: str) -> int:
    cleaned = name.strip().lower()
    column = ord(cleaned[0]) - ord("a")
    row = int(cleaned[1]) - 1
    return row * BOARD_SIZE + column


def play_sequence(game: OthelloGame, moves: list[int]) -> OthelloState:
    state = game.initial_state()
    for move in moves:
        state = game.next_state(state, move)
    return state


def test_registry_discovers_othello() -> None:
    assert "othello" in registered_games()


def test_legal_moves_match_independent_flip_scan_through_complete_games() -> None:
    game = OthelloGame()
    rng = random.Random(7)
    for _ in range(12):
        state = game.initial_state()
        while not game.is_terminal(state):
            expected = [
                i
                for i, piece in enumerate(state.board)
                if piece == EMPTY and _action_flips(state.board, state.current_player, i)
            ]
            assert game.legal_actions(state) == (expected or [PASS_ACTION])
            assert np.flatnonzero(game.encode_state(state)[2]).tolist() == expected
            state = game.next_state(state, rng.choice(expected or [PASS_ACTION]))
        assert game.legal_actions(state) == []


def test_longest_captures_in_all_eight_directions() -> None:
    game = OthelloGame()
    for start, step in ((0, 1), (0, 8), (0, 9), (7, 7)):
        for origin, stride in ((start, step), (start + 7 * step, -step)):
            board = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)
            board[origin] = BLACK
            for distance in range(1, 7):
                board[origin + distance * stride] = WHITE
            state = OthelloState(board=tuple(board), current_player=0)
            assert game.legal_actions(state) == [origin + 7 * stride]


def test_edge_discs_cannot_join_lines_across_rows() -> None:
    game = OthelloGame()
    for own, opponent in (("g1", "h1"), ("b2", "a2"), ("g1", "h2"), ("b1", "a2")):
        board = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)
        board[square(own)] = BLACK
        board[square(opponent)] = WHITE
        state = OthelloState(board=tuple(board), current_player=0)
        assert game.legal_actions(state) == [PASS_ACTION]
        assert not game.encode_state(state)[2].any()


def test_initial_position_has_standard_opening_moves() -> None:
    game = OthelloGame()
    state = game.initial_state()

    assert set(game.legal_actions(state)) == {
        square("d3"),
        square("c4"),
        square("f5"),
        square("e6"),
    }
    assert game.parse_action(state, "d3") == square("d3")
    assert game.parse_action(state, "D3") == square("d3")


def test_opening_move_flips_captured_disc() -> None:
    game = OthelloGame()
    state = game.next_state(game.initial_state(), square("d3"))

    assert state.board[square("d3")] == BLACK
    assert state.board[square("d4")] == BLACK
    assert state.current_player == 1
    assert state.last_action == square("d3")
    assert state.last_flips == (square("d4"),)


def test_pass_is_only_legal_action_when_player_has_no_moves() -> None:
    game = OthelloGame()
    board = [BLACK] * (BOARD_SIZE * BOARD_SIZE)
    board[square("a1")] = EMPTY
    board[square("b1")] = WHITE
    state = OthelloState(
        board=tuple(board),
        current_player=1,
        consecutive_passes=0,
        ply_count=sum(cell != EMPTY for cell in board),
    )

    assert game.legal_actions(state) == [PASS_ACTION]

    passed = game.next_state(state, PASS_ACTION)

    assert passed.current_player == 0
    assert passed.consecutive_passes == 1
    assert passed.last_action == PASS_ACTION
    assert game.legal_actions(passed) == [square("a1")]


def test_terminal_value_uses_disc_majority() -> None:
    game = OthelloGame()
    state = OthelloState(
        board=(BLACK,) * 40 + (WHITE,) * 24,
        current_player=0,
        consecutive_passes=2,
        ply_count=64,
    )

    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == 1.0
    assert game.terminal_value(state, 1) == -1.0


def test_canonical_encoding_matches_swapped_players() -> None:
    game = OthelloGame()
    state = play_sequence(game, [square("d3"), square("c3"), square("b3"), square("b2")])
    mirrored = OthelloState(
        board=tuple(-value for value in state.board),
        current_player=1,
        consecutive_passes=state.consecutive_passes,
        last_action=state.last_action,
        last_flips=state.last_flips,
        ply_count=state.ply_count,
    )

    assert np.array_equal(game.encode_state(state), game.encode_state(mirrored))
    assert np.array_equal(
        game.canonicalize_policy(state, game.legal_action_mask(state)),
        game.canonicalize_policy(mirrored, game.legal_action_mask(mirrored)),
    )

    payload = game.serialize_state(state)
    assert game.deserialize_state(payload) == state
