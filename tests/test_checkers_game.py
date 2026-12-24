from __future__ import annotations

from dataclasses import replace

import numpy as np

from selfplay.games.checkers import CheckersGame, CheckersState
from selfplay.games.checkers.game import CAPTURE_MOVE_TARGETS, QUIET_MOVE_TARGETS, rotate_square


def build_state(
    game: CheckersGame,
    pieces: dict[str, int],
    current_player: int = 0,
) -> CheckersState:
    board = [0] * 32
    for square_name, piece in pieces.items():
        board[game.square_index(square_name)] = piece
    return CheckersState(board=tuple(board), current_player=current_player)


def test_third_position_ends_game_even_after_serialization() -> None:
    game = CheckersGame()
    state = build_state(game, {"a1": 2, "a7": -2})
    cycle = ("a1-b2", "a7-b8", "b2-a1", "b8-a7")
    for _ in range(2):
        restored = game.deserialize_state(game.serialize_state(state))
        assert restored == state
        state = restored
        for move in cycle:
            assert not game.is_terminal(state)
            state = game.next_state(state, game.parse_action(state, move))
    assert game.is_terminal(state)
    assert game.legal_actions(state) == []
    assert game.terminal_value(state, 0) == game.terminal_value(state, 1) == 0
    assert not game.is_terminal(replace(state, current_player=1))
    legacy = game.serialize_state(state)
    del legacy["repetition_history"]
    assert not game.is_terminal(game.deserialize_state(legacy))


def test_forty_quiet_king_turns_each_and_irreversible_resets() -> None:
    game = CheckersGame()
    state = build_state(game, {"a1": 2, "a7": -2, "f6": 1})
    state = replace(state, no_progress_count=79)
    assert not game.is_terminal(state)
    draw = game.next_state(state, game.parse_action(state, "a1-b2"))
    assert game.is_terminal(draw) and game.terminal_value(draw, 1) == 0
    state = replace(state, repetition_history=(state.position_key(),))
    advanced = game.next_state(state, game.parse_action(state, "f6-e5"))
    assert advanced.no_progress_count == 0 and not advanced.repetition_history
    assert not game.is_terminal(advanced)

    state = build_state(game, {"c5": 2, "d4": -1, "f2": -1, "a7": -2})
    state = replace(state, no_progress_count=79, repetition_history=(state.position_key(),))
    for jump in ("c5xe3", "e3xg1"):
        state = game.next_state(state, game.parse_action(state, jump))
        assert state.no_progress_count == 0 and not state.repetition_history
        assert not game.is_terminal(state)


def test_initial_position_has_seven_legal_moves() -> None:
    game = CheckersGame()
    state = game.initial_state()

    legal_actions = game.legal_actions(state)

    assert len(legal_actions) == 7


def test_search_bound_counts_possible_first_diagonals() -> None:
    game = CheckersGame()
    diagonals = set()
    assert QUIET_MOVE_TARGETS.keys() == CAPTURE_MOVE_TARGETS.keys()
    for kind, steps in QUIET_MOVE_TARGETS.items():
        jumps = CAPTURE_MOVE_TARGETS[kind]
        for origin, (targets, captures) in enumerate(zip(steps, jumps, strict=True)):
            # A jump has at most one landing per adjacent enemy.
            jumped = [middle for middle, _ in captures]
            assert len(jumped) == len(set(jumped))
            assert set(jumped) <= set(targets)
            diagonals.update(tuple(sorted((origin, target))) for target in targets)
    assert len(diagonals) == game.max_legal_actions == 49
    assert game.legal_action_mask(game.initial_state()).shape == (game.action_size,) == (1024,)


def test_checkers_variants_do_not_inherit_the_standard_move_bound() -> None:
    class Variant(CheckersGame):
        pass

    game = Variant()
    assert game.max_legal_actions == game.action_size


def test_forced_capture_and_continuation_work() -> None:
    game = CheckersGame()
    state = build_state(
        game,
        {
            "c5": 1,
            "d4": -1,
            "f2": -1,
        },
        current_player=0,
    )

    first_action = game.parse_action(state, "c5xe3")
    assert game.legal_actions(state) == [first_action]

    next_state = game.next_state(state, first_action)
    assert next_state.current_player == 0
    assert next_state.forced_piece == game.square_index("e3")
    assert next_state.pending_captures == (game.square_index("d4"),)

    second_action = game.parse_action(next_state, "e3xg1")
    final_state = game.next_state(next_state, second_action)

    assert final_state.current_player == 1
    assert final_state.pending_captures == ()
    assert final_state.board[game.square_index("g1")] == 2
    assert final_state.board[game.square_index("d4")] == 0
    assert final_state.board[game.square_index("f2")] == 0


def test_canonical_actions_match_canonical_state_encoding() -> None:
    game = CheckersGame()
    state = game.initial_state()

    rotated_board = [0] * 32
    for square, piece in enumerate(state.board):
        rotated_board[rotate_square(square)] = -piece
    mirrored_state = CheckersState(
        board=tuple(rotated_board),
        current_player=1,
        ply_count=state.ply_count,
        no_progress_count=state.no_progress_count,
    )

    assert np.array_equal(game.encode_state(state), game.encode_state(mirrored_state))

    canonical_mask_state = game.canonicalize_policy(state, game.legal_action_mask(state))
    canonical_mask_mirrored = game.canonicalize_policy(
        mirrored_state,
        game.legal_action_mask(mirrored_state),
    )
    assert np.array_equal(canonical_mask_state, canonical_mask_mirrored)

    for action in game.legal_actions(mirrored_state):
        canonical = game.canonicalize_action(mirrored_state, action)
        assert game.decanonicalize_action(mirrored_state, canonical) == action
