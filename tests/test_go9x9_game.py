from __future__ import annotations

from selfplay.games.go9x9.game import Go9x9Game


def test_unchecked_next_state_matches_checked_legal_move() -> None:
    game = Go9x9Game()
    state = game.initial_state()
    action = game.parse_action(state, "D4")

    assert game.next_state_unchecked(state, action) == game.next_state(state, action)


def test_simple_ko_forbids_immediate_recapture_only():
    from selfplay.games.go9x9.game import PASS_ACTION

    game = Go9x9Game()
    board = [0] * 81
    for point in (1, 9, 19):
        board[point] = 1
    for point in (2, 10, 12, 20):
        board[point] = -1
    state = game.deserialize_state({"board": board, "current_player": 0})
    capture = game.next_state(state, 11)
    assert capture.ko_square == 10
    assert capture.board[10] == 0
    assert capture.captured_by_black == 1
    assert 10 not in game.legal_actions(capture)
    assert game.encode_state(capture)[2, 1, 1] == 1.0
    assert game.next_state(capture, PASS_ACTION).ko_square is None


def test_single_capture_with_extra_liberty_does_not_create_ko():
    game = Go9x9Game()
    board = [0] * 81
    for point in (1, 9, 19):
        board[point] = 1
    board[10] = -1
    state = game.deserialize_state({"board": board, "current_player": 0})
    capture = game.next_state(state, 11)
    assert capture.captured_by_black == 1
    assert capture.ko_square is None
    assert 10 not in game.legal_actions(capture)  # Suicide without a capture.
