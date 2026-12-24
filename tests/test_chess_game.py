from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.chess import ChessGame, ChessState
from selfplay.games.chess.game import ACTION_SIZE, encode_move_uci


def state_from_fen(
    game: ChessGame,
    fen: str,
    *,
    last_action: int | None = None,
    last_move: str | None = None,
    ply_count: int = 0,
) -> ChessState:
    return game.state_from_fen(
        fen,
        last_action=last_action,
        last_move=last_move,
        ply_count=ply_count,
    )


def test_registry_discovers_chess_and_initial_position() -> None:
    game = ChessGame()
    state = game.initial_state()

    assert "chess" in registered_games()
    assert game.player_names == ("white", "black")
    assert game.default_human_player == 0
    assert game.action_size == ACTION_SIZE == 64 * 73
    assert game.current_player(state) == 0
    assert len(game.legal_actions(state)) == 20
    assert game.parse_action(state, "e2e4") in game.legal_actions(state)
    assert game.parse_action(state, "Nf3") in game.legal_actions(state)
    assert game.square_name(game.square_index("h8")) == "h8"
    assert "To move: white" in game.render(state)


def test_next_state_serialization_encoding_and_round_trip() -> None:
    game = ChessGame()
    state = game.initial_state()
    action = game.parse_action(state, "e2e4")
    next_state = game.next_state(state, action)
    payload = game.serialize_state(next_state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(next_state)

    assert restored == next_state
    assert next_state.last_move == "e2e4"
    assert payload["last_move"]["uci"] == "e2e4"
    assert payload["white"]["pawns"] == ["a2", "b2", "c2", "d2", "e4", "f2", "g2", "h2"]
    assert payload["current_player_name"] == "black"
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == 8
    assert np.count_nonzero(encoded[5]) == 1
    assert np.count_nonzero(encoded[6]) == 8
    assert np.count_nonzero(encoded[11]) == 1


def test_castling_requires_clear_safe_transit_squares() -> None:
    game = ChessGame()
    open_castles = state_from_fen(game, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    attacked_kingside = state_from_fen(
        game,
        "r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1",
    )

    assert game.parse_action(open_castles, "e1g1") in game.legal_actions(open_castles)
    assert game.parse_action(open_castles, "e1c1") in game.legal_actions(open_castles)
    assert encode_move_uci("e1g1") not in game.legal_actions(attacked_kingside)
    assert game.parse_action(attacked_kingside, "e1c1") in game.legal_actions(attacked_kingside)


def test_en_passant_removes_the_captured_pawn() -> None:
    game = ChessGame()
    state = state_from_fen(game, "8/8/8/3pPp2/8/8/8/4K2k w - f6 0 1")
    action = game.parse_action(state, "e5f6")
    next_state = game.next_state(state, action)
    payload = game.serialize_state(next_state)

    assert action in game.legal_actions(state)
    assert "f6" in payload["white"]["pawns"]
    assert "f5" not in payload["black"]["pawns"]
    assert next_state.last_move == "e5f6"


def test_all_promotion_choices_are_legal_and_persist_piece_type() -> None:
    game = ChessGame()
    state = state_from_fen(game, "4k3/P7/8/8/8/8/8/4K3 w - - 0 1")

    legal_labels = set(game.action_to_string(state, action) for action in game.legal_actions(state))
    assert {"a7a8q", "a7a8r", "a7a8b", "a7a8n"} <= legal_labels

    knight_promotion = game.next_state(state, game.parse_action(state, "a7a8n"))
    payload = game.serialize_state(knight_promotion)
    assert payload["white"]["knights"] == ["a8"]
    assert payload["white"]["pawns"] == []


def test_checkmate_is_a_win_and_stalemate_is_a_draw() -> None:
    game = ChessGame()
    checkmate = state_from_fen(game, "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    stalemate = state_from_fen(game, "7k/5Q2/7K/8/8/8/8/8 b - - 0 1")

    assert game.is_terminal(checkmate)
    assert game.terminal_value(checkmate, 0) == 1.0
    assert game.terminal_value(checkmate, 1) == -1.0
    assert game.serialize_state(checkmate)["result"] == "1-0"

    assert game.is_terminal(stalemate)
    assert game.terminal_value(stalemate, 0) == 0.0
    assert game.terminal_value(stalemate, 1) == 0.0
    assert game.serialize_state(stalemate)["draw_reason"] == "stalemate"


def test_claimable_repetition_and_fifty_move_draws_are_terminal_for_self_play() -> None:
    game = ChessGame()
    fifty_move = state_from_fen(game, "8/8/8/8/8/8/5k2/4K3 w - - 100 76")
    repeated = state_from_fen(game, "8/8/8/8/8/8/5k2/4K3 w - - 0 1")
    repeated = ChessState(
        fen=repeated.fen,
        repetition_counts=((game.repetition_key(repeated), 3),),
        last_action=None,
        last_move=None,
        ply_count=0,
    )

    assert game.is_terminal(fifty_move)
    assert game.terminal_value(fifty_move, 0) == 0.0
    assert game.serialize_state(fifty_move)["draw_reason"] == "fifty_move"

    assert game.is_terminal(repeated)
    assert game.terminal_value(repeated, 1) == 0.0
    assert game.serialize_state(repeated)["draw_reason"] == "threefold_repetition"


def test_black_actions_canonicalize_to_white_orientation() -> None:
    game = ChessGame()
    state = state_from_fen(
        game,
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    )
    native = game.parse_action(state, "e7e5")
    canonical = game.canonicalize_action(state, native)

    assert canonical == encode_move_uci("e2e4")
    assert game.decanonicalize_action(state, canonical) == native


def test_illegal_moves_are_rejected_with_stable_action_ids() -> None:
    game = ChessGame()
    state = game.initial_state()

    assert encode_move_uci("e2e5") not in game.legal_actions(state)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, encode_move_uci("e2e5"))
    with pytest.raises(ValueError, match="Use UCI"):
        game.parse_action(state, "not a move")


@pytest.mark.parametrize(
    "fen",
    [
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
        "4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1",
    ],
)
def test_cached_masks_and_vectorized_orientation_match_individual_moves(fen: str) -> None:
    import chess

    game = ChessGame()
    state = game.state_from_fen(fen)
    legal = game.legal_actions(state)
    encoded = game.encode_state(state)
    expected = np.zeros_like(encoded[12:14])
    for action in legal:
        move = chess.Move.from_uci(game.action_to_string(state, action))
        for i, square in enumerate((move.from_square, move.to_square)):
            rank, file = divmod(square, 8)
            expected[i, rank if game.current_player(state) else 7 - rank, file] = 1
        game.next_state_unchecked(state, action)
    np.testing.assert_array_equal(encoded[12:14], expected)
    np.testing.assert_array_equal(game.encode_state(state), encoded)
    assert game.legal_actions(state) == legal
    labels = range(ACTION_SIZE)
    mapping = [game.canonicalize_action(state, action) for action in labels]
    np.testing.assert_array_equal(game.canonicalize_actions(state, labels), mapping)
    vector = np.arange(ACTION_SIZE, dtype=np.float32)
    canonical = game.canonicalize_policy(state, vector)
    np.testing.assert_array_equal(canonical[mapping], vector)
    np.testing.assert_array_equal(game.decanonicalize_policy(state, canonical), vector)


def test_pawns_only_have_their_double_push_from_the_starting_rank() -> None:
    game = ChessGame()
    state = game.initial_state()
    state = game.next_state(state, game.parse_action(state, "e2e4"))
    state = game.next_state(state, game.parse_action(state, "a7a6"))
    legal_labels = {game.action_to_string(state, action) for action in game.legal_actions(state)}

    assert "e4e5" in legal_labels
    assert "e4e6" not in legal_labels
    assert encode_move_uci("e4e6") not in game.legal_actions(state)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, encode_move_uci("e4e6"))


@pytest.mark.parametrize(
    "fen",
    [
        "r3k2r/pp3ppp/2b1pn2/1B1q4/1Q4n1/2N5/PP3PPP/R3K2R w KQkq - 0 1",
        "r3k2r/pp3ppp/2b1pn2/1B1q4/1Q4n1/2N5/PP3PPP/R3K2R b KQkq - 0 1",
    ],
)
def test_piece_bitboards_match_individual_squares_and_terminal_history(fen: str) -> None:
    from dataclasses import replace

    import chess

    game = ChessGame()
    state = game.state_from_fen(fen)
    board = chess.Board(state.fen)
    expected = np.zeros((12, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        rank, file = divmod(square, 8)
        row = 7 - rank if board.turn == chess.WHITE else rank
        plane = piece.piece_type - 1 + (0 if piece.color == board.turn else 6)
        expected[plane, row, file] = 1
    encoded = game.encode_state(state)
    np.testing.assert_array_equal(encoded[:12], expected)
    assert np.count_nonzero(encoded[12:14])
    draw = replace(state, repetition_counts=((game.repetition_key(state), 3),))
    repeated = game.encode_state(draw)
    np.testing.assert_array_equal(repeated[:12], expected)
    assert not np.count_nonzero(repeated[12:14])
    np.testing.assert_array_equal(game.encode_state(state), encoded)
