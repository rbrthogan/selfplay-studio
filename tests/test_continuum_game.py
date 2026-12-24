from __future__ import annotations

import numpy as np

from selfplay.games import registered_games
from selfplay.games.continuum import ContinuumGame, ContinuumState


def build_state(
    game: ContinuumGame,
    *,
    white: tuple[str, str],
    black: tuple[str, str],
    obstacles: tuple[str, ...] = (),
    current_player: int = 0,
    white_owner: int = 0,
    swap_available: bool = False,
    last_action: int | None = None,
    ply_count: int = 0,
) -> ContinuumState:
    return ContinuumState(
        white_positions=tuple(sorted(game.square_index(square) for square in white)),
        black_positions=tuple(sorted(game.square_index(square) for square in black)),
        obstacles=game.obstacle_bitboard(list(obstacles)),
        current_player=current_player,
        white_owner=white_owner,
        swap_available=swap_available,
        last_action=last_action,
        ply_count=ply_count,
    )


def test_registry_discovers_continuum() -> None:
    assert "continuum" in registered_games()


def test_initial_position_has_twenty_four_legal_slides() -> None:
    game = ContinuumGame()
    state = game.initial_state()

    legal_actions = game.legal_actions(state)

    assert len(legal_actions) == 24
    assert game.parse_action(state, "b2 n4 b6") in legal_actions
    assert game.parse_action(state, "g7w2") in legal_actions


def test_same_destination_can_be_reached_by_two_directions() -> None:
    game = ContinuumGame()
    state = build_state(
        game,
        white=("a1", "a3"),
        black=("c5", "f6"),
    )

    east = game.parse_action(state, "a1 e4 e1")
    west = game.parse_action(state, "a1 w4 e1")

    assert east != west
    assert game.action_to_string(state, east) == "a1 E4 e1"
    assert game.action_to_string(state, west) == "a1 W4 e1"
    assert east in game.legal_actions(state)
    assert west in game.legal_actions(state)


def test_first_reply_can_invoke_pie_swap() -> None:
    game = ContinuumGame()
    state = game.initial_state()

    after_opening = game.next_state(state, game.parse_action(state, "b2 e2 d2"))

    assert after_opening.current_player == 1
    assert after_opening.swap_available is True
    assert game.parse_action(after_opening, "swap") == game.action_size - 1

    swapped = game.next_state(after_opening, game.parse_action(after_opening, "swap"))

    assert swapped.current_player == 0
    assert swapped.white_owner == 1
    assert swapped.swap_available is False
    assert game.controlled_color_name(swapped, 0) == "black"
    assert game.controlled_color_name(swapped, 1) == "white"


def test_wrapping_slide_drops_obstacle_on_origin() -> None:
    game = ContinuumGame()
    state = build_state(
        game,
        white=("a1", "e5"),
        black=("c4", "g7"),
    )

    next_state = game.next_state(state, game.parse_action(state, "a1 w2 g1"))

    assert game.square_index("g1") in next_state.white_positions
    assert game.square_index("a1") not in next_state.white_positions
    assert next_state.obstacles & (1 << game.square_index("a1"))
    assert next_state.current_player == 1


def test_terminal_state_detects_full_immobilization() -> None:
    game = ContinuumGame()
    state = build_state(
        game,
        white=("a1", "e5"),
        black=("c3", "g7"),
        obstacles=("a2", "a8", "b1", "h1", "e6", "e4", "f5", "d5"),
    )

    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == -1.0
    assert game.terminal_value(state, 1) == 1.0


def test_serialization_round_trip_and_encoding_planes_work() -> None:
    game = ContinuumGame()
    state = build_state(
        game,
        white=("c2", "g7"),
        black=("b7", "g2"),
        obstacles=("b2", "c3", "h7"),
        current_player=1,
        white_owner=1,
        ply_count=9,
    )

    payload = game.serialize_state(state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(state)

    assert restored == state
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == 2
    assert np.count_nonzero(encoded[1]) == 2
    assert np.count_nonzero(encoded[2]) == 3
