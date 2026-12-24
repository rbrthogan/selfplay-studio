from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.vector5 import Vector5Game, Vector5State
from selfplay.games.vector5.game import SE, W, decode_action, encode_action


def build_state(
    game: Vector5Game,
    *,
    black: tuple[str, ...] = (),
    white: tuple[str, ...] = (),
    current_player: int = 0,
    last_action: int | None = None,
    last_entry: int | None = None,
    last_to: int | None = None,
    ply_count: int = 0,
) -> Vector5State:
    return Vector5State(
        black_stones=tuple(sorted(game.square_index(square) for square in black)),
        white_stones=tuple(sorted(game.square_index(square) for square in white)),
        current_player=current_player,
        last_action=last_action,
        last_entry=last_entry,
        last_to=last_to,
        ply_count=ply_count,
    )


def legal_labels(game: Vector5Game, state: Vector5State) -> set[str]:
    return {game.action_to_string(state, action) for action in game.legal_actions(state)}


def test_registry_discovers_vector5_and_hex_geometry() -> None:
    game = Vector5Game()

    assert "vector5" in registered_games()
    assert game.default_human_player == 0
    assert game.metadata()["default_human_side"] == "black"
    assert len(game.valid_squares) == 61
    assert len(game.perimeter_squares) == 24
    assert game.square_name(game.square_index("e5")) == "e5"

    with pytest.raises(ValueError, match="outside"):
        game.square_index("a1")


def test_empty_board_legal_entries_and_inward_trajectories() -> None:
    game = Vector5Game()
    state = game.initial_state()

    assert state.black_stones == ()
    assert state.white_stones == ()
    assert state.current_player == 0
    assert len(game.legal_actions(state)) == 42

    legal = legal_labels(game, state)
    assert "E1 SE -> E9" in legal
    assert "I3 W -> C3" in legal
    assert "I3 SW -> C9" in legal
    assert "E1 E" not in {label[:4] for label in legal}


def test_slide_stops_at_opposite_perimeter_on_empty_line() -> None:
    game = Vector5Game()
    state = game.initial_state()
    action = encode_action(game.square_index("e1"), SE)

    assert game.slide_destination(state, game.square_index("e1"), SE) == game.square_index("e9")

    next_state = game.next_state(state, action)

    assert next_state.black_stones == (game.square_index("e9"),)
    assert next_state.white_stones == ()
    assert next_state.current_player == 1
    assert next_state.last_entry == game.square_index("e1")
    assert next_state.last_to == game.square_index("e9")


def test_slide_stops_before_stone_and_immediate_collision_stays_on_entry() -> None:
    game = Vector5Game()
    state = build_state(game, black=("e4",), current_player=1)

    action = encode_action(game.square_index("e1"), SE)
    next_state = game.next_state(state, action)

    assert next_state.white_stones == (game.square_index("e3"),)
    assert next_state.black_stones == (game.square_index("e4"),)
    assert next_state.last_to == game.square_index("e3")

    blocked = build_state(game, black=("e2",), current_player=1)
    blocked_action = encode_action(game.square_index("e1"), SE)
    blocked_next = game.next_state(blocked, blocked_action)

    assert blocked_next.white_stones == (game.square_index("e1"),)
    assert blocked_next.last_to == game.square_index("e1")


def test_entry_must_be_empty_perimeter_and_direction_must_be_inward() -> None:
    game = Vector5Game()
    state = build_state(game, black=("e1",), current_player=1)

    occupied_entry = encode_action(game.square_index("e1"), SE)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, occupied_entry)

    interior_entry = encode_action(game.square_index("e5"), SE)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(game.initial_state(), interior_entry)


def test_exact_five_wins_on_each_axis_but_overline_does_not() -> None:
    game = Vector5Game()
    q_axis = build_state(game, black=("e3", "e4", "e5", "e6", "e7"), white=("a5",))
    r_axis = build_state(game, black=("c5", "d5", "e5", "f5", "g5"), white=("a5",))
    s_axis = build_state(game, black=("c7", "d6", "e5", "f4", "g3"), white=("a5",))
    overline = build_state(
        game,
        black=("e2", "e3", "e4", "e5", "e6", "e7"),
        white=("a5",),
    )

    for state in (q_axis, r_axis, s_axis):
        assert game.is_terminal(state)
        assert game.terminal_value(state, 0) == 1.0
        assert game.terminal_value(state, 1) == -1.0

    assert not game.has_exact_five(overline, 0)
    assert not game.is_terminal(overline)


def test_sixty_stones_without_exact_five_is_a_draw() -> None:
    game = Vector5Game()
    black: list[str] = []
    white: list[str] = []
    for square in game.valid_squares:
        name = game.square_name(square)
        if name == "e5":
            continue
        q, r, _ = game.axial_coords(square)
        if (q + 2 * r) % 3 == 0:
            black.append(name)
        else:
            white.append(name)
    black = black[:30]
    white = white[:30]
    state = build_state(
        game,
        black=tuple(black),
        white=tuple(white),
        ply_count=60,
    )

    assert not game.has_exact_five(state, 0)
    assert not game.has_exact_five(state, 1)
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == 0.0
    assert game.terminal_value(state, 1) == 0.0


def test_parse_action_serialization_and_encoding_round_trip() -> None:
    game = Vector5Game()
    state = game.initial_state()

    action = game.parse_action(state, "e1 se")
    assert action == encode_action(game.square_index("e1"), SE)
    assert decode_action(action) == (game.square_index("e1"), SE)
    assert game.action_to_string(state, action) == "E1 SE -> E9"

    with pytest.raises(ValueError, match="Illegal action"):
        game.parse_action(state, "e1 w")

    next_state = game.next_state(state, action)
    payload = game.serialize_state(next_state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(next_state)

    assert restored == next_state
    assert payload["last_move"]["entry"] == "e1"
    assert payload["last_move"]["to"] == "e9"
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == len(next_state.white_stones)
    assert np.count_nonzero(encoded[2]) == len(game.valid_squares)
    assert game.canonicalize_action(
        next_state,
        encode_action(game.square_index("i3"), W),
    ) == encode_action(game.square_index("i3"), W)
