from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre.game import (
    DEPLOY_ACTION_SIZE,
    NE,
    NW,
    SE,
    E,
    W,
    decode_action,
    encode_deploy,
    encode_pivot,
)


def build_state(
    game: GyreGame,
    *,
    onyx: tuple[tuple[str, str], ...] = (),
    alabaster: tuple[tuple[str, str], ...] = (),
    current_player: int = 0,
    last_action: int | None = None,
    last_action_type: str | None = None,
    last_anchor: int | None = None,
    last_from: int | None = None,
    last_to: int | None = None,
    ply_count: int = 0,
) -> GyreState:
    return GyreState(
        onyx_tiles=tuple(
            sorted(tuple(sorted((game.square_index(a), game.square_index(b)))) for a, b in onyx)
        ),
        alabaster_tiles=tuple(
            sorted(
                tuple(sorted((game.square_index(a), game.square_index(b)))) for a, b in alabaster
            )
        ),
        current_player=current_player,
        last_action=last_action,
        last_action_type=last_action_type,
        last_anchor=last_anchor,
        last_from=last_from,
        last_to=last_to,
        ply_count=ply_count,
    )


def test_registry_discovers_gyre_and_hex_geometry() -> None:
    game = GyreGame()

    assert "gyre" in registered_games()
    assert game.player_names == ("onyx", "alabaster")
    assert game.default_human_player == 0
    assert game.metadata()["default_human_side"] == "onyx"
    assert len(game.valid_squares) == 61
    assert len(game.perimeter_squares) == 24
    assert game.square_name(game.square_index("e5")) == "e5"

    with pytest.raises(ValueError, match="outside"):
        game.square_index("a1")


def test_empty_board_deploys_all_adjacent_pairs_once() -> None:
    game = GyreGame()
    state = game.initial_state()
    legal_actions = game.legal_actions(state)

    assert state.onyx_tiles == ()
    assert state.alabaster_tiles == ()
    assert state.current_player == 0
    assert len(legal_actions) == 156
    assert encode_deploy(game.square_index("e1"), SE) in legal_actions
    assert encode_deploy(game.square_index("f1"), W) not in legal_actions


def test_deploy_places_one_domino_and_consumes_supply() -> None:
    game = GyreGame()
    state = game.initial_state()
    action = game.parse_action(state, "Deploy F1-E1")
    next_state = game.next_state(state, action)

    assert decode_action(action) == ("deploy", (game.square_index("e1"), E))
    assert next_state.onyx_tiles == ((game.square_index("e1"), game.square_index("f1")),)
    assert next_state.alabaster_tiles == ()
    assert next_state.current_player == 1
    assert next_state.last_action_type == "deploy"
    assert next_state.last_from == game.square_index("e1")
    assert next_state.last_to == game.square_index("f1")
    assert next_state.ply_count == 1

    payload = game.serialize_state(next_state)
    assert payload["onyx_supply"] == 9
    assert payload["last_move"]["type"] == "deploy"
    assert payload["last_move"]["from"] == "e1"
    assert payload["last_move"]["to"] == "f1"


def test_deploy_requires_empty_adjacent_hexes_and_available_supply() -> None:
    game = GyreGame()
    state = build_state(game, onyx=(("e5", "f5"),), current_player=1)

    occupied = encode_deploy(game.square_index("e5"), NE)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, occupied)

    with pytest.raises(ValueError, match="share a flat border"):
        game.parse_action(game.initial_state(), "Deploy E5-G5")

    full_supply_state = build_state(
        game,
        onyx=(
            ("e1", "f1"),
            ("g1", "h1"),
            ("e2", "f2"),
            ("g2", "h2"),
            ("d3", "e3"),
            ("f3", "g3"),
            ("d4", "e4"),
            ("f4", "g4"),
            ("d5", "e5"),
            ("f5", "g5"),
        ),
        current_player=0,
    )

    assert game.legal_actions(full_supply_state)
    assert all(action >= DEPLOY_ACTION_SIZE for action in game.legal_actions(full_supply_state))


def test_pivot_swings_one_half_around_anchor() -> None:
    game = GyreGame()
    state = build_state(game, onyx=(("e5", "f5"),))
    action = encode_pivot(game.square_index("e5"), E, NE)

    assert action in game.legal_actions(state)
    assert game.pivot_routes(state, game.square_index("e5"), E, NE) == ("cw", "ccw")

    next_state = game.next_state(state, action)

    assert next_state.onyx_tiles == (
        tuple(sorted((game.square_index("e5"), game.square_index("f4")))),
    )
    assert next_state.current_player == 1
    assert next_state.last_action_type == "pivot"
    assert next_state.last_anchor == game.square_index("e5")
    assert next_state.last_from == game.square_index("f5")
    assert next_state.last_to == game.square_index("f4")


def test_pivot_arc_may_take_the_unblocked_direction_but_not_pass_through_pieces() -> None:
    game = GyreGame()
    anchor = game.square_index("e5")
    action = encode_pivot(anchor, E, NW)

    one_side_blocked = build_state(
        game,
        onyx=(("e5", "f5"),),
        alabaster=(("f4", "g4"),),
    )
    assert action in game.legal_actions(one_side_blocked)
    assert game.pivot_routes(one_side_blocked, anchor, E, NW) == ("ccw",)

    both_sides_blocked = build_state(
        game,
        onyx=(("e5", "f5"),),
        alabaster=(("f4", "g4"), ("e6", "d6")),
    )
    assert action not in game.legal_actions(both_sides_blocked)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(both_sides_blocked, action)


def test_pivot_requires_the_swinging_half_to_belong_to_the_anchored_tile() -> None:
    game = GyreGame()
    state = build_state(game, onyx=(("e5", "f5"), ("e4", "d4")))
    action = encode_pivot(game.square_index("e5"), NW, NE)

    assert game.square_index("e4") in {square for tile in state.onyx_tiles for square in tile}
    assert action not in game.legal_actions(state)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, action)


def test_trilink_requires_one_connected_group_touching_three_edges() -> None:
    game = GyreGame()
    disconnected = build_state(
        game,
        onyx=(("e1", "f1"), ("i1", "i2"), ("a5", "a6")),
        current_player=1,
    )
    connected = build_state(
        game,
        onyx=(
            ("e1", "f1"),
            ("g1", "h1"),
            ("i1", "i2"),
            ("e2", "d3"),
            ("c4", "b5"),
            ("a5", "a6"),
        ),
        current_player=1,
    )

    assert not game.has_trilink(disconnected, 0)
    assert not game.is_terminal(disconnected)
    assert game.has_trilink(connected, 0)
    assert game.is_terminal(connected)
    assert game.terminal_value(connected, 0) == 1.0
    assert game.terminal_value(connected, 1) == -1.0


def test_parse_serialization_and_encoding_round_trip() -> None:
    game = GyreGame()
    state = build_state(game, onyx=(("e5", "f5"),))
    action = game.parse_action(state, "Pivot E5 E -> NE")
    next_state = game.next_state(state, action)
    payload = game.serialize_state(next_state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(next_state)

    assert restored == next_state
    assert payload["last_move"]["type"] == "pivot"
    assert payload["last_move"]["anchor"] == "e5"
    assert payload["last_move"]["from"] == "f5"
    assert payload["last_move"]["to"] == "f4"
    assert payload["winner"] is None
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[1]) == 2
    assert np.count_nonzero(encoded[2]) == len(game.valid_squares)
    assert np.count_nonzero(encoded[9:15]) == 2
    assert game.canonicalize_action(next_state, action) == action
