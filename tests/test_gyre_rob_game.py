from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import create_game, registered_games
from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre.game import E, W, decode_action, encode_pivot
from selfplay.games.gyre_rob import GyreRobGame


def build_state(
    game: GyreGame,
    *,
    onyx: tuple[tuple[str, str], ...] = (),
    alabaster: tuple[tuple[str, str], ...] = (),
    current_player: int = 0,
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
    )


def blocked_names(game: GyreRobGame) -> tuple[str, ...]:
    return tuple(sorted(game.square_name(square) for square in game.blocked_squares))


def test_registry_discovers_gyre_rob_with_gyre_renderer_and_corner_obstacles() -> None:
    game = create_game("gyre_rob")

    assert isinstance(game, GyreRobGame)
    assert "gyre_rob" in registered_games()
    assert game.name == "gyre_rob"
    assert game.replay_renderer == "gyre"
    assert game.action_size == GyreGame().action_size
    assert game.observation_shape == GyreGame().observation_shape
    assert blocked_names(game) == ("a5", "a9", "e1", "e9", "i1", "i5")
    assert len(game.valid_squares) == 55
    assert len(game.perimeter_squares) == 18

    metadata = game.metadata()
    assert metadata["blocked_squares"] == ["a5", "a9", "e1", "e9", "i1", "i5"]
    assert metadata["board_variant"] == "blocked_corners"


def test_empty_gyre_rob_board_excludes_every_deploy_touching_a_blocked_corner() -> None:
    game = GyreRobGame()
    state = game.initial_state()
    legal_actions = game.legal_actions(state)
    blocked = set(game.blocked_squares)

    assert len(legal_actions) == 138
    for action in legal_actions:
        action_type, payload = decode_action(action)
        assert action_type == "deploy"
        from_square, direction = payload
        to_square = game.neighbor(from_square, direction)
        assert from_square not in blocked
        assert to_square not in blocked

    with pytest.raises(ValueError, match="Illegal action"):
        game.parse_action(state, "Deploy E1-F1")

    action = game.parse_action(state, "Deploy F1-G1")
    next_state = game.next_state(state, action)
    assert next_state.onyx_tiles == (
        tuple(sorted((game.square_index("f1"), game.square_index("g1")))),
    )


def test_gyre_rob_pivot_cannot_target_or_swing_through_corner_obstacle() -> None:
    game = GyreRobGame()
    base = GyreGame()
    state = build_state(game, onyx=(("e2", "f2"),))
    anchor = game.square_index("e2")

    into_blocked_corner = encode_pivot(anchor, E, 2)
    assert into_blocked_corner not in game.legal_actions(state)
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, into_blocked_corner)

    crossing_corner = encode_pivot(anchor, E, W)
    assert crossing_corner in game.legal_actions(state)
    assert base.pivot_routes(state, anchor, E, W) == ("cw", "ccw")
    assert game.pivot_routes(state, anchor, E, W) == ("ccw",)


def test_gyre_rob_serialization_and_observation_mark_obstacles_as_unplayable() -> None:
    game = GyreRobGame()
    state = game.initial_state()
    payload = game.serialize_state(state)
    encoded = game.encode_state(state)

    assert payload["blocked_squares"] == list(game.blocked_squares)
    assert payload["blocked_square_names"] == ["a5", "a9", "e1", "e9", "i1", "i5"]
    assert payload["valid_squares"] == list(game.valid_squares)
    assert np.count_nonzero(encoded[2]) == len(game.valid_squares)
    for square in game.blocked_squares:
        row, column = game._observation_coords(square)
        assert encoded[2, row, column] == 0.0
