from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.moraine import MoraineGame, MoraineState
from selfplay.games.moraine.game import (
    EAST,
    NORTH,
    SOUTH,
    decode_action,
    encode_action,
)


def build_state(
    game: MoraineGame,
    *,
    white_light: tuple[str, ...] = (),
    black_light: tuple[str, ...] = (),
    white_heavy: tuple[str, ...] = (),
    black_heavy: tuple[str, ...] = (),
    current_player: int = 0,
    last_action: int | None = None,
    last_from: int | None = None,
    last_to: int | None = None,
    last_stop: int | None = None,
    last_collision: int | None = None,
    last_merged: bool = False,
    ply_count: int = 0,
) -> MoraineState:
    return MoraineState(
        white_light=tuple(sorted(game.square_index(square) for square in white_light)),
        black_light=tuple(sorted(game.square_index(square) for square in black_light)),
        white_heavy=tuple(sorted(game.square_index(square) for square in white_heavy)),
        black_heavy=tuple(sorted(game.square_index(square) for square in black_heavy)),
        current_player=current_player,
        last_action=last_action,
        last_from=last_from,
        last_to=last_to,
        last_stop=last_stop,
        last_collision=last_collision,
        last_merged=last_merged,
        ply_count=ply_count,
    )


def test_registry_discovers_moraine_and_initial_setup() -> None:
    game = MoraineGame()
    state = game.initial_state()

    assert "moraine" in registered_games()
    assert game.player_names == ("white", "black")
    assert game.default_human_player == 0
    assert game.metadata()["default_human_side"] == "white"
    assert len(state.white_light) == 8
    assert len(state.black_light) == 8
    assert state.white_heavy == ()
    assert state.black_heavy == ()
    assert len(game.legal_actions(state)) == 26
    assert game.square_name(game.square_index("h8")) == "h8"

    with pytest.raises(ValueError, match="Invalid Moraine"):
        game.square_index("i1")


def test_slide_stops_before_enemy_piece_or_board_edge() -> None:
    game = MoraineGame()
    state = game.initial_state()
    north = encode_action(game.square_index("a1"), NORTH)
    east_to_edge = encode_action(game.square_index("g1"), EAST)

    north_next = game.next_state(state, north)
    edge_next = game.next_state(state, east_to_edge)

    assert north_next.white_light == tuple(
        sorted((set(state.white_light) - {game.square_index("a1")}) | {game.square_index("a7")})
    )
    assert north_next.last_collision == game.square_index("a8")
    assert north_next.last_stop == game.square_index("a7")
    assert not north_next.last_merged

    assert game.square_index("h1") in edge_next.white_light
    assert edge_next.last_collision is None
    assert edge_next.last_stop == game.square_index("h1")


def test_friendly_light_collision_forms_immovable_heavy_stack() -> None:
    game = MoraineGame()
    state = game.initial_state()
    action = encode_action(game.square_index("a1"), EAST)
    next_state = game.next_state(state, action)

    assert game.square_index("a1") not in next_state.white_light
    assert game.square_index("c1") not in next_state.white_light
    assert next_state.white_heavy == (game.square_index("c1"),)
    assert next_state.last_to == game.square_index("c1")
    assert next_state.last_stop == game.square_index("b1")
    assert next_state.last_collision == game.square_index("c1")
    assert next_state.last_merged
    assert next_state.current_player == 1

    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(next_state, encode_action(game.square_index("c1"), NORTH))


def test_adjacent_obstacle_cannot_be_used_to_move_or_merge() -> None:
    game = MoraineGame()
    state = build_state(game, white_light=("a1", "b1"), current_player=0)
    action = encode_action(game.square_index("a1"), EAST)

    assert action not in game.legal_actions(state)
    assert game.slide_outcome(state, game.square_index("a1"), EAST) is None
    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(state, action)


def test_friendly_heavy_is_a_wall_not_a_merge_target() -> None:
    game = MoraineGame()
    state = build_state(game, white_light=("a1",), white_heavy=("c1",), current_player=0)
    action = encode_action(game.square_index("a1"), EAST)
    next_state = game.next_state(state, action)

    assert next_state.white_light == (game.square_index("b1"),)
    assert next_state.white_heavy == (game.square_index("c1"),)
    assert next_state.last_collision == game.square_index("c1")
    assert next_state.last_to == game.square_index("b1")
    assert not next_state.last_merged


def test_enemy_light_and_enemy_heavy_are_plain_obstacles() -> None:
    game = MoraineGame()
    enemy_light = build_state(
        game,
        white_light=("a1",),
        black_light=("d1",),
        current_player=0,
    )
    enemy_heavy = build_state(
        game,
        white_light=("a1",),
        black_heavy=("d1",),
        current_player=0,
    )

    for state in (enemy_light, enemy_heavy):
        next_state = game.next_state(state, encode_action(game.square_index("a1"), EAST))
        assert next_state.white_light == (game.square_index("c1"),)
        assert next_state.last_collision == game.square_index("d1")
        assert not next_state.last_merged


def test_terminal_when_side_to_move_has_no_light_or_no_slide() -> None:
    game = MoraineGame()
    no_light = build_state(game, white_light=("a1",), current_player=1)
    trapped = build_state(
        game,
        white_light=("h8",),
        black_light=("a1",),
        white_heavy=("b1",),
        black_heavy=("a2",),
        current_player=1,
    )

    for state in (no_light, trapped):
        assert game.is_terminal(state)
        assert game.terminal_value(state, 0) == 1.0
        assert game.terminal_value(state, 1) == -1.0
        assert game.legal_actions(state) == []


def test_parse_serialization_encoding_and_canonical_action_round_trip() -> None:
    game = MoraineGame()
    state = game.initial_state()
    action = game.parse_action(state, "A1 E -> C1")
    next_state = game.next_state(state, action)
    payload = game.serialize_state(next_state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(next_state)

    assert decode_action(action) == (game.square_index("a1"), EAST)
    assert restored == next_state
    assert payload["last_move"]["from"] == "a1"
    assert payload["last_move"]["to"] == "c1"
    assert payload["last_move"]["stop"] == "b1"
    assert payload["last_move"]["collision"] == "c1"
    assert payload["last_move"]["merged"] is True
    assert "Last slide: A1 E -> C1 merge" in game.render(next_state)
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[2]) == len(next_state.white_light)
    assert np.count_nonzero(encoded[3]) == len(next_state.white_heavy)

    black_state = build_state(game, black_light=("a8",), current_player=1)
    native = encode_action(game.square_index("a8"), SOUTH)
    canonical = game.canonicalize_action(black_state, native)
    assert canonical == encode_action(game.square_index("a1"), NORTH)
    assert game.decanonicalize_action(black_state, canonical) == native
