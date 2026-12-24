from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.brace import BraceGame, BraceState
from selfplay.games.brace.game import EAST, NORTH, SOUTH, WEST, decode_action, encode_action


def build_state(
    game: BraceGame,
    *,
    white: tuple[str, ...],
    black: tuple[str, ...],
    pillars: tuple[str, ...] = (),
    current_player: int = 0,
    last_action: int | None = None,
    last_from: int | None = None,
    last_to: int | None = None,
    captured: tuple[str, ...] = (),
    ply_count: int = 0,
) -> BraceState:
    return BraceState(
        white_stones=tuple(sorted(game.square_index(square) for square in white)),
        black_stones=tuple(sorted(game.square_index(square) for square in black)),
        pillars=tuple(sorted(game.square_index(square) for square in pillars)),
        current_player=current_player,
        last_action=last_action,
        last_from=last_from,
        last_to=last_to,
        captured=tuple(sorted(game.square_index(square) for square in captured)),
        ply_count=ply_count,
    )


def legal_labels(game: BraceGame, state: BraceState) -> set[str]:
    return {game.action_to_string(state, action) for action in game.legal_actions(state)}


def test_registry_discovers_brace() -> None:
    assert "brace" in registered_games()


def test_initial_setup_and_ice_slide_legality() -> None:
    game = BraceGame()
    state = game.initial_state()

    assert game.default_human_player == 0
    assert game.metadata()["default_human_side"] == "white"
    assert state.white_stones == tuple(
        game.square_index(square) for square in ("b1", "c1", "d1", "f1", "g1", "h1")
    )
    assert state.black_stones == tuple(
        game.square_index(square) for square in ("b9", "c9", "d9", "f9", "g9", "h9")
    )
    assert state.pillars == tuple(
        game.square_index(square)
        for square in ("c3", "e3", "g3", "c5", "e5", "g5", "c7", "e7", "g7")
    )
    assert state.current_player == 0

    assert game.slide_destination(state, game.square_index("b1"), NORTH) == game.square_index("b8")
    assert game.slide_destination(state, game.square_index("c1"), NORTH) == game.square_index("c2")
    assert game.slide_destination(state, game.square_index("b1"), WEST) == game.square_index("a1")
    assert game.slide_destination(state, game.square_index("b1"), EAST) is None

    legal = legal_labels(game, state)
    assert "B1 N -> B8" in legal
    assert "C1 N -> C2" in legal
    assert "B1 W -> A1" in legal
    assert "C3 N -> C4" in legal
    assert "C3 S -> C2" in legal
    assert "B9 S -> B2" not in legal
    assert "B1 E" not in {label[:4] for label in legal}


def test_move_stops_before_blocker_and_captures_against_pillar_anvil() -> None:
    game = BraceGame()
    state = build_state(
        game,
        white=("a1",),
        black=("c1",),
        pillars=("d1",),
    )

    action = encode_action(game.square_index("a1"), EAST)
    next_state = game.next_state(state, action)

    assert next_state.white_stones == (game.square_index("b1"),)
    assert next_state.black_stones == ()
    assert next_state.pillars == (game.square_index("d1"),)
    assert next_state.captured == (game.square_index("c1"),)
    assert next_state.current_player == 1
    assert game.terminal_value(next_state, 0) == 1.0


def test_board_edge_is_not_an_anvil() -> None:
    game = BraceGame()
    state = build_state(
        game,
        white=("c1",),
        black=("a1",),
    )

    next_state = game.next_state(state, encode_action(game.square_index("c1"), WEST))

    assert next_state.white_stones == (game.square_index("b1"),)
    assert next_state.black_stones == (game.square_index("a1"),)
    assert next_state.captured == ()


def test_moving_into_enemy_bracket_does_not_capture_the_moved_stone() -> None:
    game = BraceGame()
    state = build_state(
        game,
        white=("b3",),
        black=("a1", "c1"),
    )

    next_state = game.next_state(state, encode_action(game.square_index("b3"), SOUTH))

    assert next_state.white_stones == (game.square_index("b1"),)
    assert next_state.black_stones == (
        game.square_index("a1"),
        game.square_index("c1"),
    )
    assert next_state.captured == ()


def test_neutral_pillar_can_move_and_initiate_capture_for_active_player() -> None:
    game = BraceGame()
    state = build_state(
        game,
        white=("b1",),
        black=("c1",),
        pillars=("e1",),
    )

    next_state = game.next_state(state, encode_action(game.square_index("e1"), WEST))

    assert next_state.pillars == (game.square_index("d1"),)
    assert next_state.white_stones == (game.square_index("b1"),)
    assert next_state.black_stones == ()
    assert next_state.captured == (game.square_index("c1"),)


def test_single_move_can_make_multiple_custodian_captures() -> None:
    game = BraceGame()
    state = build_state(
        game,
        white=("c5", "e1"),
        black=("d5", "e6"),
        pillars=("e7",),
    )

    next_state = game.next_state(state, encode_action(game.square_index("e1"), NORTH))

    assert next_state.white_stones == (
        game.square_index("c5"),
        game.square_index("e5"),
    )
    assert next_state.black_stones == ()
    assert next_state.captured == (
        game.square_index("d5"),
        game.square_index("e6"),
    )


def test_current_player_loses_when_all_owned_stones_and_pillars_are_locked() -> None:
    game = BraceGame()
    movable = {game.square_index("a1"), game.square_index("c3")}
    blockers = tuple(
        game.square_name(square) for square in range(game.action_size // 4) if square not in movable
    )
    state = build_state(
        game,
        white=("a1",),
        black=blockers,
        pillars=("c3",),
    )

    assert game.legal_actions(state) == []
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == -1.0
    assert game.terminal_value(state, 1) == 1.0


def test_parse_action_round_trip_serialization_and_canonical_policy() -> None:
    game = BraceGame()
    state = game.initial_state()

    action = game.parse_action(state, "b1 north")
    assert action == encode_action(game.square_index("b1"), NORTH)
    assert decode_action(action) == (game.square_index("b1"), NORTH)
    assert game.action_to_string(state, action) == "B1 N -> B8"

    with pytest.raises(ValueError, match="Illegal action"):
        game.parse_action(state, "b1 east")

    next_state = game.next_state(state, action)
    payload = game.serialize_state(next_state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(next_state)

    assert restored == next_state
    assert payload["last_move"]["from"] == "b1"
    assert payload["last_move"]["to"] == "b8"
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == len(next_state.black_stones)
    assert np.count_nonzero(encoded[2]) == len(next_state.pillars)

    canonical = game.canonicalize_action(next_state, encode_action(game.square_index("b9"), SOUTH))
    assert canonical == encode_action(game.square_index("b1"), NORTH)
    assert game.decanonicalize_action(next_state, canonical) == encode_action(
        game.square_index("b9"),
        SOUTH,
    )
