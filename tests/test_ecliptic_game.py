from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.ecliptic import EclipticGame, EclipticState


def build_state(
    game: EclipticGame,
    *,
    white: tuple[str, ...],
    black: tuple[str, ...],
    current_player: int = 0,
    last_action: int | None = None,
    ply_count: int = 0,
) -> EclipticState:
    return EclipticState(
        white_obelisks=tuple(sorted(game.square_index(square) for square in white)),
        black_obelisks=tuple(sorted(game.square_index(square) for square in black)),
        current_player=current_player,
        last_action=last_action,
        ply_count=ply_count,
    )


def legal_names(game: EclipticGame, state: EclipticState) -> set[str]:
    return {game.square_name(action) for action in game.legal_actions(state)}


def test_registry_discovers_ecliptic() -> None:
    assert "ecliptic" in registered_games()


def test_initial_setup_and_first_player_legal_placements() -> None:
    game = EclipticGame()
    state = game.initial_state()

    assert game.default_human_player == 0
    assert game.metadata()["default_human_side"] == "white"
    assert state.white_obelisks == (
        game.square_index("b2"),
        game.square_index("g7"),
    )
    assert state.black_obelisks == (
        game.square_index("g2"),
        game.square_index("b7"),
    )
    assert state.current_player == 0

    legal = legal_names(game, state)

    assert "b3" in legal
    assert "c3" in legal
    assert "d3" not in legal
    assert "e5" in legal
    assert "g2" not in legal
    assert len(legal) == 30


def test_all_obelisks_are_opaque_line_of_sight_blockers() -> None:
    game = EclipticGame()
    state = build_state(
        game,
        white=("b2",),
        black=("b4", "d2"),
    )

    legal = legal_names(game, state)

    assert "b3" in legal
    assert "b5" not in legal
    assert "c2" in legal
    assert "e2" not in legal
    assert "c3" in legal


def test_next_state_places_obelisk_and_recomputes_illumination() -> None:
    game = EclipticGame()
    state = game.initial_state()
    action = game.parse_action(state, "B3")

    next_state = game.next_state(state, action)

    assert game.square_index("b3") in next_state.white_obelisks
    assert next_state.current_player == 1
    assert next_state.last_action == action
    assert next_state.ply_count == 1
    black_legal = legal_names(game, next_state)
    assert "b4" in black_legal
    assert "b1" not in black_legal


def test_terminal_state_is_player_with_no_illuminated_empty_square() -> None:
    game = EclipticGame()
    state = build_state(
        game,
        white=("a1",),
        black=("a2", "b1", "b2"),
    )

    assert game.legal_actions(state) == []
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == -1.0
    assert game.terminal_value(state, 1) == 1.0


def test_parse_action_rejects_unilluminated_square() -> None:
    game = EclipticGame()
    state = game.initial_state()

    with pytest.raises(ValueError, match="Illegal action"):
        game.parse_action(state, "d3")


def test_serialization_round_trip_and_encoding_planes_work() -> None:
    game = EclipticGame()
    state = build_state(
        game,
        white=("b2", "b3", "g7"),
        black=("b7", "g2", "d3"),
        current_player=1,
        last_action=game.square_index("d3"),
        ply_count=2,
    )

    payload = game.serialize_state(state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(state)

    assert restored == state
    assert payload["white_squares"] == ["b2", "b3", "g7"]
    assert payload["black_squares"] == ["g2", "d3", "b7"]
    assert payload["last_move"]["square"] == "d3"
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == 3
    assert np.count_nonzero(encoded[1]) == 3
    assert np.count_nonzero(encoded[4]) == len(game.legal_actions(state))


def test_canonical_actions_match_reflected_current_player_encoding() -> None:
    game = EclipticGame()
    state = game.initial_state()
    reflected_side_to_move = EclipticState(
        white_obelisks=state.white_obelisks,
        black_obelisks=state.black_obelisks,
        current_player=1,
    )

    assert np.array_equal(game.encode_state(state), game.encode_state(reflected_side_to_move))

    canonical_white = game.canonicalize_policy(state, game.legal_action_mask(state))
    canonical_black = game.canonicalize_policy(
        reflected_side_to_move,
        game.legal_action_mask(reflected_side_to_move),
    )
    assert np.array_equal(canonical_white, canonical_black)

    for action in game.legal_actions(reflected_side_to_move):
        canonical = game.canonicalize_action(reflected_side_to_move, action)
        assert game.decanonicalize_action(reflected_side_to_move, canonical) == action
