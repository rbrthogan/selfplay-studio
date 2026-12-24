from __future__ import annotations

import numpy as np
import pytest

from selfplay.games import registered_games
from selfplay.games.shadow_point import ShadowPointGame, ShadowPointState
from selfplay.games.shadow_point.game import reflect_square


def build_state(
    game: ShadowPointGame,
    *,
    white: tuple[str, ...] = (),
    black: tuple[str, ...] = (),
    current_player: int = 0,
    last_action: int | None = None,
    ply_count: int = 0,
) -> ShadowPointState:
    return ShadowPointState(
        white_stones=tuple(sorted(game.square_index(square) for square in white)),
        black_stones=tuple(sorted(game.square_index(square) for square in black)),
        current_player=current_player,
        last_action=last_action,
        ply_count=ply_count,
    )


def legal_names(game: ShadowPointGame, state: ShadowPointState) -> set[str]:
    return {game.square_name(action) for action in game.legal_actions(state)}


def test_registry_discovers_shadow_point_and_initial_perimeter_opening() -> None:
    game = ShadowPointGame()
    state = game.initial_state()

    assert "shadow_point" in registered_games()
    assert game.player_names == ("white", "black")
    assert game.default_human_player == 0
    assert game.action_size == 144
    assert state.white_stones == ()
    assert state.black_stones == ()
    assert state.current_player == 0

    legal = legal_names(game, state)

    assert len(legal) == 44
    assert "a1" in legal
    assert "l12" in legal
    assert "f1" in legal
    assert "a6" in legal
    assert "b2" not in legal


def test_reflection_constraint_shadows_opposite_square_for_both_players() -> None:
    game = ShadowPointGame()
    state = game.next_state(game.initial_state(), game.square_index("a1"))

    legal = legal_names(game, state)

    assert "l12" not in legal
    assert "a1" not in legal
    assert "l1" in legal
    assert len(legal) == 42
    assert reflect_square(game.square_index("a1")) == game.square_index("l12")


def test_subsequent_placement_requires_own_orthogonal_adjacency_and_unshadowed_square() -> None:
    game = ShadowPointGame()
    state = build_state(game, white=("a1",), black=("l1",), current_player=0, ply_count=2)

    legal = legal_names(game, state)

    assert legal == {"a2", "b1"}
    assert "b2" not in legal
    assert "l12" not in legal

    next_state = game.next_state(state, game.square_index("a2"))

    assert game.square_index("a2") in next_state.white_stones
    assert next_state.current_player == 1
    assert next_state.last_action == game.square_index("a2")
    assert "l11" not in legal_names(game, next_state)


def test_first_stone_must_still_be_perimeter_even_if_adjacent_to_opponent() -> None:
    game = ShadowPointGame()
    state = build_state(game, white=("f6",), current_player=1, ply_count=1)

    legal = legal_names(game, state)

    assert "f7" not in legal
    assert "a1" in legal
    assert "g7" not in legal


def test_terminal_when_side_to_move_has_no_legal_expansion() -> None:
    game = ShadowPointGame()
    state = build_state(
        game,
        white=("a1",),
        black=("c3", "a2", "b1"),
        current_player=0,
        ply_count=4,
    )

    assert game.legal_actions(state) == []
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == -1.0
    assert game.terminal_value(state, 1) == 1.0


def test_parse_action_rejects_shadowed_and_non_adjacent_placements() -> None:
    game = ShadowPointGame()
    state = build_state(game, white=("a1",), black=("l1",), current_player=0, ply_count=2)

    with pytest.raises(ValueError, match="Illegal action"):
        game.parse_action(state, "l12")
    with pytest.raises(ValueError, match="Illegal action"):
        game.parse_action(state, "b2")
    assert game.parse_action(state, "A2") == game.square_index("a2")


def test_serialization_round_trip_encoding_and_canonical_reflection() -> None:
    game = ShadowPointGame()
    state = build_state(
        game,
        white=("a1", "a2"),
        black=("l1", "k1"),
        current_player=1,
        last_action=game.square_index("k1"),
        ply_count=4,
    )

    payload = game.serialize_state(state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(state)

    assert restored == state
    assert payload["white_squares"] == ["a1", "a2"]
    assert payload["black_squares"] == ["k1", "l1"]
    assert payload["last_move"]["square"] == "k1"
    assert payload["shadowed_squares"]
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == 2
    assert np.count_nonzero(encoded[1]) == 2
    assert np.count_nonzero(encoded[2]) == len(payload["shadowed_squares"])
    assert np.count_nonzero(encoded[3]) == len(game.legal_actions(state))

    native = game.square_index("k2")
    canonical = game.canonicalize_action(state, native)
    assert canonical == game.square_index("b11")
    assert game.decanonicalize_action(state, canonical) == native
