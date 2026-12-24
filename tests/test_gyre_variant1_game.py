from __future__ import annotations

from selfplay.games import create_game, registered_games
from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre_variant1 import GyreVariant1Game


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


def test_registry_discovers_gyre_variant1_with_gyre_renderer() -> None:
    game = create_game("gyre_variant1")

    assert isinstance(game, GyreVariant1Game)
    assert "gyre_variant1" in registered_games()
    assert game.name == "gyre_variant1"
    assert game.player_names == ("onyx", "alabaster")
    assert game.replay_renderer == "gyre"
    assert game.metadata()["default_human_side"] == "onyx"
    assert game.action_size == GyreGame().action_size
    assert game.observation_shape == GyreGame().observation_shape


def test_adjacent_edge_trilink_is_not_a_gyre_variant1_win() -> None:
    game = GyreVariant1Game()
    state = build_state(
        game,
        onyx=(
            ("e1", "e2"),
            ("b4", "a5"),
            ("d2", "c3"),
        ),
        current_player=1,
    )

    assert GyreGame().has_trilink(state, 0)
    assert game.edge_contacts(state, 0) == {"q-", "r-", "s+"}
    assert not game.has_trilink(state, 0)
    assert not game.is_terminal(state)


def test_wide_trilink_wins_when_one_group_touches_three_non_adjacent_edges() -> None:
    game = GyreVariant1Game()
    state = build_state(
        game,
        onyx=(
            ("e1", "e2"),
            ("e3", "e4"),
            ("e5", "e6"),
            ("e7", "e8"),
            ("d9", "e9"),
            ("f5", "g5"),
            ("h5", "i5"),
        ),
        current_player=1,
    )

    assert {"q+", "r+", "s+"}.issubset(game.edge_contacts(state, 0))
    assert game.has_trilink(state, 0)
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == 1.0
    assert game.terminal_value(state, 1) == -1.0
