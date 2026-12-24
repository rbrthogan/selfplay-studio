from __future__ import annotations

from selfplay.games import create_game, registered_games
from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre_variant2 import GyreVariant2Game


def build_state(
    game: GyreGame,
    *,
    onyx: tuple[tuple[str, str], ...] = (),
    alabaster: tuple[tuple[str, str], ...] = (),
    current_player: int = 0,
    last_action_type: str | None = None,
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
        last_action_type=last_action_type,
    )


def kinetic_trilink_tiles() -> tuple[tuple[str, str], ...]:
    return (
        ("e1", "f1"),
        ("g1", "h1"),
        ("i1", "i2"),
        ("e2", "d3"),
        ("c4", "b5"),
        ("a5", "a6"),
    )


def test_registry_discovers_gyre_variant2_with_gyre_renderer() -> None:
    game = create_game("gyre_variant2")

    assert isinstance(game, GyreVariant2Game)
    assert "gyre_variant2" in registered_games()
    assert game.name == "gyre_variant2"
    assert game.player_names == ("onyx", "alabaster")
    assert game.replay_renderer == "gyre"
    assert game.metadata()["default_human_side"] == "onyx"
    assert game.metadata()["win_condition"] == "kinetic_trilink"
    assert game.action_size == GyreGame().action_size
    assert game.observation_shape == GyreGame().observation_shape


def test_deploy_only_trilink_is_not_a_gyre_variant2_win() -> None:
    game = GyreVariant2Game()
    state = build_state(
        game,
        onyx=kinetic_trilink_tiles(),
        current_player=1,
        last_action_type="deploy",
    )

    assert GyreGame().has_trilink(state, 0)
    assert not game.has_trilink(state, 0)
    assert not game.is_terminal(state)


def test_pivot_completed_trilink_wins_for_the_last_mover() -> None:
    game = GyreVariant2Game()
    state = build_state(
        game,
        onyx=kinetic_trilink_tiles(),
        current_player=1,
        last_action_type="pivot",
    )

    assert game.has_trilink(state, 0)
    assert game.is_terminal(state)
    assert game.terminal_value(state, 0) == 1.0
    assert game.terminal_value(state, 1) == -1.0


def test_pivot_does_not_award_the_waiting_players_existing_trilink() -> None:
    game = GyreVariant2Game()
    state = build_state(
        game,
        alabaster=kinetic_trilink_tiles(),
        current_player=1,
        last_action_type="pivot",
    )

    assert GyreGame().has_trilink(state, 1)
    assert not game.has_trilink(state, 1)
    assert not game.is_terminal(state)
