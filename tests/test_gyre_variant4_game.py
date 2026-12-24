from __future__ import annotations

from selfplay.games import create_game, registered_games
from selfplay.games.gyre.game import NEIGHBORS, decode_action, encode_pivot
from selfplay.games.gyre_variant4 import GyreVariant4Game
from selfplay.games.gyre_variant4.game import INLAND_SQUARES, PERIMETER_SQUARES


def test_registry_discovers_gyre_variant4_with_gyre_renderer() -> None:
    game = create_game("gyre_variant4")

    assert isinstance(game, GyreVariant4Game)
    assert "gyre_variant4" in registered_games()
    assert game.name == "gyre_variant4"
    assert game.player_names == ("onyx", "alabaster")
    assert game.replay_renderer == "gyre"
    assert game.metadata()["win_condition"] == "kinetic_inland"


def test_perimeter_deployments_are_illegal() -> None:
    game = GyreVariant4Game()
    state = game.initial_state()

    actions = game.legal_actions(state)
    assert game.parse_action(state, "Deploy E5-E6") in actions
    for action in actions:
        kind, (start, direction) = decode_action(action)
        assert kind == "deploy"
        assert start in INLAND_SQUARES
        assert NEIGHBORS[start][direction] in INLAND_SQUARES


def test_perimeter_pivots_are_legal() -> None:
    game = GyreVariant4Game()
    state = game.initial_state()
    for move in ("Deploy E7-E8", "Deploy E4-E5"):
        state = game.next_state(state, game.parse_action(state, move))

    start, anchor, end = map(game.square_index, ("e7", "e8", "e9"))
    assert end in PERIMETER_SQUARES
    neighbors = NEIGHBORS[anchor]
    pivot = encode_pivot(anchor, neighbors.index(start), neighbors.index(end))
    assert pivot in game.legal_actions(state)
    assert game.next_state(state, pivot).onyx_tiles == (tuple(sorted((anchor, end))),)
