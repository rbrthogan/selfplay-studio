"""Rules and objective checks for the quick Cinder Run search."""

from importlib import import_module
from pathlib import Path

import pytest

from selfplay.studio.design import inspect_design, validate_game
from selfplay.studio.rules import DesignedGame


@pytest.fixture
def climb(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("climb_cinder_run")


@pytest.fixture
def game(climb, tmp_path):
    return DesignedGame(inspect_design(climb.Rules().design(), tmp_path).source)


def test_opening_and_blockers(game, climb):
    validate_game(game, game.cap)
    assert game.cap == 20
    state = game.initial_state()
    assert state.legal == (17, 23, 24, 21, 20)
    assert climb.forced_winner(game, state, 6) is None
    assert not climb.mirror_wins(game, state)
    state = game.next_state(state, 20)
    assert state.board[21] == 0
    assert state.board[22] == 2
    state = game.next_state(state, 7)
    assert 21 in state.legal
    assert 22 not in state.legal


@pytest.mark.parametrize(
    ("moves", "winner", "shot"),
    [
        ([21, 3, 16, 13, 18], 0, True),
        ([17, 7, 18, 8], 1, True),
        ([23, 1, 18, 0, 13], 0, False),
        ([23, 1, 24, 11], 1, False),
    ],
)
def test_shots_and_traps(game, moves, winner, shot):
    state = game.initial_state()
    for turn, action in enumerate(moves, start=1):
        assert action in state.legal
        state = game.next_state(state, action)
        assert state.turn == turn
        assert state.board.count(2) == 3 + turn
        assert state.board.count(0) == 20 - turn
        pieces = game.serialize_state(state)["pieceTypes"]
        assert pieces == [int(abs(v) == 1) for v in state.board]
    assert state.outcome == winner
    assert not state.legal
    assert bool(game.serialize_state(state).get("winningCells")) == shot


def test_rejects_mirror_shortcut(climb, tmp_path):
    assert climb.Rules(drive=3).design() == climb.EXAMPLE.read_text(encoding="utf-8")
    for reach, mirror in [(1, True), (2, False)]:
        rules = climb.Rules(drive=3, reach=reach)
        game = DesignedGame(inspect_design(rules.design(), tmp_path).source)
        validate_game(game, game.cap)
        assert climb.mirror_wins(game, game.initial_state()) == mirror


def test_score_requires_matched_seeds_and_playable_games(climb):
    parent = [dict(seed=i, score=1, p1=50, capped=0, lines=4) for i in range(3)]
    improved = [dict(r, score=2) for r in parent]
    assert not climb.compare(parent, improved)["problems"]
    with pytest.raises(ValueError, match="matching"):
        climb.compare(parent, improved[::-1])
    skewed = [dict(r, p1=15) for r in improved]
    assert climb.compare(parent, skewed)["problems"] == ["seat imbalance"]
    lucky = [*parent[:2], improved[2]]
    assert climb.compare(parent, lucky)["problems"] == ["no consistent gain"]
