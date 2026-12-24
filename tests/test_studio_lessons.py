"""An example must teach the rules as played, including every legal alternative."""

import hashlib
from pathlib import Path

import pytest

from selfplay.studio.design import CAPS, builtin_game, inspect_design
from selfplay.studio.lessons import lesson_for
from selfplay.studio.rules import DesignedGame
from selfplay.studio.tryout import _play

EXAMPLES = Path(__file__).parents[1] / "src/selfplay/studio/examples"


def example(name, root):
    if name in ("connect4", "tictactoe"):
        return builtin_game(name), CAPS[name], lesson_for({"game": name})
    design = inspect_design((EXAMPLES / (name + "-offline.md")).read_text(encoding="utf-8"), root)
    game = DesignedGame(design.source)
    cards = []
    for code in (design.source, design.source.rstrip()):
        digest = hashlib.sha256(code.encode()).hexdigest()
        cards.append(lesson_for(dict(game="designed", rules_sha256=digest)))
    assert cards[0] == cards[1]
    return game, game.spec["maxMoves"], cards[0]


@pytest.mark.parametrize(
    ("name", "count"),
    [("connect4", 7), ("orrery", 32), ("orrery-ii", 26), ("lanterns", 21), ("tictactoe", 5)],
)
def test_one_turn_lesson_positions_match_the_real_adapter(tmp_path, name, count):
    game, cap, card = example(name, tmp_path)
    assert card is not None
    moves = card["setup"]
    start = _play(game, moves, cap)
    assert len(start["legal"]) == count
    assert start["player"] == card["player"]
    assert start["outcome"] is None
    assert [list(row) for row in start["frame"]["board"]] == card["frame"]["board"]
    for field in ("board_layout", "action_layout"):
        assert start["frame"].get(field) == card["frame"].get(field)
    endings = {a: _play(game, [*moves, a], cap) for a in start["legal"]}
    player = card["player"]
    answers = card["choices"]
    assert len({c["action"] for c in answers}) == len(answers) == 2
    (win,) = [c["action"] for c in answers if c["frame"].get("outcome")]
    assert {a: r["outcome"] for a, r in endings.items() if r["outcome"]} == {
        win: "p" + str(player + 1)
    }
    for choice in answers:
        verified = endings[choice["action"]]
        shown = choice["frame"]
        if choice["action"] == win:
            assert shown["outcome"] == (1 if player == 0 else -1)
        assert [list(row) for row in verified["frame"]["board"]] == shown["board"]
        for key in ("board_layout", "rotation", "action_layout"):
            assert verified["frame"].get(key) == shown.get(key)
        assert list(verified["frame"].get("winning") or []) == shown.get("winning", [])


def test_orrery_ii_lesson_holds_both_spokes_only_after_the_right_turn(tmp_path):
    game, cap, card = example("orrery-ii", tmp_path)

    def spokes(*reply):
        board = _play(game, [*card["setup"], *reply], cap)["frame"]["board"]
        return {
            hour or 12
            for hour, cells in enumerate(zip(*board, strict=True))
            if all(cell == 1 for cell in cells)
        }

    assert spokes() == {12}
    assert spokes(25) == {1}
    assert spokes(35) == {12, 1}


def test_same_title_or_layout_does_not_identify_rules():
    spoof = dict(game="designed", title="Orrery", board_layout="rings", lesson={"fake": True})
    for digest in (None, {}, "orrery", "0" * 64):
        assert lesson_for(dict(spoof, rules_sha256=digest)) is None
    assert lesson_for(dict(game="orrery")) is None
    assert lesson_for(dict(game="go9x9")) is None
