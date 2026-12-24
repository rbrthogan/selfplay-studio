"""Verify the independent checks used when building a game from prose."""

import json
from importlib.resources import files
from types import SimpleNamespace

import pytest

from selfplay.studio import scenarios
from selfplay.studio.scenarios import parse_cases, run_cases


def _source(slug):
    play = files("selfplay.studio").joinpath("examples", slug + "-offline.md")
    return play.read_text(encoding="utf-8").split("```selfplay-js\n")[1].split("```")[0]


ORRERY = _source("orrery")
REVISED = _source("orrery-ii")
ROTATE = {
    "name": "Turn the outer ring",
    "actions": [11],
    "expect": {"cells": [[0, 1], [11, 0]], "player": 1, "turn": 1},
}
SPOKE = {
    "name": "One spoke wins",
    "actions": [11, 3, 23, 15, 24],
    "expect": {"outcome": 0, "cells": [[1, 1], [13, 1], [25, 1]]},
}


def _suite(*cases):
    return parse_cases(json.dumps({"cases": cases}))


def test_legal_moves_with_the_wrong_win_condition_fail_the_independent_check():
    cases = _suite(ROTATE, SPOKE)
    assert all(r["passed"] for r in run_cases(ORRERY, cases))
    rotated, spoke = run_cases(REVISED, cases)
    assert rotated["passed"] and rotated["observed"]["board"] == [1] + [0] * 35
    assert not spoke["passed"] and "move 5" in spoke["detail"]
    assert "ongoing" in spoke["detail"] and spoke["observed"]["outcome"] is None

    play_on = {**SPOKE, "expect": dict(SPOKE["expect"], outcome=None)}
    finish = {
        "name": "Two spokes win",
        "actions": [33, 22, 8, 13, 15, 0, 6, 21, 30, 18, 22],
        "expect": {"outcome": 0, "legal": []},
    }
    played = run_cases(REVISED, _suite(ROTATE, play_on, finish))
    assert all(r["passed"] for r in played)
    assert not run_cases(ORRERY, _suite(ROTATE, play_on))[1]["passed"]


def test_legal_set_order_irrelevant_and_opening_and_draw_supported():
    opening = {"name": "Opening", "actions": [], "expect": {"legal": list(range(35, -1, -1))}}
    draw = {"name": "Full board", "actions": [0, 12] * 12 + [24] * 12, "expect": {"outcome": 2}}
    for game in (ORRERY, REVISED):
        first, last = run_cases(game, _suite(opening, draw))
        assert first["passed"] and first["observed"]["moves"] == 0
        assert last["passed"] and last["observed"]["outcome"] == 2


@pytest.mark.parametrize(
    ("expect", "cause"),
    [
        ({"player": 0}, "Player 2"),
        ({"turn": 0}, "got 1"),
        ({"cells": [[11, 1]]}, "cell 11"),
        ({"cells": [[36, 0]]}, "outside"),
        ({"legal": [0, 2]}, "0 should be legal"),
        ({"legal": list(range(1, 35))}, "35 should be illegal"),
    ],
)
def test_mismatch_locates_the_first_differing_value(expect, cause):
    first, second = run_cases(ORRERY, _suite(dict(ROTATE, expect=expect), SPOKE))
    assert not first["passed"] and cause in first["detail"]
    assert second["passed"]


@pytest.mark.parametrize(
    ("actions", "move", "cause"),
    [([11, 0], 2, "illegal"), ([4095], 1, "illegal"), ([*SPOKE["actions"], 2], 6, "ended")],
)
def test_illegal_steps_report_the_previous_valid_position(actions, move, cause):
    row = run_cases(ORRERY, _suite(dict(ROTATE, actions=actions), SPOKE))[0]
    assert not row["passed"] and f"Move {move} " in row["detail"]
    assert cause in row["detail"] and row["observed"]["moves"] == move - 1


WIDE = """
let count = 0;
const spec = {rows: 1, cols: 1, actions: 4096, maxMoves: 2, opening: 0, features: 1};
function initial() {
  if (++count > 1) throw Error("shared context");
  return {board:[0], legal:Array.from({length:4096}, (_, i) => i), player:0,
          outcome:null, turn:0, extra:[[0.75]], secret:"PRIVATE"};
}
function step(s, a) {
  if (a === 1) throw Error("PRIVATE: <input>");
  s.board[0] = 1;
  s.turn++;
  return s;
}
"""


def test_fresh_runtimes_no_private_data_and_exact_comparison_after_the_display_cutoff():
    right = {"name": "Public move", "actions": [0], "expect": {"legal": list(range(4096))}}
    wrong = {"name": "Missing move", "actions": [0, 0], "expect": {"legal": list(range(4095))}}
    failed = {"name": "Broken step", "actions": [1], "expect": {"outcome": 2}}
    long = {"name": "Beyond limit", "actions": [0, 0, 0], "expect": {"outcome": 0}}
    rows = run_cases(WIDE, _suite(right, wrong, failed, long))
    assert [r["passed"] for r in rows] == [True, False, False, False]
    assert rows[0]["observed"] == {
        "moves": 1,
        "board": [1],
        "player": 0,
        "turn": 1,
        "outcome": None,
        "legal": list(range(64)),
        "legal_count": 4096,
    }
    assert "4095 should be illegal" in rows[1]["detail"]
    assert "valid state" in rows[2]["detail"]
    assert "maxMoves" in rows[3]["detail"]
    assert "PRIVATE" not in json.dumps(rows)
    assert "extra" not in json.dumps(rows)


@pytest.mark.parametrize(
    "source", ['throw Error("PRIVATE")', WIDE.replace("count > 1", "count > 0")]
)
def test_no_source_diagnostics_escape_when_loading_or_initializing(source):
    result = run_cases(source, _suite(ROTATE, SPOKE))
    assert all(not c["passed"] and c["observed"] == {} for c in result)
    assert "PRIVATE" not in json.dumps(result) and "shared context" not in json.dumps(result)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "false",
        "{",
        '{"cases":null}',
        '{"cases":[],"cases":[]}',
        "[" * 2500 + "]" * 2500,
        "\n" * (128 * 1024 + 1),
        json.dumps({"cases": [ROTATE, SPOKE], "tool": "other"}),
        json.dumps({"cases": [ROTATE, SPOKE]}).replace('"turn": 1', '"turn":0,"turn":1'),
        json.dumps({"cases": [ROTATE, SPOKE]}).replace('"turn": 1', '"turn":NaN'),
    ],
)
def test_malformed_plans(raw):
    with pytest.raises(ValueError):
        parse_cases(raw)


@pytest.mark.parametrize(
    "patch",
    [
        {"tool": "other"},
        {"name": "a" * 65},
        {"name": "A\nB"},
        {"name": "<b>alert</b>"},
        {"name": "a\ud800"},
        {"name": SPOKE["name"].upper()},
        {"actions": SPOKE["actions"]},
        {"actions": [0] * 513},
        {"actions": [4096]},
        {"actions": [-1]},
        {"actions": [True]},
        {"actions": [1.0]},
        {"actions": "1"},
        {"expect": {}},
        {"expect": {"winner": 1}},
        {"expect": {"turn": 2}},
        {"expect": {"player": False}},
        {"expect": {"player": 2}},
        {"expect": {"outcome": -1}},
        {"expect": {"outcome": True}},
        {"expect": {"outcome": None, "legal": []}},
        {"expect": {"outcome": 1, "legal": [1]}},
        {"expect": {"legal": [0, 0]}},
        {"expect": {"legal": [4096]}},
        {"expect": {"legal": [0.0]}},
        {"expect": {"cells": []}},
        {"expect": {"cells": [[0]]}},
        {"expect": {"cells": [[0, 1], [0, 1]]}},
        {"expect": {"cells": [[True, 1]]}},
        {"expect": {"cells": [[0, 4]]}},
        {"expect": {"cells": [[0, False]]}},
        {"expect": {"cells": [[361, 0]]}},
    ],
)
def test_invalid_case_rejected_before_play(patch):
    invalid = dict(ROTATE, **patch)
    with pytest.raises(ValueError):
        _suite(invalid, SPOKE)
    with pytest.raises(ValueError):
        run_cases(ORRERY, [invalid, SPOKE])


def test_limits_and_substantive_checks():
    with pytest.raises(ValueError, match="2 to 6"):
        _suite(ROTATE)
    with pytest.raises(ValueError, match="2 to 6"):
        _suite(*[dict(ROTATE, name=str(i), actions=[i]) for i in range(7)])
    long = dict(ROTATE, actions=[0] * 512)
    other = dict(SPOKE, actions=[1] * 512)
    assert len(_suite(long, other)) == 2
    with pytest.raises(ValueError, match="1024"):
        _suite(long, other, dict(ROTATE, name="More"))
    with pytest.raises(ValueError, match="check a cell"):
        _suite(dict(ROTATE, expect={"outcome": None}), dict(SPOKE, expect={"turn": 1}))
    with pytest.raises(ValueError, match="check a cell"):
        _suite(
            dict(ROTATE, actions=[], expect={"cells": [[0, 0]]}), dict(SPOKE, expect={"player": 0})
        )


def test_stop_before_and_during_play_and_bounded_runtime(monkeypatch):
    suite = _suite(ROTATE, SPOKE)
    with pytest.raises(KeyboardInterrupt):
        run_cases(ORRERY, suite, cancelled=lambda: True)
    callbacks = iter([False] * 5 + [True])
    with pytest.raises(KeyboardInterrupt):
        run_cases(ORRERY, suite, cancelled=lambda: next(callbacks))
    monkeypatch.setattr(scenarios, "_SECONDS", 0)
    rows = run_cases(ORRERY, suite)
    assert all(not r["passed"] and "time limit" in r["detail"] for r in rows)


def test_last_step_cannot_pass_over_budget(monkeypatch):
    clock = iter([0, 0, 0, 20, 20])
    monkeypatch.setattr(scenarios, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    first, second = run_cases(ORRERY, _suite(ROTATE, SPOKE))
    assert first["observed"]["moves"] == 1 and not first["passed"]
    assert not second["observed"] and not second["passed"]


def test_one_turn_can_contain_more_than_one_decision():
    source = WIDE.replace("s.turn++;", "s.turn = a === 2 ? 1 : 0;")
    cases = _suite(
        {"name": "First half", "actions": [0], "expect": {"player": 0, "turn": 0}},
        {"name": "Second half", "actions": [0, 2], "expect": {"turn": 1, "cells": [[0, 1]]}},
    )
    assert all(r["passed"] for r in run_cases(source, cases))
