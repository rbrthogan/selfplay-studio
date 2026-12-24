"""Behavior, budgets and recovery of the opt-in ChatGPT game engine builder."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from selfplay.studio.chatgpt import ChatGPT, PlanError
from selfplay.studio.design import implement, inspect_design
from selfplay.studio.jobs import create, load, save
from selfplay.studio.review import NeedsRulingError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PROSE = (EXAMPLES / "orrery.md").read_text(encoding="utf-8")
CHECKS = [
    dict(name="Turn a ring", actions=[11], expect=dict(cells=[[0, 1], [11, 0]], player=1, turn=1)),
    dict(name="One spoke wins", actions=[11, 3, 23, 15, 24], expect=dict(outcome=0)),
]
PLAN = json.dumps(dict(cases=CHECKS))
ACCEPT = '{"accept":true}'
QUESTION = json.dumps(
    dict(
        summary="Confirm the ending.",
        questions=[
            dict(
                topic="Victory",
                kind="clarify",
                question="How many spokes must be complete?",
                choices=["One spoke wins.", "Two simultaneous spokes win."],
                evidence=[],
            )
        ],
    )
)


@pytest.fixture
def run(tmp_path, monkeypatch):
    def rules(name):
        return inspect_design(
            (EXAMPLES / f"{name}-offline.md").read_text(encoding="utf-8"), tmp_path
        ).source.strip()

    correct, wrong = rules("orrery"), rules("orrery-ii")
    monkeypatch.setattr(ChatGPT, "status", lambda self: {"active": "local"})

    def build(replies=(), **kwargs):
        path = create(
            tmp_path, PROSE, "preview", device="cpu", use_chatgpt=True, build_mode="agent", **kwargs
        )
        states = []

        def update(**fields):
            data = load(path / "status.json")
            data.update(fields)
            save(path / "status.json", data)
            states.append(data)

        call = Mock(side_effect=[(v, "example") if isinstance(v, str) else v for v in replies])
        monkeypatch.setattr(ChatGPT, "implement", call)
        return path, lambda: implement(path, update), call, states

    return build, correct, wrong


def test_repair_keeps_a_blind_test_and_replays_its_original_line(run):
    build, correct, wrong = run
    path, go, call, states = build([wrong, PLAN, correct, ACCEPT])
    assert len(go()[-1]) == 6
    assert call.call_count == 4
    write, plan, repair, review = [json.loads(c.args[2]) for c in call.call_args_list]
    assert write == {"design": PROSE}
    assert set(plan) == {"design", "interface", "format_error"}
    assert plan["interface"]["rings"]
    assert repair["candidate"] == wrong and review["candidate"] == correct
    assert repair["cases"] == review["cases"] == CHECKS
    before = repair["observed"][1]
    assert not before["passed"] and before["observed"]["moves"] == 5
    assert all(r["passed"] for r in review["observed"])
    assert review["seeded_game_lengths"]
    verified = load(path / "cases.json")
    assert verified["cases"] == CHECKS
    assert verified["rules_sha256"] == hashlib.sha256(correct.encode()).hexdigest()
    assert inspect_design((path / "game.md").read_text(encoding="utf-8"), path).source == correct
    assert states[-1]["requests"] == 4 and states[-1]["build_limit"] == 5
    assert states[-1]["build_steps"][-1]["kind"] == "ready"
    assert all(
        "observed" not in row
        for item in states[-1]["build_steps"]
        for row in item.get("checks", [])
    )
    assert {s["requests"] for s in states} == {1, 2, 3, 4}
    with pytest.raises(PlanError, match="already made"):
        go()
    assert call.call_count == 4


def test_review_can_request_extra_positions_without_erasing_earlier_checks(run):
    build, correct, _ = run
    additional = [
        dict(name="Opening", actions=[], expect=dict(player=0, turn=0)),
        dict(name="Turn the inner ring", actions=[35], expect=dict(cells=[[24, 1]])),
    ]
    path, go, call, states = build([correct, PLAN, json.dumps(dict(cases=additional)), ACCEPT])
    go()
    assert load(path / "cases.json")["cases"] == CHECKS + additional
    assert len(states[-1]["build_steps"][-3]["checks"]) == 4
    assert call.call_count == 4


def test_final_review_can_change_the_implementation(run):
    build, correct, _ = run
    changed = correct + "\n// Corrected at review"
    path, go, call, states = build(["invalid!", correct, PLAN, changed, ACCEPT])
    go()
    assert call.call_count == 5
    assert (path / "rules.js").read_text(encoding="utf-8") == changed
    assert [s["state"] for s in states[-1]["build_steps"] if s["kind"] == "probe"] == [
        "passed",
        "passed",
    ]
    assert "validation_error" in json.loads(call.call_args_list[1].args[2])


@pytest.mark.parametrize("when", ["draft", "test", "repair", "review"])
def test_a_question_always_interrupts_the_build(run, when):
    build, correct, wrong = run
    start = {"draft": [], "test": [correct], "repair": [wrong, PLAN], "review": [correct, PLAN]}
    path, go, call, states = build(start[when] + [QUESTION])
    with pytest.raises(NeedsRulingError) as error:
        go()
    assert error.value.review["questions"][0]["topic"] == "Victory"
    assert states[-1]["build_steps"][-1]["state"] == "waiting"
    assert call.call_count == len(start[when]) + 1
    assert not (path / "game.md").exists()


@pytest.mark.parametrize(
    "failure",
    ["same", "too_many", "bad_tests", "bad_review", "network", "duplicate", "rejected_limit"],
)
def test_no_training_or_export_on_failure(run, failure):
    build, correct, wrong = run
    replies = {
        "same": [wrong, PLAN, wrong],
        "too_many": [wrong, PLAN, wrong + "\n// 2", wrong + "\n// 3"],
        "bad_tests": [correct, "bad"] + ["{}x"] * 2,
        "bad_review": [correct, PLAN, '{"accept":false}'],
        "network": [correct, PlanError("Account disconnected")],
        "duplicate": [correct, PLAN, PLAN],
        "rejected_limit": [],
    }[failure]
    path, go, call, states = build(replies)
    if failure == "rejected_limit":
        save(path / "status.json", {**load(path / "status.json"), "build_limit": 100})
    with pytest.raises((ValueError, PlanError)):
        go()
    assert not (path / "rules.js").exists() and not (path / "game.md").exists()
    assert not (path / "cases.json").exists()
    assert call.call_count <= 5
    assert not any(s["kind"] == "ready" for step in states for s in step.get("build_steps", []))
