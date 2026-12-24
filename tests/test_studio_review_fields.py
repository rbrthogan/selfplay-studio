"""Common Markdown field layouts should agree with equivalent prose."""

import pytest

from selfplay.studio.review import require_consistent, review_rules

ESTUARY = """# Estuary
## Board
3x3
## First move
Blue
## Play
The grid starts empty. Place one token each turn on a vacant square.
## Winning line
Three
## Ending
A full board is a draw."""
CONFIRM = "\n\n## Confirmed rules\n- **{}** \u2014 {}"


def test_field_values_are_facts_not_confirmed_overrides():
    assert not review_rules(ESTUARY)["questions"]
    impossible = ESTUARY.replace("Three", "Four")
    (issue,) = review_rules(impossible)["questions"]
    assert (issue["key"], issue["kind"]) == ("goal", "conflict")
    assert issue["evidence"] == [{"line": 3, "text": "3x3"}, {"line": 9, "text": "Four"}]
    require_consistent(impossible + CONFIRM.format("Winning line", "Three"))


@pytest.mark.parametrize(
    ("addition", "key", "where"),
    [
        ("### Board size\n4 by 4", "board", [3, 13]),
        ("### First move \u2014 Red.", "first", [5, 12]),
        ("## Win condition\n- Two in a row.", "goal", [9, 13]),
    ],
)
def test_headings_preserve_source_lines_and_rulings(addition, key, where):
    draft = ESTUARY + "\n" + addition
    (issue,) = review_rules(draft)["questions"]
    assert (issue["key"], issue["kind"]) == (key, "conflict")
    assert [ref["line"] for ref in issue["evidence"]] == where
    for answer in issue["choices"]:
        require_consistent(draft + CONFIRM.format(issue["topic"], answer))


def test_field_shorthand_requires_a_specific_heading_and_an_unqualified_value():
    for suffix in (
        "## Board\nThe central 2x2 square is a garden.",
        "## Goal\n7 points",
        "## Setup\nRed",
        "## Optional variants\n### Board size\n7x7",
        "## Board\n> 7x7",
        "## First move\nRed starts with three stones.",
    ):
        require_consistent(ESTUARY + "\n" + suffix)
    assert review_rules("## Players\n3")["questions"][0]["kind"] == "scope"
    assert review_rules("## Board size: 23x23")["questions"][0]["kind"] == "scope"


def test_conditional_chance_instruction_differs_from_a_prohibition_or_hypothetical():
    for rule in (
        "If the board fills, flip a coin to determine the winner.",
        "If the scores match, then roll a die.",
        "Toss a coin if the players are tied.",
    ):
        issue = review_rules(ESTUARY + "\n" + rule)["questions"][0]
        assert issue["key"] == issue["kind"] == "scope"
        assert issue["evidence"] == [{"line": 12, "text": rule}]
    require_consistent("If tied, do not roll a die. If you flip a coin, you lose.")


def test_a_first_move_ruling_must_resolve_explicit_alternatives():
    draft = ESTUARY + "\nRed starts."
    for answer in ("Red or Blue.", "Either Red or Blue"):
        reply = draft + CONFIRM.format("First move", answer)
        (issue,) = review_rules(reply)["questions"]
        assert (issue["key"], issue["kind"]) == ("first", "conflict")
        assert issue["evidence"] == [{"line": 15, "text": reply.splitlines()[-1]}]
        for choice in issue["choices"]:
            require_consistent(draft + CONFIRM.format("First move", choice))
    for answer in ("Red, not Blue.", "Red rather than Blue", "P1 or Player One"):
        require_consistent(draft + CONFIRM.format("First move", answer))


@pytest.mark.parametrize("size", ["3x3", "Empty 3x3", "3 by 3, starts empty."])
def test_downloaded_template_flags_an_impossible_line(size):
    text = f"""# My game

## Board and setup
{size}
Start empty.

## Moves and turns
Player 1 moves first. Place one stone in an empty cell per turn.

## Win condition
Four in a row.

## Draws and edge cases
A full board is a draw."""
    (issue,) = review_rules(text)["questions"]
    assert (issue["key"], issue["kind"]) == ("goal", "conflict")
    assert [ref["line"] for ref in issue["evidence"]] == [4, 11]
    require_consistent(text + CONFIRM.format("Winning line", "Three"))
    require_consistent(text.replace(size, "The central 2x2 square is a garden."))


def test_drop_counts_conflict_only_when_describing_ordinary_turns():
    text = ESTUARY.replace(
        "Place one token each turn on a vacant square.",
        "On your turn drop one disc into a free column.",
    )
    conflicting = text + "\nDrop two discs per turn."
    (issue,) = review_rules(conflicting)["questions"]
    assert (issue["key"], issue["kind"]) == ("moves", "conflict")
    assert [ref["line"] for ref in issue["evidence"]] == [7, 12]
    for choice in issue["choices"]:
        require_consistent(conflicting + CONFIRM.format(issue["topic"], choice))
    require_consistent(text + "\n## Optional variants\nDrop two discs per turn.")
