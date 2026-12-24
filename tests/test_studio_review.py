from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from selfplay.cli.main import app
from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.jobs import create, describe, finish, load
from selfplay.studio.review import NeedsRulingError, require_consistent, review_rules
from selfplay.studio.worker import execute

PROSE = (EXAMPLES / "lanterns.md").read_text()
DRAFT = """# Crosscurrent

Play on an empty 4 x 4 board.
The board is 5 by 5 with no blocked cells.
Blue goes first. Players take turns placing a stone on an empty cell.
Red moves first.
Four in a row wins. If the board fills, the game is a draw."""
ORIGIN = "http://127.0.0.1:8000"


def issues(text):
    return {i["key"]: i for i in review_rules(text)["questions"]}


def test_cites_the_author_and_accepts_explicit_rulings():
    items = issues(DRAFT)
    assert set(items) == {"board", "first"}
    for key, where in [("board", [3, 4]), ("first", [5, 6])]:
        question = items[key]
        assert question["kind"] == "conflict"
        assert [ref["line"] for ref in question["evidence"]] == where
        assert [ref["text"] for ref in question["evidence"]] == [
            DRAFT.splitlines()[n - 1] for n in where
        ]
        assert len(question["choices"]) == 2
    with pytest.raises(NeedsRulingError):
        require_consistent(DRAFT)
    answer = DRAFT + "\n\n## Confirmed rules\n\nThese rulings override earlier wording.\n"
    answer += "\n".join(f"- **{i['topic']}** — {i['choices'][1]}" for i in items.values())
    assert not issues(answer)
    assert issues(answer.replace("**First move**", "**Other**")).keys() == {"first"}
    require_consistent(answer)


@pytest.mark.parametrize(
    ("example", "key", "kind"),
    [
        ("# Draft\nTake turns.", "moves", "missing"),
        ("# Draft\n## Board and setup\n## Win condition", "win", "missing"),
        ("On a three-by-three board, four in a row wins.", "goal", "conflict"),
        ("A line of 3 in a row wins. Win with four in a line.", "goal", "conflict"),
        ("On your turn place two stones. Place a stone each turn.", "moves", "conflict"),
        ("If you cannot move, pass. If you have no legal moves, you lose.", "ending", "conflict"),
        ("On a 23x23 board, X starts.", "board", "scope"),
        ("Four players alternate.", "scope", "scope"),
        ("Players roll a die.", "scope", "scope"),
        ("Play on an empty 5 by 5 board.", "first", "missing"),
        ("# North\nRed starts. Place a stone. Win with three in a row.", "ending", "missing"),
    ],
)
def test_local_checks(example, key, kind):
    assert issues(example)[key]["kind"] == kind


def test_examples_variants_and_starting_pieces_are_distinct():
    assert not issues(PROSE)
    assert not issues(PROSE + "\nOptional variant: play on a 9x9 grid.")
    assert not issues(
        PROSE + "\nPlayer 1 starts with five stones. Player 2 starts with five stones."
    )
    assert not issues(
        PROSE + "\n\x60\x60\x60\nUse a 3x3 board. Blue starts. White starts.\n\x60\x60\x60"
    )
    assert not issues(PROSE + "\nA player with no legal moves passes. If both pass, draw.")
    require_consistent("Play on a 3x3 board. Choose moves.")  # Other prompts are advisory.


def test_setup_does_not_decide_who_plays_or_supply_board_dimensions():
    draft = (
        "The board starts empty. Place one stone on any empty square. "
        "Three in a row wins. A full board is a draw."
    )
    assert set(issues(draft)) == {"board", "first"}
    assert "moves" in issues("Players take turns. If no legal moves remain, the game is drawn.")
    assert "board" not in issues("Two players take stones from a pile of twelve.")
    assert "board" not in issues("Use a circular board of twelve spaces.")


@pytest.mark.parametrize(
    "sentence",
    [
        "The board is 5\u00d75 with a 2\u00d72 square in the middle.",
        "Use a 5x5 board with a 2x2 square in the middle.",
    ],
)
def test_a_subregion_is_not_a_second_board(sentence):
    assert "board" not in issues(sentence)
    assert issues(sentence + " Use a 4x4 board.")["board"]["kind"] == "conflict"


def test_short_rulings_replace_old_evidence_but_do_not_disable_limits():
    answer = DRAFT + "\n\n## Confirmed rules\n- Board size: 4x4\n* **First move** — Red."
    assert not issues(answer)
    too_large = answer.replace("size: 4x4", "size: 23x23")
    assert issues(too_large)["board"]["kind"] == "scope"
    assert issues(too_large)["board"]["evidence"] == [{"line": 10, "text": "- Board size: 23x23"}]
    too_small = answer.replace("size: 4x4", "size: 3x3") + "\nWinning line: Four in a row."
    goal = issues(too_small)["goal"]
    assert [item["line"] for item in goal["evidence"]] == [10, 12]
    with pytest.raises(NeedsRulingError):
        require_consistent(too_small)
    assert not issues(too_small.replace("Winning line: Four", "Winning line: Three"))


@pytest.mark.parametrize("answer", ["4", "four", "4 stones", "A line of 4."])
def test_winning_line_shorthand_keeps_the_board_limit(answer):
    draft = (
        "Play on an empty 3x3 board. X starts. Place one piece each turn. "
        "Four in a row wins. A full board is a draw.\n"
        "## Confirmed rules\n"
        "- **Winning line** — "
    )
    goal = issues(draft + answer)["goal"]
    assert goal["kind"] == "conflict"
    assert [ref["line"] for ref in goal["evidence"]] == [1, 3]
    with pytest.raises(NeedsRulingError):
        require_consistent(draft + answer)
    assert not issues(draft + "3")
    assert not issues(draft + "Three stones.")
    assert not issues(draft + "The player with the most stones wins.")


@pytest.mark.parametrize("answer", ["0", "zero", "\u22123", "-1 stone"])
def test_impossible_winning_line_needs_a_positive_count(answer):
    draft = f"Play on a 3x3 board.\n## Confirmed rules\n- **Winning line** — {answer}"
    goal = issues(draft)["goal"]
    assert goal["kind"] == "conflict"
    assert [ref["line"] for ref in goal["evidence"]] == [3]
    with pytest.raises(NeedsRulingError):
        require_consistent(draft)


def test_conflicting_answers_cite_only_active_values_even_after_repeated_lines():
    draft = DRAFT + "\n## Confirmed rules\n" + "- Board size: 5x5\n" * 5 + "- Board size: 4x4\n"
    question = issues(draft)["board"]
    assert [item["line"] for item in question["evidence"]] == [9, 14]


def test_offered_rulings_do_not_immediately_reopen_the_same_question():
    for text, key in [
        ("Use a 4x4 board. Use a 23x23 board.", "board"),
        ("Use a 3x3 board. Three in a row wins. Four in a row wins.", "goal"),
    ]:
        question = issues(text)[key]
        assert question["choices"]
        for choice in question["choices"]:
            amended = text + f"\n## Confirmed rules\n- **{question['topic']}** — {choice}"
            assert key not in issues(amended)


@pytest.fixture
def browser(tmp_path):
    account = ChatGPT(tmp_path / "auth")
    return TestClient(
        create_studio_app(tmp_path, account=account),
        base_url=ORIGIN,
        client=("127.0.0.1", 27392),
        headers={"X-Selfplay": "studio", "Origin": ORIGIN},
    )


def test_review_does_not_send_execute_or_create_a_run(browser, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A local review must stay offline")

    monkeypatch.setattr(ChatGPT, "implement", forbidden)
    body = {"markdown": DRAFT}
    report = browser.post(BASE + "/review", json=body).json()
    assert len(report["questions"]) == 2
    assert report["source"] == "local"
    info = browser.post(BASE + "/inspect", json=body).json()
    assert report["digest"] == info["digest"]
    assert report["questions"] == info["review"]["questions"]
    for path in (BASE, BASE + "/markdown"):
        if path == BASE:
            response = browser.post(path, json=body)
        else:
            response = browser.post(path, content=DRAFT, headers={"Content-Type": "text/markdown"})
        assert response.status_code == 422
        assert response.json()["detail"]["status"] == "needs_input"
    assert browser.post(BASE + "/review", json={**body, "use_chatgpt": "true"}).status_code == 422
    assert browser.post(BASE + "/review", json={**body, "use_chatgpt": True}).status_code == 403
    embedded = (EXAMPLES / "lanterns-offline.md").read_text()
    assert not browser.post(BASE + "/review", json={"markdown": embedded}).json()["questions"]
    assert not (tmp_path / ".studio").exists()


def test_a_separate_review_does_not_authorize_implementation(tmp_path, monkeypatch):
    account = ChatGPT(tmp_path / "auth")
    monkeypatch.setattr(account, "control_key", lambda: "proof")
    monkeypatch.setattr(account, "status", lambda: {"active": "profile1"})
    calls = []

    def review(key, instructions, design):
        calls.append((key, instructions, design))
        return json.dumps({"summary": "A clear game", "questions": []}), "model"

    monkeypatch.setattr(account, "implement", review)
    browser = TestClient(
        create_studio_app(tmp_path, account=account),
        base_url=ORIGIN,
        client=("127.0.0.1", 5183),
        headers={"X-Selfplay": "studio", "X-Selfplay-User": "proof", "Origin": ORIGIN},
    )
    body = {"markdown": PROSE, "use_chatgpt": True, "expected_connection": "old"}
    assert browser.post(BASE + "/review", json=body).status_code == 400
    assert not calls
    body["expected_connection"] = "profile1"
    result = browser.post(BASE + "/review", json=body)
    assert result.status_code == 200 and result.json()["source"] == "chatgpt"
    assert len(calls) == 1 and PROSE in calls[0][2]
    assert browser.post(BASE, json={"markdown": PROSE}).status_code == 400
    assert browser.get(BASE).json() == []


def test_plan_review_cannot_hide_local_submission_blockers(tmp_path, monkeypatch):
    monkeypatch.setattr(ChatGPT, "control_key", lambda self: "proof")
    monkeypatch.setattr(ChatGPT, "status", lambda self: {"active": "mock"})
    calls = []

    def clear(self, key, instructions, design):
        calls.append(key)
        return json.dumps({"summary": "Ready to implement.", "questions": []}), "mock"

    monkeypatch.setattr(ChatGPT, "implement", clear)
    markdown = tmp_path / "draft.md"
    markdown.write_text(DRAFT)
    result = CliRunner().invoke(
        app, ["review", str(markdown), "--root", str(tmp_path), "--use-chatgpt"]
    )
    assert result.exit_code == 0
    expected = json.loads(result.stdout)
    assert expected["questions"] == review_rules(DRAFT)["questions"]
    assert "Ready to implement" not in expected["summary"]
    client = TestClient(
        create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth")),
        base_url=ORIGIN,
        client=("127.0.0.1", 5183),
        headers={"X-Selfplay": "studio", "X-Selfplay-User": "proof", "Origin": ORIGIN},
    )
    resp = client.post(BASE + "/review", json={"markdown": DRAFT, "use_chatgpt": True})
    assert resp.json() == expected
    assert calls == ["mock", "mock"]

    def ask_again(self, key, instructions, design):
        question = {
            "topic": "Board size",
            "kind": "missing",
            "question": "Which size should we use?",
            "evidence": ["Invented quote."],
            "choices": [],
        }
        return json.dumps({"summary": "Choose a size.", "questions": [question]}), "mock"

    monkeypatch.setattr(ChatGPT, "implement", ask_again)
    resp = client.post(BASE + "/review", json={"markdown": DRAFT, "use_chatgpt": True})
    questions = resp.json()["questions"]
    assert [q["topic"] for q in questions] == ["Board size", "First move"]
    assert questions[0]["kind"] == "conflict"
    assert questions[0]["evidence"] == issues(DRAFT)["board"]["evidence"]
    assert not (tmp_path / ".studio").exists()


def test_implementation_can_request_input_before_code_or_training(tmp_path, monkeypatch):
    calls = []

    def ask(_self, _key, instructions, _design, **_kw):
        calls.append(instructions)
        return json.dumps(
            {
                "summary": "Check the winning turn.",
                "questions": [
                    {
                        "topic": "Ending priority",
                        "kind": "clarify",
                        "question": "When does the win take effect?",
                        "evidence": ["Only the player making"],
                        "choices": ["Check immediately.", "Check after the reply."],
                    }
                ],
            }
        ), "model"

    monkeypatch.setattr(ChatGPT, "implement", ask)
    monkeypatch.setattr(ChatGPT, "status", lambda _self: {"active": "id"})
    path = create(tmp_path, PROSE, "preview", device="cpu", use_chatgpt=True)
    assert execute(path) == 2
    state = describe(path)
    assert state["status"] == "needs_input"
    assert "connection" not in state
    assert state["training_steps"] == state["games"] == 0
    assert state["review"]["questions"][0]["evidence"][0]["line"] == 6
    assert len(calls) == 1 and "questions" in calls[0]
    assert not (path / "rules.js").exists()
    assert not (path / "summary.json").exists()
    finish(path, "failed", "Must not overwrite the review on worker exit.")
    assert load(path / "status.json")["status"] == "needs_input"
    assert create(tmp_path, PROSE, "preview", device="cpu", use_chatgpt=True) != path


def test_cli_editorial_checks_are_json(tmp_path):
    markdown = tmp_path / "draft.md"
    markdown.write_text(DRAFT)
    runner = CliRunner()
    result = runner.invoke(app, ["review", str(markdown), "--root", str(tmp_path)])
    assert result.exit_code == 0
    assert len(json.loads(result.stdout)["questions"]) == 2
    result = runner.invoke(
        app, ["design", str(markdown), "--root", str(tmp_path), "--device", "cpu"]
    )
    assert result.exit_code == 2 and json.loads(result.stdout)["status"] == "needs_input"


@pytest.mark.parametrize(
    "snippet",
    [
        "Three in a row doesn't win. Four in a row wins.",
        "If you can't move, pass rather than lose.",
        "Use a 3x3 grid, not a 5x5 grid.",
        "P2 plays as Gold. Gold goes first. Player Two starts.",
        "P1 moves first. The first player goes first.",
        "On a rematch, Blue plays first. Red starts.",
        "The board has 4 columns and 6 rows. Use a 6 x 4 board.",
        "The board has six rows and four columns. Use a 4 x 6 board.",
        "Four in a row wins. If you have 3 in a row, choose a bonus tile.",
        "Choose a 4x4 grid. <!-- Obsolete: 5x5 grid. -->",
    ],
)
def test_local_review_does_not_block_consistent_or_qualified_rules(snippet):
    require_consistent("# Soundings\n" + snippet)


@pytest.mark.parametrize(
    ("text", "key", "kind"),
    [
        ("Players: 3.", "scope", "scope"),
        ("Choose your action secretly.", "scope", "scope"),
        ("Toss a coin to determine the winner.", "scope", "scope"),
        ("## Confirmed rules\n- Board size: 5x5 or 20x20.", "board", "conflict"),
        ("If you can\u2019t move, pass. If you can\u2019t move, you lose.", "ending", "conflict"),
        ("The starting player: White. Black must play first.", "first", "conflict"),
        ("A 3x3 board. If you get 4 in a row, you win.", "goal", "conflict"),
        ("Three in a row wins. A player wins if they make four in a row.", "goal", "conflict"),
        ("Use a 3x3 grid, not a 5x5 grid. Use a 4x4 board.", "board", "conflict"),
        ("The grid has 20 rows and 2 columns.", "board", "scope"),
        ("The starting position is a vacant board. Players alternate.", "first", "missing"),
        ("Place a stone each turn. If nobody wins it is a draw.", "win", "missing"),
    ],
)
def test_local_review_of_declarations_and_direct_conditions(text, key, kind):
    assert issues(text)[key]["kind"] == kind


def test_ignore_retired_rules_but_restore_checks_after_variants_and_comments():
    text = """# Crossings
Use a 4x4 grid.
## Optional variants
### Five
Use a 5x5 grid.
## Main game
<!-- obsolete
Use an 8x8 grid.
--> Use a 6x6 board."""
    question = issues(text)["board"]
    assert [ref["line"] for ref in question["evidence"]] == [2, 9]
    assert question["choices"] == ["Use a 4 \u00d7 4 board.", "Use a 6 \u00d7 6 board."]


def test_named_axes_preserve_dimensions_in_rulings():
    text = "The board has 6 rows and 4 columns. The board has 6 columns and 4 rows."
    conflict = issues(text)["board"]
    assert conflict["choices"] == [
        "Use a board with 6 rows and 4 columns.",
        "Use a board with 4 rows and 6 columns.",
    ]
    text += "\n## Confirmed rules\n- Board size: "
    for answer in conflict["choices"]:
        require_consistent(text + answer)
    assert issues(text + "24 rows and 4 columns.")["board"]["kind"] == "scope"


@pytest.mark.parametrize(
    ("topic", "first", "second", "key"),
    [
        ("First move", "Black", "White", "first"),
        ("No legal moves", "Pass.", "You lose.", "ending"),
        ("Turn sequence", "Place one tile.", "Place two tiles.", "moves"),
    ],
)
def test_short_confirmed_answers_cannot_contradict_each_other(topic, first, second, key):
    text = f"Blue starts.\n## Confirmed rules\n- {topic}: {first}\n- {topic}: {second}"
    conflict = issues(text)[key]
    assert conflict["kind"] == "conflict"
    assert [ref["line"] for ref in conflict["evidence"]] == [3, 4]


@pytest.mark.parametrize(
    ("text", "key", "kind"),
    [
        ("Play with private goals which your rival can never see.", "scope", "scope"),
        ("Each player receives one hidden card.", "scope", "scope"),
        ("The grid is 3x4. The board is 5 cells wide and 3 high.", "board", "conflict"),
        ("The board is six squares tall by twenty wide.", "board", "scope"),
        ("Indigo begins. Bronze takes the first turn.", "first", "conflict"),
        ("Black takes the first turn. Four in a row wins.", "moves", "missing"),
        ("Slide a token to any adjacent empty square.", "setup", "missing"),
    ],
)
def test_local_checks_descriptions_in_prose(text, key, kind):
    assert issues(text)[key]["kind"] == kind


def test_setup_private_rules_and_qualified_examples():
    require_consistent("Never use hidden cards. Nobody has private goals.")
    require_consistent("This game has no private objectives or secret actions.")
    require_consistent("The board has 4 rows and 3 columns. The grid is 3 wide by 4 tall.")
    assert "setup" not in issues("Start with a board of 20 empty squares.")


def test_jump_to_the_rulings_that_override_the_draft():
    text = (
        "Five in a row wins.\n## Confirmed rules\n> - Winning line: 6\n"
        "<!--\n- Winning line: 3\n-->\n"
        "~~~\n- Winning line: 2\n~~~\n"
        "- **Winning line** — Four in a row wins.\n"
        "- First move: Blue.\n## Notes\n- Winning line: 5"
    )
    report = review_rules(text.replace("\n", "\r\n"))
    assert report["ruling_lines"] == [10, 11]
    assert not any(q["topic"] == "Winning line" for q in report["questions"])
    assert "ruling_lines" not in review_rules(PROSE)
