"""A position shown before training must come from the actual rules."""

import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.portable import _frame
from selfplay.studio.replay import frame, matches_frame, present_replay
from selfplay.studio.rules import DesignedGame
from selfplay.studio.tryout import _SLOTS

FOUR = (EXAMPLES / "four-in-a-row.md").read_text(encoding="utf-8")
RINGS = (EXAMPLES / "orrery-offline.md").read_text(encoding="utf-8")
TRY = BASE + "/try"
ORIGIN = "http://127.0.0.1:8873"
SWAP = """# Swap test
```selfplay-js
const spec = {
  rows:2, cols:2, actions:5, maxMoves:5, opening:1, features:0,
  notes:"Actions 0\u20133 place stones in row-major order. Action 4 swaps colors on decision two."
};
function initial() {
  return {board:[0,0,0,0], player:0, blackPlayer:0, legal:[0,1,2,3], turn:0,
          outcome:null, extra:[], private:"do not expose"};
}
function step(s,a) {
  if(a===4) {
    s.blackPlayer=1;
    s.board=s.board.map(n=>-n);
  } else s.board[a]=s.player ? -1 : 1;
  s.legal=s.legal.filter(i=>i!==a && i!==4);
  if(++s.turn===1) s.legal.unshift(4);
  s.player=1-s.player;
  return s;
}
```
"""


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "runs"
    app = create_studio_app(root, account=ChatGPT(tmp_path / "connection"))
    with TestClient(
        app,
        base_url=ORIGIN,
        client=("127.0.0.1", 9164),
        headers={"X-Selfplay": "studio", "Origin": ORIGIN},
    ) as browser:
        yield browser
    assert not list(root.rglob("status.json"))


def position(client, text, moves):
    response = client.post(TRY, json={"markdown": text, "moves": moves})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("legacy", [True, False])
def test_placements_and_a_named_swap_keep_the_original_action_ids(client, legacy):
    text = SWAP
    if not legacy:
        text = text.replace(
            "notes:",
            'actionLayout:"cells", actionLabels:{4:"Swap colors"}, playHint:"Get in line.", notes:',
        )
    initial = position(client, text, [])
    assert initial["frame"]["action_layout"] == "cells"
    assert initial["legal"] == [0, 1, 2, 3] and "Swap colors" not in initial["labels"]
    if not legacy:
        assert initial["play_hint"] == "Get in line."
    offered = position(client, text, [2])
    assert offered["legal"] == [4, 0, 1, 3]
    assert offered["labels"] == ["Swap colors", "", "", ""]
    assert offered["black_player"] == 0 and offered["player"] == 1
    assert offered["frame"]["action_labels"] == {"4": "Swap colors"}
    assert offered["frame"]["black_player"] == 0
    assert "private" not in json.dumps(offered)
    swapped = position(client, text, [2, 4])
    assert swapped["frame"]["board"] == [[0, 0], [-1, 0]]
    assert swapped["black_player"] == 1 and swapped["player"] == 0
    assert swapped["frame"]["black_player"] == 1
    assert swapped["legal"] == [0, 1, 3]
    assert client.post(TRY, json={"markdown": text, "moves": [2, 4, 4]}).status_code == 400


def test_legacy_replay_verifies_every_action_and_preserves_original_data():
    game = DesignedGame(SWAP.split("```selfplay-js\n")[1].split("```")[0])
    state = game.next_state(game.initial_state(), 2)
    old = {"board": [[0, 0], [1, 0]]}
    assert matches_frame(game, state, old)
    assert not matches_frame(game, state, dict(old, black_player=1))
    assert not matches_frame(game, state, {"board": [[0, 0], [True, 0]]})
    run = dict(
        game="designed",
        notes=game.spec["notes"],
        validation=dict(rows=2, columns=2, action_ids=5),
    )
    tape = {
        "frames": [
            {"board": [[0, 0], [0, 0]]},
            dict(old, action_id=2, player=0),
            dict(board=[[0, 0], [-1, 0]], action_id=4, player=1),
        ]
    }
    display = present_replay(tape, run)
    assert [f["black_player"] for f in display["frames"]] == [0, 0, 1]
    assert all(f["action_layout"] == "cells" for f in display["frames"])
    assert "black_player" not in tape["frames"][1]
    assert present_replay(tape, dict(run, notes="")) is tape
    tape["frames"][2]["board"][1][0] = 1
    assert present_replay(tape, run) is tape


def test_public_movement_is_bounded_and_round_trips_into_a_portable_replay():
    source = SWAP.split("```selfplay-js\n")[1].split("```")[0]
    source = source.replace("notes:", 'actionLayout:"columns", actions:2, notes:')
    source = source.replace("legal:[0,1,2,3]", "legal:[0,1]")
    for moves in ([[0, 2], [2, None]], [], [[False, 1]], [[0, 4]], "private"):
        game = DesignedGame(
            source.replace('private:"do not expose"', f"stoneMoves:{json.dumps(moves)}")
        )
        raw = json.loads(json.dumps(frame(game, game.initial_state())))
        assert raw["action_layout"] == "columns"
        assert ("stone_moves" in raw) == (moves in ([], [[0, 2], [2, None]]))
        assert _frame(raw, "designed") == raw
    with pytest.raises(ValueError):
        _frame(dict(raw, stone_moves=[[0, -1]]), "designed")


def test_incomplete_or_conflicting_mappings_stay_nonspatial(client):
    for modified in [
        SWAP.replace("0\u20133", "0-2"),
        SWAP.replace("Action 4", "Action 2"),
        SWAP.replace("notes:", 'actionLayout:"other", notes:'),
        SWAP.replace("notes:", 'actionLayout:"cells", actionLabels:{4:" "}, notes:'),
        SWAP.replace("notes:", 'actionLayout:"cells", actionLabels:{4:9}, notes:'),
    ]:
        result = position(client, modified, [1])
        assert "action_layout" not in result["frame"]
        assert "black_player" not in result
        assert result["labels"] == []


def test_builtin_uses_legal_column_ids_and_restarts_from_the_draft(client):
    moves = [0, 4, 1, 4, 2, 4, 3]
    won = position(client, FOUR, moves)
    assert won["outcome"] == "p1"
    assert won["legal"] == won["labels"] == []
    assert won["frame"]["board"][-1][:4] == [1, 1, 1, 1]
    assert set(won["frame"]["winning"]) == {35, 36, 37, 38}
    assert won["moves"] == moves
    before = position(client, FOUR, moves[:-1])
    assert before["outcome"] is None and before["turn"] == 7
    assert before["player"] == 0 and before["labels"] == list("ABCDEFG")
    assert before["frame"]["board"][-1][3] == 0
    assert client.post(TRY, json={"markdown": FOUR, "moves": [*moves, 4]}).status_code == 400
    assert client.post(TRY, json={"markdown": FOUR, "moves": [7]}).status_code == 400
    assert position(client, FOUR, [3] * 6)["legal"] == [0, 1, 2, 4, 5, 6]


def test_ring_preview_matches_the_post_rotation_position_and_winner(client):
    one = position(client, RINGS, [11])
    assert one["frame"]["board_layout"] == "rings"
    assert one["frame"]["action_layout"] == "cells"
    assert one["frame"]["board"][0][0] == 1
    assert one["frame"]["rotation"] == {"ring": 0, "steps": 1}
    assert 0 not in one["legal"] and 11 in one["legal"]
    assert one["turn"] == 2 and one["player"] == 1
    assert "raw" not in one["frame"] and "function step" not in json.dumps(one)
    win = position(client, RINGS, [11, 3, 23, 15, 24])
    assert win["outcome"] == "p1" and set(win["frame"]["winning"]) == {1, 13, 25}
    # Player 2 can give the opponent a win by turning the third ring.
    assert position(client, RINGS, [11, 3, 23, 15, 35, 26])["outcome"] == "p1"
    assert position(client, RINGS, [11, 3, 23, 15, 35, 27])["outcome"] == "p2"


def test_invalid_rules_return_an_actionable_message_instead_of_a_position(client):
    bad = client.post(TRY, json={"markdown": RINGS, "moves": [11, 0]})
    assert bad.status_code == 400 and "move 2" in bad.json()["detail"]
    missing = RINGS.replace("function initial()", "function missing()")
    invalid = client.post(TRY, json={"markdown": missing})
    assert invalid.status_code == 400 and "initial" in invalid.json()["detail"]
    # A decision limit has distinct semantics from a draw.
    capped = position(client, RINGS.replace("maxMoves: 36", "maxMoves: 3"), [11, 3, 23])
    assert capped["outcome"] == "limit" and not capped["legal"]


def test_trial_has_no_prose_or_plan_mode_and_never_takes_a_client_position(client):
    source = (EXAMPLES / "orrery.md").read_text(encoding="utf-8")
    reason = client.post(TRY, json={"markdown": source})
    assert reason.status_code == 400 and "playable" in reason.json()["detail"]
    for fields in (
        {"use_chatgpt": True},
        {"frame": {"board": [[1]]}},
        {"moves": [True]},
        {"moves": [1.1]},
        {"moves": [-1]},
        {"moves": [0] * 513},
    ):
        result = client.post(TRY, json=dict(markdown=RINGS, **fields))
        assert result.status_code == 422
    denied = client.post(TRY, json={"markdown": RINGS}, headers={"Origin": "https://other.invalid"})
    assert denied.status_code == 403


def test_trial_does_not_run_untrusted_rules_in_the_api_process(client, monkeypatch):
    def timeout(*args, **kwargs):
        assert args[0][-1] == "selfplay.studio.tryout"
        assert kwargs["timeout"] <= 10
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    for _ in range(3):
        slow = client.post(TRY, json={"markdown": RINGS})
        assert slow.status_code == 400 and "too long" in slow.json()["detail"]
    with _SLOTS, _SLOTS:
        busy = client.post(TRY, json={"markdown": RINGS})
        assert busy.status_code == 400 and "still running" in busy.json()["detail"]
    assert position(client, FOUR, [3])["player"] == 1
