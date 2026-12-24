"""Exhaustive one-action replies from the public rules, without a learner."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.design import inspect_design
from selfplay.studio.jobs import save
from selfplay.studio.replay import frame
from selfplay.studio.rules import DesignedGame
from selfplay.studio.tryout import _SLOTS

TRY = BASE + "/try"
ORIGIN = "http://127.0.0.1:8873"
FOUR = (EXAMPLES / "four-in-a-row.md").read_text(encoding="utf-8")
ORRERY = (EXAMPLES / "orrery-offline.md").read_text(encoding="utf-8")
REVISED = (EXAMPLES / "orrery-ii-offline.md").read_text(encoding="utf-8")
FORK = [31, 9, 7, 34, 9, 7, 34]


@pytest.fixture
def client(tmp_path):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "connection"))
    with TestClient(
        app,
        base_url=ORIGIN,
        client=("127.0.0.1", 9164),
        headers={"X-Selfplay": "studio", "Origin": ORIGIN},
    ) as browser:
        yield browser


def scan(client, markdown, moves):
    body = {"markdown": markdown, "moves": moves}
    response = client.post(TRY, json=dict(body, scan=True))
    assert response.status_code == 200, response.text
    position = response.json()
    check = position.pop("scan")
    assert position == client.post(TRY, json=body).json()
    assert position["moves"] == moves
    assert check["player"] == position["player"]
    assert [row["action"] for row in check["rows"]] == position["legal"]
    return check


def test_same_seven_moves_change_from_a_forced_loss_to_no_immediate_answer(client):
    original = scan(client, ORRERY, FORK)
    revised = scan(client, REVISED, FORK)
    for check in (original, revised):
        assert check["player"] == 1 and check["replies"] == 812
        assert len(check["rows"]) == 29
    assert sum(len(row["wins"]) for row in original["rows"]) == 39
    for row in original["rows"]:
        action = row["action"]
        assert row["result"] == "exposed"
        if action == 21:
            assert row["wins"] == [21]
        elif action == 20 or action // 12 != 1:
            assert row["wins"] == [22]
        else:
            assert row["wins"] == [21, 22]
    assert all(r["result"] == "open" and r["wins"] == [] for r in revised["rows"])


def test_rotating_a_ring_can_lose_or_win_on_simultaneous_spokes(client):
    before = [11, 3, 23, 15]
    first = scan(client, ORRERY, before)
    # A reply that hands the first player a win is not a winning reply.
    assert next(r for r in first["rows"] if r["action"] == 35)["wins"] == [27]
    second = scan(client, ORRERY, [*before, 35])
    results = {r["action"]: r["result"] for r in second["rows"]}
    assert results[26] == "loss" and results[27] == "win"
    assert second["replies"] == 20 * 30


def test_columns_win_block_or_allow_a_reply_and_builtin_scans_share_the_worker_limit(client):
    moves = [0, 4, 1, 4, 2, 4]
    check = scan(client, FOUR, moves)
    assert check["replies"] == 6 * 7
    assert check["rows"][3] == {"action": 3, "result": "win", "wins": []}
    assert check["rows"][4] == {"action": 4, "result": "open", "wins": []}
    for action in (0, 1, 2, 5, 6):
        assert check["rows"][action] == {"action": action, "result": "exposed", "wins": [4]}
    with _SLOTS, _SLOTS:
        busy = client.post(TRY, json={"markdown": FOUR, "scan": True})
        assert busy.status_code == 400 and "still running" in busy.json()["detail"]
        ordinary = client.post(TRY, json={"markdown": FOUR, "scan": False})
        assert ordinary.status_code == 200 and "scan" not in ordinary.json()
    ended = client.post(TRY, json={"markdown": FOUR, "moves": [*moves, 3], "scan": True})
    assert ended.status_code == 400 and "ended" in ended.json()["detail"]


def test_terminal_takes_priority_over_action_cap(client):
    draw = scan(client, "<!-- selfplay: tictactoe -->", [0, 1, 2, 4, 3, 5, 7, 6])
    assert draw["rows"] == [{"action": 8, "result": "draw", "wins": []}]
    capped = scan(client, ORRERY.replace("maxMoves: 36", "maxMoves: 5"), [11, 3, 23, 15])
    assert capped["replies"] == 0
    for row in capped["rows"]:
        assert row["result"] == ("win" if row["action"] == 24 else "limit")


BRANCHES = """
```selfplay-js
const spec = {rows: 1, cols: 1, actions: 2049, maxMoves: 2, opening: 0, features: 0};
function initial() {
  return {board: [0], player: 0, turn: 0, outcome: null, extra: [], legal: [2,0,1]};
}
function step(s,a) {
  if (s.turn++ === 0) {
    s.player = a === 2 ? 0 : 1;
    s.legal = [4,1,3];
  } else {
    s.outcome = a === 1 ? 2 : 1;
    s.legal = [];
  }
  return s;
}
```
"""


def test_another_action_for_same_player_is_not_an_opponent_reply(client):
    check = scan(client, BRANCHES, [])
    assert check["replies"] == 6
    assert check["rows"] == [
        {"action": 2, "result": "again", "wins": []},
        {"action": 0, "result": "exposed", "wins": [4, 3]},
        {"action": 1, "result": "exposed", "wins": [4, 3]},
    ]


def test_wide_positions_fail_instead_of_showing_partial_results(client):
    for field, count, reason in (("[2,0,1]", 65, "64"), ("[4,1,3]", 2049, "4,096")):
        source = BRANCHES.replace(field, f"Array.from({{length:{count}}}, (_, i) => i)")
        result = client.post(TRY, json={"markdown": source, "scan": True})
        assert result.status_code == 400 and reason in result.json()["detail"]


def saved_game(path):
    """A replay of the example line, with no checkpoint or training run."""
    path.mkdir(parents=True)
    design = inspect_design(ORRERY, path)
    game = DesignedGame(design.source)
    (path / "rules.js").write_bytes(design.source.encode())
    common = dict(
        id=path.name,
        title=design.title,
        game=game.name,
        max_moves=game.cap,
        rules_sha256=hashlib.sha256(design.source.encode()).hexdigest(),
    )
    save(
        path / "status.json",
        dict(
            common,
            created=1,
            losses=[],
            status="completed",
            digest=design.digest,
            evaluation_simulations=16,
        ),
    )
    save(
        path / "summary.json",
        dict(common, design_sha256=design.digest, seed=7, mcts_simulations=16),
    )
    state = game.initial_state()
    turns, positions = [], [frame(game, state)]
    for action in [*FORK, 21, 21]:
        turns.append(dict(action=action, player=state.player, legal_actions=state.legal))
        state = game.next_state(state, action)
        positions.append(frame(game, state))
    row = dict(game=game.name, game_index=0, game_seed=7, positions=positions, turns=turns)
    log = (json.dumps(row) + "\n").encode()
    (path / "games.jsonl").write_bytes(log)
    save(
        path / "evaluations.json",
        dict(
            bytes=len(log),
            sha256=hashlib.sha256(log).hexdigest(),
            games=[dict(game=1, offset=0, effective_turns=len(turns))],
        ),
    )
    return f"{BASE}/{path.name}/games/1/try"


def test_replay_scan_reconstructs_the_branch_without_a_model_or_new_move(client, tmp_path):
    path = tmp_path / ".studio" / ("b" * 32)
    url = saved_game(path)
    before = {f.name: f.read_bytes() for f in path.iterdir()}
    body = {"move": 6, "moves": [34], "scan": True}
    response = client.post(url, json=body)
    assert response.status_code == 200, response.text
    draft = client.post(TRY, json=dict(markdown=ORRERY, moves=FORK, scan=True)).json()
    assert response.json() == dict(draft, start=6, game_number=1, reply=None)
    conflict = client.post(url, json=dict(body, agent=True))
    assert conflict.status_code == 400 and "separate" in conflict.json()["detail"]
    for ended in ({"move": 9}, {"move": 7, "moves": [21, 21]}):
        result = client.post(url, json=dict(ended, scan=True))
        assert result.status_code == 400 and "ended" in result.json()["detail"]
    for invalid in ("true", 1, None):
        assert client.post(TRY, json=dict(markdown=FOUR, scan=invalid)).status_code == 422
        assert client.post(url, json=dict(body, scan=invalid)).status_code == 422
    assert {f.name: f.read_bytes() for f in path.iterdir()} == before
    (path / "checkpoints").mkdir()
    (path / "checkpoints/final.pt").write_bytes(b"not a model")
    plain = client.post(url, json={"move": 6, "moves": [34]})
    assert plain.status_code == 200 and "scan" not in plain.json()
    assert response.json() == dict(plain.json(), scan=draft["scan"])
    (path / "rules.js").write_bytes(b"changed")
    stale = client.post(url, json=body)
    assert stale.status_code == 400 and "changed" in stale.json()["detail"]
