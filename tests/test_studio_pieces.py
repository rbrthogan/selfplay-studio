"""Contract checks across local review, the pieces API, search inputs and replay."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from selfplay.studio import rules
from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.design import inspect_design, validate_game, validation_report
from selfplay.studio.pieces import piece_shapes, stack_planes, type_planes
from selfplay.studio.portable import _frame
from selfplay.studio.replay import frame
from selfplay.studio.review import NeedsRulingError, require_consistent, review_rules

RELAY = (EXAMPLES / "relay-offline.md").read_text()
CAIRNS = (EXAMPLES / "cairns-offline.md").read_text()
KITE = {
    "name": "Firefly",
    "shape": [[0, -1], [0.8, 0.3], [0, 0.9], [-1, 0]],
    "mark": "F",
    "moves": [
        {"offsets": [[0, -1]], "mode": "move", "relative": True, "range": 3},
        {"offsets": [[1, -1], [-1, -1]], "mode": "capture", "relative": True},
        {"offsets": [[2, 0], [2, 0]]},
    ],
}


@pytest.fixture
def api(tmp_path):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    origin = "http://127.0.0.1:8000"
    with TestClient(
        app,
        base_url=origin,
        client=("127.0.0.1", 27392),
        headers={"X-Selfplay": "studio", "Origin": origin},
    ) as client:
        yield client


@pytest.mark.parametrize(
    "text",
    [
        "Three players take turns.",
        "Players: 4",
        "Both players win together.",
        "Both players choose simultaneously.",
        "Players bid at the same time.",
        "Use simultaneous moves.",
        "Players secretly place tokens.",
        "Each player holds a private hand.",
        "Use fog of war.",
        "Players keep their pieces secret.",
        "Roll a die.",
        "Draw a random tile.",
        "Shuffle the deck.",
        "Flip a coin.",
        "Use a 20x8 board.",
        "Play in real time.",
        "Use an infinite grid.",
        "The game requires 513 decisions.",
    ],
)
def test_incompatible_format(text):
    report = review_rules(text)
    assert any(q["kind"] == "scope" for q in report["questions"])
    with pytest.raises(NeedsRulingError):
        require_consistent(text)


@pytest.mark.parametrize(
    ("text", "advice"),
    [
        ("Place two stones per turn.", "sequence"),
        ("Pick a piece then move it.", "sequence"),
        ("Slide then place a block.", "sequence"),
        ("Stack a larger piece on top.", "stacks"),
        ("Use a hexagonal grid.", "layout"),
        ("Use an irregular grid with portals.", "layout"),
        ("Place a triangle.", None),
        ("Hidden hands are forbidden.", None),
        ("No hidden information or simultaneous moves.", None),
        ("Players never roll a die.", None),
        ("Both players can see every covered piece.", None),
        ("Use a 19x19 board.", None),
        ("Capture an opponent to play again.", None),
        ("Draw if the board fills.", None),
        ("The game requires 512 decisions.", None),
        ("Move a piece.\n## Optional variants\nBoth players choose simultaneously.", None),
    ],
)
def test_advisory_only(text, advice):
    require_consistent(text)
    assert {item["key"] for item in review_rules(text).get("guidance", [])} == (
        {advice} if advice else set()
    )


def test_piece_api(api):
    assert "moves" in api.get(BASE + "/pieces").json()["properties"]
    url = BASE + "/pieces/try"
    board = [[0, 2, 0, 0], [0, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 3, -1]]
    data = {"piece": KITE, "source": 13, "board": board}
    # Empty squares straight, enemies on diagonals, jumps over holes, no duplicates.
    assert api.post(url, json=data).json() == {"targets": [9, 5, 8, 15]}
    board[:] = [[-x if abs(x) == 1 else x for x in row] for row in reversed(board)]
    data["source"] = 1
    assert api.post(url, json=data).json() == {"targets": [5, 9, 4, 3]}
    board[1][1] = 1
    board[1][0] = -1
    board[0][3] = 2
    assert api.post(url, json=data).json() == {"targets": []}
    board[0].pop()
    assert api.post(url, json=data).status_code == 422
    assert api.post(
        url, json={**data, "board": [[0, 1]], "piece": {"name": "A", "shape": "rook"}}
    ).json() == {"targets": []}


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "<g>"},
        {"mark": "XYZ"},
        {"shape": "javascript:"},
        {"shape": [[0, 0]] * 3},
        {"shape": [[0, 0], [0, 1], [1.1, 0]]},
        {"shape": [[0, 0], [1, 1], [1, 0]] * 9},
        {"moves": [{"offsets": [[0, 0]]}]},
        {"moves": [{"offsets": [[1, 0]], "range": 19}]},
        {"moves": [{"offsets": [[1, False]]}]},
        {"moves": [{"offsets": [[1, 0]], "mode": "teleport"}]},
        {"onload": "a()"},
    ],
)
def test_piece_contract(bad):
    with pytest.raises(ValueError):
        piece_shapes([{**KITE, **bad}])


def test_validation(api):
    result = api.post(BASE + "/validate", json={"markdown": RELAY}).json()
    assert result["finished"] == result["playouts"] == 6
    assert result["max_decisions_per_turn_seen"] == 2
    assert result["max_choices_seen"] >= 4
    assert result["extra_planes"] == 5
    assert result["opening_search"] == {
        "simulations": 12,
        "legal": 4,
        "visited": 4,
        "reached_turn_end": True,
    }
    assert result["piece_shapes"][3]["name"] == "Kite"
    assert api.post(BASE + "/validate", json={"markdown": "# Design\nTest."}).status_code == 400
    invalid = RELAY.replace('shape:"triangle"', 'shape:"<image>"')
    assert api.post(BASE + "/validate", json={"markdown": invalid}).status_code == 400
    assert api.post(BASE + "/inspect", json={"markdown": invalid}).status_code == 200


def play(game, actions):
    state = game.initial_state()
    for action in actions:
        state = game.next_state(state, action)
    return state


def public(game, state):
    return _frame(json.loads(json.dumps(frame(game, state))), "designed")


def test_public_stack_training_and_replay(monkeypatch):
    game = rules.DesignedGame(inspect_design(CAIRNS, EXAMPLES).source)
    stack = play(game, [13, 9, 4, 8])
    assert public(game, stack)["stacks"][8] == [1, -2]
    arr = game.encode_state(stack)
    assert arr.shape == (11, 4, 4)
    assert arr[-4:, 2, 0].tolist() == [1, -1, 0, 0]
    payload = game.serialize_state(stack)
    payload["stacks"][8] = [-1, -2]
    other = game.deserialize_state(payload)
    assert other.board == stack.board
    assert game._search_input_bytes(other) != game._search_input_bytes(stack)
    monkeypatch.setattr(rules, "grid_planes", None)
    np.testing.assert_array_equal(game.encode_state(stack), arr)
    assert public(game, play(game, [13, 9, 4, 8, 9, 5, 8, 4]))["stacks"][8] == [1]


def test_distinct_piece_moves_search_and_replay():
    game = rules.DesignedGame(inspect_design(RELAY, EXAMPLES).source)
    start = game.initial_state()
    chosen = play(game, [17])
    assert chosen.turn == start.turn and chosen.player == start.player
    assert public(game, chosen)["selected_cell"] == 17
    assert 6 in chosen.legal
    assert game._search_input_bytes(chosen) != game._search_input_bytes(start)
    state = play(game, [17, 6])
    assert state.player == 1 and state.turn == 1
    replay = public(game, state)
    assert replay["piece_types"][6] == 4
    assert "moves" not in replay["piece_shapes"][3]
    assert game.encode_state(state)[-1, 1, 1] == -1
    replay["piece_shapes"][3]["moves"] = []
    with pytest.raises(ValueError):
        _frame(replay, "designed")
    with pytest.raises(ValueError, match="20 extra planes"):
        rules.DesignedGame(
            inspect_design(RELAY.replace("features:1", "features:17"), EXAMPLES).source
        )


def test_bad_public_data():
    for layers in ([], [[1, -1]], [[2, 1]], [[False]], [[1, 5]], [[-1]], [[]]):
        with pytest.raises(ValueError):
            stack_planes(4, layers, [1], 0)
    for ids in ([], [True], [2], [0]):
        with pytest.raises(ValueError):
            type_planes([KITE], ids, [1], 0)
    with pytest.raises(ValueError):
        piece_shapes([KITE, KITE])


@pytest.mark.parametrize(("width", "complete"), [(3, True), (5, False), (9, False)])
def test_two_placements_are_supported_but_preview_may_be_too_shallow(width, complete):
    game = rules.DesignedGame(
        "const n="
        + str(width)
        + """;
    const cells = n*n, spec = {rows:n,cols:n,features:1,actions:cells,opening:2,maxMoves:cells};
    function initial(){return {board:Array(cells).fill(0),player:0,turn:0,
        legal:Array.from({length:cells},(_,i)=>i),extra:[Array(cells).fill(0)], outcome:null};}
    function step(s,a){
        s.board[a]=1-2*s.player;
        s.legal=s.legal.filter(i=>i!==a);
        const pending = 1-s.extra[0][0];
        s.extra[0].fill(pending);
        if(!pending){s.turn++;s.player=1-s.player;}
        if(!s.legal.length)s.outcome=2;
        return s;
    }"""
    )
    validate_game(game, game.cap)
    result = validation_report(game, 12)
    assert result["max_decisions_per_turn_seen"] == 2
    assert result["opening_search"]["visited"] == min(width**2, 11)
    assert result["opening_search"]["reached_turn_end"] == complete
    assert validation_report(game, 96)["opening_search"]["reached_turn_end"]
