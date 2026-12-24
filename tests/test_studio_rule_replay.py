"""A saved move should be testable even after the win condition changes."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.design import inspect_design
from selfplay.studio.jobs import save
from selfplay.studio.replay import frame
from selfplay.studio.rule_replay import compare_rules, replay
from selfplay.studio.rules import DesignedGame

ONE = "21" * 16
TWO = "22" * 16
NINE = [31, 9, 7, 34, 9, 7, 34, 20, 22]
TWO_SPOKES = [
    25,
    31,
    10,
    0,
    28,
    4,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    24,
    17,
    24,
    19,
    22,
    10,
    15,
    32,
    13,
    20,
    13,
    35,
    23,
    0,
    31,
]


def source(name):
    return inspect_design(
        (EXAMPLES / (name + "-offline.md")).read_text(encoding="utf-8"), EXAMPLES
    ).source


def line(code, actions):
    game = DesignedGame(code)
    state = game.initial_state()
    turns = []
    positions = [frame(game, state)]
    for a in actions:
        turns.append(dict(player=state.player, legal_actions=list(state.legal), action=a))
        state = game.next_state(state, a)
        positions.append(frame(game, state))
    assert state.outcome in (0, 1)
    return json.loads(
        json.dumps(
            dict(
                game="designed",
                game_index=0,
                game_seed=7,
                truncated=False,
                winner=state.outcome,
                value_for_player_zero=game.terminal_value(state, 0),
                turns=turns,
                positions=positions,
                move_count=len(turns),
            )
        )
    )


def install(root, key, title, src, actions):
    path = root / ".studio" / key
    path.mkdir(parents=True)
    (path / "rules.js").write_bytes(src.encode())
    rules = hashlib.sha256(src.encode()).hexdigest()
    d = dict(id=key, game="designed", title=title, seed=7, rules_sha256=rules, max_moves=36)
    metrics = dict(
        d, design_sha256=key, games=1, Mean_Tension=0.0, Mean_Effective_Decision_Volume=0.0
    )
    save(
        path / "status.json",
        dict(
            d,
            profile="preview",
            status="completed",
            metrics=metrics,
            created=1230,
            losses=[],
            digest=key,
        ),
    )
    save(path / "summary.json", metrics)
    raw = (json.dumps(line(src, actions)) + "\n").encode()
    log = path / "games.jsonl"
    log.write_bytes(raw)
    save(
        path / "evaluations.json",
        dict(
            bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            games=[dict(game=1, offset=0, effective_turns=0)],
        ),
    )
    return log


@pytest.fixture
def saved(tmp_path):
    a = install(tmp_path, ONE, "First", source("orrery"), NINE)
    b = install(tmp_path, TWO, "Second", source("orrery-ii"), TWO_SPOKES)
    return a, b


def test_replay_under_changed_rule_needs_no_neural_checkpoint_or_account(tmp_path, saved):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    url = f"{BASE}/{ONE}/games/1/compare/{TWO}"
    files = {p: p.read_bytes() for log in saved for p in log.parent.iterdir()}
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 8077)) as client:
        points = client.get(f"{BASE}/{TWO}/comparison").json()
        assert points["local"][0]["can_replay_rules"]
        assert client.get(url).status_code == 405
        assert client.post(url).status_code == 403
        client.headers.update({"X-Selfplay": "studio"})
        reply = client.post(url, json={})
        assert reply.status_code == 200, reply.text
        trial = reply.json()
        assert (trial["number"], trial["recorded"], trial["stop"]) == (1, 9, None)
        assert trial["mapping"] == "cells"
        assert trial["actions"] == NINE and len(trial["pairs"]) == 10
        assert all(left["board"] == right["board"] for left, right in trial["pairs"])
        left, right = trial["pairs"][-1]
        assert left["outcome"] == 1 and left["legal"] == 0 and len(left["winning"]) == 3
        assert right["outcome"] is None and right["legal"] == 27 and "winning" not in right
        assert all(
            word not in reply.text
            for word in ("rules.js", "function step", "notes", "sha256", ONE, TWO)
        )
        reverse = client.post(f"{BASE}/{TWO}/games/1/compare/{ONE}", json={}).json()
        assert reverse["stop"] == "ended"
        assert len(reverse["actions"]) < len(TWO_SPOKES)
        assert reverse["pairs"][-1][1]["outcome"] in (1, -1)
        assert client.post(url.replace("/1/", "/2/")).status_code == 409
        assert client.post(url.replace(TWO, ONE)).status_code == 400
        assert client.post(url.replace(TWO, "missing")).status_code == 404
    assert {p: p.read_bytes() for log in saved for p in log.parent.iterdir()} == files


def test_reject_drift_in_either_ruleset_or_game_records(saved):
    a, b = saved
    for log in saved:
        f = log.with_name("rules.js")
        raw = f.read_bytes()
        f.write_bytes(raw + b" ")
        with pytest.raises(ValueError, match="changed"):
            compare_rules(a, 1, b)
        f.write_bytes(raw)
    a.write_bytes(a.read_bytes() + b" ")
    with pytest.raises(ValueError, match="index"):
        compare_rules(a, 1, b)


def edited(code):
    saved = source("orrery")
    row = line(saved, NINE)
    return dict(
        sources=[saved, code],
        caps=[36, 36],
        seed=7,
        moves=[[t["player"], t["action"], t["legal_actions"]] for t in row["turns"]],
        positions=row["positions"],
        value=1,
        truncated=False,
    )


def test_common_actions_end_at_a_new_turn_illegal_action_limit_or_different_board():
    raw = source("orrery")
    for code, stop, cap, steps in [
        (raw.replace("s.player = 1 - s.player", "s.player = s.player"), "player", 36, 1),
        (raw.replace("(_, i) => i)", "(_, i) => i).filter(i=>i!==31)"), "illegal", 36, 0),
        (raw.replace("maxMoves: 36", "maxMoves: 4"), "ended", 4, 4),
    ]:
        d = edited(code)
        d["caps"][1] = cap
        result = replay(**d)
        assert result["stop"] == stop and result["actions"] == NINE[:steps]
        if cap == 4:
            assert result["pairs"][-1][1]["limit"] is True
    with pytest.raises(ValueError, match="different boards"):
        replay(**edited(raw.replace('boardLayout: "rings",', "")))
    for key in ["positions", "moves", "value", "truncated"]:
        d = edited(source("orrery-ii"))
        if key == "positions":
            d[key][3]["board"][0][0] = 42
        elif key == "moves":
            d[key][-1][0] = True
        else:
            d[key] = 1 - d[key]
        with pytest.raises(ValueError):
            replay(**d)


def test_continuation_uses_exact_saved_rules_even_after_markdown_edits(tmp_path, saved):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    folder = saved[1].parent
    url = f"{BASE}/{TWO}/try"
    (folder / "design.md").write_text(source("orrery"))
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 8077)) as client:
        assert client.post(url, json={"moves": NINE}).status_code == 403
        client.headers.update({"X-Selfplay": "studio"})
        reply = client.post(url, json={"moves": NINE, "scan": True}).json()
        assert len(reply["legal"]) == len(reply["scan"]["rows"]) == 27
        assert reply["outcome"] is None
        assert reply["frame"]["board"] == line(source("orrery"), NINE)["positions"][-1]["board"]
        assert client.post(url, json={"moves": [*NINE, 16]}).json()["moves"][-1] == 16
        for bad in ({"moves": [True]}, {"agent": True}, {"moves": [1] * 513}, {"markdown": "x"}):
            assert client.post(url, json=bad).status_code == 422
        (folder / "rules.js").write_text(source("orrery"))
        assert client.post(url, json={"moves": NINE}).status_code == 400


def test_opaque_ids_do_not_claim_identical_moves():
    bare = source("orrery").replace('actionLayout: "cells",', "")
    arg = edited(source("orrery-ii").replace('actionLayout: "cells",', ""))
    arg["sources"][0] = bare
    arg["positions"] = line(bare, NINE)["positions"]
    assert replay(**arg)["mapping"] == "numbers"
    with pytest.raises(ValueError, match="different boards"):
        replay(**edited(bare))


def test_equal_move_counts_can_hide_different_legal_cells():
    def omit(action):
        return source("orrery").replace("(_, i) => i)", f"(_, i) => i).filter(i=>i!=={action})")

    arg = edited(omit(1))
    arg["sources"][0] = omit(0)
    arg["moves"][0][2] = list(range(1, 36))
    start, after = replay(**arg)["pairs"][:2]
    assert start[0]["legal"] == start[1]["legal"] == 35
    assert start[0]["different_choices"] and start[1]["different_choices"]
    assert "different_choices" not in after[0]


def measured_record(log):
    """Add a complete search fixture to an existing, legal playthrough."""
    from selfplay.bushnell.metrics import aggregate_metrics
    from selfplay.studio.evaluations import point

    row = json.loads(log.read_bytes())
    row["turn_count"] = row["move_count"]
    for i, t in enumerate(row["turns"]):
        t.update(
            move_index=i,
            real_turn_index=i,
            action_label=str(t["action"]),
            mcts_visits=[int(a == t["action"]) for a in t["legal_actions"]],
            q_values=[0] * len(t["legal_actions"]),
            value=0.0,
        )
    markers = []
    summary = json.loads(log.with_name("summary.json").read_bytes())
    summary.update(
        aggregate_metrics([row], on_game=lambda g, v, t, e: markers.append(point(g, 0, v, t, e)))
    )
    save(log.with_name("summary.json"), summary)
    raw = json.dumps(row).encode() + b"\n"
    log.write_bytes(raw)
    save(
        log.with_name("evaluations.json"),
        dict(
            games=markers,
            bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
        ),
    )


@pytest.mark.parametrize("source", ["this", "other"])
def test_export_replays_only_verified_shared_frames(tmp_path, saved, source):
    import base64
    import gzip
    import re

    def decode(response):
        response.raise_for_status()
        blob = re.search(
            r'<script id="report-data" type="application/octet-stream">([^<]+)</script>',
            response.text,
        )
        return json.loads(gzip.decompress(base64.b64decode(blob[1])))

    for log in saved:
        measured_record(log)
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    current, peer = (ONE, TWO) if source == "this" else (TWO, ONE)
    url = f"{BASE}/{current}/report.html?compare={peer}&game=1&move=3"
    files = {p: p.read_bytes() for log in saved for p in log.parent.iterdir()}
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 8077)) as client:
        assert client.post(url, json={}).status_code == 403
        client.headers.update({"X-Selfplay": "studio"})
        line = client.post(f"{BASE}/{ONE}/games/1/compare/{TWO}", json={}).json()
        selection = dict(source=source, number=1, move=9, fingerprint=line["fingerprint"])
        ordinary = decode(client.get(url))
        assert "boards" not in ordinary["comparison"]
        exported = decode(client.post(url, json=selection))
        assert exported["run"] == ordinary["run"]
        assert exported["move"] == 3 and exported["open_comparison"]
        boards = exported["comparison"].pop("boards")
        assert exported["comparison"] == ordinary["comparison"]
        assert boards["source"] == ("offline" if source == "this" else "companion")
        assert boards["move"] == 9
        assert boards["pairs"] == line["pairs"] and boards["actions"] == NINE
        for private in (
            ONE,
            TWO,
            "rules.js",
            "function step",
            "fingerprint",
            "game_seed",
            "legal_actions",
        ):
            assert private not in json.dumps(boards)
        for obj in [
            dict(selection, source="other2"),
            dict(selection, move=True),
            dict(selection, boards=boards),
        ]:
            assert client.post(url, json=obj).status_code == 422
        assert client.post(url, json=dict(selection, move=10)).status_code == 409
        assert client.post(url, json=dict(selection, fingerprint="0" * 64)).status_code == 409
    assert {p: p.read_bytes() for log in saved for p in log.parent.iterdir()} == files
