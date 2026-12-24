"""Try a variation at an existing ply, without adding it to the evaluation."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.jobs import PROFILES, create, load, save
from selfplay.studio.worker import Run


@pytest.fixture
def saved(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    budget = replace(PROFILES["preview"], rounds=1, steps=1, evaluation_games=2)
    monkeypatch.setitem(PROFILES, "preview", budget)
    path = create(
        root, (EXAMPLES / "orrery-offline.md").read_text(encoding="utf-8"), "preview", device="cpu"
    )
    threads = torch.get_num_threads()
    try:
        Run(path).run()
    finally:
        torch.set_num_threads(threads)
    app = create_studio_app(root, account=ChatGPT(tmp_path / "connection"))
    with TestClient(
        app,
        base_url="http://127.0.0.1:8873",
        client=("127.0.0.1", 9463),
        headers={"X-Selfplay": "studio", "Origin": "http://127.0.0.1:8873"},
    ) as client:
        yield client, path, f"{BASE}/{path.name}/games/2/try"


def test_rebuild_ply_and_one_greedy_reply_preserve_original(saved):
    client, path, url = saved
    files = [
        path / f
        for f in (
            "games.jsonl",
            "summary.json",
            "status.json",
            "evaluations.json",
            "checkpoints/final.pt",
        )
    ]
    before = [f.read_bytes() for f in files]
    row = json.loads(before[0].splitlines()[1])
    start = 2
    body = {"move": start}
    first = client.post(url, json=body)
    assert first.status_code == 200, first.text
    data = first.json()
    assert data["moves"] == [t["action"] for t in row["turns"][:start]]
    assert data["legal"] == row["turns"][start]["legal_actions"]
    assert data["frame"] == row["positions"][start]
    assert data["reply"] is None
    other = next(a for a in data["legal"] if a != row["turns"][start]["action"])
    response = client.post(url, json=dict(body, moves=[other], agent=True))
    assert response.status_code == 200, response.text
    line = response.json()
    pick = line["reply"]
    assert pick["simulations"] == load(path / "summary.json")["mcts_simulations"]
    assert 0 < pick["visits"] <= pick["total"] <= pick["simulations"]
    choices = pick["candidates"]
    assert 1 <= len(choices) <= 6
    assert choices[0]["visits"] == pick["visits"]
    assert len({c["id"] for c in choices}) == len(choices)
    assert sum(c["visits"] for c in choices) <= pick["total"]
    assert any(c["id"] == pick["action"] for c in choices)
    assert all(-1 <= c["value"] <= 1 for c in choices)
    assert line["moves"] == data["moves"] + [other, pick["action"]]
    again = client.post(url, json=dict(body, moves=[other, pick["action"]])).json()
    assert line["frame"] == again["frame"]
    assert [f.read_bytes() for f in files] == before


def test_reject_stale_run_invalid_positions_and_external_inputs(saved):
    client, path, url = saved
    for extra in (
        {"moves": [True]},
        {"move": -1},
        {"agent": 1},
        {"checkpoint": "external.pt"},
        {"frame": {}},
        {"seed": 1},
        {"source": "let x=2"},
    ):
        assert client.post(url, json={"move": 0, **extra}).status_code == 422
    assert client.post(url, json={"move": 0, "moves": [99]}).status_code == 400
    assert client.post(url, json={"move": 160}).status_code == 409
    summary = load(path / "summary.json")
    save(path / "summary.json", dict(summary, id="different"))
    assert client.post(url, json={"move": 0}).status_code == 400
    save(path / "summary.json", summary)
    with (path / "rules.js").open("a") as source:
        source.write("\n")
    stale = client.post(url, json={"move": 0})
    assert stale.status_code == 400 and "changed" in stale.json()["detail"]


def test_read_only_tensor_loader_requires_matching_run(monkeypatch):
    from selfplay.studio.variations import _reply

    attempts = []

    def load_weights(path, *, map_location, weights_only):
        attempts.append((map_location, weights_only))
        return {
            "config": {"game": "connect4", "logging": {"root_dir": "old/studio/other"}},
            "metadata": {},
        }

    monkeypatch.setattr(torch, "load", load_weights)
    threads = torch.get_num_threads()
    try:
        with pytest.raises(ValueError, match="Wrong checkpoint"):
            _reply(Path("final.pt"), {"id": "selected"}, None, None, None, 7)
    finally:
        torch.set_num_threads(threads)
    assert attempts == [("cpu", True)]
