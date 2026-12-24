from __future__ import annotations

import base64
import gzip
import json
import re

import pytest
from fastapi.testclient import TestClient

from selfplay.studio.api import BASE, STATIC, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.jobs import load
from selfplay.studio.offline import BUILD_SLOT, report_file
from selfplay.studio.portable import comparison_summary, snapshot


@pytest.fixture
def browser(tmp_path):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "private"))
    with TestClient(app, base_url="http://127.0.0.1:8083", client=("127.0.0.1", 5115)) as client:
        yield client


def unpack(page):
    match = re.search(
        r'<script id="report-data" type="application/octet-stream">([^<]+)</script>', page
    )
    return json.loads(gzip.decompress(base64.b64decode(match[1], validate=True)))


def test_one_file_contains_the_interactive_report_and_only_local_assets(browser):
    response = browser.get(BASE + "/demo/report.html?game=3&move=2")
    response.raise_for_status()
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["cache-control"] == "no-store"
    page = response.text
    data = unpack(page)
    run = data["run"]
    assert run["selected"] == 3 and data["move"] == 2
    assert len(run["evaluations"]) == run["metrics"]["games"] == len(run["points"])
    assert data["comparison"]["local"] == []
    assert len(data["comparison"]["historical"]["points"]) == 5
    bundled = data["comparison"]["classics"]
    assert bundled == load(STATIC.parents[1] / "studio" / "classic-games.json")
    for classic in bundled:
        assert classic["mastery"][-1]["training_games"] == classic["metrics"]["training_games"]
        assert "id" not in classic and "evaluations" not in classic
    assert all(p["game"] != "chess" for p in data["comparison"]["historical"]["points"])
    assert "source" not in data["comparison"]["historical"]
    assert run["metrics"]["reference"]["reference_run"] == "human-games-20260813"
    assert "Three-LICENSE.txt" not in page
    assert "three.js authors" in page and "SIL OPEN FONT LICENSE" in page
    assert "default-src 'none'" in page and "/static/" not in page
    assert "https://auth.openai.com" not in page and "/api/studio" not in page


def test_a_design_title_cannot_end_a_script_or_add_markup():
    run = load(STATIC / "studio-example.json")
    attack = "</script><p id='test'>Untrusted</p><script>"
    run["title"] = attack
    run["metrics"]["reference"]["reference_run"] = "private-baseline-id"
    page = report_file(snapshot(run, None))
    assert attack not in page
    assert unpack(page)["run"]["title"] == attack
    assert "private-baseline-id" not in json.dumps(unpack(page))


def test_curated_pair_shares_only_a_summary_of_the_chosen_public_companion():
    example = load(STATIC / "studio-example.json")
    current = snapshot(example, None)
    other = snapshot(example, None)
    other["title"] = "Variant"
    other["evaluations"][0]["private"] = "not-for-export"
    other["metrics"]["reference"]["tension"] *= 2
    data = unpack(report_file(current, companion=other))
    (one,) = data["comparison"]["local"]
    assert one["label"] == "Variant" and one["id"] == "companion"
    assert one["bushnell_index"] == current["metrics"]["bushnell_index"]
    assert one["training_games"] == example["metrics"]["training_games"]
    assert "evaluations" not in one and "not-for-export" not in json.dumps(data)
    with pytest.raises(ValueError, match="public"):
        report_file(current, companion=example)


def test_paired_curves_only_include_checkpoint_numbers_and_tier_names():
    current = snapshot(load(STATIC / "studio-example.json"), None)
    m = current["metrics"]
    m.update(tier="Medium", training_games=90, training_steps=100)
    current.update(
        profile="curriculum",
        curriculum=True,
        scales=[dict(tier="Medium", after_step=0, path="private-scale")],
        learner_times=[dict(tier="Medium", games=90, updates=100, log="private-time")],
        mastery=[
            dict(m, training_steps=20, training_games=15, file="private-snapshot"),
            dict(m),
        ],
    )
    other = comparison_summary(dict(current, title="Peer", evaluations=["private-replay"]))
    data = unpack(report_file(current, companion=other))
    comparison = data["comparison"]
    peer = comparison["curve"]
    assert peer["id"] == "companion" and peer["title"] == "Peer"
    assert [r["training_games"] for r in peer["mastery"]] == [15, 90]
    assert peer["learner_times"][0]["games"] == 90
    assert "private-" not in json.dumps(comparison)
    assert "curve" not in unpack(report_file(current))["comparison"]


def test_out_of_range_game_and_move_and_concurrent_build(browser):
    path = BASE + "/demo/report.html"
    for query in ("?game=0", "?move=-1"):
        assert browser.get(path + query).status_code == 422
    for query in ("?game=1000", "?move=45"):
        assert browser.get(path + query).status_code == 409
    with BUILD_SLOT:
        response = browser.get(path)
        assert response.status_code == 409
        assert "Another report" in response.json()["detail"]
    assert browser.get(BASE + "/" + "7" * 32 + "/report.html").status_code == 404
    assert browser.get(path).status_code == 200


def test_save_comparison_export_is_explicit_and_never_opens_the_second_log(
    browser, tmp_path, monkeypatch
):
    from selfplay.studio import api

    example = load(STATIC / "studio-example.json")
    peer = "89" * 16
    folder = tmp_path / ".studio" / peer
    folder.mkdir(parents=True)
    (folder / "status.json").write_text("{}")
    run = dict(example, id=peer, title="Two spokes", created=1203899388, retest_of="private-peer")
    run["metrics"]["private"] = "audit-private"
    run["metrics"]["Mean_Tension"] = 0.095
    run["evaluations"] = None
    run.pop("points")
    run["connection"] = "private-user"
    monkeypatch.setattr(
        api, "describe", lambda path: run if path == folder else pytest.fail(str(path))
    )
    url = BASE + "/demo/report.html"
    res = browser.get(url + "?game=3&move=2&compare=" + peer)
    assert res.status_code == 200
    data = unpack(res.text)
    assert data["open_comparison"] is True
    assert data["move"] == 2 and data["run"]["selected"] == 3
    assert data["run"]["id"] == "offline"
    (other,) = data["comparison"]["local"]
    assert other["label"] == "Two spokes" and other["tension"] == 0.095
    assert other["id"] == "companion" and other["retest"]
    assert "evaluations" not in other and other["created"] is None
    for private in [peer, "private-user", "audit-private", "private-peer", "1203899388"]:
        assert private not in json.dumps(data)
    plain = unpack(browser.get(url).text)
    assert "open_comparison" not in plain and not plain["comparison"]["local"]
    assert browser.get(url + "?compare=none").status_code == 422
    assert browser.get(url + "?compare=" + ("a" * 32)).status_code == 404
    assert browser.get(url + "?compare=" + peer + "&compare=" + peer).status_code == 422
    assert browser.get(BASE + "/" + peer + "/report.html?compare=" + peer).status_code == 422
    run["status"] = "training"
    assert browser.get(url + "?compare=" + peer).status_code == 409
    run["status"] = "completed"
    run["metrics"]["Mean_Tension"] = "private-user"
    res = browser.get(url + "?compare=" + peer)
    assert res.status_code == 409 and "private-user" not in res.text


def test_turn_length_summary_preserves_counts_but_no_game_order(browser):
    from selfplay.studio.portable import turn_histograms

    example = load(STATIC / "studio-example.json")
    data = browser.get(BASE + "/demo/turns")
    data.raise_for_status()
    counts = data.json()
    assert set(counts) == {"played", "effective"}
    assert counts == turn_histograms(example["points"][::-1])
    assert sum(counts["effective"]) == sum(counts["played"]) == len(example["points"])
    assert turn_histograms([{"turns": 2, "effective_turns": 0}]) == {
        "played": [0, 0, 1],
        "effective": [1],
    }
    for bad in [
        None,
        [],
        [{}],
        [None],
        [{"turns": 1.5, "effective_turns": 1}],
        [{"turns": 1, "effective_turns": 2}],
        [{"turns": 999999, "effective_turns": 2}],
    ]:
        assert turn_histograms(bad) is None
    run = snapshot(example, None)
    other = snapshot(example, None)
    other["title"] = "Variant"
    bundle = unpack(report_file(run, companion=other))
    assert bundle["comparison"]["lengths"] == {"offline": counts, "companion": counts}
    assert "lengths" not in unpack(report_file(run))["comparison"]
