"""An edited design can open on its source without sharing training state."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from selfplay.cli import main
from selfplay.studio import jobs
from selfplay.studio.api import BASE, STATIC, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.reporting import comparison, reference_values

RULES = Path(__file__).parents[1] / "examples/orrery-ii-offline.md"
OLD = "29" * 16


@pytest.fixture
def prior(tmp_path):
    path = tmp_path / ".studio" / OLD
    path.mkdir(parents=True)
    data = jobs.load(STATIC / "studio-example.json")
    data = {
        field: data[field] for field in ("metrics", "title", "method", "status", "profile", "game")
    }
    data["metrics"]["reference"] = {"decision_volume": 12.5, "tension": 0.1}
    jobs.save(path / "status.json", dict(data, id=OLD, created=1230, losses=[]))
    (path / "final.pt").write_bytes(b"comparison only. never load these weights")
    (path / "rules.js").write_bytes(b"never copy these rules")
    return path


@pytest.fixture
def browser(tmp_path, monkeypatch):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    monkeypatch.setattr(jobs.Jobs, "_start", lambda self, path: jobs.describe(path))
    with TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 27392),
        headers={"X-Selfplay": "studio"},
    ) as client:
        yield client


@pytest.mark.parametrize(
    "case,code",
    [
        ("valid", 202),
        ("missing", 409),
        ("damaged", 400),
        ("symlink", 409),
        ("zero", 400),
        ("negative", 400),
        ("tiny", 400),
        ("oversized", 409),
        ("stopped", 409),
    ],
)
def test_reference_eligibility_matches_launch(case, code, prior, browser):
    summary = prior / "summary.json"
    axes = dict(
        id=OLD,
        Mean_Effective_Decision_Volume=0 if case == "zero" else 10,
        Mean_Tension={"negative": -1, "tiny": 5e-324}.get(case, 2),
    )
    if case == "symlink":
        jobs.save(prior / "elsewhere.json", axes)
        try:
            summary.symlink_to(prior / "elsewhere.json")
        except OSError:
            pytest.skip("File links unavailable")
    elif case == "damaged":
        summary.write_bytes(b"{")
    elif case != "missing":
        jobs.save(summary, axes)
    if case == "oversized":
        with summary.open("ab") as target:
            target.write(b" " * (8 << 20))
    if case == "stopped":
        status = prior / "status.json"
        jobs.save(status, dict(jobs.load(status), status="stopped"))

    url = BASE + "/" + OLD
    expected = code == 202
    for suffix in ("", "?brief=true"):
        assert browser.get(BASE + suffix).json()[0]["can_reference"] is expected
    assert browser.get(url).json()["can_reference"] is expected
    if case != "stopped":
        assert browser.get(url + "/comparison").status_code == 200
    response = browser.post(
        BASE, json=dict(markdown=RULES.read_text(encoding="utf-8"), reference_id=OLD, device="cpu")
    )
    assert response.status_code == code, response.text


@pytest.mark.parametrize("as_file", [False, True])
def test_pair_is_only_a_local_view_preference(as_file, prior, browser):
    before = {p.name: p.read_bytes() for p in prior.iterdir()}
    text = RULES.read_text(encoding="utf-8")
    fields = dict(compare_with=OLD, device="cpu", seed=41)
    if as_file:
        response = browser.post(
            BASE + "/markdown",
            params=fields,
            content=text,
            headers={"content-type": "text/markdown"},
        )
    else:
        response = browser.post(BASE, json=dict(fields, markdown=text))
    assert response.status_code == 202, response.text
    data = response.json()
    assert data["id"] != OLD and data["compare_with"] == OLD
    assert data["seed"] == 41 and data["training_steps"] == 0 and data["profile"] == "preview"
    assert not data.get("retest_of") and not data.get("training_seed")
    path = prior.parent / data["id"]
    assert not (path / "final.pt").exists()
    assert (path / "design.md").read_text(encoding="utf-8") == text
    assert (path / "rules.js").read_text(encoding="utf-8") in text
    assert jobs.load(path / "reference.json") == reference_values()
    assert {p.name: p.read_bytes() for p in prior.iterdir()} == before
    info = BASE + "/" + path.name
    assert browser.get(info + "/comparison").status_code == 409
    metrics = jobs.load(STATIC / "studio-example.json")["metrics"]
    jobs.save(path / "status.json", dict(data, status="completed", metrics=metrics))
    assert browser.get(info).json()["compare_with"] == OLD
    assert browser.get(BASE + "?brief=true").json()[0]["compare_with"] == OLD
    result = browser.get(info + "/comparison").json()
    assert result["compare_with"] == OLD
    assert result["local"][0]["id"] == OLD
    assert not result["local"][0].get("same_model")
    # Removing a source cannot make a newer result unusable.
    prior.rename(prior.parent / "saved-elsewhere")
    assert "compare_with" not in browser.get(info + "/comparison").json()
    assert browser.get(info).json()["metrics"] == metrics


@pytest.mark.parametrize("bad", ["missing", "damaged", "incomplete", "scores", "symlink"])
def test_unusable_peer_reserves_no_run(bad, tmp_path, prior, browser):
    target = OLD
    if bad == "missing":
        target = "00" * 16
    elif bad == "damaged":
        (prior / "status.json").write_bytes(b"{}")
    elif bad == "symlink":
        real = prior.rename(prior.parent / "kept")
        try:
            prior.symlink_to(real, target_is_directory=True)
        except OSError:
            pytest.skip("Directory links unavailable")
    else:
        row = jobs.load(prior / "status.json")
        if bad == "incomplete":
            row["status"] = "stopped"
        else:
            row["metrics"].pop("Mean_Tension")
        jobs.save(prior / "status.json", row)
    result = browser.post(
        BASE,
        json=dict(markdown=RULES.read_text(encoding="utf-8"), compare_with=target, device="cpu"),
    )
    assert result.status_code == 400 and "completed run" in result.json()["detail"]
    assert {p.name for p in (tmp_path / ".studio").iterdir() if p.is_dir()} <= {OLD, "kept"}


def test_only_one_completed_local_run_can_be_named(prior, browser):
    text = RULES.read_text(encoding="utf-8")
    for value in ["demo", "../" + OLD, OLD + "/status.json", "", False, [OLD], 123]:
        assert browser.post(BASE, json=dict(markdown=text, compare_with=value)).status_code == 422
    assert (
        browser.post(
            BASE + "/markdown?compare_with=" + OLD + "&compare_with=" + OLD,
            content=text,
            headers={"Content-Type": "text/markdown"},
        ).status_code
        == 422
    )


def test_cli_compare_with(tmp_path, prior, monkeypatch):
    roots = []
    monkeypatch.setattr(main, "_execute_design", roots.append)
    result = CliRunner().invoke(
        main.app,
        ["design", str(RULES), "--root", str(tmp_path), "--device", "cpu", "--compare-with", OLD],
    )
    assert result.exit_code == 0, result.output
    assert len(roots) == 1 and jobs.describe(roots[0])["compare_with"] == OLD


def test_only_direct_retests_claim_a_shared_model(prior):
    a = jobs.load(prior / "status.json")
    b = dict(a, id="38" * 16, retest_of=a["id"])
    c = dict(a, id="43" * 16, compare_with=a["id"])
    for current, other, shared in [
        (a, b, True),
        (b, a, True),
        (b, c, False),
        (a, c, False),
        (c, a, False),
    ]:
        row = comparison(current, [other])["local"][0]
        assert bool(row.get("same_model")) is shared
        assert "retest_of" not in json.dumps(row)
