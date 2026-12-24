"""One damaged archive must not block other designs or replace an active attempt."""

import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock

from selfplay.studio import jobs
from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.design import inspect_design, playable_markdown, validate_game
from selfplay.studio.rules import DesignedGame

FOUR = (EXAMPLES / "four-in-a-row.md").read_text(encoding="utf-8")
PROSE = (EXAMPLES / "lanterns.md").read_text(encoding="utf-8")


@pytest.fixture
def browser(tmp_path):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    return TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 27392),
        headers={"X-Selfplay": "studio"},
    )


@pytest.mark.parametrize("status", ["failed", "stopped"])
def test_recover_validated_rules_as_an_offline_draft(tmp_path, browser, status):
    source = inspect_design(
        (EXAMPLES / "lanterns-offline.md").read_text(encoding="utf-8"), tmp_path
    ).source
    game = DesignedGame(source)
    path = jobs.create(
        tmp_path,
        PROSE,
        "preview",
        device="cpu",
        use_chatgpt=True,
        account=SimpleNamespace(status=lambda: {"active": "fixture"}),
    )
    saved = jobs.load(path / "status.json")
    saved.update(game="designed", rules_sha256=hashlib.sha256(source.encode()).hexdigest())
    (path / "rules.js").write_bytes(source.encode())
    (path / "game.md").write_bytes(playable_markdown(PROSE.encode(), source))
    jobs.save(path / "status.json", saved)
    jobs.finish(path, status, "Interrupted")
    url = f"{BASE}/{path.name}"
    assert not browser.get(url).json()["can_reuse_rules"]
    saved = jobs.load(path / "status.json")
    saved["validation_lengths"] = validate_game(game, game.cap)
    for changed in ({"rules_sha256": "0" * 64}, {"retest_of": path.name}, {"status": "completed"}):
        jobs.save(path / "status.json", {**saved, **changed})
        assert not browser.get(url).json()["can_reuse_rules"]
        assert browser.get(url + "/game.md?reuse=true").status_code == 409
    jobs.save(path / "status.json", saved)
    assert browser.get(url).json()["can_reuse_rules"]
    draft = browser.get(url + "/game.md?reuse=true")
    assert draft.status_code == 200 and draft.content.startswith(PROSE.encode())
    assert (
        browser.post(BASE + "/inspect", json={"markdown": draft.text}).json()["method"]
        == "embedded"
    )
    assert inspect_design(draft.text, tmp_path).source == source
    assert inspect_design(PROSE, tmp_path).method == "chatgpt"
    assert len(browser.get(BASE).json()) == 1

    # A resumable checkpoint takes priority over starting from scratch.
    child = path / "curriculum" / "example"
    child.mkdir(parents=True)
    checkpoint = child / "latest.pt"
    checkpoint.write_bytes(b"saved")
    jobs.save(child / "run.json", {"latest_global_checkpoint": str(checkpoint)})
    jobs.save(path / "status.json", dict(saved, curriculum_id="example", profile="extended"))
    detail = browser.get(url).json()
    assert detail["can_resume"] and not detail["can_reuse_rules"]
    assert browser.get(url + "/game.md?reuse=true").status_code == 409
    jobs.save(path / "status.json", saved)

    # A change between displaying the action and clicking it must fail closed.
    (path / "game.md").write_bytes(PROSE.encode())
    assert browser.get(url + "/game.md?reuse=true").status_code == 409
    assert not browser.get(url).json()["can_reuse_rules"]
    assert browser.get(url + "/game.md").content == PROSE.encode()


@pytest.mark.parametrize("broken", [b'{"id":', b"[]", b"{}", b"\xff", b'{"connection":"private"}'])
def test_unreadable_archive_is_visible_but_does_not_block_designs(tmp_path, browser, broken):
    valid = jobs.create(tmp_path, FOUR, "preview", device="cpu")
    jobs.finish(valid, "completed", "Done")
    damaged = jobs.create(tmp_path, FOUR, "preview", device="cpu")
    (damaged / "rules.js").write_bytes(b"/* original design */")
    report = damaged / "status.json"
    report.write_bytes(broken)
    before = set(damaged.iterdir())
    assert inspect_design(PROSE, tmp_path).method == "chatgpt"
    for suffix in ("", "?brief=true"):
        response = browser.get(BASE + suffix)
        assert response.status_code == 200 and "private" not in response.text
        assert [row["id"] for row in response.json()] == [valid.name, damaged.name]
    detail = browser.get(f"{BASE}/{damaged.name}").json()
    assert detail["status"] == "failed" and damaged.name in detail["detail"]
    assert detail["losses"] == [] and detail["sample"] == 0 and not detail["can_resume"]
    assert browser.get(f"{BASE}/{damaged.name}/design.md").content == FOUR.encode()
    assert jobs.create(tmp_path, FOUR, "preview", device="cpu").is_dir()
    assert report.read_bytes() == broken and set(damaged.iterdir()) == before


def test_unreadable_locked_worker_still_owns_training_slot(tmp_path, browser):
    damaged = jobs.create(tmp_path, FOUR, "preview", device="cpu")
    report = damaged / "status.json"
    report.write_bytes(b"{")
    with FileLock(str(damaged / "worker.lock")):
        row = browser.get(BASE + "?brief=true").json()[0]
        assert row["id"] == damaged.name and row["status"] == "running"
        with pytest.raises(jobs.BusyError):
            jobs.create(tmp_path, FOUR, "preview", device="cpu")
        assert browser.post(f"{BASE}/{damaged.name}/stop").status_code == 409
        assert not (damaged / "stop").exists()
        assert browser.post(BASE + "/devices/check", json={"device": "cpu"}).status_code == 409
    assert jobs.create(tmp_path, FOUR, "preview", device="cpu").is_dir()
    assert report.read_bytes() == b"{"


def resumable(tmp_path):
    path = jobs.create(tmp_path, FOUR, "extended", device="cpu")
    child = path / "curriculum" / "example"
    child.mkdir(parents=True)
    checkpoint = child / "latest.pt"
    checkpoint.write_bytes(b"saved")
    jobs.save(child / "run.json", {"latest_global_checkpoint": str(checkpoint)})
    state = jobs.load(path / "status.json")
    jobs.save(path / "status.json", dict(state, curriculum_id="example"))
    return path


def test_late_waiter_cannot_finish_another_servers_resume(tmp_path, monkeypatch):
    path = resumable(tmp_path)
    local = jobs.Jobs(tmp_path)
    thread = Mock()
    monkeypatch.setattr(jobs, "threading", SimpleNamespace(Thread=thread, get_ident=lambda: 1))
    monkeypatch.setattr(jobs.subprocess, "Popen", Mock())
    local._start(path)
    jobs.finish(path, "stopped", "Checkpoint saved")
    jobs.prepare_resume(tmp_path, path)
    expected = (path / "status.json").read_bytes()
    # A CLI or another server resumed the job, but the new worker has not
    # published its PID yet. The original process has just finished cleanup.
    callback = thread.call_args.kwargs
    callback["target"](*callback["args"])
    assert (path / "status.json").read_bytes() == expected
    assert path.name not in local.workers


def test_orphan_check_revalidates_its_attempt_after_taking_lock(tmp_path, monkeypatch):
    path = resumable(tmp_path)
    state = jobs.load(path / "status.json")
    jobs.save(path / "status.json", dict(state, pid=1))

    def resume_before_lock(*args, **kwargs):
        monkeypatch.setattr(jobs, "FileLock", FileLock)
        jobs.finish(path, "stopped", "Checkpoint saved")
        jobs.prepare_resume(tmp_path, path)
        return FileLock(*args, **kwargs)

    monkeypatch.setattr(jobs, "FileLock", resume_before_lock)
    assert jobs.describe(path)["status"] == "running"
    assert jobs.load(path / "status.json")["stage"] == "Validation"


def test_nonfinite_measurement_does_not_break_the_list(tmp_path, browser):
    path = jobs.create(tmp_path, FOUR, "preview", device="cpu")
    report = path / "status.json"
    raw = report.read_bytes().replace(b'"losses": []', b'"losses": [1e400, NaN]')
    report.write_bytes(raw)
    assert browser.get(BASE).json()[0]["unreadable"]
    assert report.read_bytes() == raw


def test_resume_gets_its_own_attempt_in_the_same_clock_tick(tmp_path, monkeypatch):
    path = resumable(tmp_path)
    jobs.finish(path, "stopped", "Done")
    created = jobs.load(path / "status.json")["created"]
    monkeypatch.setattr(jobs, "time", SimpleNamespace(time=lambda: created))
    jobs.prepare_resume(tmp_path, path)
    assert jobs.describe(path)["resumed"] > created
