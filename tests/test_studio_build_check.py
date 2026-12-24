"""Checked builds use the normal worker and local rules, without starting a trainer."""

import hashlib
import json

import pytest
from fastapi import HTTPException, Request
from filelock import FileLock
from pydantic import ValidationError

from selfplay.studio import api, curriculum, design, jobs, tryout, worker

PROSE = (api.EXAMPLES / "lanterns.md").read_text(encoding="utf-8")
EMBEDDED = (api.EXAMPLES / "lanterns-offline.md").read_text(encoding="utf-8")
SOURCE = design.inspect_design(EMBEDDED, api.EXAMPLES).source
CASES = json.dumps(
    {
        "cases": [
            {"name": "Blocked", "actions": [], "expect": {"cells": [[12, 2]]}},
            {"name": "Corner", "actions": [1], "expect": {"cells": [[1, 1]]}},
        ]
    }
)
MOVES = [13, 20, 7, 23]


def request(*, owner=True):
    headers = [(b"host", b"127.0.0.1:8000"), (b"x-selfplay", b"studio")]
    if owner:
        headers.append((b"x-selfplay-user", b"fixture-key"))
    return Request(
        dict(
            type="http",
            method="POST",
            scheme="http",
            path=api.BASE,
            headers=headers,
            client=("127.0.0.1", 9100),
            server=("127.0.0.1", 8000),
            query_string=b"",
        )
    )


class FixturePlan:
    def __init__(self):
        self.payloads = []
        self.signed_in = True

    def control_key(self):
        return "fixture-key" if self.signed_in else None

    def status(self):
        assert self.signed_in
        return dict(active="fixture-account", approval_generation=47)

    def implement(self, connection, instructions, payload, **options):
        assert self.signed_in and connection == "fixture-account"
        assert set(options) == {"cancelled", "approval_generation"}
        self.payloads.append(payload)
        return (SOURCE, CASES, '{"accept":true}')[len(self.payloads) - 1], "fixture-model"


@pytest.fixture
def local(tmp_path, monkeypatch):
    # Call the actual synchronous route handlers directly. No listener or worker process.
    plan = FixturePlan()
    monkeypatch.setattr(design, "ChatGPT", lambda: plan)
    monkeypatch.setattr(jobs.Jobs, "_start", lambda self, path: jobs.describe(path))
    monkeypatch.setattr(worker, "probe", lambda device: None)
    monkeypatch.setattr(worker, "AlphaZeroPipeline", lambda *a, **k: pytest.fail("preview"))
    monkeypatch.setattr(curriculum, "train", lambda *a: pytest.fail("curriculum"))
    monkeypatch.setattr(
        tryout,
        "_child",
        lambda payload: tryout._play(
            design.DesignedGame(payload["source"]), payload["moves"], 24, scan=payload["scan"]
        ),
    )
    routes = {r.name: r.endpoint for r in api.studio_router(tmp_path, account=plan).routes}
    return routes, plan


def submission(**kwargs):
    options = dict(
        markdown=PROSE,
        device="cpu",
        use_chatgpt=True,
        expected_connection="fixture-account",
        pause_after_build=True,
        playtest_moves=MOVES,
        seed=41,
        evaluation_games=17,
    )
    return api.Design(**(options | kwargs))


def prepare(root, local, **options):
    routes, plan = local
    started = routes["create"](submission(**options), request())
    assert started["status"] == "running" and "fixture-account" not in str(started)
    path = root / ".studio" / started["id"]
    assert worker.execute(path) == 0
    plan.signed_in = False
    return path


@pytest.mark.parametrize(
    "profile,minutes,expected",
    [
        ("preview", None, None),
        ("extended", 30, 30),
        ("extended", None, 120),
        ("curriculum", None, None),
    ],
)
def test_choose_training_after_playtest(tmp_path, local, profile, minutes, expected):
    routes, plan = local
    path = prepare(tmp_path, local, profile="extended", max_minutes=45, max_tier="Medium")
    before = jobs.read_status(path)
    for invalid in [
        api.TrainRequest(max_minutes=15),
        api.TrainRequest(profile="preview", max_minutes=5),
    ]:
        with pytest.raises(HTTPException) as conflict:
            routes["train"](path.name, invalid)
        assert conflict.value.status_code == 409
        assert jobs.read_status(path) == before
    for extra in ({"device": "auto"}, {"seed": 1}, {"max_minutes": True}, {"profile": "invalid"}):
        with pytest.raises(ValueError):
            api.TrainRequest(**extra)
    result = routes["train"](path.name, api.TrainRequest(profile=profile, max_minutes=minutes))
    assert result["id"] == path.name and result["status"] == "running"
    row = jobs.read_status(path)
    assert row["profile"] == profile and row["max_minutes"] == expected
    assert row["max_tier"] is None and row["custom_budget"] == (minutes == 30)
    assert row["curriculum"] == (profile != "preview")
    assert row["evaluation_games"] == (32 if profile == "preview" else 500)
    assert row["training_games"] == (120 if profile == "preview" else None)
    for field in ("seed", "device", "search_device", "rules_sha256", "playtest_moves"):
        assert row[field] == before[field]
    assert len(plan.payloads) == 1


@pytest.mark.parametrize("mode,profile", [("agent", "preview"), ("direct", "extended")])
def test_check_then_train_same_id_without_plan(tmp_path, local, monkeypatch, mode, profile):
    routes, plan = local
    path = prepare(tmp_path, local, build_mode=mode, profile=profile)
    ready = routes["status"](path.name)
    brief = routes["list_jobs"](brief=True)[0]
    assert brief["status"] == "ready" and brief["stage"] == "Playtest" and brief["can_train"]
    assert "playtest_moves" not in brief and ready["playtest_moves"] == MOVES
    assert ready["pause_after_build"] and not ready["can_resume"]
    assert not ready["training_steps"] and not ready["games"] and not ready["losses"]
    assert {"design.md", "rules.js", "game.md"} <= set(ready["artifacts"])
    assert "config.json" not in ready["artifacts"]
    assert len(plan.payloads) == (3 if mode == "agent" else 1)
    for payload in plan.payloads:
        assert "playtest_moves" not in payload and json.dumps(MOVES) not in payload
    for secret in ("fixture-account", "fixture-key", "approval_generation"):
        assert secret not in str(ready) and secret not in str(jobs.read_status(path))

    # The controlled trial works from verified source, even without a portable bundle.
    (path / "game.md").unlink()
    trial = routes["play_saved_trial"](path.name, api.SavedTrial(moves=MOVES, scan=True))
    assert trial["moves"] == MOVES and trial["scan"]["rows"]
    assert jobs.read_status(path)["status"] == "ready"
    with pytest.raises(HTTPException) as bad:
        routes["play_saved_trial"](path.name, api.SavedTrial(moves=[12]))
    assert bad.value.status_code == 400
    with pytest.raises(HTTPException):
        routes["resume"](path.name)

    result = routes["train"](path.name)
    assert result["id"] == path.name and result["status"] == "running"
    assert result["train_started"] > ready["created"] and "resumed" not in result
    for key in ("profile", "seed", "device", "search_device", "evaluation_games", "max_minutes"):
        assert result[key] == ready[key]
    jobs.finish(path, "failed", "old builder", attempt=ready["created"])
    with pytest.raises(jobs.BusyError):
        jobs.Jobs(tmp_path, plan).stop(path.name, attempt=ready["created"])
    assert jobs.read_status(path)["status"] == "running"
    assert not (path / "stop").exists()
    with pytest.raises(HTTPException) as duplicate:
        routes["train"](path.name)
    assert duplicate.value.status_code == 409

    # Exercise the local second worker up to the training boundary, never beyond.
    class BoundaryError(Exception):
        pass

    def before_training(*args, **kwargs):
        raise BoundaryError

    monkeypatch.setattr(worker, "implement", lambda *a: pytest.fail("generated twice"))
    monkeypatch.setattr(worker, "AlphaZeroPipeline", before_training)
    monkeypatch.setattr(curriculum, "train", before_training)
    with pytest.raises(BoundaryError):
        worker.Run(path).run()
    training = jobs.read_status(path)
    assert (
        training["stage"] == "Training"
        and training["validation_lengths"] == ready["validation_lengths"]
    )
    if profile == "preview":
        program = jobs.load(path / "config.json")["rules_js"].encode()
        assert program == (path / "rules.js").read_bytes()
        assert hashlib.sha256(program).hexdigest() == ready["rules_sha256"]


@pytest.mark.parametrize("name", ["rules.js", "design.md"])
@pytest.mark.parametrize("change", ["symlink", "edit"])
def test_try_and_train_refuse_changed_build(tmp_path, local, name, change):
    routes, _ = local
    path = prepare(tmp_path, local)
    target = path / name
    if change == "symlink":
        target.rename(tmp_path / name)
        target.symlink_to(tmp_path / name)
    else:
        target.write_bytes(target.read_bytes() + b"\n")
    assert not routes["status"](path.name)["can_train"]
    for route, args in [("train", ()), ("play_saved_trial", (api.SavedTrial(),))]:
        with pytest.raises(HTTPException) as failure:
            routes[route](path.name, *args)
        assert failure.value.status_code == 409
    assert jobs.read_status(path)["status"] == "ready"


def test_recheck_in_training_worker_and_later_stages(tmp_path, local):
    routes, _ = local
    path = prepare(tmp_path, local)
    run = routes["train"](path.name)
    (path / "rules.js").write_bytes(SOURCE.replace("\n", "\r\n").encode())
    with pytest.raises(ValueError, match="missing or changed"):
        design.training_rules(path, run)
    assert worker.execute(path) == 1
    assert jobs.read_status(path)["status"] == "failed"
    assert not (path / "config.json").exists()


def test_exclusive_claim_and_busy_training_slot(tmp_path, local, monkeypatch):
    routes, plan = local
    path = prepare(tmp_path, local)
    other = jobs.create(tmp_path, EMBEDDED, "preview", device="cpu")
    with pytest.raises(HTTPException) as busy:
        routes["train"](path.name)
    assert busy.value.status_code == 409
    jobs.finish(other, "stopped", "test")
    # Simulate another Studio server holding either lock, without threads or delays.
    monkeypatch.setattr(jobs, "FileLock", lambda name, timeout: FileLock(name, timeout=0))
    for lock in (path.parent / "launch.lock", path / "worker.lock"):
        with FileLock(lock, timeout=0), pytest.raises(HTTPException) as error:
            routes["train"](path.name)
        assert error.value.status_code == 409
        assert jobs.read_status(path)["status"] == "ready"

    def try_again_before_spawn(self, claimed):
        assert claimed == path
        with pytest.raises(jobs.BusyError):
            jobs.Jobs(tmp_path, plan).train(path.name)
        return jobs.describe(path)

    monkeypatch.setattr(jobs.Jobs, "_start", try_again_before_spawn)
    assert routes["train"](path.name)["status"] == "running"


def test_consent_json_types_and_ordinary_workflow(tmp_path, local):
    routes, plan = local
    with pytest.raises(HTTPException) as denied:
        routes["create"](submission(), request(owner=False))
    assert denied.value.status_code == 403
    for change in (
        {"pause_after_build": 1},
        {"pause_after_build": "true"},
        {"use_chatgpt": "true"},
        *(
            {"playtest_moves": values}
            for values in (
                None,
                [True],
                [-1],
                [1.5],
                ["1"],
                [2**31],
                [0] * 513,
            )
        ),
    ):
        with pytest.raises(ValidationError):
            submission(**change)
    with pytest.raises(ValidationError):
        api.TrainRequest(use_chatgpt=True)
    for invalid in (
        submission(pause_after_build=False),
        submission(use_chatgpt=False),
        submission(expected_connection="changed"),
        submission(markdown=EMBEDDED),
        submission(markdown="<!-- selfplay: connect4 -->"),
    ):
        with pytest.raises(HTTPException) as bad:
            routes["create"](invalid, request())
        assert bad.value.status_code in {400, 422}
    assert not plan.payloads and not list(jobs.run_folders(tmp_path))
    row = routes["create"](api.Design(markdown=EMBEDDED, device="cpu"), request(owner=False))
    assert "pause_after_build" not in row and "playtest_moves" not in row
    with pytest.raises(HTTPException):
        routes["train"](row["id"])


def test_unavailable_device_keeps_build_ready(tmp_path, local, monkeypatch):
    routes, _ = local
    path = prepare(tmp_path, local)
    reference = (path / "reference.json").read_bytes()
    with monkeypatch.context() as unavailable:
        unavailable.setattr(jobs, "select_device", lambda target: "other")
        with pytest.raises(HTTPException) as error:
            routes["train"](path.name)
        assert error.value.status_code == 409
        assert jobs.read_status(path)["status"] == "ready"
    assert routes["train"](path.name)["status"] == "running"
    assert (path / "reference.json").read_bytes() == reference


def test_default_prose_build_has_no_extra_stop(tmp_path, local, monkeypatch):
    routes, _ = local
    raw = api.Design(markdown=PROSE, device="cpu", use_chatgpt=True)
    job = routes["create"](raw, request())
    assert "pause_after_build" not in job and "playtest_moves" not in job
    path = tmp_path / ".studio" / job["id"]

    def stop_here(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(worker, "AlphaZeroPipeline", stop_here)
    assert worker.execute(path) == 130
    assert jobs.read_status(path)["stage"] == "Training"
    assert "train_started" not in jobs.read_status(path)
