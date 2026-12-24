"""The optional preview process has one owner and receives no draft before launch."""

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from selfplay.studio import jobs, standby
from selfplay.studio.api import create_studio_app


@pytest.fixture
def child(monkeypatch):
    process = Mock(stdout=io.BytesIO(b"+"), stdin=MagicMock())
    process.poll.return_value = None
    process.stdin.__enter__.return_value = process.stdin
    process.stdin.write.return_value = 33
    monkeypatch.setattr(standby.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(standby.threading, "Timer", Mock())
    return process


def complete(local, **changes):
    path = local.root / ".studio" / ("a" * 32)
    path.mkdir(parents=True)
    state = dict(
        id=path.name,
        title="Example",
        created=1,
        losses=[],
        status="completed",
        method="embedded",
        profile="preview",
    )
    state.update(changes)
    jobs.save(path / "status.json", state)
    worker = SimpleNamespace(wait=lambda: None, returncode=0)
    local.workers[path.name] = worker
    local._wait(path, worker, 1)


def test_handoff_is_one_shot_and_expiry_cannot_kill_claimed_worker(child, tmp_path, monkeypatch):
    monkeypatch.setenv("SELFPLAY_WARM_PREVIEWS", "1")
    local = jobs.Jobs(tmp_path)
    complete(local)
    idle = local._standby
    assert idle.ready and not local.workers
    child.stdin.write.assert_not_called()
    job = "b" * 32
    assert local._spawn(tmp_path / job, dict(profile="preview", method="builtin")) is child
    child.stdin.write.assert_called_once_with(job.encode() + b"\n")
    idle.take()
    local.close()
    child.kill.assert_not_called()


@pytest.mark.parametrize("reason", ["expiry", "shutdown", "broken", "early", "prose"])
def test_failed_or_unclaimed_handoff_reaps_idle_worker(reason, child, tmp_path, monkeypatch):
    monkeypatch.setenv("SELFPLAY_WARM_PREVIEWS", "1")
    local = jobs.Jobs(tmp_path)
    complete(local)
    idle = local._standby
    if reason == "expiry":
        idle.take()
    elif reason == "shutdown":
        local.close()
    else:
        if reason == "early":
            idle.ready = False
        elif reason == "broken":
            child.stdin.write.side_effect = BrokenPipeError
        path = tmp_path / ("b" * 32)
        path.mkdir()
        standby.subprocess.Popen.return_value = fresh = Mock()
        method = "chatgpt" if reason == "prose" else "embedded"
        assert local._spawn(path, dict(profile="preview", method=method)) is fresh
    child.kill.assert_called_once()
    child.wait.assert_called_once()
    assert idle.take("c" * 32) is None


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"profile": "extended"},
        {"method": "chatgpt"},
        {"retest_of": "x"},
        {"status": "failed"},
    ],
)
def test_requires_opt_in_and_successful_offline_preview(change, child, tmp_path, monkeypatch):
    monkeypatch.setenv("SELFPLAY_WARM_PREVIEWS", "0" if change is None else "1")
    complete(jobs.Jobs(tmp_path), **(change or {}))
    standby.subprocess.Popen.assert_not_called()


def test_timer_failure_reaps_unowned_process(tmp_path, child, monkeypatch):
    monkeypatch.setenv("SELFPLAY_WARM_PREVIEWS", "1")
    standby.threading.Timer.return_value.start.side_effect = RuntimeError()
    local = jobs.Jobs(tmp_path)
    complete(local)
    assert local._standby is None
    child.kill.assert_called_once()
    child.wait.assert_called_once()


def test_server_shutdown_closes_standby(tmp_path, monkeypatch):
    close = Mock()
    monkeypatch.setattr(jobs.Jobs, "close", close)
    app = create_studio_app(tmp_path)

    async def serve():
        async with app.router.lifespan_context(app):
            close.assert_not_called()

    asyncio.run(serve())
    close.assert_called_once()


@pytest.mark.parametrize(
    ("default", "desired", "spawn"),
    [("0", True, True), ("1", False, False), ("0", None, False), ("1", None, True)],
)
def test_request_can_override_automatic_previews(
    default, desired, spawn, child, tmp_path, monkeypatch
):
    monkeypatch.setenv("SELFPLAY_WARM_PREVIEWS", default)
    local = jobs.Jobs(tmp_path)
    complete(local, warm_next=desired)
    assert bool(local._standby) is spawn
    local.close()
