"""Failure paths for spawned actors, without launching a process or using a GPU."""

import queue
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from selfplay.studio.devices import failure_message
from selfplay.training import continuous


@pytest.mark.parametrize(
    "cause", [RuntimeError("HIP out of memory"), torch.OutOfMemoryError("CUDA allocator failed")]
)
def test_actor_error_reaches_studio_even_when_exit_beats_queue(monkeypatch, cause):
    monkeypatch.setattr(continuous, "watch_learner", lambda: None)
    monkeypatch.setattr(continuous, "_worker_config", Mock(side_effect=cause))
    control = {}
    results = queue.Queue()
    with pytest.raises(RuntimeError):
        continuous._continuous_actor_main({}, control, results, 0)
    learner = object.__new__(continuous.ContinuousAlphaZeroPipeline)
    learner.replay_buffer = []
    with pytest.raises(RuntimeError) as exited:
        learner._wait_for_training_readiness(
            results,
            [SimpleNamespace(exitcode=1)],
            next_game_id=0,
            warmup_examples=1,
            minimum_training_steps=1,
            actor_control=control,
        )
    with pytest.raises(RuntimeError) as drained:
        learner._drain_actor_results(results, next_game_id=0)
    assert str(exited.value) == str(drained.value)
    message = failure_message(exited.value)
    assert "Insufficient memory" in message and str(cause) in message


def test_native_crash_still_has_exit_code():
    learner = object.__new__(continuous.ContinuousAlphaZeroPipeline)
    with pytest.raises(RuntimeError, match="exited with code 7"):
        learner._ensure_processes_alive([SimpleNamespace(exitcode=7)], "self-play actor", {})


def test_failed_spawn_keeps_startup_error():
    process = continuous.mp.get_context("spawn").Process()
    with pytest.raises(OSError, match="start failed"):
        try:
            raise OSError("start failed")
        finally:
            continuous._stop_worker(process)
            continuous._stop_worker(None)


def test_started_worker_still_gets_grace_then_termination():
    worker = Mock(pid=124)
    worker.is_alive.return_value = True
    continuous._stop_worker(worker)
    assert worker.join.call_args_list == [call(timeout=2.0), call(timeout=2.0)]
    worker.terminate.assert_called_once_with()
