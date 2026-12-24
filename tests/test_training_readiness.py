"""Simulate slow game arrivals against a deterministic monotonic clock."""

import queue
from types import SimpleNamespace

import numpy as np
import pytest

from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.core.types import TrainingExample
from selfplay.models import BoardGameNetwork
from selfplay.training import continuous
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.checkpoints import load_checkpoint_payload, save_checkpoint
from selfplay.training.continuous import ContinuousAlphaZeroPipeline


def config(tmp_path):
    cfg = ExperimentConfig(game="connect4", experiment_name="ready")
    cfg.model = ModelConfig(channels=8, residual_blocks=2, value_hidden_size=16)
    cfg.training.mode = "continuous"
    cfg.training.iterations = 10
    cfg.training.device = cfg.self_play.device = cfg.evaluation.device = "cpu"
    cfg.training.wall_clock_limit_minutes = 1.0 / 60
    cfg.training.max_replay_passes_per_game = 1
    cfg.training.replay_warmup_examples = 1
    cfg.training.steps_per_epoch = cfg.training.epochs_per_iteration = 1
    cfg.training.batch_size = 1
    cfg.training.checkpoint_every = 100
    cfg.logging.root_dir = str(tmp_path / "runs")
    cfg.logging.checkpoint_dir = str(tmp_path / "saved")
    cfg.logging.tensorboard = False
    cfg.self_play.workers = 1
    cfg.evaluation.enabled = False
    return cfg


def example():
    return TrainingExample(
        np.zeros((5, 6, 7), dtype=np.float32),
        np.arange(1, 8, dtype=np.float32) / 28,
        1.0,
        0,
        np.ones(7, dtype=np.float32),
    )


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=10.0, games=0, started=0)

    class Results(queue.Queue):
        def get(self, block=True, timeout=None):
            if block and self.empty():
                state.now += timeout
            return super().get(block=False)

    def start():
        state.started += 1
        actor.pid = state.started
        for _ in range(state.games):
            games.put(
                dict(
                    examples=[example()],
                    policy_version=0,
                    completed_at=1.0,
                    move_count=1,
                    value_for_player_zero=1.0,
                    policy_entropies=[0.0],
                    truncated=False,
                )
            )

    def manager(_ctx):
        state.now += 0.125
        return SimpleNamespace(dict=dict, shutdown=lambda: None)

    games = Results()
    queues = iter((games, Results()))
    actor = SimpleNamespace(
        start=start, join=lambda timeout: None, is_alive=lambda: False, exitcode=None, pid=None
    )
    ctx = SimpleNamespace(Queue=lambda maxsize: next(queues), Process=lambda **kwargs: actor)
    monkeypatch.setattr(continuous, "start_control_manager", manager)
    monkeypatch.setattr(continuous, "mp", SimpleNamespace(get_context=lambda _: ctx))
    monkeypatch.setattr(continuous, "time", SimpleNamespace(perf_counter=lambda: state.now))
    return state


def test_orphaned_worker_exits_even_when_its_main_thread_is_blocked(monkeypatch):
    from threading import Event

    from selfplay.utils import worker_lifetime

    waiting, disconnected, exited = Event(), Event(), Event()

    def join():
        waiting.set()
        disconnected.wait()

    parent = SimpleNamespace(join=join)
    monkeypatch.setattr(worker_lifetime, "mp", SimpleNamespace(parent_process=lambda: parent))
    worker_lifetime.watch_learner(on_exit=lambda code: exited.set())
    assert waiting.wait(2)
    assert not exited.is_set()
    disconnected.set()
    assert exited.wait(2)


def test_setup_can_consume_whole_chunk_without_starting_actors(clock, tmp_path):
    learner = ContinuousAlphaZeroPipeline(config(tmp_path))
    learner.chunk_start_counter = clock.now - 0.95
    result = learner.run()
    assert result["latest_iteration"] == clock.started == 0
    assert result["stop_reason"] == "wall_clock_limit"
    assert load_checkpoint_payload(result["checkpoint"])["iteration"] == 0


def test_readiness_wait_stops_on_budget_and_preserves_partial_replay(clock, tmp_path):
    clock.games = 1
    cfg = config(tmp_path)
    cfg.training.replay_warmup_examples = 2
    learner = ContinuousAlphaZeroPipeline(cfg)
    learner.chunk_start_counter = clock.now
    result = learner.run()
    assert clock.now == 11.0
    assert result["latest_iteration"] == 0
    saved = load_checkpoint_payload(result["checkpoint"])
    assert saved["iteration"] == 0
    assert saved["replay_buffer_state"]["next_game_id"] == 2


def test_wait_after_last_successful_step_keeps_optimizer_and_iteration(clock, tmp_path):
    clock.games = 1
    learner = ContinuousAlphaZeroPipeline(config(tmp_path))
    learner.chunk_start_counter = clock.now
    result = learner.run()
    assert result["latest_iteration"] == 1
    assert result["stop_reason"] == "wall_clock_limit"
    saved = load_checkpoint_payload(result["checkpoint"])
    assert saved["iteration"] == 1
    assert saved["optimizer_state_dict"]["state"]
    assert saved["metadata"]["training_metrics"]["training_steps"] == 1
    assert clock.now == 11.0


def test_transfer_keeps_game_ids_and_remaining_draws_distinct(clock, tmp_path):
    clock.games = 1
    cfg = config(tmp_path)
    cfg.training.replay_warmup_examples = 2
    cfg.training.max_replay_passes_per_game = 8
    cfg.training.iterations = 1
    old = config(tmp_path)
    old.model.residual_blocks = 1
    replay = ReplayBuffer(64, max_replay_passes_per_game=8)
    replay.extend([example()])
    replay.sample_examples(2, np.random.default_rng(42))
    path = tmp_path / "transfer.pt"
    previous = BoardGameNetwork((5, 6, 7), 7, old.model)
    save_checkpoint(path, previous, old, iteration=99, replay_buffer=replay)
    learner = ContinuousAlphaZeroPipeline(cfg)
    learner.chunk_start_counter = clock.now
    result = learner.run(transfer_checkpoint=path)
    assert [g.game_id for g in learner.replay_buffer.games()] == [1, 2]
    assert learner.replay_buffer.remaining_sample_budget() == 6 + 8 - 1
    assert (
        load_checkpoint_payload(result["checkpoint"])["metadata"]["continuous"]["next_game_id"] == 3
    )


def test_default_warmup_must_fit_without_reducing_training_work(tmp_path):
    cfg = config(tmp_path)
    cfg.training.replay_warmup_examples = 0
    cfg.training.batch_size = 128
    cfg.training.steps_per_epoch = 89
    cfg.training.max_replay_passes_per_game = 8
    cfg.self_play.replay_buffer_size = 9088
    learner = ContinuousAlphaZeroPipeline(cfg)
    try:
        assert learner._replay_warmup_examples() == 1424
        assert learner._configured_training_steps() == 89
        cfg.training.replay_warmup_examples = 128
        assert learner._replay_warmup_examples() == 128
        cfg.training.replay_warmup_examples = 9089
        with pytest.raises(ValueError, match="warmup"):
            learner._validate_continuous_configuration()
        cfg.training.replay_warmup_examples = 128
        cfg.training.replay_sampling_strategy = "outcome_weighted"
        cfg.training.replay_decisive_sampling_weight = 0
        cfg.training.replay_draw_sampling_weight = 0
        cfg.training.replay_truncated_sampling_weight = 0
        with pytest.raises(ValueError, match="positive"):
            learner._validate_continuous_configuration()
    finally:
        learner.logger.close()


def test_standalone_smoke_budget_still_completes_first_step(clock, tmp_path):
    clock.games = 1
    cfg = config(tmp_path)
    cfg.training.wall_clock_limit_minutes = 1e-6
    learner = ContinuousAlphaZeroPipeline(cfg)

    def spend_budget(*_args):
        clock.now += 0.1

    learner.on_iteration = spend_budget
    result = learner.run()
    assert result["latest_iteration"] == 1
    assert result["stop_reason"] == "wall_clock_limit"
    assert load_checkpoint_payload(result["checkpoint"])["iteration"] == 1


def test_stop_during_warmup_saves_early_games_before_leaving(clock, tmp_path):
    cfg = config(tmp_path)
    cfg.training.replay_warmup_examples = 4
    cfg.training.wall_clock_limit_minutes = 60.0
    learner = ContinuousAlphaZeroPipeline(cfg)
    clock.games = 1
    learner.stop_requested = lambda: clock.now >= 10.25
    collected = []
    learner.on_collection_end = lambda count, idle: collected.append((count, idle))
    result = learner.run()
    assert result["stop_reason"] == "requested_stop"
    assert result["latest_iteration"] == 0
    assert collected == [(1, 0.25)]
    saved = load_checkpoint_payload(result["checkpoint"])
    assert saved["iteration"] == 0
    assert saved["replay_buffer_state"]["next_game_id"] == 2
