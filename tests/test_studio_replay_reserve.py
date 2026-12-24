"""Training should spend replay gradually, including when a single game fills a batch."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from selfplay.config import ExperimentConfig
from selfplay.config.tiers import TIER_SPECS, replay_capacity
from selfplay.core.types import TrainingExample
from selfplay.training.buffer import ReplayBuffer, ReplayGame, ReplayReserve
from selfplay.training.continuous import ContinuousAlphaZeroPipeline


def setup(tier, length, limit):
    t = TIER_SPECS[tier]
    config = ExperimentConfig()
    config.self_play.games_per_iteration = t.games_per_iteration
    config.self_play.max_moves_per_game = limit
    config.self_play.replay_buffer_size = replay_capacity(t, length)
    config.training.batch_size = t.batch_size
    config.training.max_replay_passes_per_game = 16
    config.training.replay_sampling_strategy = "outcome_weighted"
    pipe = object.__new__(ContinuousAlphaZeroPipeline)
    pipe.config = config
    pipe.replay_buffer = ReplayBuffer(config.self_play.replay_buffer_size, 16)
    pipe.replay_reserve = ReplayReserve.for_iteration(config, t.replay_window_iterations)
    return pipe


def add(buffer, length, kind="draw"):
    key = buffer.next_game_id()
    x = TrainingExample(
        np.zeros((1, 1, 1), np.float32),
        np.ones(1, np.float32),
        float(kind == "decisive"),
        0,
        np.ones(1, np.float32),
        {"game_id": key, "outcome_kind": kind},
    )
    buffer.extend_games([ReplayGame(key, 0, 0, length, length, kind, (x,) * length)])


def test_one_long_draw_cannot_drain_the_learner_even_after_resume():
    pipe = setup("Small", 70.33, 175)
    assert pipe.replay_buffer.capacity == 27008
    assert pipe.replay_reserve.games == 16
    add(pipe.replay_buffer, 134)
    assert pipe.replay_buffer.remaining_sample_budget() == 2144
    assert pipe._available_training_steps() == 0
    for _ in range(16):
        add(pipe.replay_buffer, 134)
    available = pipe._available_training_steps()
    assert available > 0
    rng = np.random.default_rng(42)
    b = pipe.replay_buffer
    for _ in range(available):
        batch = b.sample_batch(128, rng, torch.device("cpu"))
        assert batch.game_count > 1
    assert b.remaining_sample_budget() == 17 * 134 * 16 - available * 128
    saved = b.state_dict()
    resumed = setup("Small", 70.33, 175)
    resumed.replay_buffer.load_state_dict(saved)
    assert resumed._available_training_steps() == pipe._available_training_steps()
    assert resumed.replay_buffer.remaining_sample_budget() == b.remaining_sample_budget()


def test_exhausted_or_excluded_games_do_not_satisfy_readiness():
    pipe = setup("Nano", 9, 20)
    pipe.config.training.replay_draw_sampling_weight = 0
    for _ in range(30):
        add(pipe.replay_buffer, 9)
    add(pipe.replay_buffer, 9, "decisive")
    assert pipe._available_training_steps() == 0
    for _ in range(10):
        add(pipe.replay_buffer, 9, "decisive")
    assert pipe._available_training_steps() > 0
    pipe.replay_reserve = None
    assert pipe._available_training_steps() == 11 * 9 * 16 // 64


@pytest.mark.parametrize(
    "tier,length,limit,actual",
    [
        ("Nano", 1, 512, 1),  # short custom game, loose move limit
        ("Nano", 1, 512, 512),  # same design reaches its limit
        ("Nano", 8.5, 20, 9),
        ("Small", 20, 50, 23),
        ("Medium", 60, 150, 60),
        ("Large", 105, 265, 150),
        ("XLarge", 140, 350, 240),
    ],
)
def test_reserve_progresses_and_carries_real_budgets_across_batches(tier, length, limit, actual):
    pipe = setup(tier, length, limit)
    b = pipe.replay_buffer
    batch = pipe.config.training.batch_size
    reserve = pipe.replay_reserve
    assert reserve and reserve.games > 0
    for _ in range(b.capacity // actual):
        add(b, actual)
        if pipe._available_training_steps() > 0:
            break
    assert pipe._available_training_steps() > 0
    available = pipe._available_training_steps()
    start = b.remaining_sample_budget()
    rng = np.random.default_rng(9)
    for _ in range(available):
        assert b.game_count() > reserve.games
        b.sample_examples(batch, rng)
    assert b.remaining_sample_budget() == start - batch * available
    assert b.remaining_sample_budget() >= reserve.games * reserve.draws_per_game
    assert b.game_count() >= reserve.games
    assert b.game_count() <= math.floor(b.capacity / actual)
