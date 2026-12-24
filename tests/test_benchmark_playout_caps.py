"""Small CPU checks for the paired playout-cap experiment."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selfplay.config import ExperimentConfig, MCTSConfig, ModelConfig
from selfplay.search.batch import Move


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_playout_caps

    return benchmark_playout_caps


def test_only_full_turns_become_targets_and_search_settings_are_restored(bench):
    original = MCTSConfig(simulations=10)
    tree = SimpleNamespace(config=original)

    def fake_steps():
        for i in range(4):
            assert tree.config is original
            yield Move(tree, i, 0.75 if i < 2 else 0.0, True)
        return SimpleNamespace(examples=list("abcd"))

    choices = iter([0.24, 0.25, 0.9, 0.0])
    stream = bench.capped_game(fake_steps(), SimpleNamespace(random=choices.__next__), 2, 0.25)
    reply = None
    for budget, temperature, noise in (
        (10, 0.75, True),
        (2, 0.0, False),
        (2, 0.0, False),
        (10, 0.0, True),
    ):
        request = stream.send(reply)
        assert request.tree.config.simulations == budget
        assert request.temperature == temperature
        assert request.noise == noise
        reply = SimpleNamespace(visit_counts=np.array([budget - 1]))
    with pytest.raises(StopIteration) as done:
        stream.send(reply)
    assert done.value.value.examples == ["a", "d"]
    assert tree.config is original


def test_bad_cap_fails_and_restores_settings(bench):
    tree = SimpleNamespace(config=MCTSConfig(simulations=10))

    def fake_steps():
        yield Move(tree, None, 1.0, True)

    stream = bench.capped_game(fake_steps(), np.random.default_rng(1), 2, 0)
    assert next(stream).tree.config.simulations == 2
    with pytest.raises(RuntimeError, match="visits"):
        stream.send(SimpleNamespace(visit_counts=np.array([9])))
    assert tree.config.simulations == 10


def test_symmetric_match_has_equal_points_and_correct_replayed_outcomes(bench, tmp_path):
    cfg = ExperimentConfig(game="tictactoe")
    cfg.model = ModelConfig(
        channels=4, residual_blocks=1, value_hidden_size=8, policy_hidden_size=8
    )
    cfg.logging.tensorboard = False
    cfg.self_play.inference_batch_size = 4
    pipe = bench.learner(asdict(cfg), 27, tmp_path, "cpu")
    game = pipe.game
    lines = bench.openings(game, 4, 2, 12)
    try:
        pairs = bench.match({"caps": pipe, "full": pipe}, lines, 8, 77)
    finally:
        pipe.logger.close()
    assert len({tuple(p["opening"]) for p in pairs}) == 4
    for pair in pairs:
        assert pair["first"]["actions"] == pair["second"]["actions"]
        for side, key in enumerate(("first", "second")):
            state = game.initial_state()
            assert pair[key]["actions"][:2] == pair["opening"]
            for action in pair[key]["actions"]:
                state = game.next_state(state, action)
            assert game.is_terminal(state)
            assert pair[key]["value"] == game.terminal_value(state, side)
    assert bench.score(pairs)["score"] == 0.5


def test_time_ratio_is_separate_from_game_throughput(bench):
    def row(arm, games, seconds):
        return dict(
            arm=arm,
            games=games,
            moves=100,
            targets=50,
            updates=5,
            simulations=500,
            unique=200,
            empty=0,
            truncated=0,
            selfplay_s=seconds - 1,
            learner_s=1,
            total_s=seconds,
        )

    records = {7: [dict(first={"value": 1}, second={"value": -1})]}
    result = bench.summary([row("full", 8, 10), row("caps", 16, 8)], records)
    assert result["speedup"] == 1.25
    assert result["games_per_second_ratio"] == 2.5
    # Resampling the two seats independently would give spurious uncertainty.
    assert result["opening_ci95"] == [0.5, 0.5]


def test_live_actor_keeps_only_full_moves_and_restores_production_settings(
    bench, tmp_path, monkeypatch
):
    """Exercise the continuous actor's incremental searches without spawning a GPU worker."""
    import benchmark_live_playout_caps as live

    cfg = ExperimentConfig(game="othello")
    cfg.model = ModelConfig(
        channels=4, residual_blocks=1, value_hidden_size=8, policy_hidden_size=8
    )
    cfg.logging.tensorboard = False
    cfg.self_play.inference_batch_size = 4
    cfg.mcts.simulations = 10
    pipe = bench.learner(asdict(cfg), 27, tmp_path, "cpu")
    evaluator, _ = bench.snapshot(pipe)
    original_steps = live.continuous.AlphaZeroPipeline.self_play_steps
    original_search = live.continuous.ActorSearch

    def play():
        games = {}
        selected = [0] * 4
        caps = set()
        queue = live.continuous.ActorSearch(evaluator, 4)
        for i in range(4):
            stream = pipe.self_play_steps(
                1, i, evaluator, bench.ReplayCaptureConfig(False, False, 0), i, pipe.game
            )
            games[i] = stream
            queue.add(i, next(stream))
        for _ in range(1000):
            if not games:
                break
            for i, (move, reply) in queue.advance(8).items():
                budget = move.tree.config.simulations
                caps.add(budget)
                assert budget == (10 if move.noise else 2)
                assert reply.visit_counts.sum() == budget - 1
                selected[i] += int(move.noise)
                try:
                    queue.add(i, games[i].send(reply))
                except StopIteration as done:
                    assert len(done.value.examples) == selected[i]
                    assert 0 < selected[i] < done.value.move_count
                    del games[i]
        assert not games
        assert caps == {2, 10}

    monkeypatch.setattr(live.continuous, "_continuous_actor_main", play)
    try:
        with live.torch.inference_mode():
            live.actor(probability=0.5)
    finally:
        pipe.logger.close()
    assert live.continuous.AlphaZeroPipeline.self_play_steps is original_steps
    assert live.continuous.ActorSearch is original_search
    assert pipe.config.mcts.simulations == 10


def test_promotion_credit_counts_choices_before_filtering(bench, monkeypatch):
    import benchmark_curriculum_caps as trial
    import benchmark_live_playout_caps as live

    results = []
    queue = SimpleNamespace(put=results.append)
    cls = live.continuous.AlphaZeroPipeline
    harness = SimpleNamespace(config=ExperimentConfig())
    harness.config.mcts.simulations = 10

    def fake_steps(self, iteration, game_index, evaluator, replay_config, game_seed, game):
        tree = SimpleNamespace(config=self.config.mcts)
        masks = [[1, 0], [1, 1], [1, 1], [1, 1]]
        for _ in masks:
            yield Move(tree, None, 1.0, True)
        return SimpleNamespace(examples=[SimpleNamespace(action_mask=np.array(m)) for m in masks])

    def deliver(config, control, result_queue, actor_id):
        stream = cls.self_play_steps(harness, 1, 19, None, None, 7, None)
        reply = None
        for _ in range(4):
            request = stream.send(reply)
            reply = SimpleNamespace(visit_counts=np.array([request.tree.config.simulations - 1]))
        with pytest.raises(StopIteration) as done:
            stream.send(reply)
        result_queue.put(dict(game_index=19, examples=done.value.value.examples, move_count=4))

    monkeypatch.setattr(cls, "self_play_steps", fake_steps)
    monkeypatch.setattr(live.continuous, "_continuous_actor_main", deliver)
    for probability in (0.0, 1.0):
        live.actor(None, None, queue, 0, probability=probability, record_choices=True)
    assert [len(row["examples"]) for row in results] == [0, 4]
    assert [row["choices_before_filter"] for row in results] == [3, 3]
    assert trial.choice_metrics(results, cap=2) == {
        "credited_decisions_since_last_step": 4,
        "selfplay_moves_before_filter": 8,
        "selfplay_empty_targets": 1,
    }
