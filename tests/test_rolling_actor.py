"""Exercise rolling actors with local queues and deterministic CPU policies."""

from collections import Counter
from queue import Queue

import numpy as np
import torch

from selfplay.config import ExperimentConfig
from selfplay.games import create_game
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import serial
from selfplay.training import continuous
from selfplay.training.buffer import ReplayBuffer


class Policy(torch.nn.Module):
    def __init__(self, version):
        super().__init__()
        self.version = version
        self.logits = torch.linspace(-1, 1, 7).roll(version)

    def forward(self, inputs):
        return self.logits.expand(len(inputs), -1), inputs[:, 4, 0, 0]


def learner(monkeypatch):
    class Source:
        def frozen_snapshot(self, device):
            return Policy(self.version).to(device)

    def load(path, source, *, map_location):
        source.version = int(path)

    monkeypatch.setattr(continuous, "load_checkpoint", load)
    pipeline = object.__new__(continuous.ContinuousAlphaZeroPipeline)
    pipeline.game = create_game("connect4")
    pipeline.model = Source()
    pipeline.config = ExperimentConfig(game="connect4", seed=7)
    pipeline.config.mcts.simulations = 24
    pipeline.config.self_play.max_moves_per_game = 24
    pipeline.self_play_device = torch.device("cpu")
    pipeline.replay_buffer = ReplayBuffer(1024, max_replay_passes_per_game=8)
    return pipeline


def publication(version):
    return dict(
        policy_version=version, policy_iteration=16 * version, policy_checkpoint=str(version)
    )


def test_actor_respects_slot_seeds_frozen_snapshots_and_completed_game_ids(monkeypatch):
    pipeline = learner(monkeypatch)
    control = publication(0)
    observed = {}

    def record(number, move, result):
        version = move.tree.evaluator.model.version
        assert observed.setdefault(number, version) == version

    class Results(Queue):
        def put(self, result):
            super().put(result)
            if self.qsize() == 1:
                control.update(publication(1))
            if self.qsize() >= 10:
                control["stop"] = True

    results = Results()
    continuous._batched_actor(pipeline, control, results, 3, 4, record)
    completed, _, next_id = pipeline._drain_actor_results(results, next_game_id=11)
    assert observed and len(completed) >= 10
    counts_by_backend = pipeline._summarize_actor_results(completed)
    assert counts_by_backend["games_finished_pytorch"] == len(completed)
    assert {row["policy_version"] for row in completed} == {0, 1}
    assert pipeline.replay_buffer.next_game_id() == next_id == 11 + len(completed)
    assert pipeline.replay_buffer.remaining_sample_budget() == 8 * sum(
        row["move_count"] for row in completed
    )
    counts = Counter()
    for game_id, row in enumerate(completed, 11):
        slot = row["actor_id"]
        assert 3 <= slot < 7
        index = slot * 1_000_000 + counts[slot]
        counts[slot] += 1
        assert row["game_index"] == index
        version = row["policy_version"]
        iteration = row["source_iteration"]
        assert iteration == 16 * version
        evaluator = TorchPolicyValueEvaluator(
            pipeline.game, Policy(version), pipeline.self_play_device
        )
        expected = serial(
            pipeline.self_play_steps(
                iteration,
                index,
                evaluator,
                continuous.ReplayCaptureConfig(False, False, 0),
                pipeline._self_play_seed(iteration, index),
                pipeline.game,
            )
        )
        assert row["value_for_player_zero"] == expected.value_for_player_zero
        assert row["assigned_game_id"] == game_id
        for sample, reference in zip(row["examples"], expected.examples, strict=True):
            assert sample.metadata["game_id"] == game_id
            assert sample.metadata["policy_version"] == version
            assert sample.metadata["self_play_iteration"] == iteration
            assert sample.metadata["game_index"] == index
            np.testing.assert_array_equal(sample.state_tensor, reference.state_tensor)
            np.testing.assert_array_equal(sample.policy_target, reference.policy_target)


def test_stop_mid_search_discards_partial_games(monkeypatch):
    pipeline = learner(monkeypatch)
    pipeline.config.mcts.simulations = 192
    control = publication(0)
    calls = []
    forward = Policy.forward

    def stop(model, inputs):
        control["stop"] = True
        calls.append(len(inputs))
        return forward(model, inputs)

    monkeypatch.setattr(Policy, "forward", stop)
    results = Queue()
    continuous._batched_actor(pipeline, control, results, 0, 4, None)
    assert 1 <= len(calls) <= 8
    assert pipeline._drain_actor_results(results, next_game_id=19) == ([], 0.0, 19)
    assert len(pipeline.replay_buffer) == 0


def test_only_accepted_slot_seeds_advance_after_same_iteration_restart(monkeypatch, tmp_path):
    pipeline = learner(monkeypatch)
    control = publication(2)

    class Results(Queue):
        def put(self, result):
            super().put(result)
            control["stop"] = True

    # End the chunk just after the learner accepts one game, with other games
    # either unfinished or waiting in the input queue.
    finished = Results()
    continuous._batched_actor(pipeline, control, finished, 2, 4, None)
    accepted = Queue()
    row = finished.get_nowait()
    accepted.put(row)
    _, _, next_id = pipeline._drain_actor_results(accepted, next_game_id=41)
    metadata = pipeline._continuous_state(
        next_game_id=next_id, policy_version=2, latest_evaluated_iteration=0
    )
    path = tmp_path / "accepted.pt"
    torch.save(metadata, path)
    state = torch.load(path, map_location="cpu", weights_only=True)

    # Legacy checkpoints can recover cursors from retained examples. New
    # checkpoints preserve the cursor even after those examples are evicted.
    offsets = {row["actor_id"]: 1}
    assert continuous._resume_slots({}, pipeline.replay_buffer, 32) == offsets
    assert continuous._resume_slots(state, ReplayBuffer(1), 32) == offsets
    assert not continuous._resume_slots(state, pipeline.replay_buffer, 33)

    resumed = learner(monkeypatch)
    resumed.replay_buffer.load_state_dict(pipeline.replay_buffer.state_dict())
    started = []
    seed = resumed._self_play_seed

    def observe(iteration, index):
        started.append((iteration, index))
        return seed(iteration, index)

    monkeypatch.setattr(resumed, "_self_play_seed", observe)
    control = dict(publication(2), slot_offsets=offsets)
    q = Results()
    continuous._batched_actor(resumed, control, q, 2, 4, None)
    assert started[:4] == [(32, i * 1_000_000 + offsets.get(i, 0)) for i in range(2, 6)]
    assert (32, row["game_index"]) not in started
    rows, _, cursor = resumed._drain_actor_results(q, next_game_id=state["next_game_id"])
    assert rows[0]["assigned_game_id"] == 42
    assert cursor == resumed.replay_buffer.next_game_id() == 42 + len(rows)


def test_metal_lookahead_preserves_observers_slots_boundaries_and_game_order(monkeypatch):
    # The inert MPS descriptor selects the test backend. All computations are CPU.
    from selfplay.search import metal

    def execute(overlap, stop_in_pair=False):
        monkeypatch.setenv("SELFPLAY_OVERLAP", str(int(overlap)))
        pipeline = learner(monkeypatch)
        pipeline.self_play_device = torch.device("mps")
        trace, paired, intervals = [], [], []
        calls = 0

        class Published(dict):
            def get(self, key, default=None):
                nonlocal calls
                if key == "stop":
                    intervals.append(calls)
                    calls = 0
                return super().get(key, default)

        control = Published(publication(0))

        class Backend:
            during = None

            def __init__(self, model, width, shape, *, observations=None):
                self.policy = model

            def predict(self, arrays):
                nonlocal calls
                calls += 1
                if self.during is not None:
                    paired.append(self.policy.version)
                    self.during()
                    if stop_in_pair:
                        control["stop"] = True
                rows, scores = self.policy(torch.from_numpy(np.stack(arrays)))
                return torch.cat((rows, scores[:, None]), 1).numpy()

        monkeypatch.setattr(metal.MetalPolicy, "prepare", Backend)

        class Results:
            count = 0

            def put(self, result):
                self.count += 1
                if self.count % 3 == 0:
                    control.update(publication(self.count // 3))
                if self.count >= 20:
                    control["stop"] = True
                trace.append(
                    (
                        result["game_index"],
                        result["source_iteration"],
                        result["policy_version"],
                        result["value_for_player_zero"],
                    )
                )
                for example in result["examples"]:
                    trace.append((example.policy_target.tobytes(), example.state_tensor.tobytes()))

        def observe(index, move, result):
            trace.append(
                (
                    index,
                    move.tree.evaluator.model.version,
                    result.action,
                    result.visit_counts.tobytes(),
                    tuple(result.action_values.items()),
                )
            )

        continuous._batched_actor(pipeline, control, Results(), 0, 6, observe)
        assert max(intervals) <= 8
        assert bool(paired) == overlap
        return trace

    expected = execute(False)
    assert execute(True) == expected
    stopped = execute(True, True)
    assert stopped == expected[: len(stopped)] and len(stopped) < len(expected)


def test_progressive_search_freezes_depth_and_leaves_evaluation_unchanged(monkeypatch):
    pipeline = learner(monkeypatch)
    pipeline.config.mcts.simulations = 160
    control = publication(0)
    control["search_options"] = {"early_start": 100.0}
    elapsed = [0]
    monkeypatch.setattr(continuous.time, "monotonic", lambda: 100.0 + elapsed[0])
    assert continuous._policy_simulations(None) is None
    for t, depth in [(71.9, 32), (72, 64), (143.9, 64), (144, None)]:
        elapsed[0] = t
        assert continuous._policy_simulations(100.0) == depth
    elapsed[0] = 0
    visits = []

    def observe(index, move, result):
        visits.append(int(result.visit_counts.sum()))
        elapsed[0] = 72

    class Results(Queue):
        def put(self, result):
            super().put(result)
            if self.qsize() == 1:
                control.update(publication(1))
            else:
                control["stop"] = True

    continuous._batched_actor(pipeline, control, Results(), 0, 1, observe)
    assert visits[0] == 31 and visits[-1] == 63
    assert visits == sorted(visits) and set(visits) == {31, 63}
    assert pipeline.config.mcts.simulations == 160
