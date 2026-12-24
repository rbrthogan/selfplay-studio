from __future__ import annotations

import numpy as np
import pytest
import torch

from selfplay.bushnell.generation import BushnellGameSettings, bushnell_steps
from selfplay.bushnell.metrics import aggregate_metrics
from selfplay.config.schema import MCTSConfig, ModelConfig
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork, TorchPolicyValueEvaluator
from selfplay.search.batch import InferenceBatch, Move, SnapshotBatches, play_batch, serial
from selfplay.search.mcts import MCTS

CPU = torch.device("cpu")


def network(game, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return BoardGameNetwork(
            game.observation_shape,
            game.action_size,
            ModelConfig(channels=8, residual_blocks=1, value_hidden_size=12, policy_hidden_size=12),
        )


@pytest.mark.parametrize("name", ["connect4", "checkers", "go9x9"])
def test_serial_and_batch_agree_on_moves_visits_and_metrics(name):
    game = create_game(name)
    model = network(game, 17)
    evaluator = TorchPolicyValueEvaluator(game, model, CPU)
    config = MCTSConfig(simulations=8)
    settings = BushnellGameSettings(opening_moves=4, max_moves=10, seed=7)

    def steps(index):
        return bushnell_steps(
            game=game, evaluator=evaluator, mcts_config=config, settings=settings, game_index=index
        )

    expected = [serial(steps(index)) for index in range(4)]
    batch = InferenceBatch(model, CPU)
    completed = []
    actual = play_batch(
        [steps(i) for i in range(4)],
        batch,
        on_finish=lambda i, record: completed.append(record["game_index"]),
    )
    assert sorted(completed) == [0, 1, 2, 3]
    assert batch.reused >= 3
    assert batch.unique <= batch.positions
    for a, b in zip(actual, expected, strict=True):
        assert a["game_index"] == b["game_index"]
        assert a["winner"] == b["winner"]
        for turn, ref in zip(a["turns"], b["turns"], strict=True):
            for key in ("action", "legal_actions", "mcts_visits", "player", "real_turn_index"):
                assert turn[key] == ref[key]
            assert turn["q_values"] == pytest.approx(ref["q_values"], abs=1e-5)
    assert aggregate_metrics(actual) == pytest.approx(aggregate_metrics(expected), abs=1e-5)


def root(game, evaluator, seed, *, noise=True, simulations=16):
    search = MCTS(game, evaluator, MCTSConfig(simulations=simulations), np.random.default_rng(seed))
    return Move(search, game.initial_state(), temperature=1.0, noise=noise)


def test_deduplicating_network_inputs_preserves_independent_noise_and_rng():
    game = create_game("connect4")
    model = network(game, 33)
    evaluator = TorchPolicyValueEvaluator(game, model, CPU)
    batch = InferenceBatch(model, CPU)
    moves = [root(game, evaluator, seed) for seed in range(6)]
    for _ in range(2):
        actual = batch.search(moves)
        assert len({tuple(r.visit_counts) for r in actual}) > 1
        assert batch.unique < batch.positions and batch.reused == 0
    references = [root(game, evaluator, seed) for seed in range(6)]
    for ref, observed in zip(references, actual, strict=True):
        ref.tree.search(ref.state, add_exploration_noise=True)
        expected = ref.tree.search(ref.state, add_exploration_noise=True)
        np.testing.assert_array_equal(observed.visit_counts, expected.visit_counts)
        assert observed.action == expected.action
        assert observed.root_value == pytest.approx(expected.root_value, abs=1e-5)


def test_shared_evaluation_search_keeps_independent_draws_and_repeated_games():
    """Identical visits can yield different sampled actions or repeat an entire game."""
    game = create_game("connect4")
    model = network(game, 15)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    policy = TorchPolicyValueEvaluator(game, model, CPU)
    batch = InferenceBatch(model, CPU, width=8)
    config = MCTSConfig(simulations=8)
    settings = BushnellGameSettings(opening_moves=1, max_moves=1, seed=7)
    games = [
        bushnell_steps(
            game=game, evaluator=policy, mcts_config=config, settings=settings, game_index=i
        )
        for i in range(32)
    ]
    rows = play_batch(games, batch)
    assert batch.reused == 31
    draws = []
    for row in rows:
        (turn,) = row["turns"]
        assert turn["mcts_visits"] == [1] * 7
        rng = np.random.default_rng(row["game_seed"])
        assert turn["action"] == rng.choice(7, p=np.full(7, 1 / 7, dtype=np.float32))
        draws.append(turn["action"])
    assert 1 < len(set(draws)) < len(rows)
    counted = []
    aggregate_metrics(rows, on_game=lambda row, *_: counted.append(row["game_index"]))
    assert counted == list(range(32))


def test_snapshot_partition_preserves_order_and_uses_the_right_weights():
    game = create_game("connect4")
    snapshots = SnapshotBatches()
    policies = []
    for seed in (2, 21):
        model = network(game, seed)
        evaluator = TorchPolicyValueEvaluator(game, model, CPU)
        snapshots.batches[id(evaluator)] = InferenceBatch(model, CPU)
        policies.append(evaluator)
    moves = [root(game, policies[i], i, noise=False) for i in (0, 1, 1, 0)]
    outputs = snapshots.search(moves)
    assert outputs[0].root_value != outputs[1].root_value
    for move, actual in zip(moves, outputs, strict=True):
        expected = move.tree.search(move.state)
        assert actual.root_value == pytest.approx(expected.root_value, abs=1e-5)
        np.testing.assert_array_equal(actual.visit_counts, expected.visit_counts)
    assert all(batch.reused == 1 for batch in snapshots.batches.values())


def test_frozen_policy_is_an_independent_inference_only_copy():
    game = create_game("connect4")
    model = network(game, 14)
    inputs = torch.rand(3, *game.observation_shape)
    model.train()
    model(inputs)
    snapshot = model.frozen_snapshot(CPU)
    assert model.training and not snapshot.training
    assert not any(parameter.requires_grad for parameter in snapshot.parameters())
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in snapshot.modules())
    model.eval()
    with torch.no_grad():
        before = model(inputs)
        for actual, expected in zip(snapshot(inputs), before, strict=True):
            torch.testing.assert_close(actual, expected)
        for param in model.parameters():
            param.zero_()
        for actual, expected in zip(snapshot(inputs), before, strict=True):
            torch.testing.assert_close(actual, expected)


def test_batch_rejects_mixed_budgets_and_non_frozen_policy():
    game = create_game("connect4")
    model = network(game, 15)
    policy = TorchPolicyValueEvaluator(game, model, CPU)
    batch = InferenceBatch(model, CPU)
    move = root(game, policy, seed=5)
    with pytest.raises(ValueError, match="budget"):
        batch.search([move, root(game, policy, seed=5, simulations=3)])
    model.train()
    with pytest.raises(RuntimeError, match="fresh inference"):
        batch.search([move])


@pytest.mark.parametrize("name", ["othello", "connect4", "go9x9"])
def test_stream_can_share_predictions_but_not_roots_across_caps(name):
    from selfplay.search.batch import play_stream

    game = create_game(name)
    model = network(game, 15)
    policy = TorchPolicyValueEvaluator(game, model, CPU)
    batch = InferenceBatch(model, CPU, width=4)

    def one(cap):
        return (yield root(game, policy, seed=5, noise=False, simulations=cap))

    for caps in ((16, 3, 3, 16), (3, 16, 3, 16)):
        results = play_stream(map(one, caps), batch, width=4, capacity=4, allow_mixed_budgets=True)
        for cap, result in zip(caps, results, strict=True):
            expected = serial(one(cap))
            np.testing.assert_array_equal(result.visit_counts, expected.visit_counts)
            assert result.action == expected.action
    assert batch.reused == 6


def test_stream_refills_slots_bounds_memory_and_emits_in_original_order():
    from selfplay.search.batch import play_stream

    allocated = set()
    finished = []
    calls = []

    class PassThrough:
        def search(self, moves):
            calls.append(tuple(moves))
            return moves

    def game(index, turns):
        allocated.add(index)
        assert len(allocated) <= 5
        for _ in range(turns):
            assert (yield index) == index
        return index

    lengths = [7, 1, 0, 1, 1, 0, 4, 2, 0, 0, 3, 5]
    jobs = (game(i, n) for i, n in enumerate(lengths))
    out = play_stream(
        jobs, PassThrough(), width=2, capacity=5, on_finish=lambda index, _: finished.append(index)
    )
    for i, result in enumerate(out):
        assert result == i
        allocated.remove(i)
    assert not allocated
    assert calls[:3] == [(0, 1), (0, 3), (0, 4)]
    assert finished[:5] == [1, 2, 3, 4, 0]
    assert sorted(finished) == list(range(len(lengths)))
    assert not list(play_stream([], PassThrough(), width=1, capacity=1))
    with pytest.raises(ValueError, match="capacity"):
        list(play_stream([], PassThrough(), width=2, capacity=1))


def test_rolling_evaluation_preserves_actions_and_reduces_network_calls():
    from selfplay.search.batch import play_stream

    game = create_game("connect4")
    model = network(game, 17)
    evaluator = TorchPolicyValueEvaluator(game, model, CPU)
    config = MCTSConfig(simulations=8)
    settings = BushnellGameSettings(opening_moves=8, max_moves=42, seed=7)

    def steps(index):
        return bushnell_steps(
            game=game, evaluator=evaluator, mcts_config=config, settings=settings, game_index=index
        )

    reference = []
    fixed = InferenceBatch(model, CPU, width=4)
    for start in range(0, 24, 4):
        reference.extend(play_batch([steps(i) for i in range(start, start + 4)], fixed))
    rolling = InferenceBatch(model, CPU, width=4)
    results = list(play_stream((steps(i) for i in range(24)), rolling, width=4, capacity=12))
    assert rolling.calls < fixed.calls
    for row, expected in zip(results, reference, strict=True):
        assert row["game_index"] == expected["game_index"]
        assert row["winner"] == expected["winner"]
        for turn, ref in zip(row["turns"], expected["turns"], strict=True):
            assert turn["action"] == ref["action"]
            assert turn["mcts_visits"] == ref["mcts_visits"]
    assert aggregate_metrics(results) == pytest.approx(aggregate_metrics(reference), abs=1e-5)


def test_network_input_size_is_independent_of_active_game_count():
    from selfplay.studio.worker import evaluation_layout

    game = create_game("connect4")
    assert evaluation_layout(game, 500, 42, 24) == (32, 500, 500)
    w, active, cap = evaluation_layout(game, 10_000, 42, 384)
    assert w == 32 < active <= cap < 10_000
    tiny = evaluation_layout(create_game("chess"), 500, 512, 512)
    assert 1 <= tiny[0] <= tiny[1] <= tiny[2] < w

    model = network(game, 17)
    sizes = []
    handle = model.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
    try:
        batch = InferenceBatch(model, CPU, width=3)
        obs = [game.encode_state(game.next_state(game.initial_state(), col)) for col in range(7)]
        with torch.inference_mode():
            batch._infer({a.tobytes(): a for a in obs})
        assert sizes == [3, 3, 1]
        assert batch.calls == 3 and batch.unique == 7
        assert len(batch.cache) == 7
    finally:
        handle.remove()


def test_prediction_sample_survives_eviction_without_refilling_search():
    from selfplay.studio.predictions import check_cache

    scores = np.ones((100, 8), np.float32)
    batch = InferenceBatch(torch.nn.Identity(), CPU)
    batch.cache = {bytes([i]): (row, float(i)) for i, row in enumerate(scores)}
    batch._evict_cache()
    assert not batch.cache_for_check()  # Unobserved searches keep nothing.
    batch.preserve_sample = True
    batch.cache = {bytes([i]): (row, float(i)) for i, row in enumerate(scores)}
    batch._evict_cache()
    assert not batch.cache
    retained = batch.cache_for_check()
    assert len(retained) == 64
    assert not np.shares_memory(retained[b"\0"][0], scores)
    # Two distinct inputs, including one recomputation. Never inflate coverage.
    batch.cache[b"\0"] = (scores[0], 0.0)
    batch.cache[b"z"] = (scores[1], 100.0)
    check = check_cache(batch.cache_for_check())
    assert check == dict(source="search", positions=65, policies=1, values=65)
    assert len(batch.cache) == 2
    batch.cache[b"z"] = (scores[1], np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        check_cache(batch.cache_for_check())
    batch._evict_cache()
    assert len(batch.cache_for_check()) == 64
    batch.cache = {bytes([i]): (row, float(i)) for i, row in enumerate(scores)}
    assert batch.cache_for_check() is batch.cache


@pytest.mark.parametrize("opponent", [True, False])
def test_batched_checkpoint_match_aligns_odd_seats_and_seeds(tmp_path, opponent):
    from selfplay.config.schema import ExperimentConfig
    from selfplay.evaluation import ArenaSettings, LoadedCheckpoint, run_checkpoint_match

    game = create_game("connect4")
    config = ExperimentConfig()
    config.game = game.name
    config.model = ModelConfig(
        channels=8, residual_blocks=1, value_hidden_size=12, policy_hidden_size=12
    )
    left = LoadedCheckpoint(tmp_path / "left.pt", config, network(game, 19), game.name, 15)
    right = None
    if opponent:
        right = LoadedCheckpoint(tmp_path / "right.pt", config, network(game, 23), game.name, 6)
    settings = ArenaSettings(
        games=9,
        workers=1,
        seed=17,
        device="cpu",
        random_opening_moves=3,
        max_moves_per_game=42,
        simulations=8,
        temperature=0.0,
    )
    serial_steps = []
    baseline = run_checkpoint_match(left, right, settings, progress_callback=serial_steps.append)
    config.self_play.inference_batch_size = 3
    batched_steps = []
    from selfplay.studio.predictions import SAMPLE, check_cache

    observations = []

    def observe(cache):
        # The candidate is observed once, after all games, without another search.
        observations.append(len(batched_steps))
        return check_cache(cache)

    actual = run_checkpoint_match(
        left, right, settings, progress_callback=batched_steps.append, candidate_check=observe
    )
    assert observations == [9]
    sample = actual["checkpoint_a"]["prediction_check"]
    assert sample["source"] == "search"
    assert 1 < sample["values"] <= sample["positions"] <= SAMPLE
    assert "prediction_check" not in (actual.get("checkpoint_b") or {})
    assert "prediction_check" not in baseline["checkpoint_a"]
    assert baseline["metrics"] == actual["metrics"]

    def lengths(steps):
        return {step["last_game_index"]: step["last_game_moves"] for step in steps}

    assert len(lengths(batched_steps)) == 9
    assert lengths(serial_steps) == lengths(batched_steps)
    assert [s["completed_games"] for s in batched_steps] == list(range(1, 10))


@pytest.mark.parametrize("kind", ["cpu", "mps", "cuda"])
def test_fixed_upload_matches_blocking_inference_and_preserves_cached_output(kind):
    if kind == "mps" and not torch.backends.mps.is_available():
        pytest.skip("No Metal device")
    if kind == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA/ROCm device")
    from selfplay.search.batch import _Upload

    device = torch.device(kind)
    game = create_game("connect4")
    model = network(game, 19).eval().to(device)
    batch = InferenceBatch(model, device, width=3)
    observations = [
        game.encode_state(game.next_state(game.initial_state(), col)) for col in range(7)
    ]
    expected = {}
    seen = []
    with torch.inference_mode():
        direct = _Upload(device, 3, observations[0].shape)
        for part in (observations[:3], observations[3:4], observations[4:6], observations[6:]):
            data = np.stack(part)
            if kind == "mps":
                data = np.pad(data, [(0, 3 - len(part)), (0, 0), (0, 0), (0, 0)])
            reference = torch.from_numpy(data).to(device)
            assert torch.equal(direct.copy(part), reference)
            logits, values = model(reference)
            for i, observation in enumerate(part):
                expected[observation.tobytes()] = logits[i].cpu().numpy(), values[i].item()
            batch._infer({a.tobytes(): a for a in part})
            if kind != "cpu":
                seen.append(batch._upload.inputs.data_ptr())
    assert len(set(seen)) == (0 if kind == "cpu" else 1)
    assert batch.calls == 4 and batch.unique == len(observations)
    for key, (row, value) in expected.items():
        np.testing.assert_array_equal(batch.cache[key][0], row)
        assert batch.cache[key][1] == value


def test_cache_hits_feed_next_moves_to_partial_batches_without_changing_draws():
    """Only four of eight leaves are unknown. They alternate between game slots."""
    from selfplay.search.batch import play_stream

    game = create_game("connect4")
    model = network(game, 19)
    evaluator = TorchPolicyValueEvaluator(game, model, CPU)
    initial = game.initial_state()
    states = [initial] + [game.next_state(initial, i) for i in range(7)]
    config = MCTSConfig(simulations=1)

    def series(i):
        tree = MCTS(game, evaluator, config, np.random.default_rng(i + 3))
        actions = []
        for state in states[i * 4 : i * 4 + 4]:
            result = yield Move(tree, state, temperature=1.0, noise=True)
            actions.append(result.action)
        return actions, tree.rng.bit_generator.state

    expected = [serial(series(i)) for i in range(2)]
    batch = InferenceBatch(model, CPU, width=2)
    known = [game.encode_state(states[i]) for i in (0, 2, 5, 7)]
    with torch.inference_mode():
        batch._infer({a.tobytes(): a for a in known})
    before = batch.calls
    actual = list(play_stream((series(i) for i in range(2)), batch, width=2, capacity=2))
    assert actual == expected
    assert batch.calls - before == 2  # Two full batches instead of four half-empty ones.
    assert batch.positions == batch.searches == batch.unique == 8
    assert batch.reused == 0


def test_interrupted_search_does_not_leave_an_incomplete_root_in_the_cache():
    game = create_game("connect4")
    model = network(game, 37)
    evaluator = TorchPolicyValueEvaluator(game, model, CPU)
    batch = InferenceBatch(model, CPU, width=2)
    moves = [root(game, evaluator, i, noise=False) for i in range(4)]

    def interrupt(_module, _args):
        if batch.calls:
            raise RuntimeError("interrupted")

    handle = model.register_forward_pre_hook(interrupt)
    try:
        with pytest.raises(RuntimeError, match="interrupted"):
            batch.search(moves)
    finally:
        handle.remove()
    assert not batch.roots
    results = batch.search(moves)
    reference = InferenceBatch(model, CPU, width=2)
    expected = reference.search([root(game, evaluator, i, noise=False) for i in range(4)])
    assert len(batch.roots) == 1
    for result, ref in zip(results, expected, strict=True):
        assert result.action == ref.action
        np.testing.assert_array_equal(result.visit_counts, ref.visit_counts)


@pytest.mark.parametrize("pin_available", [True, False])
def test_cuda_upload_respects_card_and_host_memory_limits(monkeypatch, pin_available):
    from contextlib import contextmanager, nullcontext

    from selfplay.search.batch import _Upload

    selected = torch.device("cuda:1")
    contexts = []
    zeros, empty = torch.zeros, torch.empty
    pins = []

    @contextmanager
    def device_scope(device):
        contexts.append(device)
        try:
            yield
        finally:
            contexts.pop()

    def host(*args, **kwargs):
        if kwargs.pop("pin_memory", False):
            pins.extend(contexts)
            if not pin_available:
                raise RuntimeError("Driver refused to lock CPU RAM")
        return zeros(*args, **kwargs)

    def inputs(*args, device, **kwargs):
        assert device == selected
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "device", device_scope)
    monkeypatch.setattr(torch, "zeros", host)
    monkeypatch.setattr(torch, "empty", inputs)
    warn = (
        nullcontext() if pin_available else pytest.warns(RuntimeWarning, match="pinned host memory")
    )
    with warn:
        upload = _Upload(selected, 2, (3,))
    rows = np.arange(6, dtype=np.float32).reshape(2, 3)
    for observations in (rows, rows[1:]):
        np.testing.assert_array_equal(upload.copy(observations).numpy(), observations)
    assert pins == [selected] and not contexts
    assert upload.non_blocking == pin_available
