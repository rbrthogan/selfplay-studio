"""Parity for the optional Metal graph and its ordinary PyTorch fallback."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.config.schema import ModelConfig
from selfplay.models import BoardGameNetwork
from selfplay.search import metal
from selfplay.search.batch import InferenceBatch


def _model(planes, height, width, actions, device):
    torch.manual_seed(7)
    cfg = ModelConfig(channels=24, residual_blocks=2, value_hidden_size=64)
    model = BoardGameNetwork((planes, height, width), actions, cfg)
    model.blocks[-1].set_residual_scale(0.303)
    for block in model.blocks:
        block.bn1.running_var.uniform_(0.6, 1.4)
        block.bn2.running_mean.uniform_(-0.2, 0.2)
    return model.frozen_snapshot(device)


def test_torch_fallback_on_disabled_graph_build_failure_and_prediction_mismatch(monkeypatch):
    cls = metal.MetalPolicy
    shape = (5, 6, 7)
    model = _model(*shape, 7, torch.device("cpu"))

    def fail(*args):
        raise RuntimeError("unsupported operation")

    backend = SimpleNamespace(create=fail, predict=fail)
    monkeypatch.setattr(metal, "_metal", backend)
    monkeypatch.setenv("SELFPLAY_NO_METAL", "1")
    assert cls.prepare(model, 8, shape) is None
    monkeypatch.delenv("SELFPLAY_NO_METAL")
    assert cls.prepare(model, 129, shape) is None
    with pytest.warns(UserWarning, match="Using PyTorch"):
        assert cls.prepare(model, 8, shape) is None
    backend.create = lambda *a: object()
    backend.predict = lambda *a: bytes(8 * 8 * 4)
    with pytest.warns(UserWarning, match="Using PyTorch"):
        assert cls.prepare(model, 8, shape) is None


def test_runtime_failure_recomputes_pending_batch_with_torch(monkeypatch):
    shape = (5, 6, 7)
    device = torch.device("cpu")
    batch = InferenceBatch(_model(*shape, 7, device), device, width=2)
    state = np.ones(shape, np.float32)

    def fail(*args):
        raise RuntimeError("graph stopped")

    batch._metal = SimpleNamespace(predict=fail)
    with torch.inference_mode(), pytest.warns(UserWarning, match="Continuing with PyTorch"):
        batch._infer({b"sample": state})
        logits, values = batch.model(torch.from_numpy(state[None]))
    assert batch.backend == "PyTorch"
    row, value = batch.cache[b"sample"]
    assert np.array_equal(row, logits.numpy()[0])
    assert value == values.item()


@pytest.mark.parametrize("shape, actions", [((5, 6, 7), 7), ((9, 5, 5), 25), ((11, 9, 9), 82)])
def test_complete_metal_policy_matches_folded_model_including_partial_batches(
    monkeypatch, shape, actions
):
    if not torch.backends.mps.is_available() or metal._metal is None:
        pytest.skip("Requires the Apple silicon extension and an available Metal device")
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    device = torch.device("mps")
    batch = InferenceBatch(_model(*shape, actions, device), device, width=4)
    rng = np.random.default_rng(42)
    with torch.inference_mode():
        for count in (4, 2, 1, 3):
            sample = rng.standard_normal((count, *shape)).astype(np.float32)
            batch._infer({a.tobytes(): a for a in sample})
            assert batch.backend == "MPSGraph"
            logits, values = batch.model(torch.from_numpy(sample).to(device))
            for i, a in enumerate(sample):
                row, score = batch.cache[a.tobytes()]
                np.testing.assert_allclose(row, logits[i].cpu().numpy(), atol=2e-5, rtol=2e-5)
                assert abs(float(values[i]) - score) < 2e-5
    assert batch.calls == 4 and batch.unique == 10


def test_other_policy_host_errors_are_not_device_retries(monkeypatch):
    from selfplay.search.batch import ActorSearch

    model = torch.nn.Identity()
    actor = ActorSearch(SimpleNamespace(model=model, device=torch.device("cpu")), 2)
    peer = ActorSearch(SimpleNamespace(model=model, device=torch.device("cpu")), 2)
    actor.batch._metal = SimpleNamespace(during=None)
    peer.batch._metal = SimpleNamespace(during=None)

    def fail(_):
        raise RuntimeError("rules failed")

    monkeypatch.setattr(peer.frontier, "advance", fail)
    monkeypatch.setattr(actor, "advance", lambda _: actor.batch._metal.during())
    with pytest.raises(ValueError, match="Second policy") as caught:
        actor.advance_pair(4, peer)
    assert str(caught.value.__cause__) == "rules failed"
    assert actor.batch._metal.during is None and not peer.prefetched


def test_paired_search_stops_scheduling_when_peer_falls_back(monkeypatch):
    from selfplay.search.batch import ActorSearch

    evaluator = SimpleNamespace(model=torch.nn.Identity(), device=torch.device("cpu"))
    actor, peer = ActorSearch(evaluator, 2), ActorSearch(evaluator, 2)
    actor.batch._metal = SimpleNamespace(during=None)
    peer.batch._metal = SimpleNamespace(during=None)

    def fallback(_):
        peer.batch._metal = None
        peer.batch.calls += 1
        return {}

    def advance(max_calls):
        for _ in range(max_calls):
            if actor.batch._metal.during is not None:
                actor.batch._metal.during()

    monkeypatch.setattr(peer.frontier, "advance", fallback)
    monkeypatch.setattr(actor, "advance", advance)
    actor.advance_pair(4, peer)
    assert peer.prefetched == peer.batch.calls == 1
    assert actor.batch._metal.during is None


def _roll(monkeypatch, overlap, *, unknown=False, noise=False, rules=None, stopped=None):
    """Use a real QuickJS context and tree search with a synchronous Metal double."""
    from selfplay.bushnell.generation import BushnellGameSettings, bushnell_steps
    from selfplay.config.schema import MCTSConfig
    from selfplay.models import TorchPolicyValueEvaluator
    from selfplay.search.batch import play_stream
    from selfplay.studio.rules import DesignedGame

    # A mutable call counter deliberately makes even one extra transition or
    # a different ordering observable. Private fields can share network inputs.
    default_rules = """
        const spec = {rows:1, cols:3, actions:3, maxMoves:4, opening:1, features:0};
        let count = 0;
        function initial() {
          const id = count++;
          return {id, board:[id%3,0,0], player:0, turn:0, legal:[0,1,2], outcome:null, extra:[]};
        }
        function step(s,a) {
          s.id = count++;
          s.board[s.turn%3] = a;
          s.player = 1 - s.player;
          if (++s.turn == 4) { s.legal = []; s.outcome = s.id%3; }
          return s;
        }
    """
    game = DesignedGame(rules or default_rules)
    trace, requests, calls = [], [], []
    step = game.js.step

    def transition(raw, action):
        trace.append((raw, action))
        return step(raw, action)

    game.js.step = transition
    graph = SimpleNamespace(during=None, actions=None if unknown else 3)

    def predict(rows):
        requests.append(rows.tobytes())
        if graph.during is not None:
            calls.append(len(requests))
            graph.during()
            if stopped is not None and len(calls) == 1:
                (stopped / "stop").touch()
        heads = np.zeros((len(rows), 4), dtype=np.float32)
        if rules:
            heads[:, :3] = rows[:, 0, 0, :] - rows[:, 1, 0, :]
            heads[:, 3] = 0.25 * rows[:, -1, 0, 0]
        return heads

    graph.predict = predict
    monkeypatch.setattr(metal.MetalPolicy, "prepare", lambda *args, **kwargs: graph)
    model = torch.nn.Identity().eval()
    device = torch.device("mps")  # Graph double prevents any device allocation.
    engine = InferenceBatch(model, device, width=2)
    evaluator = TorchPolicyValueEvaluator(game, model, device)

    def steps(index):
        job = bushnell_steps(
            game=game,
            evaluator=evaluator,
            mcts_config=MCTSConfig(simulations=5),
            settings=BushnellGameSettings(1, 4, 17),
            game_index=index,
        )
        try:
            move = next(job)
            while True:
                move.noise = noise
                move = job.send((yield move))
        except StopIteration as done:
            return done.value

    if stopped is not None:
        from selfplay.studio.worker import Run

        run = Run.__new__(Run)
        run.path = stopped
        run.stats = {}
        run.data = {"stage": "Evaluation", "max_moves": 4}
        with pytest.raises(KeyboardInterrupt):
            list(run.watch(game, (steps(i) for i in range(13)), engine, 1, active=6, capacity=12))
        assert graph.during is None and engine._metal is graph
        assert not run.data["samples"]
        return requests, calls
    games = list(
        play_stream(
            (steps(i) for i in range(13)),
            engine,
            width=6,
            capacity=12,
            overlap_evaluation=overlap,
            on_move=lambda i, m, r: trace.append((i, m.state.raw, r.action)),
            on_finish=lambda i, r: trace.append(("done", i)),
        )
    )
    assert graph.during is None
    return (trace, games, requests, list(engine.cache), engine.positions, engine.unique), calls


def test_evaluation_overlap_preserves_js_order_hidden_states_and_callbacks(monkeypatch):
    monkeypatch.setenv("SELFPLAY_OVERLAP", "1")
    reference, inactive = _roll(monkeypatch, False)
    actual, calls = _roll(monkeypatch, True)
    assert not inactive and calls
    assert actual == reference
    assert _roll(monkeypatch, True, unknown=True) == (reference, [])
    assert not _roll(monkeypatch, True, noise=True)[1]


def test_evaluation_overlap_same_player_variable_legal_and_extra_features(monkeypatch):
    rules = """
        const spec = {rows:1, cols:3, actions:3, maxMoves:4, opening:1, features:1};
        let count = 0;
        function initial() {
          const id = count++;
          return {id, board:[id%3,0,0], player:0, turn:0, ply:0, legal:[2,0,1],
                  outcome:null, extra:[[0,0,0]]};
        }
        function step(s,a) {
          s.id = count++;
          s.board[a] = s.player ? -1 : 1;
          s.extra[0][0] = (s.id%3 - 1) / 2;
          s.legal = s.id % 2 ? [2,0] : [1,0,2];
          if (++s.ply % 2 === 0) { s.player = 1 - s.player; s.turn++; }
          if (s.ply === 4) { s.legal = []; s.outcome = s.id%3; }
          return s;
        }
    """
    ref, _ = _roll(monkeypatch, False, rules=rules)
    actual, calls = _roll(monkeypatch, True, rules=rules)
    assert calls and actual == ref


def test_evaluation_overlap_honours_studio_stop_file(monkeypatch, tmp_path):
    monkeypatch.setenv("SELFPLAY_MPS_EVAL_OVERLAP", "1")
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_OVERLAP", raising=False)
    assert _roll(monkeypatch, True, stopped=tmp_path)[1]


def _queue(case, *, width=2, overlap=True, failure=None, actions=2):
    """Script the per-tree requests, including dependencies on a pending reply."""
    from selfplay.search.batch import _Frontier

    class Model(torch.nn.Module):
        def forward(self, inputs):
            return inputs.repeat(1, 2), inputs[:, 0]

    engine = InferenceBatch(Model(), torch.device("cpu"), width=width)
    engine._metal = graph = SimpleNamespace(during=None, actions=actions)
    submissions, visits, callbacks = [], [], []

    def predict(rows):
        submissions.append(rows.tobytes())
        if failure == "before":
            raise RuntimeError("Device failure")
        if graph.during is not None and failure != "unsupported":
            callbacks.append(engine.calls)
            graph.during()
        if failure == "after":
            raise RuntimeError("Device failure")
        return rows.repeat(3, axis=1)

    def task(i, keys):
        for k in keys:
            if isinstance(k, BaseException):
                raise k
            key = np.float32(k).tobytes()
            visits.append((i, k))
            answer = engine.cache.get(key)
            if answer is None:
                answer = yield key, (1,)
            assert answer[1] == k
        return i

    graph.predict = predict
    queue = _Frontier(engine, overlap_evaluation=overlap)
    for i, keys in enumerate(case):
        queue.ready.append(((i, None, task(i, keys)), None))
    return queue, graph, submissions, visits, callbacks


def _drain(case, **options):
    queue, graph, submissions, visits, callbacks = _queue(case, **options)
    waves = []
    left = len(case)
    while left:
        wave = list(queue.advance().items())
        assert wave
        waves.append(wave)
        left -= len(wave)
    assert graph.during is None
    engine = queue.batch
    return (waves, visits, engine.calls, engine.unique, list(engine.cache)), submissions, callbacks


def test_evaluation_overlap_stops_on_duplicate_and_finishes_the_same_wave(monkeypatch):
    from selfplay.search import batch

    case = [[0], [1], [2], [0, 1, 3], [4]]
    ref, rows, _ = _drain(case, overlap=False)
    assert [np.frombuffer(row, np.float32).tolist() for row in rows] == [[0, 1], [2, 3], [4]]
    actual, requests, callbacks = _drain(case)
    assert (actual, requests) == (ref, rows)
    assert callbacks
    # Two four-byte observations, two outputs per row. Equality retains the cache.
    for boundary, expected in [(536, 1), (535, 0)]:
        monkeypatch.setattr(batch, "_CACHE_LIMIT", boundary)
        repeat = [[0], [1], [0], [1]]
        actual, requests, callbacks = _drain(repeat)
        assert len(callbacks) == expected
        assert (actual, requests) == _drain(repeat, overlap=False)[:2]


@pytest.mark.parametrize("failure", ["before", "after", "unsupported"])
def test_evaluation_overlap_preserves_replies_on_fallback(failure):
    case = [[0, 3], [1], [2, 0], [0, 1, 3], [4]]
    ref = _drain(case, overlap=False)[0]
    if failure == "unsupported":
        assert _drain(case, failure=failure)[0] == ref
    else:
        with pytest.warns(UserWarning, match="Continuing with PyTorch"):
            actual, _, callbacks = _drain(case, failure=failure)
        assert actual == ref
        assert len(callbacks) == int(failure == "after")


def test_evaluation_host_error_is_not_a_device_failure():
    failure = RuntimeError("Bad rule")
    queue, graph, _, _, callbacks = _queue([[0], [1], [failure]])
    with pytest.raises(RuntimeError, match="Bad rule") as exc:
        queue.advance()
    assert exc.value is failure
    assert callbacks == [0] and graph.during is None
    assert queue.batch._metal is graph


def test_evaluation_overlap_interrupt_clears_callback():
    queue, graph, _, _, callbacks = _queue([[0], [1], [KeyboardInterrupt()]])
    with pytest.raises(KeyboardInterrupt):
        queue.advance()
    assert callbacks == [0] and graph.during is None
    assert queue.batch._metal is graph and not queue.batch.cache and not queue.batch.calls


def test_evaluation_overlap_eviction_preserves_prediction_sample(monkeypatch):
    from selfplay.search import batch
    from selfplay.studio.predictions import check_cache

    monkeypatch.setattr(batch, "_CACHE_LIMIT", 536)
    queue, graph, _, _, callbacks = _queue([[0], [1], [2], [3]])
    queue.batch.preserve_sample = True
    assert list(queue.advance()) == [0, 1, 2, 3]
    assert callbacks == [0] and graph.during is None
    assert not queue.batch.cache and queue.batch.calls == 2
    assert check_cache(queue.batch.cache_for_check())["positions"] == 4


def test_evaluation_does_not_replace_peer_or_bounded_actor_callback():
    case = [[0], [1], [2]]
    queue, graph, _, _, callbacks = _queue(case)
    peer = []
    graph.during = lambda: peer.append(1)
    queue.advance()
    queue.advance()
    assert peer == [1, 1] and callbacks == [0, 1]
    assert graph.during is not None
    queue, _, _, _, callbacks = _queue(case)
    assert queue.advance(1) == {}
    assert not callbacks


def test_studio_overlap_requires_explicit_wide_custom_mps_evaluation(monkeypatch):
    from selfplay.studio import worker
    from selfplay.studio.rules import DesignedGame

    observed = []
    run = worker.Run.__new__(worker.Run)
    run.stats = {}
    engine = InferenceBatch(torch.nn.Identity(), torch.device("mps"), width=32)
    game = DesignedGame.__new__(DesignedGame)

    def play(*args, **kwargs):
        observed.append(kwargs["overlap_evaluation"])
        return ()

    def enabled(stage="Evaluation", active=66, design=game, provider=engine):
        run.data = {"stage": stage}
        assert not list(run.watch(design, (), provider, 1, active=active))
        return observed.pop()

    monkeypatch.setattr(worker, "play_stream", play)
    monkeypatch.delenv("SELFPLAY_MPS_EVAL_OVERLAP", raising=False)
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_OVERLAP", raising=False)
    assert not enabled()
    alternate = SimpleNamespace(search=lambda moves: [])
    assert not enabled(provider=alternate)
    monkeypatch.setenv("SELFPLAY_MPS_EVAL_OVERLAP", "1")
    assert enabled()
    assert not enabled(provider=alternate)
    assert not enabled(active=32)
    assert not enabled(stage="Training")
    assert not enabled(design=object())
    monkeypatch.setenv("SELFPLAY_OVERLAP", "0")
    assert not enabled()
    monkeypatch.setenv("SELFPLAY_OVERLAP", "1")
    monkeypatch.setenv("SELFPLAY_NO_METAL", "1")
    assert not enabled()
    monkeypatch.delenv("SELFPLAY_NO_METAL")
    engine.device = torch.device("cpu")
    assert not enabled()
    engine.device = torch.device("cuda")
    assert not enabled()


def test_narrow_checks_never_duplicate_the_peer_and_reject_late_drift():
    class Graph:
        actions = 7
        during = None
        offset = 0

        def predict(self, inputs):
            if self.during:
                self.during()
            return np.full((len(inputs), 8), self.offset, dtype=np.float32)

    full, small = Graph(), Graph()
    candidate = metal._LargeBatch(full, lambda: small, (5, 6, 7))
    rows = np.zeros((32, 5, 6, 7), np.float32)
    calls = []
    candidate.during = lambda: calls.append(1)
    for _ in range(128 + 255):
        candidate.predict(rows[:19])
    assert candidate.routed == 256 and candidate.checked == 1
    assert len(calls) == 383 and full.during is small.during is None
    small.offset = 1
    assert not candidate.predict(rows).any()
    with pytest.raises(metal._DispatchError, match="changed"):
        candidate.predict(rows[:20])
    assert len(calls) == 385
    with pytest.raises(metal._DispatchError, match="Invalid"):
        candidate.predict(rows)
    assert full.during is small.during is None


def test_narrow_preflight_rejects_mismatch_and_keeps_reference():
    full = SimpleNamespace(
        actions=7, during=None, predict=lambda x: np.zeros((len(x), 8), np.float32)
    )
    small = SimpleNamespace(predict=lambda x: np.ones((len(x), 8), np.float32))
    graph = metal._LargeBatch(full, lambda: small, (5, 6, 7))
    graph.pending = 1
    with pytest.warns(UserWarning, match="checks differ"):
        assert not graph.predict(np.zeros((1, 5, 6, 7), np.float32)).any()
    assert graph.narrow is None and graph.routed == 0


@pytest.mark.parametrize(("shape", "actions"), [((5, 6, 7), 7), ((6, 3, 12), 36)])
def test_adaptive_large_native_matches_full_width(monkeypatch, shape, actions):
    if (
        not torch.backends.mps.is_available()
        or not hasattr(metal._metal, "predict_during")
        or torch.__version__.split("+", 1)[0] != "2.10.0"
    ):
        pytest.skip("Needs the validated Metal runtime")
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    torch.manual_seed(7)
    cfg = ModelConfig(channels=192, residual_blocks=12, value_hidden_size=384)
    network = BoardGameNetwork(shape, actions, cfg)
    model = network.frozen_snapshot(torch.device("mps"))
    graph = metal.MetalPolicy.prepare(model, 32, shape, adaptive=True)
    assert isinstance(graph, metal._LargeBatch)
    rng = np.random.default_rng(42)
    for n in range(130):
        rows = rng.integers(0, 2, size=(1 + n % 24, *shape)).astype(np.float32)
        assert graph.predict(rows).tobytes() == graph.base.predict(rows).tobytes()
    assert graph.routed == 3 and graph.checked == 1


def test_actor_overlap_keeps_last_dispatch_synchronous():
    case = [[i, i + 8] for i in range(8)]
    ref, _, ref_rows, ref_visits, _ = _queue(case, overlap=False)
    actor, graph, rows, visits, callbacks = _queue(case, overlap=False)
    actor.actor_overlap = True
    for limit in (1, 3, 2, 1, 2, 4):
        if not ref.ready:
            assert not actor.ready
            break
        count = len(callbacks)
        end = actor.batch.calls + limit
        assert actor.advance(limit) == ref.advance(limit)
        assert actor.batch.calls <= end
        assert all(call < end - 1 for call in callbacks[count:])
        assert graph.during is None
        assert (rows, visits) == (ref_rows, ref_visits)
    assert callbacks and actor.batch.calls == 8
