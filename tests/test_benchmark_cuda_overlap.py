"""Small CPU fixtures for the isolated CUDA / ROCm dispatch benchmark."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.games import configured_game
from selfplay.models import BoardGameNetwork
from selfplay.search.batch import InferenceBatch

RULES = """
const spec = {rows:1,cols:5,features:0,actions:5,maxMoves:5,opening:3};
function initial() {
 return {board:[0,0,0,0,0],player:0,turn:0,legal:[0,1,2,3,4],outcome:null,extra:[]};
}
function step(s,a) {
 s.board[a]=s.player ? -1 : 1;
 s.player=1-s.player;
 s.turn++;
 s.legal=s.legal.filter(i=>i!==a);
 if (!s.legal.length) s.outcome=2;
 return s;
}
"""


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_cuda_overlap

    previous = torch.get_num_threads()
    try:
        yield benchmark_cuda_overlap
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


def fixture(bench, path, game):
    cfg = ExperimentConfig(game=game, experiment_name="Tiny")
    cfg.self_play.max_moves_per_game = 5
    cfg.mcts.simulations = 6
    cfg.mcts.temperature_drop_move = 2
    if game == "designed":
        cfg.rules_js = RULES
    cfg.model = ModelConfig(
        channels=4, residual_blocks=1, value_hidden_size=8, policy_hidden_size=8
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        g = configured_game(cfg)
        model = BoardGameNetwork(g.observation_shape, g.action_size, cfg.model)
    source = path / "original.pt"
    common = path / "common.pt"
    torch.save(dict(model_state_dict=model.state_dict(), config=asdict(cfg), iteration=1), source)
    options = bench.prepare(source, common, None)
    options.update(device="cpu", games=12)
    return common, options


@pytest.mark.parametrize("game", ["connect4", "designed"])
@pytest.mark.parametrize("portable", [True, False])
def test_full_generator_and_hook_return_identical_records(
    bench,
    monkeypatch,
    tmp_path,
    game,
    portable,
):
    if portable:
        monkeypatch.setattr(bench.batch, "_puct", None)
    common, options = fixture(bench, tmp_path, game)
    assert options["opening_moves"] == (3 if game == "designed" else 2)
    monkeypatch.setattr(bench.worker, "evaluation_layout", lambda *a: (2, 6, 12))
    originals = (bench.batch._Frontier, bench.worker.Run, bench.worker.InferenceBatch)
    a = bench.measured(options, common, tmp_path / "a", "eager", True)
    b = bench.measured(options, common, tmp_path / "b", "ahead", True)
    assert (bench.batch._Frontier, bench.worker.Run, bench.worker.InferenceBatch) == originals
    assert a["callbacks"] == 0 and b["callbacks"] > 0
    assert b["histogram"][1] and b["histogram"][2]
    for key in (
        "record_sha256",
        "actions_visits_sha256",
        "audit_digest",
        "metrics",
        "inference",
        "moves",
        "evaluation_layout",
        "histogram",
    ):
        assert a[key] == b[key], key


def exercise(queue_type, width, sequences, evict):
    """Use virtual key sizes to cross the real eviction limit without large inputs."""

    class Key(str):
        def __len__(self):
            return 8 * 1024**2 if evict else 12

    def tree(seq):
        outputs = []
        for letter in seq:
            key = Key(letter)
            answer = b.cache.get(key)
            if answer is None:
                answer = yield key, (3,)
            outputs.append(answer)
        return outputs

    def infer(missing):
        calls.append(tuple(missing))
        callback, b.during = b.during, None
        if callback is not None:
            callback()
        for key in missing:
            b.cache[key] = ((key, key), len(calls))

    calls, completed = [], []
    b = InferenceBatch(torch.nn.Identity(), torch.device("cpu"), width=width)
    b._infer = infer
    b.during = None
    q = queue_type(b)
    q.actions = 2
    for i, seq in enumerate(sequences):
        q.ready.append(((i, None, tree(seq)), None))
    while q.ready or q.missing:
        completed.extend(q.advance().items())
    assert len(completed) == len(sequences)
    return calls, completed, b.cache


@pytest.mark.parametrize("evict", [True, False])
def test_dependencies_completion_order_and_eviction(bench, evict):
    rng = random.Random(44)
    for _ in range(100):
        paths = [
            rng.choices("abcdefg", k=rng.randrange(1, 10)) for _ in range(rng.randrange(3, 14))
        ]
        args = rng.randrange(1, 5), paths, evict
        assert exercise(bench.Ahead, *args) == exercise(bench.batch._Frontier, *args)


@pytest.mark.parametrize("fault", ["pin", "hook"])
def test_failed_host_callback_or_unpinned_upload_aborts(bench, monkeypatch, tmp_path, fault):
    source, options = fixture(bench, tmp_path, "connect4")
    model = torch.nn.Identity()
    calls = []

    def error():
        raise RuntimeError("rule failed")

    def inner(*args):
        probe = bench.worker.InferenceBatch(model, torch.device("cuda:1"), width=2)
        if fault == "hook":
            probe.during = error
            model(torch.ones(2, 1))
        else:
            probe._upload = SimpleNamespace(non_blocking=False)
            probe._predict(None, 2)

    def stream(device):
        return SimpleNamespace(synchronize=lambda: calls.append(str(device)))

    monkeypatch.setattr(bench.evaluation, "worker", inner)
    monkeypatch.setattr(bench.batch.InferenceBatch, "_predict", lambda *a: ([], []))
    monkeypatch.setattr(torch.cuda, "current_stream", stream)
    with pytest.raises(RuntimeError, match="rule failed" if fault == "hook" else "pageable"):
        bench.measured(options, source, tmp_path / "unused", "ahead", False)
    assert not model._forward_hooks
    assert calls == (["cuda:1"] if fault == "hook" else [])


def test_ratio_excludes_audit_and_refuses_inactive_or_mismatched_trials(bench):
    base = dict(
        gpu="fixture",
        native_tree=True,
        native_connect4=True,
        record_sha256="all",
        actions_visits_sha256="visits",
        metrics={},
        inference=dict(calls=2, unique=3, searches=12),
        moves=12,
        evaluation_layout=dict(width=2),
        histogram=[0, 1, 1],
        evaluation_backend="PyTorch",
        pinned=True,
    )
    pairs = []
    for i in range(5):
        row = dict(base, audit_digest=None if i else "ab" * 32)
        a = dict(row, seconds=12 if i else 5, watch_seconds=4, callbacks=0)
        b = dict(row, seconds=10 if i else 15, watch_seconds=3, callbacks=1)
        pairs.append(dict(ahead=b, eager=a) if i % 2 else dict(eager=a, ahead=b))
    assert "seconds" not in bench.compare(pairs[:1])
    summary = bench.compare(pairs)
    assert summary["seconds"]["paired_median"] == 1.2 and summary["seconds"]["cleared"]
    for index, key, value in [
        (0, "audit_digest", "55" * 32),
        (3, "record_sha256", "other"),
        (4, "gpu", "other"),
        (2, "pinned", False),
        (1, "callbacks", 2),
        (2, "seconds", float("nan")),
    ]:
        row = pairs[index]["ahead"]
        old, row[key] = row[key], value
        with pytest.raises(ValueError):
            bench.compare(pairs)
        row[key] = old
    for pair in pairs:
        pair["ahead"]["callbacks"] = 0
    assert not bench.compare(pairs)["active"] and "seconds" not in bench.compare(pairs)


@pytest.mark.parametrize(("hip", "runtime"), [(None, "CUDA"), ("7.1", "ROCm")])
def test_device_index_and_runtime_are_reported_without_real_gpu(
    bench, monkeypatch, tmp_path, hip, runtime
):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", None if hip else "12.8")
    common, options = fixture(bench, tmp_path, "connect4")
    assert options["runtime"] == runtime
    options["device"] = "cuda:1"
    seen = []

    def device(target):
        seen.append(target)
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda target: seen.append(target))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda target: 23)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda target: str(target))
    monkeypatch.setattr(bench, "measured", lambda *a: dict())
    row = bench.child(options, common, tmp_path, "ahead", True)
    assert row == dict(gpu="cuda:1", peak_bytes=23)
    assert seen == [torch.device("cuda:1")] * 2
    options["source_sha256"] = "corrupt"
    with pytest.raises(RuntimeError, match="Source changed"):
        bench.child(options, common, tmp_path, "ahead", True)
