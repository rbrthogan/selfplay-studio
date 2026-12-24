"""Exercise graph scheduling and acceptance with small, in-memory CPU fixtures."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_cuda_graph

    return benchmark_cuda_graph


@pytest.mark.parametrize("difference", ["none", "record_sha256", "metrics", "graph_calls", "moves"])
def test_summary_checks_the_log_all_repeats_and_actual_capture(bench, difference):
    row = dict(
        gpu="fake",
        seconds=2,
        moves=123,
        inference={},
        evaluation_layout={},
        full_calls=bench.WARM + 8,
        actions_visits_sha256="moves",
        record_sha256="all",
        metrics={"bushnell_index": 0.1},
        graph_calls=0,
    )
    pairs = [dict(eager=row, graph=dict(row, graph_calls=8, seconds=1)) for _ in range(3)]
    if difference != "none":
        pairs[-1]["graph"][difference] = 0
    report = bench.compare(pairs)
    assert report["comparable"] is (difference == "none")
    assert report["speedup"] == (2 if difference == "none" else None)


@pytest.mark.parametrize("failure", ["none", "drift", "buffer"])
def test_frozen_batch_boundary_and_exact_prediction_gate(bench, monkeypatch, failure):
    import torch

    from selfplay.studio import worker as studio

    class Upload:
        def __init__(self):
            self.inputs = torch.zeros(2, 1)

        def copy(self, values):
            return self.inputs[: len(values)].copy_(values)

    class Eager:
        width = 2

        def __init__(self):
            self._upload = Upload()
            self.model = lambda x: (x, x[:, 0])

        def _predict(self, arrays, count):
            return "eager"

    def capture(model, fixed):
        result = SimpleNamespace(cpu=lambda: bench.heads(model, fixed) + (failure == "drift"))
        return SimpleNamespace(replay=lambda: None), result

    def worker(*args):
        batch = studio.InferenceBatch()
        data = torch.ones(2, 1)
        for _ in range(bench.WARM):
            assert batch._predict(data, 2) == "eager"
        assert batch._predict(data[:1], 1) == "eager"
        old = batch._predict(data, 2)[1]
        assert batch._predict(data[:1], 1) == "eager"
        if failure == "buffer":
            batch._upload = Upload()
        assert batch._predict(data * 3, 2)[1] == [3, 3]
        assert old == [1, 1]
        return {}

    monkeypatch.setattr(bench, "capture", capture)
    monkeypatch.setattr(bench, "worker", worker)
    monkeypatch.setattr(studio, "InferenceBatch", Eager)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def invoke():
        return bench.child(dict(device="cuda:1"), "", "", "graph")

    if failure == "none":
        result = invoke()
        assert result["full_calls"] == bench.WARM + 2
        assert result["graph_calls"] == 2
    else:
        with pytest.raises(RuntimeError, match=r"predictions differ|buffer changed"):
            invoke()
    assert studio.InferenceBatch is Eager


def test_trial_checks_budget_and_scores_even_for_identical_sampling(bench, monkeypatch, tmp_path):
    options = dict(games=1, seed=7, simulations=2, max_moves=42, opening_moves=4, device="cuda:1")
    summary = dict(
        options,
        mcts_simulations=2,
        average_game_length=1,
        bushnell_index=0.3,
        normalized_decision_volume=0.3,
        normalized_tension=0.3,
        distinct_lines=1,
        decisive_from_start=0,
        reference={},
        search_device="cuda:1",
        inference={"calls": 8},
    )
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(
        bench.subprocess,
        "check_output",
        lambda *a, **k: json.dumps(dict(output=str(tmp_path), full_calls=4, graph_calls=2)),
    )

    def trial(value, visits=1):
        turn = dict(
            player=0,
            legal_actions=[0],
            action=0,
            mcts_visits=[visits],
            q_values=[value],
            value=value,
        )
        game = dict(game_index=0, move_count=1, turns=[turn])
        (tmp_path / "games.jsonl").write_text(json.dumps(game))
        return bench.trial(options, "common", tmp_path, "graph")

    a, b = trial(0.1), trial(0.2)
    assert a["replay_fraction"] == 0.25
    assert a["actions_visits_sha256"] == b["actions_visits_sha256"]
    assert a["record_sha256"] != b["record_sha256"]
    with pytest.raises(ValueError, match="Visit budget"):
        trial(0.1, visits=2)
