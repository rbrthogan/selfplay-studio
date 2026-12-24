"""Tiny, single-thread tests for the separate Studio comparison protocol."""

from __future__ import annotations

import json
import pickle
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.evaluation import connect4_cpu
from selfplay.models import BoardGameNetwork
from selfplay.training.checkpoints import save_checkpoint


@pytest.fixture
def paired(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_studio_paired

    return benchmark_studio_paired


def test_predeclared_panel(paired):
    cases = paired.panel(19, 686)
    assert cases[0] == {"opening": [6, 5, 2], "seat": 0, "tie_seed": 2791120895}
    assert len({tuple(row["opening"]) for row in cases}) == 343
    assert paired.panel(19, 8) == cases[:8]
    assert paired.panel(20, 8) != cases[:8]
    for left, right in zip(cases[::2], cases[1::2], strict=True):
        assert left["opening"] == right["opening"]
        assert (left["seat"], right["seat"]) == (0, 1)
        assert left["tie_seed"] != right["tie_seed"]
    for count in (2, 5, 688):
        with pytest.raises(ValueError, match="even game count"):
            paired.panel(1, count)


def test_cutoff_and_plan_lock(paired, tmp_path):
    folder = tmp_path / "strength"
    folder.mkdir()
    manifest = folder / "snapshots.json"
    records = [
        dict(
            wall_elapsed_minutes=t,
            iteration=i,
            checkpoint_path=f"/other/machine/strength/point-{i:04}.pt",
        )
        for i, t in enumerate([0, 19.9, 20.01])
    ]
    records[1]["stage_tier"] = "Medium"
    manifest.write_text(json.dumps({"records": records}))
    point = folder / "point-0001.pt"
    point.write_bytes(b"plan only, never deserialized")
    output = tmp_path / "comparison"
    args = [
        "--run",
        f"a={tmp_path}",
        "--run",
        f"b={tmp_path}",
        "--minutes",
        "20",
        "--output",
        str(output),
        "--plan-only",
    ]
    paired.main(args)
    plan = json.loads((output / "plan.json").read_text())
    assert plan["snapshots"][0]["wall_elapsed_minutes"] == 19.9
    assert plan["snapshots"][0]["stage_tier"] == "Medium"
    assert plan["snapshots"][0]["manifest_iteration"] == 1
    assert not (output / "result.json").exists()
    paired.main([*args, "--workers", "2"])
    with pytest.raises(SystemExit):
        paired.main([*args, "--seed", "18"])
    source = paired.snapshot(f"a={tmp_path}", 20)
    point.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="changed"):
        paired.load_snapshot(source)
    with pytest.raises(SystemExit):
        paired.main(args)
    (folder / "point-0002.pt").symlink_to(point)
    with pytest.raises(ValueError, match="local"):
        paired.snapshot(f"a={tmp_path}", 21)


def test_inputs_are_restricted(paired, tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    path.write_bytes(b"dummy")
    source = paired.snapshot(f"one={path}", None)
    with pytest.raises(ValueError, match="distinct labels"):
        paired.plan_for([source, source], None, 4, 17, 8)

    def verify(_stream, *, weights_only, map_location):
        assert weights_only is True and map_location == "cpu"
        return {"config": {"game": "connect4", "rules_js": "untrusted"}}

    monkeypatch.setattr(torch, "load", verify)
    with pytest.raises(ValueError, match="native"):
        paired.load_snapshot(source)

    def rejected(_stream, *, weights_only, map_location):
        assert weights_only is True
        raise pickle.UnpicklingError("forbidden type")

    monkeypatch.setattr(torch, "load", rejected)
    with pytest.raises(ValueError, match="weights-only"):
        paired.load_snapshot(source)


def test_paired_statistics_and_order(paired, tmp_path):
    a, b = [paired.Snapshot(label, tmp_path, "digest") for label in "ab"]
    plan = paired.plan_for([a, b], None, 4, 1, 2)

    def rows(scores):
        return [
            {**case, "score": s, "result": {1: "W", 0.5: "D", 0: "L"}[s]}
            for case, s in zip(plan["games"], scores, strict=True)
        ]

    results = {"a": {"games": rows([0, 0, 1, 1])}, "b": {"games": rows([1, 1, 0.5, 0.5])}}
    summary = paired.summarize(plan, results)
    assert results["b"]["expected_score"] == 0.75
    assert results["b"]["wins"] == results["b"]["draws"] == 2
    assert results["b"]["by_seat"]["0"]["draws"] == 1
    delta = summary["difference_from_baseline"]["b"]
    assert delta["openings"] == 2
    assert delta["delta"] == 0.25
    # Differences per opening are +1 and -0.5. Treating the seats independently
    # would underestimate the sampling error in this example.
    assert delta["opening_cluster_se"] == pytest.approx(0.75)
    results["b"]["games"].reverse()
    with pytest.raises(ValueError, match="panel game"):
        paired.summarize(plan, results)
    results["b"]["games"] = rows([1, 0, 0.5, 0])
    paired.summarize(plan, results)
    assert results["b"]["by_seat"]["0"]["expected_score"] == 0.75
    assert results["b"]["by_seat"]["1"]["losses"] == 2
    assert results["b"]["by_seat"]["1"]["expected_score"] == 0


class _InlinePool:
    """Exercise shard assembly out of order without creating worker processes."""

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def submit(self, function, *args):
        task = Future()
        task.set_result(function(*args))
        return task


def test_shards_moves_and_seed_independence(paired, monkeypatch, tmp_path):
    # Avoid real benchmark matches. Treat every legal bot action as a tie.
    class Bot:
        def select_action(self, state, rng):
            return SimpleNamespace(action=int(rng.choice(paired.GAME.legal_actions(state))))

    monkeypatch.setattr(paired, "Connect4BaselineBot", Bot)
    monkeypatch.setattr(connect4_cpu, "_DepthFive", Bot)
    monkeypatch.setattr(paired, "ProcessPoolExecutor", _InlinePool)
    monkeypatch.setattr(paired, "as_completed", reversed)
    config = ExperimentConfig(game="connect4", model=ModelConfig(channels=4, residual_blocks=1))
    with torch.random.fork_rng(devices=[]):
        model = BoardGameNetwork((5, 6, 7), 7, config.model)
        sources = []
        for iteration in (24, 204):
            config.seed = iteration + 7
            path = tmp_path / f"{iteration}.pt"
            save_checkpoint(path, model, config, iteration)
            sources.append(paired.snapshot(f"model{iteration}={path}", None))
        plan = paired.plan_for(sources, None, 4, 19, 2)
        threads = torch.get_num_threads()
        try:
            regular = paired.score(sources, plan, 1, False)
            fast = paired.score(sources, plan, 4, True)
        finally:
            torch.set_num_threads(threads)
    assert regular["results"] == fast["results"]
    difference = regular["difference_from_baseline"]["model204"]
    assert difference["delta"] == 0
    assert difference["approximate_95_interval"] is None
    games = regular["results"]["model24"]["games"]
    assert games == regular["results"]["model204"]["games"]
    for row in games:
        assert row["moves"][:3] == row["opening"]
        state = paired.GAME.initial_state()
        for action in row["moves"]:
            state = paired.GAME.next_state(state, action)
        assert paired.GAME.is_terminal(state)
        assert row["score"] == (1 + paired.GAME.terminal_value(state, row["seat"])) / 2


def test_cli_saves_all_comparisons_once(paired, monkeypatch, tmp_path):
    source = tmp_path / "weights.pt"
    source.write_bytes(b"test plan")
    output = tmp_path / "experiment"
    args = ["--output", str(output), "--games", "4", "--workers", "1"]
    for label in ("first", "new", "third"):
        args.extend(("--checkpoint", f"{label}={source}"))

    def fixture_score(sources, plan, workers, fast):
        assert json.loads((output / "plan.json").read_text()) == plan
        assert workers == 1 and not fast
        results = {
            s.label: {"games": [{**case, "score": 0.5, "result": "D"} for case in plan["games"]]}
            for s in sources
        }
        return paired.summarize(plan, results)

    monkeypatch.setattr(paired, "score", fixture_score)
    paired.main(args)
    report = json.loads((output / "result.json").read_text())
    assert report["baseline"] == "first"
    assert set(report["difference_from_baseline"]) == {"new", "third"}
    with pytest.raises(SystemExit):
        paired.main(args)
