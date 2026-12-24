"""Reproduce search across game adapters without needing a GPU or a training run."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]
ORRERY = str(ROOT / "src/selfplay/studio/examples/orrery-offline.md")


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import benchmark_search

    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield benchmark_search
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("name", ["othello", "go9x9", "chess", ORRERY])
def test_fixture_uses_identical_work_across_batch_widths(bench, name):
    rng = torch.get_rng_state()
    bundle, states = bench.fixture(name, "Nano", 3, 7, "cpu")
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(states) == 3 and all(bundle.game.legal_actions(s) for s in states)
    first = bench.search(bundle, states, 1, 7)
    # Include a partial final batch. The warm-up must not supply cached results.
    second = bench.search(bundle, states, 2, 7)
    assert first["moves_visits"] == second["moves_visits"]
    assert first["next_draws"] == second["next_draws"]
    assert first["distinct_predictions"] == second["distinct_predictions"] > 0
    np.testing.assert_allclose(first["root_values"], second["root_values"], atol=1e-5)
    assert first["backend"] == "PyTorch"


def test_fixture_rejects_prose_without_running_an_agent(bench, tmp_path):
    design = tmp_path / "design.md"
    design.write_text("# A board game\nCapture three tiles.")
    with pytest.raises(ValueError, match="embedded"):
        bench.fixture(str(design), "Nano", 1, 7, "cpu")


def test_positions_resume_seeded_and_archived_games(bench, tmp_path, monkeypatch):
    game = bench.create_game("othello")
    initial = game.initial_state()
    changed = game.next_state(initial, game.legal_actions(initial)[0])
    monkeypatch.setattr(game, "seeded_initial_state", {42: changed}.__getitem__)
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps({"game": "othello", "turns": []}) + "\n")
    with pytest.raises(ValueError, match="No recorded decisions"):
        bench.positions(game, log, 1, 7)
    record = {"game": "othello", "turns": [{"action": 0}]}
    with log.open("a") as out:
        print(json.dumps(record), file=out)
        print(json.dumps(dict(record, game_seed=42)), file=out)
    assert bench.positions(game, log, 4, 7) == [initial, changed]
    with pytest.raises(ValueError, match="Expected"):
        bench.positions(bench.create_game("chess"), log, 1, 7)


@pytest.mark.parametrize("changed", [None, "moves_visits", "root_values", "next_draws"])
def test_parity_guard_keeps_machine_readable_diagnostics(bench, changed, monkeypatch, capsys):
    baseline = dict(
        moves_visits="one",
        root_values=[0.1],
        next_draws="draw",
        seconds=1,
        backend="PyTorch",
        decisions_per_second=1,
    )
    other = baseline.copy()
    if changed:
        other[changed] = [0.2] if changed == "root_values" else "two"
    results = iter([baseline, other])
    monkeypatch.setattr(bench, "search", lambda *_: next(results))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--device",
            "cpu",
            "--fixture",
            "go9x9",
            "--tier",
            "Nano",
            "--widths",
            "1",
            "2",
            "--repeat",
            "1",
            "--positions",
            "1",
            "--require-parity",
        ],
    )
    if changed:
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code == 1
    else:
        bench.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["comparable"] is (changed is None)
    assert summary["median_seconds"] == {"1": 1, "2": 1}
    assert summary["simulations"] == 64


def test_reference_does_not_credit_a_different_model_or_search(bench):
    bundle, states = bench.fixture("go9x9", "Nano", 2, 7, "cpu")
    baseline = bench.workload_digest(bundle, states, 7)
    assert baseline == bench.workload_digest(bundle, list(states), 7)
    assert baseline != bench.workload_digest(bundle, states, 8)
    assert baseline != bench.workload_digest(bundle, states[:1], 7)
    with torch.no_grad():
        next(bundle.model.parameters()).view(-1)[0].add_(0.1)
    assert baseline != bench.workload_digest(bundle, states, 7)
    with pytest.raises(ValueError, match="different"):
        bench.comparison({"workload_sha256": baseline}, {"workload_sha256": "other"})


@pytest.mark.parametrize("changed", [False, True])
def test_reference_checks_every_repeat_and_uses_same_width(bench, changed):
    row = dict(
        seconds=2.0, backend="PyTorch", root_values=[0.1, 0.3], moves_visits="a", next_draws="b"
    )
    before = dict(row, seconds=4.0)
    current = dict(
        workload_sha256="digest",
        comparable=True,
        runs={4: [row, dict(row, next_draws="c" if changed else "b")]},
        median_seconds={4: 2.0},
    )
    reference = dict(workload_sha256="digest", comparable=True, runs={"4": [before, before]})
    report = bench.comparison(current, reference)
    assert report[4]["comparable"] is not changed
    assert report[4]["speedup"] == (None if changed else 2.0)
    with pytest.raises(ValueError, match="width"):
        bench.comparison(current, dict(reference, runs={"8": [before]}))


@pytest.mark.parametrize("cut", [False, True])
def test_checkpoint_self_play_uses_original_settings_and_rejects_truncation(
    bench, tmp_path, monkeypatch, capsys, cut
):
    from dataclasses import asdict

    from selfplay.config.schema import ExperimentConfig, MCTSConfig, ModelConfig

    cfg = ExperimentConfig(
        game="tictactoe",
        seed=163,
        mcts=MCTSConfig(simulations=16),
        model=ModelConfig(channels=8, residual_blocks=1, value_hidden_size=16),
    )
    cfg.self_play.sample_move_cutoff = 3
    cfg.self_play.max_moves_per_game = 1 if cut else 9
    cfg.self_play.inference_batch_size = 2
    game = bench.create_game(cfg.game)
    net = bench.BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
    model = tmp_path / "weights.pt"
    torch.save(dict(model_state_dict=net.state_dict(), config=asdict(cfg)), model)
    monkeypatch.chdir(tmp_path)
    argv = ["bench", str(model), "--device", "cpu", "--self-play-games", "3"]
    monkeypatch.setattr(sys, "argv", [*argv, "--require-parity"])
    if cut:
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code == 1
    else:
        bench.main()
    summary = json.loads(capsys.readouterr().out)
    assert list(tmp_path.iterdir()) == [model]  # No training logs or checkpoint writes.
    assert summary["seed"] == 163 and summary["positions"] is None
    assert summary["simulations"] == 16 and summary["sample_move_cutoff"] == 3
    assert summary["comparable"] is not cut
    (game_run,) = summary["runs"]["2"]
    assert game_run["games"] == 3
    assert game_run["truncated"] == (3 if cut else 0)
    assert game_run["decisions"] == len(game_run["root_values"])
    if cut:
        return
    assert 15 <= game_run["decisions"] <= 27
    ref = tmp_path / "reference.json"
    ref.write_text(json.dumps(summary))
    monkeypatch.setattr(sys, "argv", [*argv, "--reference", str(ref), "--require-parity"])
    bench.main()
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["comparison"]["2"]["speedup"] > 0
    assert repeated["comparison"]["2"]["moves_match"] is True
    assert repeated["comparison"]["2"]["visits_match"] is True
    assert repeated["comparison"]["2"]["first_value_mismatch"] is None
    assert sum(game_run["game_lengths"]) == game_run["decisions"]
    monkeypatch.setattr(sys, "argv", [*argv, "--widths", "1", "3", "--require-parity"])
    bench.main()
    other = json.loads(capsys.readouterr().out)
    assert other["workload_sha256"] == summary["workload_sha256"]
    assert other["runs"]["1"][0]["moves_visits"] == game_run["moves_visits"]
    assert other["runs"]["3"][0]["next_draws"] == game_run["next_draws"]


def test_comparing_different_game_lengths_omits_ratio(bench):
    old = dict(
        seconds=1, backend="PyTorch", root_values=[0.1, 0.3], moves_visits="a", next_draws="b"
    )
    report = dict(workload_sha256="same", comparable=True, runs={"2": [old]})
    current = dict(report, runs={2: [dict(old, root_values=[0.1])]}, median_seconds={2: 1})
    delta = bench.comparison(current, report)[2]
    assert delta["max_value_error"] is None and delta["speedup"] is None


def test_move_agreement_does_not_hide_different_search_visits(bench):
    old = dict(
        seconds=1,
        backend="A",
        root_values=[0.1, 0.3, 0.8],
        moves_visits="a",
        next_draws="b",
        game_lengths=[2, 1],
        moves="same",
        visits="first",
    )
    report = dict(workload_sha256="same", comparable=True, runs={"2": [old]})
    current = dict(
        old, backend="B", moves_visits="c", visits="second", root_values=[0.1, 0.3, 0.81]
    )
    result = bench.comparison(dict(report, runs={2: [current]}, median_seconds={2: 1}), report)[2]
    assert result["speedup"] is None
    assert result["moves_match"] and result["draws_match"]
    assert not result["visits_match"] and not result["combined_trace_matches"]
    assert result["first_value_mismatch"] == {"decision": 3, "game": 2, "move": 1}
    assert not bench.matched(old, dict(old, visits="different"))[0]


def test_legacy_and_different_length_reports_do_not_invent_diagnostics(bench):
    old = dict(root_values=[0.1], moves_visits="a", next_draws="b")
    detail = bench._diagnose([old, dict(old, root_values=[0.2, 0.4])])
    assert detail["first_value_mismatch"] is None
    assert detail["moves_match"] is detail["visits_match"] is None
