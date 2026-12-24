"""Parity failures must not produce an apparent fixed-work speedup."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_studio_evaluation

    return benchmark_studio_evaluation


def test_checkpoint_adapter_preserves_tensors_and_input(bench, tmp_path):
    from dataclasses import asdict

    import torch

    from selfplay.config import ExperimentConfig

    cfg = ExperimentConfig(game="connect4")
    cfg.self_play.inference_batch_size = 32
    original = tmp_path / "input.pt"
    common = tmp_path / "both.pt"
    weights = {"test": torch.arange(5)}
    torch.save(dict(model_state_dict=weights, iteration=5, config=asdict(cfg)), original)
    before = original.read_bytes()
    options = bench.prepare(original, common, None)
    converted = torch.load(common, weights_only=True)
    assert original.read_bytes() == before
    assert torch.equal(weights["test"], converted["model_state_dict"]["test"])
    assert "rules_js" not in converted["config"]
    assert "inference_batch_size" not in converted["config"]["self_play"]
    assert options["simulations"] == cfg.mcts.simulations


@pytest.mark.parametrize(
    "difference",
    [
        "none",
        "visit",
        "action",
        "metric",
        "outcome",
        "budget",
        "root",
        "q",
        "nan",
        "narrow",
        "tiny",
    ],
)
def test_evaluation_checks_individual_decisions(bench, difference, tmp_path, monkeypatch):
    move = dict(
        player=0,
        action=1,
        legal_actions=[0, 1],
        mcts_visits=[1, 2],
        value=0.25,
        q_values=[0.1, 0.2],
    )
    game = dict(game_index=0, winner=1, truncated=False, move_count=2, turns=[move, deepcopy(move)])
    settings = dict(games=1, max_moves=42, opening_moves=3, simulations=4, seed=7, device="cpu")

    def worker(command, **_):
        side = json.loads(command[-1])[0]
        path = tmp_path / side
        path.mkdir()
        record = deepcopy(game)
        summary = dict(
            games=1,
            max_moves=42,
            opening_moves=3,
            mcts_simulations=4,
            Mean_Tension=0.3,
            average_game_length=2.0,
        )
        if side == "studio":
            record["game_seed"] = 7
            summary["Mean_Tension"] += 1e-8
            if difference == "visit":
                record["turns"][0]["mcts_visits"] = [2, 1]
            elif difference == "action":
                for turn in record["turns"]:
                    turn["action"] = 0
            elif difference == "metric":
                summary["Mean_Tension"] += 1e-3
            elif difference == "outcome":
                record["winner"] = 0
            elif difference == "root":
                record["turns"][1]["value"] += 1e-3
            elif difference == "q":
                record["turns"][1]["q_values"][1] -= 1e-3
            elif difference == "nan":
                record["turns"][1]["q_values"][0] = float("nan")
            elif difference == "narrow":
                record["turns"][0]["q_values"].pop()
            elif difference == "tiny":
                record["turns"][1]["value"] += 1e-7
                record["turns"][0]["q_values"][0] -= 1e-7
            elif difference == "budget":
                record["turns"][0]["mcts_visits"] = [2, 2]
        (path / "games.jsonl").write_text(json.dumps(record))
        (path / "summary.json").write_text(json.dumps(summary))
        return json.dumps(dict(output=str(path), seconds=1))

    monkeypatch.setattr(bench.subprocess, "check_output", worker)
    args = (tmp_path, "", "", settings, bench.SIDES)
    if difference in {"nan", "narrow"}:
        with pytest.raises(ValueError, match="Invalid decision"):
            bench.trial(*args)
        return
    if difference == "budget":
        with pytest.raises(ValueError, match="Visit budget"):
            bench.trial(*args)
        return
    pair = bench.trial(*args)
    assert pair["comparable"] == (difference in {"none", "tiny"})
    if difference in {"root", "q"}:
        assert pair["first_value_difference"]["move_index"] == 1
        assert pair["first_difference"] is None
    else:
        assert pair["first_value_difference"] is None
    assert pair["visit_mismatches"] == int(difference == "visit")
    assert pair["shared_positions"] == (1 if difference == "action" else 2)
    if difference in {"visit", "action"}:
        assert pair["first_difference"]["move_index"] == 0
    if difference == "metric":
        assert pair["metric_differences"] == ["Mean_Tension"]


def test_cli_separates_sampling_from_play_order_and_outcome(bench, tmp_path):
    from benchmark_studio_e2e import fingerprint

    move = dict(player=0, legal_actions=[0, 1], action=1, mcts_visits=[1, 2])
    game = dict(game_index=0, winner=0, truncated=False, move_count=1, turns=[move])
    summary = dict(games=1, mcts_simulations=4, opening_moves=3)

    def score(row):
        (tmp_path / "games.jsonl").write_text(json.dumps(row) + "\n")
        return fingerprint(tmp_path, summary)

    first = score(game)
    other = score(dict(game, winner=1))
    assert other["rules_and_outcomes"] != first["rules_and_outcomes"]
    assert other["actions_visits"] == first["actions_visits"]
    another = score(dict(game, turns=[dict(move, action=0)]))
    assert another["rules_and_outcomes"] == first["rules_and_outcomes"]
    assert another["actions_visits"] != first["actions_visits"]
    with pytest.raises(ValueError, match="order"):
        score(dict(game, game_index=1))
    with pytest.raises(ValueError, match="visit budget"):
        score(dict(game, turns=[dict(move, mcts_visits=[1, 1])]))
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        fingerprint(tmp_path, dict(summary, games=2, mcts_simulations=3))
