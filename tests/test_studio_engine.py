"""Cross-game CPU tuning stays independent from model training and saved rule text."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from selfplay.config import ExperimentConfig, load_experiment_config_from_mapping
from selfplay.games import configured_game, create_game
from selfplay.search.batch import InferenceBatch, Move
from selfplay.search.inputs import InputCache, encoder, packed_encoder
from selfplay.search.mcts import MCTS
from selfplay.studio import engine
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.curriculum import tuned_actors
from selfplay.studio.design import inspect_design
from selfplay.studio.jobs import PROFILES, create, load
from selfplay.studio.rules import DesignedGame
from selfplay.studio.worker import Run

EXAMPLES = Path(__file__).parents[1] / "src/selfplay/studio/examples"
MARKDOWN = (EXAMPLES / "lanterns-offline.md").read_text()
SOURCE = inspect_design(MARKDOWN, EXAMPLES).source


def test_local_probe_preserves_rule_state_and_requires_no_model(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The engine check cannot use a plan or a neural model")

    monkeypatch.setattr(ChatGPT, "implement", forbidden)
    monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
    game = DesignedGame(SOURCE)
    original = game.transition.cache_info()
    report = engine.calibrate(game, game.cap)
    assert report["check_plan"]["sample_games"] == 8
    assert report["samples"] == 5 and report["searches"] > 8
    assert report["positions"] >= report["searches"] and report["hits"] > 0
    assert report["searches_per_second"] > 0
    assert game.transition.cache_info() == original
    assert not isinstance(game._search_input_bytes, InputCache)
    assert engine.benchmark(game, game.cap, seconds=0)["reason"] == "budget"
    with pytest.raises(KeyboardInterrupt):
        engine.calibrate(game, game.cap, cancelled=lambda: True)


def test_compare_alternating_trials_and_reject_wrong_bytes(monkeypatch):
    assert engine._select([(120, 100)] * 4 + [(90, 100)])
    assert not engine._select([(109, 100)] * 5)
    assert not engine._select([(120, 100)] * 3 + [(90, 100)] * 2)
    monkeypatch.setattr(InputCache, "__call__", lambda self, state: b"incorrect")
    report = engine.benchmark(create_game("tictactoe"), 9)
    assert report["reason"] == "mismatch" and report["mode"] == "standard"


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*offline.md")), ids=lambda p: p.stem)
def test_packed_planes_match_ordinary_encoder_for_both_sides(path):
    source = inspect_design(path.read_text(), EXAMPLES).source
    game = DesignedGame(source)
    encode = packed_encoder(game)
    rng = np.random.default_rng(7)
    for _ in range(3):
        state = game.initial_state()
        for _ in range(game.cap):
            assert encode(state) == game.encode_state(state).tobytes()
            if game.is_terminal(state):
                break
            state = game.next_state(state, int(rng.choice(game.legal_actions(state))))


@pytest.mark.parametrize("name", ["designed", "othello", "connect4"])
def test_worker_reconstructs_exact_cache_and_search(name):
    config = ExperimentConfig(game=name, rules_js=SOURCE if name == "designed" else None)
    config.mcts.simulations = 16
    standard = configured_game(config)
    config.self_play.search_input_mode = "packed_cached" if name == "designed" else "cached"
    tuned = configured_game(load_experiment_config_from_mapping(asdict(config)))
    assert isinstance(tuned._search_input_bytes, InputCache)
    state = tuned.initial_state()
    for _ in range(2):
        assert tuned._search_input_bytes(state) == encoder(standard)(state)
    assert tuned._search_input_bytes.hits == 1

    class Fixed(torch.nn.Module):
        def forward(self, inputs):
            n = inputs.shape[0]
            return torch.zeros(n, tuned.action_size), inputs[:, 0].mean(dim=(1, 2))

    def search(game):
        batch = InferenceBatch(Fixed(), torch.device("cpu"), width=4)
        return batch.search(
            [
                Move(
                    MCTS(game, lambda *_: None, config.mcts, np.random.default_rng(i)),
                    game.initial_state(),
                    1.0,
                    True,
                )
                for i in range(4)
            ]
        )

    for a, b in zip(search(standard), search(tuned), strict=True):
        assert (a.legal_actions, a.action, a.action_values) == (
            b.legal_actions,
            b.action,
            b.action_values,
        )
        np.testing.assert_array_equal(a.visit_counts, b.visit_counts)


def test_only_measured_splits_with_room_and_no_resume(monkeypatch):
    monkeypatch.setattr("selfplay.search.batch.native_othello_available", lambda: False)
    game = create_game("othello")
    assert engine.split_widths(game, 128) == {"Medium": 56}
    assert not engine.split_widths(create_game("connect4"), 42)
    monkeypatch.setattr(engine, "_parallel", lambda *_: 1.5)
    report = engine.calibrate(game, 128, device="mps")
    data = {"search_device": "mps", "max_moves": 128, "engine": report}
    widths, processes = {"Medium": 32, "Large": 32}, {"Medium": 1, "Large": 1}
    tuned_actors(game, dict(data, resumed=123), widths, processes)
    tuned_actors(game, dict(data, search_device="cpu"), widths, processes)
    tuned_actors(game, dict(data, max_moves=4096), widths, processes)
    assert widths["Medium"] == 32 and processes["Medium"] == 1
    tuned_actors(game, data, widths, processes)
    assert widths == {"Medium": 56, "Large": 32}
    assert processes == {"Medium": 2, "Large": 1}
    monkeypatch.setattr(engine, "_parallel", lambda *_: 1.07)
    report = engine.calibrate(game, 128, device="mps")
    assert report["parallel"]["widths"] == {}


def test_native_othello_keeps_the_tuned_batch(monkeypatch):
    monkeypatch.setattr("selfplay.search.batch._puct", object())
    monkeypatch.setattr("selfplay.search.batch.native_othello_available", lambda: True)
    monkeypatch.setattr(engine, "_parallel", lambda *_: pytest.fail("No Python rules timing"))
    report = engine.calibrate(create_game("othello"), 150, device="mps")
    assert report["reason"] == "native" and report["mode"] == "standard"
    assert "parallel" not in report


def test_preview_applies_settings_and_keeps_source(tmp_path, monkeypatch):
    monkeypatch.setitem(PROFILES, "preview", replace(PROFILES["preview"], rounds=1, steps=1))
    monkeypatch.setattr(engine, "_select", lambda samples: True)
    path = create(tmp_path, MARKDOWN, "preview", device="cpu", evaluation_games=2)
    threads = torch.get_num_threads()
    try:
        Run(path).run()
    finally:
        torch.set_num_threads(threads)
    state = load(path / "status.json")
    assert state["status"] == "completed" and not state.get("requests")
    assert state["engine"] == load(path / "summary.json")["engine"]
    assert state["engine"]["mode"] == "packed_cached"
    forecast = state["engine"]["check_plan"]
    assert forecast["preview_games"] == state["games"]
    assert all(t["preview_estimate"] > 0 for t in forecast["tiers"].values())
    assert load(path / "config.json")["self_play"]["search_input_mode"] == "packed_cached"
    assert (path / "rules.js").read_text() == SOURCE


def test_resume_preserves_original_policy(tmp_path, monkeypatch):
    path = create(tmp_path, MARKDOWN, "curriculum", device="cpu")
    run = Run(path)
    monkeypatch.setattr(engine, "calibrate", lambda *_: pytest.fail("No new benchmark on resume"))
    game = DesignedGame(SOURCE)
    run.data["resumed"] = 1
    run.prepare_engine(game, game.cap)
    assert not isinstance(game._search_input_bytes, InputCache)
    run.data["engine"] = {"mode": "cached"}
    run.prepare_engine(game, game.cap)
    assert isinstance(game._search_input_bytes, InputCache)
