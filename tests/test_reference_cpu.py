"""Parity of the opt-in Connect 4 scorer with the unmodified match driver."""

from __future__ import annotations

import math
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.evaluation import connect4_cpu, reference_bots
from selfplay.games.connect4.game import Connect4Game
from selfplay.models import BoardGameNetwork
from selfplay.search import MCTS
from selfplay.training.checkpoints import save_checkpoint
from selfplay.training.pipeline import AlphaZeroPipeline


@pytest.mark.skipif(connect4_cpu._connect4 is None, reason="Optional extension is absent.")
def test_depth_five_scores_and_tie_breaks():
    game = Connect4Game()
    rng = np.random.default_rng(42)
    state = game.initial_state()
    for _ in range(24):
        python = reference_bots.Connect4BaselineBot()
        fast = connect4_cpu._DepthFive()
        scores = connect4_cpu._connect4.depth5(
            state.board, state.current_player, connect4_cpu._SCORES, reference_bots._TERMINAL_SCORE
        )
        for move in game.legal_actions(state):
            child = game.next_state_unchecked(state, move)
            assert scores[move] == -reference_bots._connect4_negamax(child, 4, -math.inf, math.inf)
        left, right = np.random.default_rng(15), np.random.default_rng(15)
        assert fast.select_action(state, left) == python.select_action(state, right)
        assert left.bit_generator.state == right.bit_generator.state
        state = game.next_state(state, int(rng.choice(game.legal_actions(state))))
        if game.is_terminal(state):
            state = game.initial_state()


@pytest.fixture
def checkpoint(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            config = ExperimentConfig(game="connect4", seed=7)
            config.model = ModelConfig(
                channels=8, residual_blocks=1, value_hidden_size=16, policy_hidden_size=16
            )
            config.mcts.simulations = 24
            config.evaluation.random_opening_moves = 3
            config.evaluation.max_moves_per_game = 60
            config.evaluation.temperature = 0.0
            model = BoardGameNetwork((5, 6, 7), 7, config.model)
            # Exercise nonzero folded biases and a transfer scale.
            model.blocks[0].bn1.running_mean.normal_(std=0.1)
            model.blocks[0].bn2.running_var.uniform_(0.5, 1.5)
            model.blocks[0].set_residual_scale(0.17)
            path = tmp_path / "example.pt"
            save_checkpoint(path, model, config, iteration=24)
            yield path, model.eval()
    finally:
        torch.set_num_threads(threads)


def test_frozen_specialization_is_bitwise_exact(checkpoint):
    _, model = checkpoint
    samples = torch.randn(24, 1, 5, 6, 7)
    with torch.inference_mode():
        baseline = torch.jit.freeze(torch.jit.trace(model, samples[0]))
        candidate = connect4_cpu.specialize(baseline)
        if (
            sys.platform == "darwin"
            and platform.machine() == "arm64"
            and torch.__version__.split("+")[0] == "2.10.0"
        ):
            assert baseline is not candidate
        for sample in samples:
            for a, b in zip(baseline(sample), candidate(sample), strict=True):
                assert a.numpy().tobytes() == b.numpy().tobytes()


def test_reference_range_matches_seeds_openings_visits_and_outcomes(checkpoint, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import score_range

    path, _ = checkpoint
    play = AlphaZeroPipeline._play_evaluation_game
    move = Connect4Game.next_state
    search = MCTS.search
    trace = []

    def game(self, **kwargs):
        trace.append((kwargs["game_index"], kwargs["candidate_player"], kwargs["evaluation_seed"]))
        return play(self, **kwargs)

    def advance(self, state, action):
        trace.append(("move", state.current_player, action))
        return move(self, state, action)

    def choose(self, *args, **kwargs):
        result = search(self, *args, **kwargs)
        trace.append((result.visit_counts.tobytes(), result.root_value, result.action_values))
        return result

    monkeypatch.setattr(AlphaZeroPipeline, "_play_evaluation_game", game)
    monkeypatch.setattr(Connect4Game, "next_state", advance)
    monkeypatch.setattr(MCTS, "search", choose)

    def run(fast):
        trace.clear()
        rows, _ = score_range({"checkpoint_path": str(path)}, 3, 2, path.parent, fast_cpu=fast)
        assert trace[0] == (3, 1, 7 * 1_000_003 + 24 * 10_007 + 3 * 97 + 1)
        assert sum(r[0] == "move" for r in trace) == sum(r["moves"] for r in rows)
        return rows, trace.copy()

    baseline = run(False)
    assert run(True) == baseline
    monkeypatch.setattr(connect4_cpu, "_connect4", None)
    monkeypatch.setattr(connect4_cpu, "specialize", lambda model: model)
    assert run(True) == baseline
