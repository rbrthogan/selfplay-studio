"""Sparse game policies and frozen evaluation caches across board layouts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.config.schema import MCTSConfig, ModelConfig
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.search import batch
from selfplay.search.mcts import MCTS
from selfplay.studio.curriculum import actor_widths
from selfplay.studio.devices import search_capacity
from selfplay.studio.worker import evaluation_layout


@pytest.mark.parametrize(
    ("name", "expected", "evaluation"),
    [
        ("othello", [32, 32, 16], (32, 42, 98)),
        ("go9x9", [32, 32, 16], (32, 34, 84)),
        ("chess", [8, 4, 4], (6, 6, 18)),
    ],
)
def test_policy_width_and_legal_branching_are_independent(name, expected, evaluation):
    game = create_game(name)
    settings = SimpleNamespace(search_device="mps", self_play_workers=16)
    tiers = ["Medium", "Large", "XLarge"]
    assert actor_widths(game, 150, settings, tiers) == dict(zip(tiers, expected, strict=True))
    assert evaluation_layout(game, 500, 150, 384) == evaluation


def test_custom_game_can_bound_edges_but_dense_targets_are_still_full_price():
    game = SimpleNamespace(observation_shape=(22, 8, 8), action_size=4672)
    dense = search_capacity(game, 150, 384, training=True)
    for bad in [None, True, 0, -1, 3.5, 5000]:
        game.max_legal_actions = bad
        assert search_capacity(game, 150, 384, training=True) == dense
    game.max_legal_actions = 100
    games, trees = search_capacity(game, 150, 384, training=True)
    assert games == dense[0] and trees > dense[1]
    assert search_capacity(game, 150, 384)[0] > games


def test_lru_preserves_history_and_budget_when_same_board_is_repeated(monkeypatch):
    game = create_game("chess")
    initial = game.initial_state()
    key = game.repetition_key(initial)
    again = replace(initial, repetition_counts=((key, 2),))
    third = game.next_state(initial, game.parse_action(initial, "e4"))
    np.testing.assert_array_equal(game.encode_state(initial), game.encode_state(again))
    model = BoardGameNetwork(
        game.observation_shape, game.action_size, ModelConfig(channels=8, residual_blocks=1)
    ).eval()
    group = batch.InferenceBatch(model, torch.device("cpu"), width=4)

    def search(state, seed):
        tree = MCTS(game, lambda _: None, MCTSConfig(simulations=8), np.random.default_rng(seed))
        return group.search([batch.Move(tree, state, 1.0, False)])[0]

    result = search(initial, 7)
    cost = group._root_bytes
    monkeypatch.setattr(batch, "_ROOT_LIMIT", 2 * cost + 256)
    search(again, 8)
    assert group.reused == 0 and len(group.roots) == 2
    cached = search(initial, 7)
    assert group.reused == 1
    np.testing.assert_array_equal(result.visit_counts, cached.visit_counts)
    search(third, 9)
    assert {k[1] for k in group.roots} == {initial, third}
    assert group._root_bytes <= batch._ROOT_LIMIT
