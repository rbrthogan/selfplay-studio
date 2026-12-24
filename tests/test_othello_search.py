"""Parity of the optional Othello search kernel with the public rules."""

import random

import numpy as np
import pytest
import torch

from selfplay.config.schema import MCTSConfig, ModelConfig
from selfplay.games.othello import OthelloGame, OthelloState
from selfplay.games.othello.game import PASS_ACTION
from selfplay.models import BoardGameNetwork
from selfplay.search import batch
from selfplay.search.mcts import MCTS

step = getattr(batch._puct, "othello_step", None)
native = pytest.mark.skipif(step is None, reason="Native Othello search unavailable")


def test_incomplete_extension_and_different_custom_rules_keep_the_generic_path(monkeypatch):
    from types import SimpleNamespace

    class Variant(OthelloGame):
        pass

    monkeypatch.setattr(batch, "_puct", SimpleNamespace(othello_batch=object()))
    assert batch.native_board_kernel(OthelloGame()) is None
    monkeypatch.setattr(batch, "native_othello_available", lambda: True)
    assert batch.native_board_kernel(OthelloGame()) is not None
    assert batch.native_board_kernel(Variant()) is None


def check_step(game, state, action):
    child = game.next_state(state, action)
    encoded = game.encode_state(state).tobytes()
    key = batch._puct.othello_key(encoded)
    assert batch._puct.othello_batch((key,)) == encoded
    result = step(key, action)
    if game.is_terminal(child):
        assert result == game.terminal_value(child, game.current_player(child))
    else:
        child_key, legal = result
        assert child_key == batch._puct.othello_key(game.encode_state(child).tobytes())
        assert legal == tuple(game.legal_actions(child))


@native
def test_native_all_alternatives_and_planes_through_whole_games():
    rng = random.Random(7)
    game = OthelloGame()
    for _ in range(24):
        state = game.initial_state()
        while not game.is_terminal(state):
            legal = game.legal_actions(state)
            for action in legal:
                check_step(game, state, action)
            state = game.next_state(state, rng.choice(legal))


@native
def test_native_double_pass_full_board_tie_and_saturated_ply():
    game = OthelloGame()
    state = OthelloState((1,) * 63 + (0,), 1, ply_count=70)
    check_step(game, state, PASS_ACTION)
    check_step(game, game.next_state(state, PASS_ACTION), PASS_ACTION)
    # A1 flips only B1 (the vertical and diagonal neighbours are friendly).
    board = [1] * 64
    board[0] = 0
    board[1] = -1
    board[32:] = [-1] * 32
    check_step(game, OthelloState(tuple(board), 0), 0)
    assert game.terminal_value(game.next_state(OthelloState(tuple(board), 0), 0), 1) == 0


@native
def test_native_rejects_bad_inputs():
    game = OthelloGame()
    encoded = game.encode_state(game.initial_state()).tobytes()
    with pytest.raises(ValueError):
        batch._puct.othello_key(encoded[:-1])
    encoded = batch._puct.othello_key(encoded)
    with pytest.raises(ValueError):
        batch._puct.othello_batch((encoded, b"wrong"))
    for action in (-1, 0, 27, PASS_ACTION, 65):
        with pytest.raises(ValueError):
            step(encoded, action)
    with pytest.raises(ValueError):
        step(encoded[:-1], 19)


@native
@pytest.mark.parametrize("noise", [False, True])
def test_native_search_matches_generic_for_visits_values_and_rng(monkeypatch, noise):
    game = OthelloGame()
    torch.manual_seed(7)
    model = BoardGameNetwork(
        game.observation_shape, game.action_size, ModelConfig(channels=8, residual_blocks=1)
    )
    states = []
    rng = random.Random(97)
    state = game.initial_state()
    while not game.is_terminal(state):
        if state.ply_count in (0, 9, 28, 54, 57, 59) or game.legal_actions(state) == [PASS_ACTION]:
            states.append(state)
        state = game.next_state(state, rng.choice(game.legal_actions(state)))

    def search():
        trees = [
            MCTS(game, lambda _: None, MCTSConfig(simulations=128), np.random.default_rng(i))
            for i in range(len(states))
        ]
        inference = batch.InferenceBatch(model, torch.device("cpu"), width=4)
        results = inference.search(
            [batch.Move(tree, state, 1.0, noise) for tree, state in zip(trees, states, strict=True)]
        )
        return results, [tree.rng.random() for tree in trees], list(inference.cache)

    actual, rng_after, keys = search()
    packed = batch._puct.othello_batch(tuple(keys))
    monkeypatch.setattr(batch, "_puct", None)
    reference, expected_rng, expected_keys = search()
    assert rng_after == expected_rng and packed == b"".join(expected_keys)
    for result, expected in zip(actual, reference, strict=True):
        assert result.action == expected.action
        assert result.action_values == expected.action_values
        assert result.root_value == expected.root_value
        np.testing.assert_array_equal(result.visit_counts, expected.visit_counts)


def test_only_noise_free_roots_survive_across_evaluation_waves(monkeypatch):
    game = OthelloGame()
    initial = game.initial_state()
    left, right = [game.next_state(initial, a) for a in game.legal_actions(initial)[:2]]
    cfg = ModelConfig(channels=8, residual_blocks=1)
    model = BoardGameNetwork(game.observation_shape, game.action_size, cfg).eval()
    inference = batch.InferenceBatch(model, torch.device("cpu"), width=4)
    # Two four-action roots fit, a third forces replacement.
    monkeypatch.setattr(batch, "_ROOT_LIMIT", 2 * (1536 + 4 * 208))

    def play(state, seed, *, noise=False, group=inference):
        rng = np.random.default_rng(seed)
        tree = MCTS(game, lambda _: None, MCTSConfig(simulations=16), rng)
        result = group.search([batch.Move(tree, state, 1.0, noise)])[0]
        return result, rng.random()

    play(initial, 10)
    play(left, 11)
    play(initial, 12)
    play(right, 13)
    assert {key[1] for key in inference.roots} == {initial, right}
    assert inference._root_bytes <= batch._ROOT_LIMIT
    before = inference.calls
    hit, drawn = play(initial, 14)
    assert inference.reused == 2 and inference.calls == before
    fresh = batch.InferenceBatch(model, torch.device("cpu"), width=4)
    other, expected = play(initial, 14, group=fresh)
    assert (hit.action, hit.action_values, drawn) == (other.action, other.action_values, expected)
    np.testing.assert_array_equal(hit.visit_counts, other.visit_counts)
    play(initial, 15, noise=True)
    assert inference.reused == 2
