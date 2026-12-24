"""Sparse action counts size search without changing move IDs or training targets."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.config.schema import MCTSConfig
from selfplay.games import create_game
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import ActorSearch, Move
from selfplay.search.mcts import MCTS
from selfplay.studio.curriculum import actor_widths
from selfplay.studio.design import validate_game
from selfplay.studio.devices import search_capacity
from selfplay.studio.rules import DesignedGame

RULES = """
const spec = {rows: 1, cols: 2, actions: 1024, maxMoves: 4, opening: 1, features: 0};
function initial() {
    return {board:[0,0], player:0, turn:0, legal:[1023], outcome:null, extra:[]};
}
function step(s,a) {
    s.turn++;
    s.player = 1 - s.player;
    s.legal = s.turn===1 ? [0,1023] : [];
    if (!s.legal.length) s.outcome=2;
    return s;
}
"""


RARE = """
const spec = {rows:1, cols:2, actions:1024, opening:1, features:0, maxMoves:4};
function initial() {
  return {board:[0,0], player:0, turn:0, legal:[0,1,2,3,4,5,6,7], outcome:null, extra:[]};
}
function step(s,a) {
  s.turn++;
  s.player=1-s.player;
  s.board[0] = 1;
  s.legal = s.turn===1 && a===4 ? [0,1,2,3,4,5,6,7,1023] : [];
  if(!s.legal.length) s.outcome=2;
  return s;
}
"""


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("field", ["", "8", "1", "null", "'invalid'"])
def test_rules_alone_determine_legal_moves_even_after_validation(fallback, field):
    source = RARE + (f"spec.maxLegalActions={field};" if field else "")
    game = DesignedGame(source)
    if fallback:
        game._decode = None
    # None of the six sampled openings takes action 4.
    assert validate_game(game, game.cap) == [1] * 6
    state = game.next_state(game.initial_state(), 4)
    assert game.legal_actions(state) == (*range(8), 1023)
    assert game.deserialize_state(game.serialize_state(state)) == state
    assert game.is_terminal(game.next_state(state, 1023))


def test_training_estimate_is_independent_of_rules_bounds_and_dense_targets():
    game = DesignedGame(RULES)
    assert game.max_legal_actions == game.action_size == 1024
    dense = search_capacity(game, 4, 256, training=True)
    evaluation = search_capacity(game, 4, 256)
    cache_size = game.transition.cache_info().maxsize
    validate_game(game, game.cap)
    assert game.transition.cache_info().maxsize > cache_size
    pending, trees = search_capacity(game, 4, 256, training=True)
    assert pending == dense[0] and trees > dense[1]
    assert search_capacity(game, 4, 256) == evaluation
    assert game.max_legal_actions == 1024
    state = game.next_state(game.initial_state(), 1023)
    mask = game.legal_action_mask(state)
    assert mask.shape == (1024,)
    np.testing.assert_array_equal(np.flatnonzero(mask), [0, 1023])
    assert game.is_terminal(game.next_state(state, 1023))


@pytest.mark.parametrize("noise", [False, True])
def test_unseen_dense_turn_reduces_concurrency_and_finishes_every_search(noise):
    source = RARE.replace("[0,1,2,3,4,5,6,7,1023]", "Array.from({length:1024}, (_,i)=>i)")
    game = DesignedGame(source)
    validate_game(game, game.cap)
    settings = SimpleNamespace(self_play_workers=16, search_device="mps")
    assert actor_widths(game, game.cap, settings, ["Medium"])["Medium"] == 32
    cache_size = game.transition.cache_info().maxsize

    class Fixed(torch.nn.Module):
        def forward(self, inputs):
            return torch.zeros(len(inputs), 1024), torch.zeros(len(inputs))

    evaluator = TorchPolicyValueEvaluator(game, Fixed(), torch.device("cpu"))
    actor = ActorSearch(evaluator, 32)
    config = MCTSConfig(simulations=256)

    def move(state, seed):
        return Move(MCTS(game, evaluator, config, np.random.default_rng(seed)), state, 0.0, noise)

    start = game.initial_state()
    for i in range(8):
        actor.add(i, move(start, i))
    # A rare position appears while smaller searches are already in flight.
    state = game.next_state(start, 4)
    assert len(state.legal) == 1024 and game.transition.cache_info().maxsize < cache_size
    limit = search_capacity(game, game.cap, 256, training=True)[1]
    assert limit == 5
    for i in range(8, 16):
        actor.add(i, move(state, i))
    assert actor.batch.searches == 8
    results = {}
    for _ in range(100):
        results.update(actor.advance(16))
        if not actor.moves:
            break
        if len(results) >= 8:
            assert actor.batch.searches - len(results) <= limit
    assert set(results) == set(range(16))
    assert actor.batch.searches == 16
    for i in range(8, 16):
        _, result = results[i]
        assert result.legal_actions == tuple(range(1024))
        assert result.visit_counts.sum() == config.simulations - 1

    # Compare the last queued search to the same seed run alone.
    single = ActorSearch(evaluator, 1)
    single.add(15, move(state, 15))
    reference, expected = single.advance(256)[15]
    actual, queued = results[15]
    np.testing.assert_array_equal(queued.visit_counts, expected.visit_counts)
    assert queued.action == expected.action
    assert actual.tree.rng.random() == reference.tree.rng.random()


@pytest.mark.parametrize("invalid", ["[0,0]", "[0,1024]", "[-1,4]"])
def test_duplicate_and_out_of_range_ids_still_fail(invalid):
    game = DesignedGame(RULES.replace("legal:[1023]", "legal:" + invalid))
    with pytest.raises(ValueError):
        game.initial_state()


@pytest.mark.parametrize("name, expected", [("chess", 5), ("checkers", 16)])
def test_long_game_apple_gpu_capacity(name, expected):
    settings = SimpleNamespace(self_play_workers=16, search_device="mps")
    game = create_game(name)
    assert actor_widths(game, 512, settings, ["Medium"])["Medium"] == expected
    assert expected <= min(search_capacity(game, 512, 256, training=True))
    if name == "chess":
        settings.search_device = "cuda:0"
        assert actor_widths(game, 512, settings, ["Medium"])["Medium"] == 4
