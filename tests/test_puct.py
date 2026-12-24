"""Exact numerical parity for the optional batched search accelerator."""

from pathlib import Path

import numpy as np
import pytest
import torch

from selfplay.config.schema import MCTSConfig
from selfplay.games import create_game
from selfplay.search import MCTS, batch
from selfplay.studio.rules import DesignedGame

TWO_PLY = """
const spec = {rows:1, cols:1, actions:3, maxMoves:4, opening:1, features:0};
function initial() {
  return {board:[0], legal:[2,0], player:0, turn:0, outcome:null, extra:[], moves:0};
}
function step(s, a) {
  s.moves++;
  s.board[0] = a - 1;
  s.turn = Math.floor(s.moves / 2);
  s.player = s.turn % 2;
  if (s.moves === 4) {
    s.legal = [];
    s.outcome = a === 2 ? 0 : 1;
  }
  return s;
}
"""


class Policy(torch.nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.logits = torch.linspace(-1, 1, actions)

    def forward(self, inputs):
        return self.logits.expand(len(inputs), -1), inputs.flatten(1).mean(1)


def run(game, simulations):
    policy = Policy(game.action_size)
    engine = batch.InferenceBatch(policy, torch.device("cpu"))
    moves = []
    for seed, noise in enumerate((True, True, False, False)):
        config = MCTSConfig(simulations=simulations)
        tree = MCTS(game, policy, config, np.random.default_rng(seed))
        moves.append(batch.Move(tree, game.initial_state(), float(seed % 2), noise))
    out = []
    for _ in range(2):
        for move, result in zip(moves, engine.search(moves), strict=True):
            out.append(
                (
                    result.action,
                    result.root_value,
                    result.legal_actions,
                    result.action_values,
                    result.visit_counts.tobytes(),
                    result.improved_policy.tobytes(),
                    move.tree.rng.bit_generator.state,
                )
            )
    return out, engine.calls, engine.positions, engine.reused, engine.unique


@pytest.mark.skipif(batch._puct is None, reason="Optional native extension is absent.")
@pytest.mark.parametrize("name", ["connect4", "go9x9", "lanterns", "two-ply"])
@pytest.mark.parametrize("simulations", [2, 384])
def test_native_matches_python_for_noise_and_reused_roots(name, simulations, monkeypatch):
    if name == "lanterns":
        path = Path(__file__).parents[1] / "src/selfplay/studio/examples/lanterns-offline.md"
        source = path.read_text(encoding="utf-8").split("```selfplay-js")[1].split("```")[0]
        game = DesignedGame(source)
    elif name == "two-ply":
        game = DesignedGame(TWO_PLY)
    else:
        game = create_game(name)
    native = run(game, simulations)
    monkeypatch.setattr(batch, "_puct", None)
    assert native == run(game, simulations)


def test_connect4_tensor_step_matches_every_plane_and_terminal_result():
    engine = batch._connect4_kernel()
    if engine is None:
        pytest.skip("Optional Connect 4 extension is absent.")
    game = create_game("connect4")
    rng = np.random.default_rng(42)
    # Include a draw and a win on the very last square.
    paths = [
        "506204610260302432410521251335463466534511",
        "421626306653441500533461533061155122242004",
    ]
    terminal = set()
    for path in [*paths, *([""] * 64)]:
        state = game.initial_state()
        while not game.is_terminal(state):
            encoded = game.encode_state(state).tobytes()
            choices = game.legal_actions(state)
            for column in choices:
                child = game.next_state(state, column)
                packed = engine.input_key(encoded)
                assert engine.input_planes(packed) == encoded
                actual = engine.input_step(packed, column)
                if game.is_terminal(child):
                    assert actual == game.terminal_value(child, child.current_player)
                    if child.ply_count == 42:
                        terminal.add(actual)
                else:
                    key, mask = actual
                    assert engine.input_planes(key) == game.encode_state(child).tobytes()
                    assert key == engine.input_key(game.encode_state(child).tobytes())
                    assert list(batch._COLUMNS[mask]) == game.legal_actions(child)
            move = int(path[state.ply_count]) if path else int(rng.choice(choices))
            state = game.next_state(state, move)
    assert terminal == {0, -1}


def test_connect4_tensor_step_checks_lengths_and_columns():
    engine = batch._connect4_kernel()
    if engine is None:
        pytest.skip("Optional Connect 4 extension is absent.")
    game = create_game("connect4")
    state = game.initial_state()
    for _ in range(6):
        state = game.next_state(state, 1)
    encoded = game.encode_state(state).tobytes()
    with pytest.raises(ValueError):
        engine.input_key(encoded[:-1])
    raw = engine.input_key(encoded)
    with pytest.raises(ValueError):
        engine.input_planes(raw[:-1])
    for key, col in [(raw[:-1], 0), (raw + b"x", 0), (raw, -1), (raw, 7), (raw, 1)]:
        with pytest.raises(ValueError):
            engine.input_step(key, col)


@pytest.mark.skipif(batch._puct is None, reason="Optional native extension is absent.")
def test_connect4_native_tree_still_works_without_the_tensor_kernel(monkeypatch):
    game = create_game("connect4")
    expected = run(game, 160)
    monkeypatch.setattr(batch, "_connect4_kernel", lambda: None)
    assert run(game, 160) == expected


def test_connect4_compact_keys_retain_different_last_moves_on_the_same_board():
    engine = batch._connect4_kernel()
    if engine is None:
        pytest.skip("Optional Connect 4 extension is absent.")
    game = create_game("connect4")

    def position(*columns):
        state = game.initial_state()
        for column in columns:
            state = game.next_state(state, column)
        return state

    a, b = position(0, 1, 2, 3), position(2, 3, 0, 1)
    assert a.board == b.board
    assert a.last_action != b.last_action
    keys = [engine.input_key(game.encode_state(state).tobytes()) for state in (a, b)]
    assert len(keys[0]) == len(keys[1]) == 24
    assert keys[0] != keys[1]


@pytest.mark.skipif(batch._expand_logits is None, reason="Optional native extension is absent.")
@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_native_logits_fall_back_to_uniform_for_a_nonfinite_input(nonfinite):
    engine = batch._puct
    tree = engine.create(1.0)
    engine.expand_logits(tree, [1.0, nonfinite, -20.0], batch._COMPENSATED_SUM)
    for i in range(3):
        assert engine.choose(tree) == (0, i)
        engine.update(tree, 0.0, True, True)
    assert engine.stats(tree) == [(1, 0.0)] * 3

    tree = engine.create(1.0)
    with pytest.raises(ValueError):
        engine.expand_logits(tree, [], batch._COMPENSATED_SUM)
    with pytest.raises(TypeError):
        engine.expand_logits(tree, [1.0, "x"], batch._COMPENSATED_SUM)
    # A bad expansion must leave the tree reusable.
    engine.expand_logits(tree, [-999.0, 0.0, 999.0], batch._COMPENSATED_SUM)
    assert engine.choose(tree) == (0, 2)


def test_connect4_writable_batch_matches_each_canonical_input_in_order():
    engine = batch._connect4_kernel()
    if engine is None:
        pytest.skip("Optional Connect 4 extension is absent.")
    game = create_game("connect4")
    state = game.initial_state()
    values = []
    for move in "506204610260302432410521251335463466534511":
        values.append(game.encode_state(state).tobytes())
        state = game.next_state(state, int(move))
    selected = [values[i] for i in (0, 40, 4, 17, 7, 4, 41)]
    keys = tuple(map(engine.input_key, selected))
    packed = engine.input_batch(keys)
    assert packed == b"".join(selected)
    packed[0] ^= 1
    assert engine.input_batch(keys) == b"".join(selected)
    assert engine.input_batch(()) == b""
    with pytest.raises(TypeError):
        engine.input_batch(list(keys))
    for bad in (keys[0][:-1], keys[0] + b"x", 42, None):
        with pytest.raises(ValueError):
            engine.input_batch((keys[0], bad))


@pytest.mark.parametrize("name", ["lanterns", "orrery"])
def test_designed_batch_uses_exact_plane_keys_in_cache_order(name, monkeypatch):
    path = Path(__file__).parents[1] / f"src/selfplay/studio/examples/{name}-offline.md"
    game = DesignedGame(path.read_text(encoding="utf-8").split("```selfplay-js")[1].split("```")[0])
    root = game.initial_state()
    model = Policy(game.action_size)
    engine = batch.InferenceBatch(model, torch.device("cpu"), width=3)
    calls = []

    def predict(observations, count):
        calls.append(np.asarray(observations))
        return np.zeros((count, game.action_size), np.float32), [0.0] * count

    monkeypatch.setattr(engine, "_predict", predict)
    states = [game.next_state(root, action) for action in root.legal[:7]]
    states.insert(1, states[0])
    moves = [
        batch.Move(
            MCTS(game, model, MCTSConfig(simulations=1), np.random.default_rng(i)), s, 0, True
        )
        for i, s in enumerate(states)
    ]
    engine.search(moves)
    arrays = [game.encode_state(s) for s in states[1:]]
    keys = [a.tobytes() for a in arrays]
    assert list(engine.cache) == keys
    assert [len(call) for call in calls] == [3, 3, 1]
    assert all(call.flags.c_contiguous and call.flags.writeable for call in calls)
    assert np.concatenate(calls).tobytes() == b"".join(keys)
    engine.search(moves)
    assert len(calls) == 3
    engine._infer({keys[0]: game.observation_shape, b"ordinary": arrays[1]})
    assert calls[-1].tobytes() == keys[0] + keys[1]


def test_connect4_batch_width_and_mixed_observations(monkeypatch):
    engine = batch._connect4_kernel()
    if engine is None:
        pytest.skip("Optional Connect 4 extension is absent.")
    game = create_game("connect4")
    first = game.initial_state()
    states = [first, *(game.next_state(first, i) for i in range(7))]
    arrays = [game.encode_state(s) for s in states]
    keys = [engine.input_key(a.tobytes()) for a in arrays]
    subject = batch.InferenceBatch(Policy(7), torch.device("cpu"), width=3)
    calls = []

    def predict(observations, count):
        calls.append(np.asarray(observations))
        return np.zeros((count, 7), np.float32), [0.0] * count

    monkeypatch.setattr(subject, "_predict", predict)
    subject._infer(dict.fromkeys(keys))
    assert [len(call) for call in calls] == [3, 3, 2]
    assert all(call.flags.c_contiguous and call.flags.writeable for call in calls)
    np.testing.assert_array_equal(np.concatenate(calls), arrays)
    assert list(subject.cache) == keys
    calls.clear()
    subject._infer({keys[0]: None, b"ordinary": arrays[1], keys[3]: None})
    np.testing.assert_array_equal(calls[0], [arrays[0], arrays[1], arrays[3]])


@pytest.mark.parametrize("past_limit", [False, True])
def test_compact_keys_retain_rolling_cache_eviction_boundary(past_limit):
    # The free slot after an eviction determines which seeded game starts next.
    # Charge each key as if its five full float32 input planes were still stored.
    if batch._connect4_kernel() is None or batch._puct is None:
        pytest.skip("Optional Connect 4 extensions are absent.")
    game = create_game("connect4")
    model = Policy(7)
    engine = batch.InferenceBatch(model, torch.device("cpu"), width=1)
    cost = game.encode_state(game.initial_state()).nbytes + game.action_size * 4 + 256
    maximum = (32 * 1024**2) // cost
    previous = maximum if past_limit else maximum - 1
    sample = (np.zeros(game.action_size, np.float32), 0.0)
    engine.cache = dict.fromkeys((i.to_bytes(4, "little") for i in range(previous)), sample)
    mcts = MCTS(game, model, MCTSConfig(simulations=2), np.random.default_rng(42))
    frontier = batch._Frontier(engine)
    frontier.add(0, batch.Move(mcts, game.initial_state(), 0.0, False))
    assert not frontier.advance(1)
    assert engine.calls == 1
    assert len(engine.cache) == (0 if past_limit else maximum)
    assert 0 in frontier.advance()
