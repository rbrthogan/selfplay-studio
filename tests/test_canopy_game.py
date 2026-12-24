"""Cross-check the bitboards against stacks kept in absolute player order."""

import json
import random

import numpy as np
import pytest
import torch

from selfplay.config.schema import MCTSConfig
from selfplay.games import create_game
from selfplay.games.canopy import CanopyGame
from selfplay.games.canopy.game import LIMIT
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import InferenceBatch, Move
from selfplay.search.mcts import MCTS
from selfplay.studio.design import CAPS, inspect_design
from selfplay.studio.portable import _frame
from selfplay.studio.replay import frame
from selfplay.studio.tryout import try_position


def play(*moves):
    game = create_game("canopy")
    state = game.initial_state()
    for move in moves:
        state = game.next_state(state, game.parse_action(state, move))
    return state


def test_opening_and_reserve_exhaustion():
    game = CanopyGame()
    start = game.initial_state()
    assert len(game.legal_actions(start)) == 26
    assert game.observation_shape == (7, 3, 3)
    assert game.action_size == 108
    for move in ("L B2", "A1 B2", "S D4", "B2", "zz"):
        with pytest.raises(ValueError):
            game.parse_action(start, move)
    state = play("s b2", "Medium → B2", "S A1", "S C3")
    for move in ("S B3", "A1 C3", "B2 B3", "A1 A1", "C3 A3", "L B2"):
        with pytest.raises(ValueError):
            game.parse_action(state, move)
    assert game.parse_action(state, "A1 -> A2") == 84
    assert game.parse_action(state, "M C3") == 11
    assert game.legal_action_mask(state).shape == (108,)
    assert game.serialize_state(start)["stacks"] == [[] for _ in range(9)]


def test_cover_reveal_and_simultaneous_lines():
    game = CanopyGame()
    # Tide is hidden at A3. Ember lands on C1, completing two lines at once.
    state = play("S A1", "S A3", "L A3", "S B3", "M B1", "M C3")
    assert not game.is_terminal(state)
    assert frame(game, state)["stacks"][0] == [-1, 3]
    assert game.encode_state(state)[3, 0, 0] == 1
    for move in ("A3 C1", "A3 C2"):
        end = game.next_state(state, game.parse_action(state, move))
        assert end.winner == 1 and game.is_terminal(end)
        assert game.terminal_value(end, 0) == -1
        assert game.terminal_value(end, 1) == 1
        assert not game.legal_actions(end)
        assert game.serialize_state(end)["winning_cells"] == [0, 1, 2]
        assert game.deserialize_state(game.serialize_state(end)) == end
    # Covering one of the opposing owls breaks the exposed line.
    saved = game.next_state(state, game.parse_action(state, "A3 B3"))
    assert not game.is_terminal(saved)
    assert frame(game, saved)["stacks"][1] == [-1, 3]


def test_clock_is_observed_and_draw_is_terminal():
    game = CanopyGame()
    cycle = ["A3 A2", "C3 C2", "A2 A3", "C2 C3"]
    a = play("L A3", "L C3")
    b = play("L A3", "L C3", *cycle)
    assert a.own == b.own and a.other == b.other
    assert not np.array_equal(game.encode_state(a), game.encode_state(b))
    end = play("L A3", "L C3", *(cycle * 14), *cycle[:2])
    assert end.ply_count == LIMIT == CAPS["canopy"]
    assert game.is_terminal(end) and game.terminal_value(end, 0) == 0
    assert not game.legal_actions(end)


def reference_moves(stacks, sign):
    result = set()
    for source in range(12):
        if source < 3:
            piece = sign * (source + 1)
            if sum(piece in stack for stack in stacks) == 2:
                continue
        else:
            stack = stacks[source - 3]
            if not stack or stack[-1] * sign < 0:
                continue
            piece = stack[-1]
        for dest, stack in enumerate(stacks):
            if dest == 4 and abs(piece) == 3:
                continue
            if not stack or abs(stack[-1]) < abs(piece):
                result.add(9 * source + dest)
    return result


def test_independent_rules_observations_and_bounds_through_random_games():
    lines = [(0, 4, 8), (2, 4, 6)]
    for k in range(3):
        lines.extend([(3 * k, 3 * k + 1, 3 * k + 2), (k, k + 3, k + 6)])
    rng = random.Random(791)
    game = CanopyGame()
    for _ in range(100):
        state = game.initial_state()
        stacks = [[] for _ in range(9)]
        for ply in range(LIMIT + 1):
            player, sign = ply % 2, 1 - 2 * (ply % 2)
            payload = game.serialize_state(state)
            assert payload["stacks"] == stacks
            assert game.deserialize_state(json.loads(json.dumps(payload))) == state
            winner = next(
                (
                    p
                    for p in (player, 1 - player)
                    if any(
                        all(stacks[i] and stacks[i][-1] * (1 - 2 * p) > 0 for i in line)
                        for line in lines
                    )
                ),
                None,
            )
            assert state.winner == winner
            assert game.is_terminal(state) == (winner is not None or ply == LIMIT)
            if game.is_terminal(state):
                break
            obs = np.zeros((7, 9), np.float32)
            obs[6] = ply / LIMIT
            for i, stack in enumerate(stacks):
                for piece in stack:
                    obs[abs(piece) - 1 + 3 * int(piece * sign < 0), i] = 1
            assert game._search_input_bytes(state) == obs.tobytes()
            assert np.array_equal(game.encode_state(state), obs.reshape(7, 3, 3))
            moves = game.legal_actions(state)
            assert set(moves) == reference_moves(stacks, sign)
            assert 0 < len(set(moves)) == len(moves) <= game.max_legal_actions == 40
            move = rng.choice(moves)
            assert game.parse_action(state, game.action_to_string(state, move)) == move
            source, dest = divmod(move, 9)
            piece = sign * (source + 1) if source < 3 else stacks[source - 3].pop()
            stacks[dest].append(piece)
            state = game.next_state_unchecked(state, move)


def test_playtest_and_offline_frame_preserve_all_three_layers(tmp_path):
    design = inspect_design("# Canopy\n<!-- selfplay: canopy -->", tmp_path)
    position = try_position(design, [0, 9, 18])
    public = position["frame"]
    assert public["board"][0][0] == 1 and public["stacks"][0] == [1, -2, 3]
    assert _frame(public, "canopy") == public
    for bad in ([1, 1], [True], [-1], [1, 3, -2], [4]):
        with pytest.raises(ValueError):
            _frame(dict(public, stacks=[bad, *public["stacks"][1:]]), "canopy")
    with pytest.raises(ValueError, match="not legal"):
        try_position(design, [22])


def test_batch_gather_and_packed_inputs_match_generic_search():
    class Generic(CanopyGame):
        _search_identity = False
        _search_input_bytes = None

        def encode_state(self, state):
            return CanopyGame().encode_state(state)

    class Policy(torch.nn.Module):
        def forward(self, inputs):
            logits = torch.arange(108, dtype=torch.float32).sin().repeat(len(inputs), 1)
            return logits, inputs.mean(dim=(1, 2, 3))

    def search(game):
        model = Policy().eval()
        device = torch.device("cpu")
        evaluator = TorchPolicyValueEvaluator(game, model, device)
        batch = InferenceBatch(model, device, width=3)
        config = MCTSConfig(simulations=96)
        return batch.search(
            [
                Move(MCTS(game, evaluator, config, np.random.default_rng(i)), state, 0, False)
                for i, state in enumerate(
                    [play(), play("S A1", "M A1"), play("S A3", "L A2", "M B2")]
                )
            ]
        )

    for fast, plain in zip(search(CanopyGame()), search(Generic()), strict=True):
        assert fast.action == plain.action and fast.root_value == plain.root_value
        np.testing.assert_array_equal(fast.visit_counts, plain.visit_counts)
        np.testing.assert_array_equal(fast.action_values, plain.action_values)
