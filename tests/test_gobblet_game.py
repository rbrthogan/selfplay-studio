"""Check the fast bitboards against independent stacks in absolute player order."""

import json
import random
from itertools import combinations_with_replacement, product

import numpy as np
import pytest
import torch

from selfplay.config.schema import MCTSConfig
from selfplay.games import create_game
from selfplay.games.gobblet import GobbletGame
from selfplay.games.gobblet.game import LIMIT
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import InferenceBatch, Move
from selfplay.search.mcts import MCTS
from selfplay.studio.design import CAPS, inspect_design
from selfplay.studio.portable import _frame
from selfplay.studio.replay import frame
from selfplay.studio.tryout import try_position


def play(*moves):
    game = create_game("gobblet")
    state = game.initial_state()
    for move in moves:
        state = game.next_state(state, game.parse_action(state, move))
    return state


def test_opening_reserve_order_and_cover_restrictions():
    game = GobbletGame()
    assert game.legal_actions(play()) == tuple(range(48, 64))
    state = play("XL A4", "XL D4", "L B4", "L D3")
    for move in ("S A1", "XL D3", "XL B4", "B4 D3", "D4 A1", "A4 D4", "A4 A4"):
        with pytest.raises(ValueError):
            game.parse_action(state, move)
    assert game.parse_action(state, "A4 -> B4") == 65
    assert game.parse_action(state, "M B2") == 25
    assert game.legal_action_mask(state).shape == (320,)
    assert frame(game, play("XL A4", "XL D4", "L B4", "L D3", "A4 B4"))["stacks"][1] == [3, 4]
    with pytest.raises(ValueError):
        game.next_state(state, 0)


def test_reserve_defense_reveal_and_simultaneous_lines():
    # Black covers one of three White tops from reserve, then White fills D4.
    moves = ["XL A1", "XL A4", "L B1", "L B4", "M C1", "M C4", "XL B4", "XL D4"]
    state = play(*moves)
    game = GobbletGame()
    assert frame(game, state)["stacks"][1] == [-3, 4]
    for move in ("B4 D1", "B4 C3"):
        end = play(*moves, move)
        assert end.winner == 1 and game.is_terminal(end)
        assert game.terminal_value(end, 0) == -1
        assert game.terminal_value(end, 1) == 1
        assert not game.legal_actions(end)
        assert game.serialize_state(end)["winning_cells"] == [0, 1, 2, 3]
        assert game.deserialize_state(game.serialize_state(end)) == end
    saved = play(*moves, "B4 C4")
    assert not game.is_terminal(saved)
    assert frame(game, saved)["stacks"][2] == [-2, 4]
    assert play(*moves, "S D1").winner == 0


def test_consecutive_cycles_and_move_limit():
    game = GobbletGame()
    start = ["XL A4", "XL D4"]
    cycle = ["A4 A3", "D4 D3", "A3 A4", "D3 D4"]
    almost = play(*start, *cycle, *cycle)
    assert not game.is_terminal(almost)
    end = play(*start, *(cycle * 3))
    assert end.repeated and game.is_terminal(end) and game.terminal_value(end, 0) == 0
    assert game.deserialize_state(game.serialize_state(end)) == end
    assert not game.legal_actions(end)
    assert play(*start, *cycle, *cycle, "L A1").history == ()
    assert CAPS["gobblet"] == LIMIT
    assert game.is_terminal(almost._replace(ply_count=LIMIT))


def test_upper_bound_across_all_visible_and_deployed_counts():
    # Ignore all opposing blockers, even those concealing a friendly piece.
    bounds = []
    for p in combinations_with_replacement(range(4), 4):
        for v in product(*(range(n + 1) for n in p)):
            board = sum(n * (16 - sum(v[i:])) for i, n in enumerate(v))
            reserve = sum(x < y for x, y in zip(p, (*p[1:], 3), strict=True)) * (16 - sum(v))
            bounds.append(board + reserve)
    assert max(bounds) == GobbletGame.max_legal_actions == 106


LINES = [(0, 5, 10, 15), (3, 6, 9, 12)]
for k in range(4):
    LINES.extend([range(k * 4, k * 4 + 4), range(k, 16, 4)])


def reference_moves(stacks, sign, racks):
    tops = [s[-1] if s else 0 for s in stacks]
    threats = set()
    for line in LINES:
        theirs = [i for i in line if tops[i] * sign < 0]
        if len(theirs) == 3:
            threats.update(theirs)
    moves = set()
    for dest, top in enumerate(tops):
        for size in racks:
            if size > abs(top) and (not top or dest in threats):
                moves.add(16 * (size - 1) + dest)
        for src, piece in enumerate(tops):
            if piece * sign > abs(top):
                moves.add(16 * (src + 4) + dest)
    return moves


def test_independent_rules_observations_and_bounds_through_random_games():
    rng = random.Random(791)
    game = GobbletGame()
    for _ in range(80):
        state = game.initial_state()
        stacks = [[] for _ in range(16)]
        racks = [[4, 4, 4], [4, 4, 4]]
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
                        for line in LINES
                    )
                ),
                None,
            )
            assert state.winner == winner
            assert game.is_terminal(state) == (winner is not None or ply == LIMIT or state.repeated)
            if game.is_terminal(state):
                break
            obs = np.zeros((9, 16), np.float32)
            obs[8] = ply / LIMIT
            for i, stack in enumerate(stacks):
                for piece in stack:
                    obs[abs(piece) - 1 + 4 * int(piece * sign < 0), i] = 1
            assert game._search_input_bytes(state) == obs.tobytes()
            assert np.array_equal(game.encode_state(state), obs.reshape(9, 4, 4))
            moves = game.legal_actions(state)
            assert set(moves) == reference_moves(stacks, sign, racks[player])
            assert 0 < len(set(moves)) == len(moves) <= game.max_legal_actions
            move = rng.choice(moves)
            assert game.parse_action(state, game.action_to_string(state, move)) == move
            source, dest = divmod(move, 16)
            if source < 4:
                racks[player][racks[player].index(source + 1)] -= 1
                piece = sign * (source + 1)
            else:
                piece = stacks[source - 4].pop()
            stacks[dest].append(piece)
            state = game.next_state_unchecked(state, move)


def test_playtest_and_offline_frame_preserve_layers(tmp_path):
    design = inspect_design("# Gobblet\n<!-- selfplay: gobblet -->", tmp_path)
    public = try_position(design, [48, 63, 33, 46, 78])["frame"]
    assert public["board"][3][2] == 1 and public["stacks"][14] == [-3, 4]
    assert _frame(public, "gobblet") == public
    for bad in ([1, 1], [True], [-1], [1, 3, -2], [5]):
        with pytest.raises(ValueError):
            _frame(dict(public, stacks=[*public["stacks"][:14], bad, []]), "gobblet")
    with pytest.raises(ValueError, match="not legal"):
        try_position(design, [22])


def test_packed_inputs_match_generic_search():
    class Generic(GobbletGame):
        _search_identity = False
        _search_input_bytes = None

        def encode_state(self, state):
            return GobbletGame().encode_state(state)

    class Policy(torch.nn.Module):
        def forward(self, inputs):
            logits = torch.arange(320, dtype=torch.float32).sin().repeat(len(inputs), 1)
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
                    [play(), play("XL A1", "XL D4"), play("XL A3", "XL A2", "L B2")]
                )
            ]
        )

    for fast, plain in zip(search(GobbletGame()), search(Generic()), strict=True):
        assert fast.action == plain.action and fast.root_value == plain.root_value
        np.testing.assert_array_equal(fast.visit_counts, plain.visit_counts)
        np.testing.assert_array_equal(fast.action_values, plain.action_values)
