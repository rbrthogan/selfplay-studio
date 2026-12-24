from __future__ import annotations

import json

import numpy as np
import pytest

from selfplay.evaluation.optimality import verify_policy
from selfplay.evaluation.reference_bots import TicTacToePerfectBot
from selfplay.games.tictactoe.game import TicTacToeGame
from selfplay.studio.rules import DesignedGame


def test_every_tic_tac_toe_state_allows_any_optimal_tie():
    bot = TicTacToePerfectBot()
    rng = np.random.default_rng(42)

    def choose(states):
        # Always take the first of the reference bot's equally good moves.
        return [bot.select_action(s, rng).move_distribution[0][0] for s in states]

    report = verify_policy(TicTacToeGame(), choose, seconds=20)
    assert report.status == "perfect"
    # Full states distinguish the most recent action even on identical boards.
    assert report.states == 16_168 and report.edges == 43_653
    assert report.checked == report.decisions == 13_306
    assert report.mistakes == 0 and report.counterexample is None
    assert report.root_value == 0 and report.worst_case == (0, 0)
    assert report.guarantees == (True, True)


# Player zero can win immediately, or choose to act again. The second move
# can lose. Both positions have the same encoded board, player and turn.
TWO_MOVES = """
const spec = {rows:1, cols:2, actions:2, maxMoves:2, opening:0, features:0};
function initial() {
  return {board:[0,0],player:0,turn:0,legal:[0,1],outcome:null,extra:[],phase:0};
}
function step(s,a) {
  if (!s.phase && a===1) {s.phase=1;return s;}
  s.legal=[];
  s.outcome=s.phase ? 1-a : 0;
  return s;
}
"""


def zeros(states):
    return [0] * len(states)


def miss_win(states):
    return [1 - json.loads(s.raw)["phase"] for s in states]


def test_a_root_guarantee_can_hide_a_mistake_after_another_action():
    report = verify_policy(DesignedGame(TWO_MOVES), zeros, batch_size=1)
    assert report.status == "imperfect"
    assert report.root_value == 1 and report.worst_case == (1, 1)
    assert report.guarantees == (True, True)
    assert report.mistakes == 1 and report.checked == 2
    assert report.counterexample == dict(
        moves=(1,), player=0, action=0, optimal_actions=(1,), action_value=-1, optimal_value=1
    )


def test_extra_turn_and_optimal_replies_use_the_correct_player():
    report = verify_policy(DesignedGame(TWO_MOVES), miss_win)
    assert report.worst_case == (-1, 1)
    assert report.guarantees == (False, True)
    assert report.mistakes == 1  # Taking the extra move is fine if followed by the win.


def test_second_player_can_force_a_win_and_first_player_cannot_avoid_it():
    game = DesignedGame(TWO_MOVES.replace("player:0", "player:1").replace("1-a : 0", "a : 1"))
    report = verify_policy(game, miss_win)
    assert report.root_value == -1 and report.worst_case == (-1, 1)
    assert report.guarantees == (True, False)
    assert report.counterexample["player"] == 1
    assert report.counterexample["action_value"] == -1


@pytest.mark.parametrize(
    ("limit", "reason"),
    [
        ({"max_depth": 1}, "depth_limit"),
        ({"max_states": 3}, "state_limit"),
        ({"max_edges": 3}, "edge_limit"),
        ({"max_bytes": 2048}, "memory_limit"),
        ({"seconds": 0}, "time_limit"),
    ],
)
def test_unfinished_graph_never_runs_the_policy_or_claims_a_result(limit, reason):
    report = verify_policy(DesignedGame(TWO_MOVES), lambda _: pytest.fail(), **limit)
    assert report.status == "inconclusive" and report.reason == reason
    assert report.checked == 0 and report.root_value is None
    assert report.guarantees is None and report.worst_case is None


@pytest.mark.parametrize("outputs", [[], [0], [1, 0, 0], [0, -1], [1.0, 0], [False, True]])
def test_bad_policy_output_cannot_be_certified(outputs):
    report = verify_policy(DesignedGame(TWO_MOVES), lambda _: outputs)
    assert report.status == "inconclusive" and report.guarantees is None


def test_cycle_is_inconclusive_even_if_another_move_wins():
    loop = TWO_MOVES.replace("s.phase=1;return s;", "return s;")
    report = verify_policy(DesignedGame(loop), zeros)
    assert report.status == "inconclusive" and report.reason == "cycle"


def test_a_seeded_opening_is_not_certified_from_just_one_position():
    class Seeded(TicTacToeGame):
        def seeded_initial_state(self, seed):
            return self.next_state(self.initial_state(), seed % 9)

    report = verify_policy(Seeded(), zeros)
    assert report.status == "inconclusive" and report.reason == "variable_start"


def test_time_budget_covers_final_policy_call(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("selfplay.evaluation.optimality.monotonic", lambda: now[0])

    def late(states):
        now[0] = 3.0
        return [1] * len(states)

    report = verify_policy(DesignedGame(TWO_MOVES), late, seconds=2.0)
    assert report.status == "inconclusive" and report.reason == "time_limit"
    assert report.guarantees is None


@pytest.mark.parametrize("feature_planes", [False, True])
def test_custom_state_memory_includes_private_rules_and_decoded_planes(feature_planes):
    source = TWO_MOVES
    if feature_planes:
        source = source.replace("features:0", "features:20").replace(
            "extra:[]", "extra:Array(20).fill([0,0])"
        )
    else:
        source = source.replace("phase:0", 'phase:0,privateData:"x".repeat(4096)')
    game = DesignedGame(source)
    if feature_planes:
        assert len(game.initial_state().raw) < 1024
    report = verify_policy(game, lambda _: pytest.fail(), max_bytes=2560)
    assert report.status == "inconclusive" and report.reason == "memory_limit"
    assert report.states == 0 and report.edges == 0
    assert verify_policy(game, zeros).checked == 2


def test_transposition_cannot_hide_a_longer_path():
    # Both moves lead to the same decision. One takes an extra step on the way.
    rules = TWO_MOVES.replace(
        "if (!s.phase && a===1) {s.phase=1;return s;}",
        """
        if (!s.phase) {s.phase=a+1;return s;}
        if (s.phase===2) {s.phase=1;return s;}
        """,
    )
    game = DesignedGame(rules)
    report = verify_policy(game, zeros, max_depth=2)
    assert report.status == "inconclusive" and report.reason == "depth_limit"
    report = verify_policy(game, zeros, max_depth=3)
    assert report.status == "imperfect" and report.checked == 3
