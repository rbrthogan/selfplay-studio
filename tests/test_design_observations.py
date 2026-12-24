"""A public rule variable must be visible to the network when it affects play."""

import pytest

from selfplay.studio.design import validate_game
from selfplay.studio.rules import DesignedGame

# Player 1 lights a public gate. Player 2 must avoid it to win.
GATES = """
const spec = {rows:1, cols:2, actions:2, maxMoves:2, opening:1, features:0};
function initial() {
  return {board:[0,0],player:0,turn:0,legal:[0,1],outcome:null,extra:[]};
}
function step(s,a) {
  if(s.turn===0) {
    s.gate=a;
    s.player=1;
  } else {
    s.board[a]=-1;
    s.legal=[];
    s.outcome=s.gate===a?0:1;
  }
  s.turn++;
  return s;
}
"""


def test_sampled_positions_must_expose_move_restrictions():
    game = DesignedGame(GATES.replace("s.gate=a;", "s.gate=a; s.legal=[a];"))
    with pytest.raises(ValueError, match=r"different legal moves.*extra"):
        validate_game(game, game.cap)


def test_examples_cannot_give_opposite_winners_for_the_same_model_input_and_move():
    game = DesignedGame(
        GATES
        + """
    spec.tests=[{actions:[0,0],outcome:0},{actions:[1,0],outcome:1}];
    """
    )
    with pytest.raises(ValueError, match=r"action 0.*different results.*extra"):
        validate_game(game, game.cap)


def test_public_switch_encoded_in_features_passes():
    source = GATES.replace("features:0", "features:1").replace("extra:[]", "extra:[[0,0]]")
    game = DesignedGame(source.replace("s.gate=a;", "s.gate=a; s.extra[0][a]=1;"))
    assert validate_game(game, game.cap) == [2] * 6


def test_irrelevant_metadata_and_move_order_do_not_create_false_conflicts():
    source = GATES.replace("s.gate=a;", "s.gate=a; if (a) s.legal.reverse();")
    game = DesignedGame(source.replace("s.gate===a?0:1", "a"))
    assert validate_game(game, game.cap) == [2] * 6


@pytest.mark.parametrize("case", ["{actions:[false,0],outcome:0}", "{actions:[0,0],outcome:false}"])
def test_example_ids_and_outcomes_are_strict_integers(case):
    game = DesignedGame(
        GATES.replace("s.gate=a;", "s.gate=a; s.board[a]=1;") + f"spec.tests=[{case}];"
    )
    with pytest.raises(ValueError, match="integer"):
        validate_game(game, game.cap)
