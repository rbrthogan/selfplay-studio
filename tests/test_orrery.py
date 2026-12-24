"""Rotating boards remain ordinary row-major game states for the learner."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selfplay.studio.design import inspect_design, validate_game
from selfplay.studio.replay import frame, record_frame
from selfplay.studio.review import review_rules
from selfplay.studio.rules import DesignedGame

ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "src/selfplay/studio/examples"


def example(name):
    content = (EXAMPLES / name).read_bytes()
    assert content == (ROOT / "examples" / name).read_bytes()
    return content.decode()


@pytest.fixture
def orrery(tmp_path):
    design = inspect_design(example("orrery-offline.md"), tmp_path)
    assert design.method == "embedded"
    return DesignedGame(design.source)


@pytest.mark.parametrize("name", ["orrery", "orrery-ii"])
def test_examples_pass_local_review_and_validation(tmp_path, name):
    text = example(f"{name}.md")
    offline = example(f"{name}-offline.md")
    assert offline.startswith(text)
    assert inspect_design(text, tmp_path).method == "chatgpt"
    assert not review_rules(text)["questions"]
    design = inspect_design(offline, tmp_path)
    assert design.method == "embedded"
    game = DesignedGame(design.source)
    assert game.observation_shape == (6, 3, 12)
    assert len(validate_game(game, game.cap)) == 6


def test_move_rotates_both_colours_and_reopens_the_chosen_socket(orrery):
    initial = orrery.initial_state()
    assert "rotation" not in frame(orrery, initial)
    first = orrery.next_state(initial, 11)
    assert first.board[0] == 1 and 11 in first.legal
    with pytest.raises(ValueError, match="Illegal action"):
        orrery.next_state(first, 0)
    second = orrery.next_state(first, 3)
    assert second.board[1] == 1 and second.board[4] == -1
    assert second.legal == tuple(i for i in range(36) if i not in (1, 4))
    third = orrery.next_state(second, 23)
    assert third.board[:12] == second.board[:12] and third.board[12] == 1
    assert (third.turn, third.player) == (3, 1)


@pytest.mark.parametrize(
    "actions,outcome,winning",
    [
        ([11, 3, 23, 15, 25], None, None),  # A line turns away before scoring.
        ([11, 3, 23, 15, 24], 0, [1, 13, 25]),
        ([3, 11, 15, 23, 26, 35], 1, [0, 12, 24]),
        ([11, 3, 23, 15, 35, 26], 0, [1, 13, 25]),  # The opponent wins.
        ([11, 3, 23, 15, 35, 27], 1, [4, 16, 28]),  # Both line up. The mover wins.
        ([0, 12] * 12 + [24] * 12, 2, None),
        ([0, 13] * 11 + [13, 0] + [26] * 12, 1, [1, 13, 25]),  # Win before full-board draw.
    ],
)
def test_orrery_endings(orrery, actions, outcome, winning):
    state = orrery.initial_state()
    for action in actions:
        state = orrery.next_state(state, action)
    assert state.outcome == outcome
    assert bool(state.legal) == (outcome is None)
    assert frame(orrery, state).get("winning") == winning


def test_replay_keeps_pre_turn_actions_and_post_turn_board(orrery, monkeypatch):
    frames = []
    calls = []
    serialize = orrery.serialize_state

    def track(state):
        calls.append(state.turn)
        return serialize(state)

    monkeypatch.setattr(orrery, "serialize_state", track)
    state = orrery.initial_state()
    for i, action in enumerate([11, 3, 23, 15, 24], 1):
        move = SimpleNamespace(state=state)
        counts = np.zeros(36, dtype=int)
        counts[action] = 1
        result = SimpleNamespace(
            action=action,
            root_value=0,
            legal_actions=state.legal,
            visit_counts=counts,
            action_values=np.zeros(36),
        )
        assert record_frame(frames, orrery, move, result, 36) == (i == 5)
        state = orrery.next_state(state, action)
        assert frames[-1]["action_id"] == action
        assert frames[-1]["rotation"] == {"ring": action // 12, "steps": 1}
        assert frames[-1]["turn"] == i
    assert calls == list(range(1, 6))  # Parse both hints on the final move just once.
    assert all(f["board_layout"] == "rings" and f["action_layout"] == "cells" for f in frames)
    assert frames[-1]["winning"] == [1, 13, 25] and frames[-1]["outcome"] == 1.0


@pytest.mark.parametrize(
    "rows,cols,layout,valid",
    [
        (1, 4, "rings", True),
        (5, 16, "rings", True),
        (6, 12, "rings", False),
        (2, 3, "rings", False),
        (2, 17, "rings", False),
        (3, 12, "other", False),
    ],
)
def test_ring_hints_are_optional_and_independent_of_action_layout(rows, cols, layout, valid):
    game = DesignedGame(f"""
      const spec = {{rows:{rows}, cols:{cols}, boardLayout:"{layout}",
                    actions:2, maxMoves:4, opening:0, features:0}};
      function initial() {{}}
      function step() {{}}
    """)
    rotation = {"ring": rows - 1, "steps": 1 - cols}
    state = game.deserialize_state(
        dict(
            board=[0] * (rows * cols),
            player=1,
            turn=1,
            legal=[0, 1],
            outcome=None,
            extra=[],
            rotation=rotation,
        )
    )
    replay = frame(game, state)
    assert "action_layout" not in replay
    assert replay.get("board_layout") == ("rings" if valid else None)
    assert replay.get("rotation") == (rotation if valid else None)


def test_invalid_rotations_are_ignored_and_do_not_change_model_inputs(orrery):
    state = orrery.next_state(orrery.initial_state(), 11)
    raw = orrery.serialize_state(state)
    invalid = [None, [], {}, "rotate", {"ring": 0}, {"steps": 1}]
    invalid += [dict(ring=i, steps=1) for i in (False, 1.0, -1, 3, "1")]
    invalid += [dict(ring=0, steps=i) for i in (True, 1.0, -12, 0, 12, "1")]
    for value in invalid:
        bad = orrery.deserialize_state(dict(raw, rotation=value))
        assert "rotation" not in frame(orrery, bad)
        assert orrery.encode_state(bad).tobytes() == orrery.encode_state(state).tobytes()
