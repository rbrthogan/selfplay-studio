from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from selfplay.config import load_experiment_config
from selfplay.games import registered_games
from selfplay.games.twin_flames import TwinFlamesGame, TwinFlamesState
from selfplay.games.twin_flames.game import (
    ACTION_SIZE,
    BLACK,
    SINGLE_ACTIONS,
    WHITE,
    decode_pair_action,
    encode_pair_action,
    encode_single_action,
)


def test_registry_discovers_twin_flames_and_small_board_geometry() -> None:
    game = TwinFlamesGame(seed=7)

    assert "twin_flames" in registered_games()
    assert game.player_names == ("black", "white")
    assert game.default_human_player == 0
    assert game.row_lengths == (6, 7, 8, 9, 10, 9, 8, 7, 6)
    assert len(game.valid_squares) == 70
    assert game.action_size == ACTION_SIZE == SINGLE_ACTIONS == 140
    assert game.square_name(game.square_index("a1")) == "a1"
    assert game.square_name(game.square_index("e10")) == "e10"
    assert game.square_name(game.square_index("i6")) == "i6"


def test_initial_state_generates_reproducible_legal_blockers_with_seed() -> None:
    first = TwinFlamesGame(seed=11)
    second = TwinFlamesGame(seed=11)

    state = first.initial_state()
    same_seed_state = second.initial_state()

    assert state.blockers == same_seed_state.blockers
    assert len(state.blockers) == 4
    assert state.black_stones == ()
    assert state.white_stones == ()
    assert state.current_player == 0
    assert state.placements_remaining == 1
    assert state.ply_count == 0

    for blocker in state.blockers:
        assert blocker in first.valid_squares
        assert not first.is_edge_square(blocker)

    for index, blocker in enumerate(state.blockers):
        later_blockers = state.blockers[index + 1 :]
        assert all(other not in first.neighbors(blocker) for other in later_blockers)


def test_explicit_blocker_layout_is_validated_and_used() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    state = game.initial_state()

    assert tuple(game.square_name(square) for square in state.blockers) == (
        "b2",
        "d4",
        "f6",
        "h2",
    )


def test_opening_allows_only_one_black_piece_on_empty_non_blocker_cells() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    state = game.initial_state()

    legal = set(game.legal_actions(state))
    a1_black = encode_single_action(game.square_index("a1"), BLACK)
    a1_white = encode_single_action(game.square_index("a1"), WHITE)
    b2_black = encode_single_action(game.square_index("b2"), BLACK)

    assert len(legal) == 66
    assert a1_black in legal
    assert a1_white not in legal
    assert b2_black not in legal

    next_state = game.next_state(state, a1_black)

    assert next_state.black_stones == (game.square_index("a1"),)
    assert next_state.white_stones == ()
    assert next_state.current_player == 1
    assert next_state.placements_remaining == 2
    assert next_state.last_placements == ((game.square_index("a1"), BLACK),)
    assert next_state.ply_count == 1


def test_normal_turn_is_factored_into_two_same_player_placements() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    state = game.next_state(
        game.initial_state(),
        encode_single_action(game.square_index("a1"), BLACK),
    )
    a2 = game.square_index("a2")
    a3 = game.square_index("a3")

    first = encode_single_action(a2, BLACK)
    second = encode_single_action(a3, WHITE)

    assert len(game.legal_actions(state)) == 130
    assert first in game.legal_actions(state)
    assert encode_single_action(a2, WHITE) in game.legal_actions(state)

    mid_turn = game.next_state(state, first)

    assert mid_turn.black_stones == tuple(sorted((game.square_index("a1"), a2)))
    assert mid_turn.white_stones == ()
    assert mid_turn.current_player == 1
    assert mid_turn.placements_remaining == 1
    assert mid_turn.last_placements == ((a2, BLACK),)
    assert mid_turn.ply_count == 2

    next_state = game.next_state(mid_turn, second)

    assert next_state.black_stones == tuple(sorted((game.square_index("a1"), a2)))
    assert next_state.white_stones == (a3,)
    assert next_state.current_player == 0
    assert next_state.placements_remaining == 2
    assert next_state.last_placements == ((a2, BLACK), (a3, WHITE))
    assert next_state.ply_count == 3

    assert game.bushnell_turn_index(state, 1) == 1
    assert game.bushnell_turn_index(mid_turn, 2) == 1
    assert game.bushnell_turn_index(next_state, 3) == 2

    with pytest.raises(ValueError, match="Illegal action"):
        game.next_state(mid_turn, encode_single_action(game.square_index("a1"), WHITE))


def test_pair_actions_are_not_legal_in_factored_play() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    state = game.next_state(
        game.initial_state(),
        encode_single_action(game.square_index("a1"), BLACK),
    )

    pair_action = encode_pair_action(
        game.square_index("a2"),
        BLACK,
        game.square_index("a3"),
        WHITE,
    )

    assert pair_action >= game.action_size
    assert decode_pair_action(pair_action) == (
        (game.square_index("a2"), BLACK),
        (game.square_index("a3"), WHITE),
    )
    assert pair_action not in game.legal_actions(state)
    with pytest.raises(ValueError, match="one placement"):
        game.parse_action(state, "B a2 + W a3")


def test_final_single_cell_can_be_filled_with_either_color() -> None:
    game = TwinFlamesGame(blockers=())
    final_empty = game.square_index("i6")
    black = tuple(square for square in game.valid_squares if square != final_empty)
    state = TwinFlamesState(
        black_stones=black,
        white_stones=(),
        blockers=(),
        current_player=1,
        placements_remaining=1,
        ply_count=35,
    )

    legal = set(game.legal_actions(state))

    assert legal == {
        encode_single_action(final_empty, BLACK),
        encode_single_action(final_empty, WHITE),
    }

    next_state = game.next_state(state, encode_single_action(final_empty, WHITE))

    assert next_state.white_stones == (final_empty,)
    assert next_state.current_player == 0
    assert next_state.placements_remaining == 2
    assert game.is_terminal(next_state)


def test_score_uses_two_largest_islands_or_single_island_size() -> None:
    game = TwinFlamesGame(blockers=())
    state = TwinFlamesState(
        black_stones=tuple(
            sorted(game.square_index(square) for square in ("a1", "a2", "c1", "c2", "c3", "i6"))
        ),
        white_stones=tuple(game.square_index(square) for square in ("e5", "e6", "e7", "e8")),
        blockers=(),
        current_player=0,
        placements_remaining=2,
    )

    assert game.island_sizes(state, 0) == (3, 2, 1)
    assert game.score(state, 0) == 6
    assert game.island_sizes(state, 1) == (4,)
    assert game.score(state, 1) == 4


def test_terminal_tied_score_is_a_white_win() -> None:
    game = TwinFlamesGame(blockers=())
    black = (game.square_index("a1"),)
    white = (game.square_index("i6"),)
    blockers = tuple(square for square in game.valid_squares if square not in {*black, *white})
    state = TwinFlamesState(
        black_stones=black,
        white_stones=white,
        blockers=blockers,
        current_player=0,
        placements_remaining=2,
    )

    assert game.is_terminal(state)
    assert game.score(state, 0) == 1
    assert game.score(state, 1) == 1
    assert game.terminal_value(state, 0) == -1.0
    assert game.terminal_value(state, 1) == 1.0


def test_parse_action_action_string_serialization_and_encoding_round_trip() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    state = game.initial_state()
    opening = game.parse_action(state, "B a1")
    opened = game.next_state(state, opening)
    first = encode_single_action(game.square_index("a2"), BLACK)
    second = encode_single_action(game.square_index("a3"), WHITE)

    assert opening == encode_single_action(game.square_index("a1"), BLACK)
    assert game.action_to_string(opened, first) == "B a2"
    assert game.parse_action(opened, "B a2") == first

    mid_turn = game.next_state(opened, first)
    assert game.action_to_string(mid_turn, second) == "W a3"

    next_state = game.next_state(mid_turn, second)
    payload = game.serialize_state(next_state)
    restored = game.deserialize_state(payload)
    encoded = game.encode_state(next_state)

    assert restored == next_state
    assert payload["black_squares"] == ["a1", "a2"]
    assert payload["white_squares"] == ["a3"]
    assert payload["blocker_squares"] == ["b2", "d4", "f6", "h2"]
    assert payload["last_move"] == ["B a2", "W a3"]
    assert payload["placements_remaining"] == 2
    assert encoded.shape == game.observation_shape
    assert np.count_nonzero(encoded[0]) == 2
    assert np.count_nonzero(encoded[1]) == 1
    assert np.count_nonzero(encoded[2]) == 4
    assert np.count_nonzero(encoded[3]) == 63
    assert np.count_nonzero(encoded[4]) == 70
    assert np.count_nonzero(encoded[5]) == 2
    assert np.count_nonzero(encoded[6]) == 90
    assert np.count_nonzero(encoded[7]) == 90


def test_mid_turn_state_is_encoded_for_learning() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    opened = game.next_state(
        game.initial_state(),
        encode_single_action(game.square_index("a1"), BLACK),
    )
    mid_turn = game.next_state(opened, encode_single_action(game.square_index("a2"), WHITE))
    encoded = game.encode_state(mid_turn)

    assert mid_turn.current_player == opened.current_player
    assert mid_turn.placements_remaining == 1
    assert np.all(encoded[6] == 0.5)


def test_render_shows_turn_scores_board_and_last_move() -> None:
    game = TwinFlamesGame(blockers=("b2", "d4", "f6", "h2"))
    assert "To move: black (opening placement)" in game.render(game.initial_state())

    state = game.next_state(
        game.initial_state(),
        encode_single_action(game.square_index("a1"), BLACK),
    )

    rendered = game.render(state)

    assert "To move: white (placement 1 of 2)" in rendered
    assert "Scores: black=1 white=0" in rendered
    assert "Last move: B a1" in rendered
    assert "A  B  .  .  .  .  ." in rendered
    assert "# " in rendered


def test_twin_flames_small_training_config_loads() -> None:
    config = load_experiment_config(Path("configs/twin_flames_small.toml"))

    assert config.experiment_name == "twin-flames-small-factored"
    assert config.game == "twin_flames"
    assert config.self_play.max_moves_per_game == 80
    assert config.evaluation.random_opening_moves == 8
    assert config.logging.root_dir == "runs/twin-flames-small-factored"
    assert config.logging.checkpoint_dir == "checkpoints/twin-flames-small-factored"
