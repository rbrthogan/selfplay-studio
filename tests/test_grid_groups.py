"""Portable grid primitives and their optional compiled implementation."""

from itertools import product
from random import Random

import numpy as np
import pytest

from selfplay.games import grid
from selfplay.games.go9x9 import game as go


def test_members_and_distinct_liberties_are_separate_from_contact_count(monkeypatch):
    # The single empty touches the same group on two sides.
    for native in (grid._native_groups, None):
        monkeypatch.setattr(grid, "_native_groups", native)
        assert grid.groups((1, 1, 1, 0), 2, 2) == ((), [((0, 2, 1), (3,), 2)])
        assert grid.groups((0, 0, 0), 1, 3) == ((0, 1, 2), [])
        assert grid.groups((1, -1), 2, 1) == ((), [((0,), (), 0), ((1,), (), 0)])
        assert grid.groups((1 << 100,), 1, 1) == ((), [((0,), (), 0)])
        # A custom game may exceed the fast path's 19-square edge.
        assert grid.groups((1,) * 20, 1, 20) == ((), [(tuple(range(20)), (), 0)])
        with pytest.raises(ValueError):
            grid.groups((1,), 1, 3)


def test_native_matches_python_for_every_small_board_and_irregular_edges():
    fast = grid._native_groups
    if fast is None:
        pytest.skip("Optional native grid extension unavailable")
    for board in product((-1, 0, 1), repeat=9):
        assert fast(board, 3, 3) == grid._groups(board, grid.neighbors(3, 3))
    rng = Random(23)
    for rows, cols in [(1, 19), (19, 1), (3, 12), (9, 9), (19, 19)]:
        adjacent = grid.neighbors(rows, cols)
        boards = [(piece,) * (rows * cols) for piece in (0, 1, -1)]
        for _ in range(50):
            boards.append(tuple(rng.choices(range(-1, 4), k=rows * cols)))
        for board in boards:
            assert fast(board, rows, cols) == grid._groups(board, adjacent)


def test_native_rejects_bad_grid_dimensions_and_cells():
    fast = grid._native_groups
    if fast is None:
        pytest.skip("Optional native grid extension unavailable")
    for rows, cols in [(0, 1), (1, -1), (1, 2), (20, 1), (1, 20)]:
        with pytest.raises(ValueError):
            fast((0,), rows, cols)
    with pytest.raises(TypeError):
        fast([0], 1, 1)
    with pytest.raises(TypeError):
        fast((object(),), 1, 1)
    with pytest.raises(OverflowError):
        fast((1 << 100,), 1, 1)


def test_go_moves_and_features_agree_with_portable_groups(monkeypatch):
    game = go.Go9x9Game()
    rng = Random(32)
    samples = []
    for _ in range(3):
        state = game.initial_state()
        for _ in range(105):
            if game.is_terminal(state):
                break
            legal = game.legal_actions(state)
            action = rng.choice(legal)
            child = game.next_state_unchecked(state, action)
            samples.append((state, legal, game.encode_state(state), action, child))
            state = child
    monkeypatch.setattr(grid, "_native_groups", None)
    go._analyze.cache_clear()
    for state, legal, features, action, child in samples:
        assert game.legal_actions(state) == legal
        np.testing.assert_array_equal(game.encode_state(state), features)
        assert game.next_state_unchecked(state, action) == child
    go._analyze.cache_clear()
