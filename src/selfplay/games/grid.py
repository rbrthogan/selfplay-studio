"""Orthogonal groups shared by rectangular grid games."""

from __future__ import annotations

from functools import lru_cache

try:
    from selfplay.search._puct import grid_groups as _native_groups
except ImportError:
    _native_groups = None


@lru_cache(maxsize=32)
def neighbors(rows: int, cols: int) -> tuple[tuple[int, ...], ...]:
    """Indices immediately above, below, left and right, without edge wrapping."""
    result = []
    for pos in range(rows * cols):
        row, col = divmod(pos, cols)
        adjacent = []
        if row:
            adjacent.append(pos - cols)
        if row + 1 < rows:
            adjacent.append(pos + cols)
        if col:
            adjacent.append(pos - 1)
        if col + 1 < cols:
            adjacent.append(pos + 1)
        result.append(tuple(adjacent))
    return tuple(result)


def groups(board: tuple[int, ...], rows: int, cols: int):
    """Find connected groups of equal nonzero integers in row-major order.

    Return the empty cells with an empty neighbour and a list of groups.
    Each group contains its members, distinct empty neighbours and number of
    edges touching an empty neighbour. Games decide what the counts mean.
    """
    if rows < 1 or cols < 1 or len(board) != rows * cols:
        raise ValueError("Expected one cell per square on a nonempty grid.")
    if _native_groups is not None and rows <= 19 and cols <= 19 and isinstance(board, tuple):
        try:
            return _native_groups(board, rows, cols)
        except OverflowError:
            pass  # Custom Python cell identifiers can exceed a native long.
    return _groups(board, neighbors(rows, cols))


def _groups(board, adjacent):
    shared, regions = [], []
    visited = bytearray(len(board))
    for start, color in enumerate(board):
        if not color:
            for other in adjacent[start]:
                if not board[other]:
                    shared.append(start)
                    break
            continue
        if visited[start]:
            continue
        visited[start] = 1
        members = [start]
        liberties = {}
        contacts = 0
        for pos in members:
            for other in adjacent[pos]:
                if not board[other]:
                    liberties[other] = None
                    contacts += 1
                elif board[other] == color and not visited[other]:
                    visited[other] = 1
                    members.append(other)
        regions.append((tuple(members), tuple(liberties), contacts))
    return tuple(shared), regions
