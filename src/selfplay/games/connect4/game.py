from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from selfplay.core.game import Game

ROWS = 6
COLUMNS = 7
CONNECT_N = 4
ACTION_SIZE = COLUMNS
BOARD_CELLS = ROWS * COLUMNS
EMPTY = 0
PLAYER_ZERO_DISC = 1
PLAYER_ONE_DISC = -1
COLUMN_NAMES = tuple(chr(ord("a") + column) for column in range(COLUMNS))
COLUMN_LOOKUP = {name: index for index, name in enumerate(COLUMN_NAMES)}
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _index(row: int, column: int) -> int:
    return row * COLUMNS + column


def _in_bounds(row: int, column: int) -> bool:
    return 0 <= row < ROWS and 0 <= column < COLUMNS


def _rows_from_board(board: tuple[int, ...]) -> list[list[int]]:
    return [list(board[row * COLUMNS : (row + 1) * COLUMNS]) for row in range(ROWS)]


def _infer_column_heights(board: tuple[int, ...]) -> tuple[int, ...]:
    heights: list[int] = []
    for column in range(COLUMNS):
        height = 0
        for row in range(ROWS - 1, -1, -1):
            if board[_index(row, column)] != EMPTY:
                height += 1
            else:
                break
        heights.append(height)
    return tuple(heights)


def _ray(row: int, column: int, dr: int, dc: int) -> tuple[int, ...]:
    cells = []
    row += dr
    column += dc
    while _in_bounds(row, column):
        cells.append(_index(row, column))
        row += dr
        column += dc
    return tuple(cells)


def _lines(row: int, column: int):
    for dr, dc in DIRECTIONS:
        left = _ray(row, column, -dr, -dc)
        right = _ray(row, column, dr, dc)
        if len(left) + len(right) + 1 >= CONNECT_N:
            yield left, right


# Keep the original direction order and all cells in a winning line, including
# overlines. Search visits the same 42 origins many times.
_LINES = tuple(tuple(_lines(*divmod(i, COLUMNS))) for i in range(BOARD_CELLS))


def _winning_cells_for_move(
    board: tuple[int, ...],
    row: int,
    column: int,
    piece: int,
) -> tuple[int, ...]:
    origin = _index(row, column)
    for left, right in _LINES[origin]:
        before = after = 0
        for cell in left:
            if board[cell] != piece:
                break
            before += 1
        for cell in right:
            if board[cell] != piece:
                break
            after += 1
        if before + after + 1 >= CONNECT_N:
            return (*reversed(left[:before]), origin, *right[:after])
    return ()


@dataclass(frozen=True, slots=True)
class Connect4State:
    board: tuple[int, ...]
    current_player: int
    column_heights: tuple[int, ...]
    winner: int | None = None
    winning_cells: tuple[int, ...] = ()
    last_action: int | None = None
    ply_count: int = 0


class Connect4Game(Game[Connect4State]):
    name = "connect4"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("red", "yellow")

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (5, ROWS, COLUMNS)

    def initial_state(self) -> Connect4State:
        return Connect4State(
            board=(EMPTY,) * BOARD_CELLS,
            current_player=0,
            column_heights=(0,) * COLUMNS,
        )

    def current_player(self, state: Connect4State) -> int:
        return state.current_player

    def legal_actions(self, state: Connect4State) -> list[int]:
        if self.is_terminal(state):
            return []
        return [column for column, height in enumerate(state.column_heights) if height < ROWS]

    def next_state(self, state: Connect4State, action: int) -> Connect4State:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: Connect4State, action: int) -> Connect4State:
        column = int(action)
        row = ROWS - 1 - state.column_heights[column]
        piece = PLAYER_ZERO_DISC if state.current_player == 0 else PLAYER_ONE_DISC
        board = list(state.board)
        board[_index(row, column)] = piece
        column_heights = list(state.column_heights)
        column_heights[column] += 1
        position = tuple(board)
        winning_cells = _winning_cells_for_move(position, row, column, piece)
        return Connect4State(
            board=position,
            current_player=1 - state.current_player,
            column_heights=tuple(column_heights),
            winner=state.current_player if winning_cells else None,
            winning_cells=winning_cells,
            last_action=column,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: Connect4State) -> bool:
        return state.winner is not None or state.ply_count >= BOARD_CELLS

    def terminal_value(self, state: Connect4State, player: int) -> float:
        if state.winner is None:
            return 0.0
        return 1.0 if state.winner == player else -1.0

    def encode_state(self, state: Connect4State) -> np.ndarray:
        planes = np.zeros((5, BOARD_CELLS), dtype=np.float32)
        positive, negative = planes[0], planes[1]
        if state.current_player:
            positive, negative = negative, positive
        for square, piece in enumerate(state.board):
            if piece == PLAYER_ZERO_DISC:
                positive[square] = 1.0
            elif piece == PLAYER_ONE_DISC:
                negative[square] = 1.0
        if state.last_action is not None:
            row = ROWS - state.column_heights[state.last_action]
            if 0 <= row < ROWS:
                planes[2, _index(row, state.last_action)] = 1.0
        if not self.is_terminal(state):
            for column, height in enumerate(state.column_heights):
                if height < ROWS:
                    planes[3, column] = 1.0
        planes[4].fill(min(state.ply_count / BOARD_CELLS, 1.0))
        return planes.reshape(self.observation_shape)

    def render(self, state: Connect4State) -> str:
        rows = [f"Player to move: {self.player_name(state.current_player)}"]
        header = "    " + "   ".join(name.upper() for name in COLUMN_NAMES)
        border = "  +" + "---+" * COLUMNS
        rows.append(header)
        rows.append(border)
        last_square = self._last_square(state)
        winning = set(state.winning_cells)
        for row in range(ROWS):
            cells = []
            for column in range(COLUMNS):
                square = _index(row, column)
                symbol = self._render_cell(state.board[square], square, last_square, winning)
                cells.append(f" {symbol} ")
            rows.append(f"{ROWS - row} |" + "|".join(cells) + f"| {ROWS - row}")
            rows.append(border)
        rows.append(header)
        rows.append(f"Ply: {state.ply_count}")
        return "\n".join(rows)

    def action_to_string(self, state: Connect4State, action: int) -> str:
        del state
        return COLUMN_NAMES[int(action)].upper()

    def parse_action(self, state: Connect4State, action_text: str) -> int:
        cleaned = action_text.strip().lower().replace("column", "").replace("col", "").strip()
        if cleaned in COLUMN_LOOKUP:
            action = COLUMN_LOOKUP[cleaned]
            self.validate_action(state, action)
            return action
        if cleaned.isdigit():
            action = int(cleaned) - 1
            self.validate_action(state, action)
            return action
        raise ValueError(f"Could not parse move '{action_text}'. Use a column like d or 4.")

    def serialize_state(self, state: Connect4State) -> dict[str, Any]:
        return {
            "board": _rows_from_board(state.board),
            "current_player": state.current_player,
            "column_heights": list(state.column_heights),
            "winner": state.winner,
            "winning_cells": list(state.winning_cells),
            "last_action": state.last_action,
            "ply_count": state.ply_count,
        }

    def deserialize_state(self, payload: dict[str, Any]) -> Connect4State:
        board_payload = payload["board"]
        if board_payload and isinstance(board_payload[0], list):
            board = tuple(int(value) for row in board_payload for value in row)
        else:
            board = tuple(int(value) for value in board_payload)
        return Connect4State(
            board=board,
            current_player=int(payload["current_player"]),
            column_heights=tuple(
                int(value) for value in payload.get("column_heights", _infer_column_heights(board))
            ),
            winner=payload.get("winner"),
            winning_cells=tuple(int(value) for value in payload.get("winning_cells", [])),
            last_action=payload.get("last_action"),
            ply_count=int(payload.get("ply_count", sum(value != EMPTY for value in board))),
        )

    def _last_square(self, state: Connect4State) -> int | None:
        if state.last_action is None:
            return None
        row = ROWS - state.column_heights[state.last_action]
        if not _in_bounds(row, state.last_action):
            return None
        return _index(row, state.last_action)

    def _render_cell(
        self,
        piece: int,
        square: int,
        last_square: int | None,
        winning: set[int],
    ) -> str:
        symbol = {
            EMPTY: ".",
            PLAYER_ZERO_DISC: "r",
            PLAYER_ONE_DISC: "y",
        }[piece]
        if square == last_square and symbol != ".":
            return symbol.upper()
        if square in winning and symbol != ".":
            return "*"
        return symbol
