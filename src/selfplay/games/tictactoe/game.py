from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 3
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE  # 9
ACTION_SIZE = BOARD_CELLS
EMPTY = 0
X = 1  # player 0's mark
O = -1  # noqa: E741 - public mark for the player opposite X

COLUMN_NAMES = ("A", "B", "C")
COLUMN_LOOKUP = {"a": 0, "b": 1, "c": 2}

WINNING_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),  # rows
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),  # cols
    (0, 4, 8),
    (2, 4, 6),  # diagonals
)


def _find_winning_cells(board: tuple[int, ...], mark: int) -> tuple[int, ...]:
    for line in WINNING_LINES:
        if all(board[sq] == mark for sq in line):
            return line
    return ()


@dataclass(frozen=True, slots=True)
class TicTacToeState:
    board: tuple[int, ...]
    current_player: int
    winning_cells: tuple[int, ...] = ()
    winner: int | None = None
    last_action: int | None = None
    ply_count: int = 0


class TicTacToeGame(Game[TicTacToeState]):
    name = "tictactoe"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("X", "O")

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (3, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> TicTacToeState:
        return TicTacToeState(
            board=(EMPTY,) * BOARD_CELLS,
            current_player=0,
        )

    def current_player(self, state: TicTacToeState) -> int:
        return state.current_player

    def legal_actions(self, state: TicTacToeState) -> list[int]:
        if self.is_terminal(state):
            return []
        return [sq for sq in range(BOARD_CELLS) if state.board[sq] == EMPTY]

    def next_state(self, state: TicTacToeState, action: int) -> TicTacToeState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: TicTacToeState, action: int) -> TicTacToeState:
        mark = X if state.current_player == 0 else O
        board = list(state.board)
        board[action] = mark
        board_tuple = tuple(board)
        winning_cells = _find_winning_cells(board_tuple, mark)
        return TicTacToeState(
            board=board_tuple,
            current_player=1 - state.current_player,
            winning_cells=winning_cells,
            winner=state.current_player if winning_cells else None,
            last_action=action,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: TicTacToeState) -> bool:
        return state.winner is not None or state.ply_count >= BOARD_CELLS

    def terminal_value(self, state: TicTacToeState, player: int) -> float:
        if state.winner is None:
            return 0.0
        return 1.0 if state.winner == player else -1.0

    def encode_state(self, state: TicTacToeState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_mark = X if state.current_player == 0 else O
        opp_mark = -own_mark
        for sq in range(BOARD_CELLS):
            r, c = divmod(sq, BOARD_SIZE)
            if state.board[sq] == own_mark:
                planes[0, r, c] = 1.0
            elif state.board[sq] == opp_mark:
                planes[1, r, c] = 1.0
        planes[2, :, :] = state.ply_count / BOARD_CELLS
        return planes

    def render(self, state: TicTacToeState) -> str:
        mark_map = {EMPTY: ".", X: "X", O: "O"}
        header = "  A B C"
        rows = [f"Player to move: {self.player_name(state.current_player)}", header]
        winning = set(state.winning_cells)
        for r in range(BOARD_SIZE):
            cells = []
            for c in range(BOARD_SIZE):
                sq = r * BOARD_SIZE + c
                symbol = mark_map[state.board[sq]]
                if sq in winning and symbol != ".":
                    symbol = "*"
                cells.append(symbol)
            rows.append(f"{r + 1} {' '.join(cells)}")
        rows.append(f"Ply: {state.ply_count}")
        return "\n".join(rows)

    def action_to_string(self, state: TicTacToeState, action: int) -> str:
        del state
        r, c = divmod(action, BOARD_SIZE)
        return f"{COLUMN_NAMES[c]}{r + 1}"

    def parse_action(self, state: TicTacToeState, action_text: str) -> int:
        cleaned = action_text.strip().lower()
        if len(cleaned) == 2:
            col_char, row_char = cleaned[0], cleaned[1]
            if col_char in COLUMN_LOOKUP and row_char.isdigit():
                c = COLUMN_LOOKUP[col_char]
                r = int(row_char) - 1
                if 0 <= r < BOARD_SIZE:
                    action = r * BOARD_SIZE + c
                    self.validate_action(state, action)
                    return action
        raise ValueError(f"Could not parse move '{action_text}'. Use format like 'B2'.")

    def serialize_state(self, state: TicTacToeState) -> dict[str, Any]:
        return {
            "board": [
                list(state.board[r * BOARD_SIZE : (r + 1) * BOARD_SIZE]) for r in range(BOARD_SIZE)
            ],
            "current_player": state.current_player,
            "winner": state.winner,
            "winning_cells": list(state.winning_cells),
            "last_action": state.last_action,
            "ply_count": state.ply_count,
        }

    def deserialize_state(self, payload: dict[str, Any]) -> TicTacToeState:
        board_payload = payload["board"]
        if board_payload and isinstance(board_payload[0], list):
            board = tuple(int(v) for row in board_payload for v in row)
        else:
            board = tuple(int(v) for v in board_payload)
        return TicTacToeState(
            board=board,
            current_player=int(payload["current_player"]),
            winner=payload.get("winner"),
            winning_cells=tuple(int(v) for v in payload.get("winning_cells", [])),
            last_action=payload.get("last_action"),
            ply_count=int(payload.get("ply_count", sum(v != EMPTY for v in board))),
        )
