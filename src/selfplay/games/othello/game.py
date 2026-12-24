from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 8
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
PASS_ACTION = BOARD_CELLS
ACTION_SIZE = BOARD_CELLS + 1

_SQUARE_BITS = tuple(1 << square for square in range(BOARD_CELLS))
_BOARD_MASK = (1 << BOARD_CELLS) - 1
_INNER_FILES = 0x7E7E7E7E7E7E7E7E  # B through G on every row of the 8x8 board.

EMPTY = 0
BLACK = 1
WHITE = -1

COLUMN_NAMES = tuple(chr(ord("A") + column) for column in range(BOARD_SIZE))
COLUMN_LOOKUP = {name.lower(): index for index, name in enumerate(COLUMN_NAMES)}
DIRECTIONS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _index(row: int, column: int) -> int:
    return row * BOARD_SIZE + column


def _in_bounds(row: int, column: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= column < BOARD_SIZE


@lru_cache(maxsize=262_144)
def _action_flips(board: tuple[int, ...], current_player: int, action: int) -> tuple[int, ...]:
    if action < 0 or action >= BOARD_CELLS or board[action] != EMPTY:
        return ()

    own_piece = BLACK if current_player == 0 else WHITE
    opponent_piece = -own_piece
    row, column = divmod(action, BOARD_SIZE)
    flips: list[int] = []

    for dr, dc in DIRECTIONS:
        line: list[int] = []
        scan_row = row + dr
        scan_col = column + dc
        while _in_bounds(scan_row, scan_col):
            square = _index(scan_row, scan_col)
            piece = board[square]
            if piece == opponent_piece:
                line.append(square)
            elif piece == own_piece:
                if line:
                    flips.extend(line)
                break
            else:
                break
            scan_row += dr
            scan_col += dc

    return tuple(flips)


@lru_cache(maxsize=65_536)
def _board_legal_actions(board: tuple[int, ...], current_player: int) -> tuple[int, ...]:
    """Find all placements in parallel. Only the chosen move needs its exact flips."""
    black = white = 0
    for bit, piece in zip(_SQUARE_BITS, board, strict=True):
        if piece == BLACK:
            black |= bit
        elif piece == WHITE:
            white |= bit
    own, opponent = (black, white) if current_player == 0 else (white, black)

    # Horizontal and diagonal captures cannot have an edge disc *between*
    # their endpoints. Excluding those discs prevents wrapping across rows.
    inner = opponent & _INNER_FILES
    candidates = 0
    for step, capturable in ((1, inner), (7, inner), (8, opponent), (9, inner)):
        # Grow runs from our discs in both directions. After the first two
        # discs we can advance by pairs, up to six intervening discs in all.
        forward = (own << step) & capturable
        backward = (own >> step) & capturable
        forward |= (forward << step) & capturable
        backward |= (backward >> step) & capturable
        forward_pairs = capturable & (capturable << step)
        backward_pairs = capturable & (capturable >> step)
        double = 2 * step
        forward |= (forward << double) & forward_pairs
        backward |= (backward >> double) & backward_pairs
        forward |= (forward << double) & forward_pairs
        backward |= (backward >> double) & backward_pairs
        candidates |= (forward << step) | (backward >> step)

    # Extract the least significant bit first to preserve seeded search order.
    moves = candidates & (_BOARD_MASK ^ (black | white))
    actions = []
    while moves:
        bit = moves & -moves
        actions.append(bit.bit_length() - 1)
        moves ^= bit
    return tuple(actions)


@lru_cache(maxsize=65_536)
def _disc_counts(board: tuple[int, ...]) -> tuple[int, int]:
    black_count = sum(1 for piece in board if piece == BLACK)
    white_count = sum(1 for piece in board if piece == WHITE)
    return black_count, white_count


def _rows_from_board(board: tuple[int, ...]) -> list[list[int]]:
    return [list(board[row * BOARD_SIZE : (row + 1) * BOARD_SIZE]) for row in range(BOARD_SIZE)]


@dataclass(frozen=True, slots=True)
class OthelloState:
    board: tuple[int, ...]
    current_player: int
    consecutive_passes: int = 0
    last_action: int | None = None
    last_flips: tuple[int, ...] = ()
    ply_count: int = 0


class OthelloGame(Game[OthelloState]):
    name = "othello"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("black", "white")

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (6, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> OthelloState:
        board = [EMPTY] * BOARD_CELLS
        board[_index(3, 3)] = WHITE
        board[_index(3, 4)] = BLACK
        board[_index(4, 3)] = BLACK
        board[_index(4, 4)] = WHITE
        return OthelloState(board=tuple(board), current_player=0)

    def current_player(self, state: OthelloState) -> int:
        return state.current_player

    def legal_actions(self, state: OthelloState) -> list[int]:
        if self.is_terminal(state):
            return []
        board_actions = list(_board_legal_actions(state.board, state.current_player))
        return board_actions if board_actions else [PASS_ACTION]

    def next_state(self, state: OthelloState, action: int) -> OthelloState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: OthelloState, action: int) -> OthelloState:
        if action == PASS_ACTION:
            return OthelloState(
                board=state.board,
                current_player=1 - state.current_player,
                consecutive_passes=state.consecutive_passes + 1,
                last_action=PASS_ACTION,
                last_flips=(),
                ply_count=state.ply_count + 1,
            )

        own_piece = BLACK if state.current_player == 0 else WHITE
        flips = _action_flips(state.board, state.current_player, action)
        board = list(state.board)
        board[action] = own_piece
        for square in flips:
            board[square] = own_piece
        return OthelloState(
            board=tuple(board),
            current_player=1 - state.current_player,
            consecutive_passes=0,
            last_action=action,
            last_flips=flips,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: OthelloState) -> bool:
        black_count, white_count = _disc_counts(state.board)
        return state.consecutive_passes >= 2 or black_count + white_count >= BOARD_CELLS

    def terminal_value(self, state: OthelloState, player: int) -> float:
        black_count, white_count = _disc_counts(state.board)
        if black_count == white_count:
            return 0.0
        winner = 0 if black_count > white_count else 1
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: OthelloState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_piece = BLACK if state.current_player == 0 else WHITE
        opponent_piece = -own_piece

        for square, piece in enumerate(state.board):
            row, column = divmod(square, BOARD_SIZE)
            if piece == own_piece:
                planes[0, row, column] = 1.0
            elif piece == opponent_piece:
                planes[1, row, column] = 1.0

        for action in _board_legal_actions(state.board, state.current_player):
            row, column = divmod(action, BOARD_SIZE)
            planes[2, row, column] = 1.0

        if state.last_action is not None and state.last_action != PASS_ACTION:
            row, column = divmod(state.last_action, BOARD_SIZE)
            planes[3, row, column] = 1.0

        planes[4, :, :] = min(state.consecutive_passes / 2.0, 1.0)
        planes[5, :, :] = min(state.ply_count / float(BOARD_CELLS + 2), 1.0)
        return planes

    def render(self, state: OthelloState) -> str:
        legal_actions = {action for action in self.legal_actions(state) if action != PASS_ACTION}
        black_count, white_count = _disc_counts(state.board)
        rows = [
            f"Player to move: {self.player_name(state.current_player)}",
            f"Discs: black={black_count} white={white_count}",
        ]
        if state.last_action == PASS_ACTION:
            rows.append("Last action: pass")
        elif state.last_action is not None:
            rows.append(f"Last action: {self.action_to_string(state, state.last_action)}")
        if state.consecutive_passes:
            rows.append(f"Consecutive passes: {state.consecutive_passes}")
        header = "    " + " ".join(COLUMN_NAMES)
        rows.append(header)
        for row in range(BOARD_SIZE):
            cells: list[str] = []
            for column in range(BOARD_SIZE):
                square = _index(row, column)
                piece = state.board[square]
                if piece == BLACK:
                    symbol = "B"
                elif piece == WHITE:
                    symbol = "W"
                elif square in legal_actions:
                    symbol = "*"
                else:
                    symbol = "."
                if square == state.last_action and symbol in {"B", "W"}:
                    symbol = symbol.lower()
                cells.append(symbol)
            rows.append(f"{row + 1:>2}  " + " ".join(cells))
        if legal_actions:
            moves = [self.action_to_string(state, action) for action in sorted(legal_actions)]
            rows.append("Legal moves: " + ", ".join(moves))
        elif not self.is_terminal(state):
            rows.append("Legal moves: pass")
        rows.append(f"Ply: {state.ply_count}")
        return "\n".join(rows)

    def action_to_string(self, state: OthelloState, action: int) -> str:
        del state
        if action == PASS_ACTION:
            return "pass"
        row, column = divmod(action, BOARD_SIZE)
        return f"{COLUMN_NAMES[column]}{row + 1}"

    def parse_action(self, state: OthelloState, action_text: str) -> int:
        cleaned = action_text.strip().lower().replace(" ", "")
        if cleaned == "pass":
            self.validate_action(state, PASS_ACTION)
            return PASS_ACTION
        if len(cleaned) == 2 and cleaned[0] in COLUMN_LOOKUP and cleaned[1].isdigit():
            column = COLUMN_LOOKUP[cleaned[0]]
            row = int(cleaned[1]) - 1
            if 0 <= row < BOARD_SIZE:
                action = _index(row, column)
                self.validate_action(state, action)
                return action
        raise ValueError(f"Could not parse move '{action_text}'. Use format like 'D3' or 'pass'.")

    def serialize_state(self, state: OthelloState) -> dict[str, Any]:
        return {
            "board": _rows_from_board(state.board),
            "current_player": state.current_player,
            "consecutive_passes": state.consecutive_passes,
            "last_action": state.last_action,
            "last_flips": list(state.last_flips),
            "ply_count": state.ply_count,
        }

    def deserialize_state(self, payload: dict[str, Any]) -> OthelloState:
        board_payload = payload["board"]
        if board_payload and isinstance(board_payload[0], list):
            board = tuple(int(value) for row in board_payload for value in row)
        else:
            board = tuple(int(value) for value in board_payload)
        return OthelloState(
            board=board,
            current_player=int(payload["current_player"]),
            consecutive_passes=int(payload.get("consecutive_passes", 0)),
            last_action=payload.get("last_action"),
            last_flips=tuple(int(value) for value in payload.get("last_flips", [])),
            ply_count=int(payload.get("ply_count", sum(value != EMPTY for value in board))),
        )
