from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import lru_cache
from struct import Struct
from typing import Any

import numpy as np

from selfplay.core.game import Game

BLACK_MAN = 1
BLACK_KING = 2
WHITE_MAN = -1
WHITE_KING = -2
EMPTY = 0

BOARD_SIZE = 8
PLAYABLE_SQUARES = 32
ACTION_SIZE = PLAYABLE_SQUARES * PLAYABLE_SQUARES
MAX_NO_PROGRESS_PLIES = 80
_POSITION = Struct("32bB")  # Signed piece codes and the side to move.

FORWARD_DIRS = {
    0: ((1, -1), (1, 1)),
    1: ((-1, -1), (-1, 1)),
}
KING_DIRS = ((1, -1), (1, 1), (-1, -1), (-1, 1))

SQUARE_TO_COORD: list[tuple[int, int]] = []
COORD_TO_SQUARE: dict[tuple[int, int], int] = {}
for row in range(BOARD_SIZE):
    for col in range(BOARD_SIZE):
        if (row + col) % 2 == 1:
            square = len(SQUARE_TO_COORD)
            SQUARE_TO_COORD.append((row, col))
            COORD_TO_SQUARE[(row, col)] = square

SQUARE_NAMES = tuple(f"{chr(ord('a') + col)}{BOARD_SIZE - row}" for row, col in SQUARE_TO_COORD)
NAME_TO_SQUARE = {name: index for index, name in enumerate(SQUARE_NAMES)}


def encode_action(from_square: int, to_square: int) -> int:
    return from_square * PLAYABLE_SQUARES + to_square


def decode_action(action: int) -> tuple[int, int]:
    return divmod(action, PLAYABLE_SQUARES)


def rotate_square(square: int) -> int:
    row, col = SQUARE_TO_COORD[square]
    return COORD_TO_SQUARE[(BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col)]


BLACK_MAN_MOVES = 0
WHITE_MAN_MOVES = 1
KING_MOVES = 2


def _movement_key(piece: int) -> int:
    if abs(piece) == BLACK_KING:
        return KING_MOVES
    return BLACK_MAN_MOVES if piece > 0 else WHITE_MAN_MOVES


def _pending_lookup(pending_captures: tuple[int, ...]) -> Collection[int]:
    if len(pending_captures) <= 1:
        return pending_captures
    return set(pending_captures)


MOVEMENT_DIRECTIONS = {
    BLACK_MAN_MOVES: FORWARD_DIRS[0],
    WHITE_MAN_MOVES: FORWARD_DIRS[1],
    KING_MOVES: KING_DIRS,
}


def _build_quiet_move_targets() -> dict[int, tuple[tuple[int, ...], ...]]:
    targets: dict[int, list[tuple[int, ...]]] = {}
    for movement_key, directions in MOVEMENT_DIRECTIONS.items():
        per_square: list[tuple[int, ...]] = []
        for row, col in SQUARE_TO_COORD:
            destinations: list[int] = []
            for dr, dc in directions:
                destination = (row + dr, col + dc)
                if destination in COORD_TO_SQUARE:
                    destinations.append(COORD_TO_SQUARE[destination])
            per_square.append(tuple(destinations))
        targets[movement_key] = per_square
    return {key: tuple(value) for key, value in targets.items()}


def _build_capture_move_targets() -> dict[int, tuple[tuple[tuple[int, int], ...], ...]]:
    targets: dict[int, list[tuple[tuple[int, int], ...]]] = {}
    for movement_key, directions in MOVEMENT_DIRECTIONS.items():
        per_square: list[tuple[tuple[int, int], ...]] = []
        for row, col in SQUARE_TO_COORD:
            destinations: list[tuple[int, int]] = []
            for dr, dc in directions:
                middle = (row + dr, col + dc)
                landing = (row + 2 * dr, col + 2 * dc)
                if middle in COORD_TO_SQUARE and landing in COORD_TO_SQUARE:
                    destinations.append((COORD_TO_SQUARE[middle], COORD_TO_SQUARE[landing]))
            per_square.append(tuple(destinations))
        targets[movement_key] = per_square
    return {key: tuple(value) for key, value in targets.items()}


QUIET_MOVE_TARGETS = _build_quiet_move_targets()
CAPTURE_MOVE_TARGETS = _build_capture_move_targets()
ROTATED_ACTIONS = np.asarray(
    [
        encode_action(rotate_square(from_square), rotate_square(to_square))
        for from_square in range(PLAYABLE_SQUARES)
        for to_square in range(PLAYABLE_SQUARES)
    ],
    dtype=np.int64,
)
ACTION_CAPTURED_SQUARE = np.full(ACTION_SIZE, -1, dtype=np.int16)
for action in range(ACTION_SIZE):
    from_square, to_square = decode_action(action)
    from_row, from_col = SQUARE_TO_COORD[from_square]
    to_row, to_col = SQUARE_TO_COORD[to_square]
    if abs(from_row - to_row) == 2 and abs(from_col - to_col) == 2:
        jumped = ((from_row + to_row) // 2, (from_col + to_col) // 2)
        ACTION_CAPTURED_SQUARE[action] = COORD_TO_SQUARE[jumped]


def _player_piece(piece: int, player: int) -> bool:
    return (player == 0 and piece > 0) or (player == 1 and piece < 0)


def _enemy_piece(piece: int, player: int) -> bool:
    return piece != EMPTY and not _player_piece(piece, player)


def _king_row(player: int) -> int:
    return BOARD_SIZE - 1 if player == 0 else 0


def _piece_counts_for_state(state: CheckersState) -> tuple[int, int]:
    pending = _pending_lookup(state.pending_captures)
    black_pieces = 0
    white_pieces = 0
    for square, piece in enumerate(state.board):
        if square in pending:
            continue
        if piece > 0:
            black_pieces += 1
        elif piece < 0:
            white_pieces += 1
    return black_pieces, white_pieces


def _quiet_moves_from_state(state: CheckersState, square: int) -> list[int]:
    moves: list[int] = []
    piece = state.board[square]
    for target_square in QUIET_MOVE_TARGETS[_movement_key(piece)][square]:
        if state.board[target_square] == EMPTY:
            moves.append(encode_action(square, target_square))
    return moves


def _captures_from_state(
    state: CheckersState,
    square: int,
    pending_captures: Collection[int] | None = None,
) -> list[int]:
    captures: list[int] = []
    pending = pending_captures or ()
    piece = state.board[square]
    if piece == EMPTY or square in pending:
        return captures

    for jumped_square, landing_square in CAPTURE_MOVE_TARGETS[_movement_key(piece)][square]:
        jumped_piece = state.board[jumped_square]
        if (
            jumped_square not in pending
            and _enemy_piece(jumped_piece, state.current_player)
            and state.board[landing_square] == EMPTY
        ):
            captures.append(encode_action(square, landing_square))
    return captures


def _legal_actions_no_terminal_for_state(state: CheckersState) -> tuple[int, ...]:
    pending = _pending_lookup(state.pending_captures)
    if state.forced_piece is not None:
        return tuple(_captures_from_state(state, state.forced_piece, pending))

    capture_actions: list[int] = []
    quiet_actions: list[int] = []
    for square, piece in enumerate(state.board):
        if square in pending or not _player_piece(piece, state.current_player):
            continue
        captures = _captures_from_state(state, square, pending)
        if captures:
            capture_actions.extend(captures)
        elif not capture_actions:
            quiet_actions.extend(_quiet_moves_from_state(state, square))
    return tuple(capture_actions if capture_actions else quiet_actions)


@dataclass(frozen=True, slots=True)
class CheckersState:
    board: tuple[int, ...]
    current_player: int
    forced_piece: int | None = None
    pending_captures: tuple[int, ...] = ()
    ply_count: int = 0
    no_progress_count: int = 0
    repetition_history: tuple[bytes, ...] = ()

    def position_key(self) -> bytes:
        return _POSITION.pack(*self.board, self.current_player)


class CheckersGame(Game[CheckersState]):
    name = "checkers"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("black", "white")

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def max_legal_actions(self) -> int:
        if type(self) is not CheckersGame:
            return super().max_legal_actions
        # Each 2x2 square has one diagonal between playable cells. Only
        # one end can start a legal move along it. The other end is either
        # empty (step) or occupied by an opponent (jump). Each further
        # jump is a separate decision, even when the same player continues.
        return (BOARD_SIZE - 1) ** 2

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (8, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> CheckersState:
        board = [EMPTY] * PLAYABLE_SQUARES
        for square, (row, _) in enumerate(SQUARE_TO_COORD):
            if row <= 2:
                board[square] = BLACK_MAN
            elif row >= 5:
                board[square] = WHITE_MAN
        return CheckersState(board=tuple(board), current_player=0)

    def current_player(self, state: CheckersState) -> int:
        return state.current_player

    def legal_actions(self, state: CheckersState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: CheckersState, action: int) -> CheckersState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: CheckersState, action: int) -> CheckersState:
        from_square, to_square = decode_action(action)
        board = list(state.board)
        piece = board[from_square]
        board[from_square] = EMPTY
        board[to_square] = piece

        pending_captures = set(state.pending_captures)
        is_capture, jumped_square = self._capture_metadata(from_square, to_square)
        promoted = False
        if is_capture and jumped_square is not None:
            pending_captures.add(jumped_square)

        destination_row, _ = SQUARE_TO_COORD[to_square]
        if abs(piece) == BLACK_MAN and destination_row == _king_row(state.current_player):
            board[to_square] = BLACK_KING if piece > 0 else WHITE_KING
            promoted = True

        # A capture or a man's advance is irreversible. Only quiet king turns
        # can repeat a position, so we never need more than 80 prior keys.
        progress = is_capture or abs(piece) == BLACK_MAN
        no_progress_count = 0 if progress else state.no_progress_count + 1
        ply_count = state.ply_count + 1

        if is_capture and not promoted:
            interim = CheckersState(
                board=tuple(board),
                current_player=state.current_player,
                forced_piece=to_square,
                pending_captures=tuple(sorted(pending_captures)),
                ply_count=ply_count,
                no_progress_count=no_progress_count,
            )
            if self._captures_from(interim, to_square, pending_captures):
                return interim

        for captured_square in pending_captures:
            board[captured_square] = EMPTY

        return CheckersState(
            board=tuple(board),
            current_player=1 - state.current_player,
            forced_piece=None,
            pending_captures=(),
            ply_count=ply_count,
            no_progress_count=no_progress_count,
            repetition_history=()
            if progress
            else (*state.repetition_history, state.position_key()),
        )

    def is_terminal(self, state: CheckersState) -> bool:
        # In self-play automatically adjudicate the two WCDF 1.32 claims at
        # turn boundaries. Never include a partial multi-jump in the history.
        if state.forced_piece is None and (
            state.no_progress_count >= MAX_NO_PROGRESS_PLIES
            or (
                # Returning both kings to their squares takes at least four plies.
                len(state.repetition_history) >= 8
                and state.repetition_history.count(state.position_key()) >= 2
            )
        ):
            return True
        player_zero_count, player_one_count = self._piece_counts_cached(state)
        if player_zero_count == 0 or player_one_count == 0:
            return True
        if state.forced_piece is not None:
            return False
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: CheckersState, player: int) -> float:
        # Capturing the last piece or blocking all moves takes precedence.
        player_zero_count, player_one_count = self._piece_counts_cached(state)
        if player_zero_count == 0 and player_one_count == 0:
            return 0.0
        if player_zero_count == 0:
            winner = 1
        elif player_one_count == 0:
            winner = 0
        elif len(self.legal_actions_no_terminal(state)) == 0:
            winner = 1 - state.current_player
        else:
            return 0.0
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: CheckersState) -> np.ndarray:
        board = state.board
        pending = _pending_lookup(state.pending_captures)
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        current_player = state.current_player
        for square, piece in enumerate(board):
            row, col = SQUARE_TO_COORD[square]
            if current_player == 1:
                row = BOARD_SIZE - 1 - row
                col = BOARD_SIZE - 1 - col
                piece = -piece
            if square in pending:
                planes[4, row, col] = 1.0
                continue
            if piece == BLACK_MAN:
                planes[0, row, col] = 1.0
            elif piece == BLACK_KING:
                planes[1, row, col] = 1.0
            elif piece == WHITE_MAN:
                planes[2, row, col] = 1.0
            elif piece == WHITE_KING:
                planes[3, row, col] = 1.0
        if state.forced_piece is not None:
            row, col = SQUARE_TO_COORD[state.forced_piece]
            if current_player == 1:
                row = BOARD_SIZE - 1 - row
                col = BOARD_SIZE - 1 - col
            planes[5, row, col] = 1.0
        planes[6, :, :] = min(state.no_progress_count / MAX_NO_PROGRESS_PLIES, 1.0)
        planes[7, :, :] = min(state.ply_count / 256.0, 1.0)
        return planes

    def render(self, state: CheckersState) -> str:
        pending = set(state.pending_captures)
        rows: list[str] = []
        header = "    a   b   c   d   e   f   g   h"
        border = "  +" + "---+" * BOARD_SIZE
        rows.append(f"Player to move: {'black' if state.current_player == 0 else 'white'}")
        if state.forced_piece is not None:
            rows.append(
                "Forced continuation: "
                f"{self.square_name(state.forced_piece)} must continue capturing"
            )
        rows.append(header)
        rows.append(border)
        for row in range(BOARD_SIZE):
            cells = []
            for col in range(BOARD_SIZE):
                if (row + col) % 2 == 0:
                    symbol = " "
                else:
                    square = COORD_TO_SQUARE[(row, col)]
                    symbol = self._render_piece(
                        state.board[square],
                        square,
                        pending,
                        state.forced_piece,
                    )
                cells.append(f" {symbol} ")
            rank = BOARD_SIZE - row
            rows.append(f"{rank} |" + "|".join(cells) + f"| {rank}")
            rows.append(border)
        rows.append(header)
        rows.append(
            "Ply: "
            f"{state.ply_count}  "
            f"No-progress: {state.no_progress_count}/{MAX_NO_PROGRESS_PLIES}"
        )
        return "\n".join(rows)

    def action_to_string(self, state: CheckersState, action: int) -> str:
        from_square, to_square = decode_action(action)
        separator = "x" if self._capture_metadata(from_square, to_square)[0] else "-"
        return f"{self.square_name(from_square)}{separator}{self.square_name(to_square)}"

    def parse_action(self, state: CheckersState, action_text: str) -> int:
        cleaned = action_text.strip().lower().replace(":", "x")
        for separator in ("x", "-"):
            if separator in cleaned:
                parts = cleaned.split(separator)
                if len(parts) != 2:
                    break
                from_square = self.square_index(parts[0])
                to_square = self.square_index(parts[1])
                action = encode_action(from_square, to_square)
                self.validate_action(state, action)
                return action
        raise ValueError(f"Could not parse move '{action_text}'. Use forms like b6-a5 or c3xe5.")

    def serialize_state(self, state: CheckersState) -> dict[str, Any]:
        return {
            "board": list(state.board),
            "current_player": state.current_player,
            "forced_piece": state.forced_piece,
            "pending_captures": list(state.pending_captures),
            "ply_count": state.ply_count,
            "no_progress_count": state.no_progress_count,
            "repetition_history": [key.hex() for key in state.repetition_history],
        }

    def deserialize_state(self, payload: dict[str, Any]) -> CheckersState:
        return CheckersState(
            board=tuple(int(value) for value in payload["board"]),
            current_player=int(payload["current_player"]),
            forced_piece=payload.get("forced_piece"),
            pending_captures=tuple(int(value) for value in payload.get("pending_captures", [])),
            ply_count=int(payload.get("ply_count", 0)),
            no_progress_count=int(payload.get("no_progress_count", 0)),
            repetition_history=tuple(
                bytes.fromhex(key) for key in payload.get("repetition_history", [])
            ),
        )

    def canonicalize_action(self, state: CheckersState, action: int) -> int:
        if state.current_player == 0:
            return action
        return int(ROTATED_ACTIONS[action])

    def decanonicalize_action(self, state: CheckersState, action: int) -> int:
        return self.canonicalize_action(state, action)

    def canonicalize_actions(self, state: CheckersState, actions: Collection[int]) -> np.ndarray:
        if state.current_player == 0:
            return np.asarray(actions, dtype=np.int64)
        return np.take(ROTATED_ACTIONS, np.asarray(actions, dtype=np.int64))

    def canonicalize_policy(self, state: CheckersState, vector: np.ndarray) -> np.ndarray:
        if state.current_player == 0:
            return vector.copy()
        return np.take(vector, ROTATED_ACTIONS)

    def decanonicalize_policy(self, state: CheckersState, vector: np.ndarray) -> np.ndarray:
        if state.current_player == 0:
            return vector.copy()
        return np.take(vector, ROTATED_ACTIONS)

    def legal_actions_no_terminal(self, state: CheckersState) -> list[int]:
        return list(self._legal_actions_no_terminal_cached(state))

    def square_name(self, square: int) -> str:
        return SQUARE_NAMES[square]

    def square_index(self, square_name: str) -> int:
        lookup = square_name.strip().lower()
        try:
            return NAME_TO_SQUARE[lookup]
        except KeyError as exc:
            raise ValueError(f"Unknown square '{square_name}'") from exc

    def _piece_count(self, state: CheckersState, player: int) -> int:
        return self._piece_counts_cached(state)[player]

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _piece_counts_cached(state: CheckersState) -> tuple[int, int]:
        return _piece_counts_for_state(state)

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _legal_actions_no_terminal_cached(state: CheckersState) -> tuple[int, ...]:
        return _legal_actions_no_terminal_for_state(state)

    def _quiet_moves_from(self, state: CheckersState, square: int) -> list[int]:
        return _quiet_moves_from_state(state, square)

    def _captures_from(
        self,
        state: CheckersState,
        square: int,
        pending_captures: Collection[int] | None = None,
    ) -> list[int]:
        return _captures_from_state(state, square, pending_captures)

    def _capture_metadata(self, from_square: int, to_square: int) -> tuple[bool, int | None]:
        jumped_square = int(ACTION_CAPTURED_SQUARE[encode_action(from_square, to_square)])
        return jumped_square >= 0, jumped_square if jumped_square >= 0 else None

    def _directions_for_piece(self, piece: int, captures: bool) -> Iterable[tuple[int, int]]:
        if abs(piece) == BLACK_KING:
            return KING_DIRS
        return FORWARD_DIRS[0 if piece > 0 else 1]

    def _render_piece(
        self,
        piece: int,
        square: int,
        pending_captures: set[int],
        forced_piece: int | None,
    ) -> str:
        if square in pending_captures:
            return "*"
        symbol = {
            BLACK_MAN: "b",
            BLACK_KING: "B",
            WHITE_MAN: "w",
            WHITE_KING: "W",
            EMPTY: ".",
        }[piece]
        if square == forced_piece and symbol != ".":
            return "!" if symbol.islower() else "K"
        return symbol
