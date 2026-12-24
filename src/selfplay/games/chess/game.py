from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import chess
import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 8
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
ACTION_PLANES = 73
ACTION_SIZE = BOARD_CELLS * ACTION_PLANES
MAX_HALFMOVE_CLOCK = 100

PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)
PIECE_KEYS = ("pawns", "knights", "bishops", "rooks", "queens", "kings")
PIECE_SYMBOLS = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}

DIRECTION_DELTAS = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)
DIRECTION_LOOKUP = {delta: index for index, delta in enumerate(DIRECTION_DELTAS)}
REFLECTED_DIRECTION = {
    index: DIRECTION_LOOKUP[(file_delta, -rank_delta)]
    for index, (file_delta, rank_delta) in enumerate(DIRECTION_DELTAS)
}

KNIGHT_DELTAS = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)
KNIGHT_LOOKUP = {delta: index for index, delta in enumerate(KNIGHT_DELTAS)}
REFLECTED_KNIGHT = {
    index: KNIGHT_LOOKUP[(file_delta, -rank_delta)]
    for index, (file_delta, rank_delta) in enumerate(KNIGHT_DELTAS)
}

UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
UNDERPROMOTION_LOOKUP = {piece_type: index for index, piece_type in enumerate(UNDERPROMOTIONS)}
UCI_PATTERN = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ChessState:
    fen: str
    repetition_counts: tuple[tuple[str, int], ...]
    last_action: int | None = None
    last_move: str | None = None
    ply_count: int = 0


def square_index(name: str) -> int:
    try:
        return chess.parse_square(name.strip().lower())
    except ValueError as exc:
        raise ValueError(f"Invalid chess square '{name}'") from exc


def square_name(square: int) -> str:
    if not 0 <= int(square) < BOARD_CELLS:
        raise ValueError(f"Invalid chess square index {square}")
    return chess.square_name(int(square))


def reflect_square(square: int) -> int:
    return chess.square(chess.square_file(square), BOARD_SIZE - 1 - chess.square_rank(square))


def encode_action(from_square: int, plane: int) -> int:
    if not 0 <= int(from_square) < BOARD_CELLS:
        raise ValueError(f"from_square must be in [0, {BOARD_CELLS}), got {from_square}")
    if not 0 <= int(plane) < ACTION_PLANES:
        raise ValueError(f"plane must be in [0, {ACTION_PLANES}), got {plane}")
    return int(from_square) * ACTION_PLANES + int(plane)


def decode_action(action: int) -> tuple[int, int]:
    action = int(action)
    if not 0 <= action < ACTION_SIZE:
        raise ValueError(f"action must be in [0, {ACTION_SIZE}), got {action}")
    return divmod(action, ACTION_PLANES)


def encode_move_uci(uci: str) -> int:
    try:
        return encode_move(chess.Move.from_uci(uci.strip().lower()))
    except ValueError as exc:
        raise ValueError(f"Invalid UCI move '{uci}'") from exc


def encode_move(move: chess.Move) -> int:
    from_square = int(move.from_square)
    to_square = int(move.to_square)
    file_delta = chess.square_file(to_square) - chess.square_file(from_square)
    rank_delta = chess.square_rank(to_square) - chess.square_rank(from_square)

    if move.promotion in UNDERPROMOTION_LOOKUP:
        if rank_delta not in (-1, 1) or file_delta not in (-1, 0, 1):
            raise ValueError(f"Invalid underpromotion move '{move.uci()}'")
        file_slot = file_delta + 1
        promotion_slot = UNDERPROMOTION_LOOKUP[int(move.promotion)]
        return encode_action(from_square, 64 + file_slot * len(UNDERPROMOTIONS) + promotion_slot)

    distance = max(abs(file_delta), abs(rank_delta))
    if distance > 0 and distance <= 7:
        normalized = (
            0 if file_delta == 0 else file_delta // abs(file_delta),
            0 if rank_delta == 0 else rank_delta // abs(rank_delta),
        )
        if normalized in DIRECTION_LOOKUP and (
            file_delta == 0 or rank_delta == 0 or abs(file_delta) == abs(rank_delta)
        ):
            plane = DIRECTION_LOOKUP[normalized] * 7 + (distance - 1)
            return encode_action(from_square, plane)

    if (file_delta, rank_delta) in KNIGHT_LOOKUP:
        return encode_action(from_square, 56 + KNIGHT_LOOKUP[(file_delta, rank_delta)])

    raise ValueError(f"Move '{move.uci()}' is not representable in chess action space")


@lru_cache(maxsize=4096)
def _encoded_move(start: int, end: int, promotion: int | None) -> int:
    # The policy label is independent of the position. Cache the three
    # fields so a mutable Move cannot change a cached key.
    return encode_move(chess.Move(start, end, promotion))


def reflect_action(action: int) -> int:
    from_square, plane = decode_action(action)
    reflected_from = reflect_square(from_square)
    if plane < 56:
        direction, distance_index = divmod(plane, 7)
        return encode_action(reflected_from, REFLECTED_DIRECTION[direction] * 7 + distance_index)
    if plane < 64:
        return encode_action(reflected_from, 56 + REFLECTED_KNIGHT[plane - 56])
    return encode_action(reflected_from, plane)


@lru_cache(maxsize=1)
def _reflected_actions() -> np.ndarray:
    return np.fromiter(map(reflect_action, range(ACTION_SIZE)), dtype=np.intp)


@lru_cache(maxsize=2048)
def _parsed_board(fen: str) -> chess.Board:
    # Never hand out the cached board to callers that could push or pop.
    return chess.Board(fen)


def _board_from_state(state: ChessState) -> chess.Board:
    return _parsed_board(state.fen).copy(stack=False)


def _repetition_key(board: chess.Board) -> str:
    return "|".join(str(part) for part in board._transposition_key())


def _counts_with_key(key: str) -> tuple[tuple[str, int], ...]:
    return ((key, 1),)


def _increment_repetition(
    counts: tuple[tuple[str, int], ...],
    key: str,
) -> tuple[tuple[str, int], ...]:
    mutable = dict(counts)
    mutable[key] = int(mutable.get(key, 0)) + 1
    return tuple(sorted(mutable.items()))


class ChessGame(Game[ChessState]):
    name = "chess"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("white", "black")

    @property
    def default_human_player(self) -> int:
        return 0

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def max_legal_actions(self) -> int:
        # A player starts with 16 pieces and promotion replaces one of them.
        # At most 27 queen destinations per piece also covers all 12 possible
        # pawn promotions and a king's moves including castling.
        return 16 * 27

    @staticmethod
    def _search_state_bytes(state: ChessState) -> int:
        # A cached root retains an immutable history, including its FEN keys.
        return 512 + 256 * len(state.repetition_counts)

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (22, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> ChessState:
        board = chess.Board()
        key = _repetition_key(board)
        return ChessState(fen=board.fen(), repetition_counts=_counts_with_key(key))

    def state_from_fen(
        self,
        fen: str,
        *,
        last_action: int | None = None,
        last_move: str | None = None,
        ply_count: int = 0,
    ) -> ChessState:
        board = chess.Board(fen)
        return ChessState(
            fen=board.fen(),
            repetition_counts=_counts_with_key(_repetition_key(board)),
            last_action=last_action,
            last_move=last_move,
            ply_count=ply_count,
        )

    def current_player(self, state: ChessState) -> int:
        return 0 if _parsed_board(state.fen).turn == chess.WHITE else 1

    def legal_actions(self, state: ChessState) -> list[int]:
        if self.is_terminal(state):
            return []
        return list(self._legal_moves_cached(state.fen)[0])

    def next_state(self, state: ChessState, action: int) -> ChessState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: ChessState, action: int) -> ChessState:
        board = _board_from_state(state)
        move = self._action_to_move(board, action)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal action {action} for chess: {move.uci()}")
        board.push(move)
        key = _repetition_key(board)
        return ChessState(
            fen=board.fen(),
            repetition_counts=_increment_repetition(state.repetition_counts, key),
            last_action=int(action),
            last_move=move.uci(),
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: ChessState) -> bool:
        board = _board_from_state(state)
        return board.is_checkmate() or self._draw_reason(board, state) is not None

    def terminal_value(self, state: ChessState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        board = _board_from_state(state)
        if not board.is_checkmate():
            return 0.0
        winner = 1 - self.current_player(state)
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: ChessState) -> np.ndarray:
        board = _board_from_state(state)
        perspective = self.current_player(state)
        own_color = chess.WHITE if perspective == 0 else chess.BLACK
        planes = np.zeros(self.observation_shape, dtype=np.float32)

        # Square zero is a1. Unpack little-endian bitboards in file order,
        # then put the opponent at the top for each side to move.
        masks = [
            board.pieces_mask(piece, color)
            for color in (own_color, not own_color)
            for piece in PIECE_TYPES
        ]
        starts = ends = 0
        if not self.is_terminal(state):
            _, starts, ends = self._legal_moves_cached(state.fen)
        words = np.asarray([*masks, starts, ends], dtype="<u8")
        bits = np.unpackbits(words.view(np.uint8), bitorder="little").reshape(14, 8, 8)
        planes[:14] = bits[:, ::-1] if own_color == chess.WHITE else bits

        if state.last_move:
            move = chess.Move.from_uci(state.last_move)
            from_row, from_column = self._observation_coords(move.from_square, perspective)
            to_row, to_column = self._observation_coords(move.to_square, perspective)
            planes[14, from_row, from_column] = 1.0
            planes[15, to_row, to_column] = 1.0

        self._write_castling_planes(planes, board, perspective)
        if board.ep_square is not None:
            row, column = self._observation_coords(board.ep_square, perspective)
            planes[20, row, column] = 1.0
        planes[21, :, :] = min(board.halfmove_clock / MAX_HALFMOVE_CLOCK, 1.0)
        return planes

    def render(self, state: ChessState) -> str:
        board = _board_from_state(state)
        rows = [
            f"To move: {self.player_name(self.current_player(state))}",
            f"Legal moves: {len(self.legal_actions(state))}",
            f"FEN: {state.fen}",
        ]
        if state.last_move:
            rows.append(f"Last move: {state.last_move}")
        result = self._result(board, state)
        if result != "*":
            reason = self._draw_reason(board, state)
            rows.append(f"Result: {result}" + (f" ({reason})" if reason else ""))
        rows.append("      a   b   c   d   e   f   g   h")
        rows.append("   +---+---+---+---+---+---+---+---+")
        for rank in range(BOARD_SIZE - 1, -1, -1):
            cells = []
            for file_index in range(BOARD_SIZE):
                piece = board.piece_at(chess.square(file_index, rank))
                cells.append(f" {piece.symbol() if piece else '.'} ")
            label = str(rank + 1)
            rows.append(f"{label:>2} |" + "|".join(cells) + f"| {label}")
            rows.append("   +---+---+---+---+---+---+---+---+")
        rows.append("      a   b   c   d   e   f   g   h")
        return "\n".join(rows)

    def action_to_string(self, state: ChessState, action: int) -> str:
        board = _board_from_state(state)
        return self._action_to_move(board, action).uci()

    def parse_action(self, state: ChessState, action_text: str) -> int:
        board = _board_from_state(state)
        text = action_text.strip()
        try:
            move = (
                chess.Move.from_uci(text.lower())
                if UCI_PATTERN.match(text)
                else board.parse_san(text)
            )
        except ValueError as exc:
            raise ValueError("Use UCI like 'e2e4' or SAN like 'Nf3'.") from exc
        action = encode_move(move)
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: ChessState) -> dict[str, Any]:
        board = _board_from_state(state)
        current_player = self.current_player(state)
        payload: dict[str, Any] = {
            "fen": state.fen,
            "board_fen": board.board_fen(),
            "current_player": current_player,
            "current_player_name": self.player_name(current_player),
            "last_action": state.last_action,
            "last_move": None if state.last_move is None else {"uci": state.last_move},
            "ply_count": state.ply_count,
            "halfmove_clock": board.halfmove_clock,
            "fullmove_number": board.fullmove_number,
            "castling_rights": board.castling_xfen(),
            "en_passant": None if board.ep_square is None else square_name(board.ep_square),
            "repetition_counts": [list(item) for item in state.repetition_counts],
            "result": self._result(board, state),
            "winner": self._winner(board, state),
            "draw_reason": self._draw_reason(board, state),
        }
        payload["white"] = self._piece_payload(board, chess.WHITE)
        payload["black"] = self._piece_payload(board, chess.BLACK)
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> ChessState:
        counts = tuple(
            (str(key), int(count)) for key, count in payload.get("repetition_counts", [])
        )
        board = chess.Board(str(payload["fen"]))
        if not counts:
            counts = _counts_with_key(_repetition_key(board))
        last_move = payload.get("last_move")
        return ChessState(
            fen=board.fen(),
            repetition_counts=tuple(sorted(counts)),
            last_action=payload.get("last_action"),
            last_move=last_move.get("uci") if isinstance(last_move, dict) else last_move,
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: ChessState, action: int) -> int:
        if self.current_player(state) == 0:
            return int(action)
        return reflect_action(action)

    def decanonicalize_action(self, state: ChessState, action: int) -> int:
        return self.canonicalize_action(state, action)

    def canonicalize_actions(self, state: ChessState, actions: Sequence[int]) -> np.ndarray:
        # All labels in one policy have the same perspective. Reflect once
        # per vector, including the dense training targets and legal masks.
        indices = np.asarray(actions, dtype=np.intp)
        if self.current_player(state) == 0:
            return indices
        return _reflected_actions()[indices]

    def square_index(self, name: str) -> int:
        return square_index(name)

    def square_name(self, square: int) -> str:
        return square_name(square)

    def repetition_key(self, state: ChessState) -> str:
        return _repetition_key(_board_from_state(state))

    def _action_to_move(self, board: chess.Board, action: int) -> chess.Move:
        from_square, plane = decode_action(action)
        from_file = chess.square_file(from_square)
        from_rank = chess.square_rank(from_square)

        if plane < 56:
            direction, distance_index = divmod(plane, 7)
            file_delta, rank_delta = DIRECTION_DELTAS[direction]
            distance = distance_index + 1
            to_file = from_file + file_delta * distance
            to_rank = from_rank + rank_delta * distance
            if not self._in_bounds(to_file, to_rank):
                return chess.Move.null()
            to_square = chess.square(to_file, to_rank)
            promotion = self._queen_promotion_for(board, from_square, to_square)
            return chess.Move(from_square, to_square, promotion=promotion)

        if plane < 64:
            file_delta, rank_delta = KNIGHT_DELTAS[plane - 56]
            to_file = from_file + file_delta
            to_rank = from_rank + rank_delta
            if not self._in_bounds(to_file, to_rank):
                return chess.Move.null()
            return chess.Move(from_square, chess.square(to_file, to_rank))

        underpromotion = plane - 64
        file_slot, promotion_slot = divmod(underpromotion, len(UNDERPROMOTIONS))
        file_delta = file_slot - 1
        rank_delta = 1 if board.turn == chess.WHITE else -1
        to_file = from_file + file_delta
        to_rank = from_rank + rank_delta
        if not self._in_bounds(to_file, to_rank):
            return chess.Move.null()
        return chess.Move(
            from_square,
            chess.square(to_file, to_rank),
            promotion=UNDERPROMOTIONS[promotion_slot],
        )

    def _queen_promotion_for(
        self,
        board: chess.Board,
        from_square: int,
        to_square: int,
    ) -> int | None:
        piece = board.piece_at(from_square)
        if piece is None or piece.piece_type != chess.PAWN:
            return None
        target_rank = chess.square_rank(to_square)
        if target_rank == 0 or target_rank == BOARD_SIZE - 1:
            return chess.QUEEN
        return None

    def _draw_reason(self, board: chess.Board, state: ChessState) -> str | None:
        if board.is_stalemate():
            return "stalemate"
        if board.halfmove_clock >= MAX_HALFMOVE_CLOCK:
            return "fifty_move"
        repetition_count = dict(state.repetition_counts).get(_repetition_key(board), 0)
        if repetition_count >= 5:
            return "fivefold_repetition"
        if repetition_count >= 3:
            return "threefold_repetition"
        if board.is_seventyfive_moves():
            return "seventyfive_move"
        if board.is_insufficient_material():
            return "insufficient_material"
        return None

    def _result(self, board: chess.Board, state: ChessState) -> str:
        if board.is_checkmate():
            return "0-1" if board.turn == chess.WHITE else "1-0"
        if self._draw_reason(board, state) is not None:
            return "1/2-1/2"
        return "*"

    def _winner(self, board: chess.Board, state: ChessState) -> int | None:
        if not board.is_checkmate():
            return None
        return 1 - self.current_player(state)

    def _piece_payload(self, board: chess.Board, color: chess.Color) -> dict[str, list[str]]:
        return {
            key: sorted(square_name(square) for square in board.pieces(piece_type, color))
            for key, piece_type in zip(PIECE_KEYS, PIECE_TYPES, strict=True)
        }

    def _write_castling_planes(
        self,
        planes: np.ndarray,
        board: chess.Board,
        perspective: int,
    ) -> None:
        own_color = chess.WHITE if perspective == 0 else chess.BLACK
        opponent_color = not own_color
        planes[16, :, :] = float(board.has_kingside_castling_rights(own_color))
        planes[17, :, :] = float(board.has_queenside_castling_rights(own_color))
        planes[18, :, :] = float(board.has_kingside_castling_rights(opponent_color))
        planes[19, :, :] = float(board.has_queenside_castling_rights(opponent_color))

    def _observation_coords(self, square: int, perspective_player: int) -> tuple[int, int]:
        if perspective_player == 1:
            square = reflect_square(square)
        rank = chess.square_rank(square)
        file_index = chess.square_file(square)
        return BOARD_SIZE - 1 - rank, file_index

    @staticmethod
    def _in_bounds(file_index: int, rank: int) -> bool:
        return 0 <= file_index < BOARD_SIZE and 0 <= rank < BOARD_SIZE

    @staticmethod
    @lru_cache(maxsize=8192)
    def _legal_moves_cached(fen: str) -> tuple[tuple[int, ...], int, int]:
        # Save the two observation masks while the decoded moves are in hand.
        # Repetition draws are still checked against each state's own history.
        board = _parsed_board(fen).copy(stack=False)
        actions = []
        starts = ends = 0
        for move in board.legal_moves:
            actions.append(_encoded_move(move.from_square, move.to_square, move.promotion))
            starts |= chess.BB_SQUARES[move.from_square]
            ends |= chess.BB_SQUARES[move.to_square]
        return tuple(sorted(actions)), starts, ends
