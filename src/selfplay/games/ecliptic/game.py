from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 8
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
ACTION_SIZE = BOARD_CELLS
MAX_PLIES = BOARD_CELLS - 4

FILES = tuple(chr(ord("a") + index) for index in range(BOARD_SIZE))
FILE_LOOKUP = {name: index for index, name in enumerate(FILES)}
SQUARE_BITS = tuple(1 << square for square in range(BOARD_CELLS))
DIRECTIONS = tuple(
    (rank_delta, file_delta)
    for rank_delta in (-1, 0, 1)
    for file_delta in (-1, 0, 1)
    if (rank_delta, file_delta) != (0, 0)
)

WHITE = 1
BLACK = -1
EMPTY = 0


def _square(file_index: int, rank_index: int) -> int:
    return rank_index * BOARD_SIZE + file_index


def _coords(square: int) -> tuple[int, int]:
    return divmod(square, BOARD_SIZE)


def _square_name(square: int) -> str:
    rank_index, file_index = _coords(int(square))
    return f"{FILES[file_index]}{rank_index + 1}"


def _in_bounds(rank_index: int, file_index: int) -> bool:
    return 0 <= rank_index < BOARD_SIZE and 0 <= file_index < BOARD_SIZE


def _bitboard(squares: tuple[int, ...]) -> int:
    bitboard = 0
    for square in squares:
        bitboard |= SQUARE_BITS[int(square)]
    return bitboard


def _occupied_bitboard(state: EclipticState) -> int:
    return _bitboard(state.white_obelisks) | _bitboard(state.black_obelisks)


def reflect_square(square: int) -> int:
    rank_index, file_index = _coords(int(square))
    return _square(file_index, BOARD_SIZE - 1 - rank_index)


@dataclass(frozen=True, slots=True)
class EclipticState:
    white_obelisks: tuple[int, ...]
    black_obelisks: tuple[int, ...]
    current_player: int
    last_action: int | None = None
    ply_count: int = 0


class EclipticGame(Game[EclipticState]):
    name = "ecliptic"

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
    def observation_shape(self) -> tuple[int, ...]:
        return (7, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> EclipticState:
        return EclipticState(
            white_obelisks=tuple(sorted((self.square_index("b2"), self.square_index("g7")))),
            black_obelisks=tuple(sorted((self.square_index("b7"), self.square_index("g2")))),
            current_player=0,
        )

    def current_player(self, state: EclipticState) -> int:
        return state.current_player

    def legal_actions(self, state: EclipticState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: EclipticState, action: int) -> EclipticState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: EclipticState, action: int) -> EclipticState:
        action = int(action)
        if state.current_player == 0:
            white_obelisks = tuple(sorted((*state.white_obelisks, action)))
            black_obelisks = state.black_obelisks
        else:
            white_obelisks = state.white_obelisks
            black_obelisks = tuple(sorted((*state.black_obelisks, action)))
        return EclipticState(
            white_obelisks=white_obelisks,
            black_obelisks=black_obelisks,
            current_player=1 - state.current_player,
            last_action=action,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: EclipticState) -> bool:
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: EclipticState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        winner = 1 - state.current_player
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: EclipticState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_obelisks = self._player_obelisks(state, state.current_player)
        opponent_obelisks = self._player_obelisks(state, 1 - state.current_player)
        own_illumination = self._illumination_for_player(state, state.current_player)
        opponent_illumination = self._illumination_for_player(state, 1 - state.current_player)

        self._write_squares(planes[0], own_obelisks, state.current_player)
        self._write_squares(planes[1], opponent_obelisks, state.current_player)
        self._write_bitboard(planes[2], own_illumination, state.current_player)
        self._write_bitboard(planes[3], opponent_illumination, state.current_player)
        self._write_squares(
            planes[4],
            tuple(self.legal_actions_no_terminal(state)),
            state.current_player,
        )
        if state.last_action is not None:
            row, column = self._observation_coords(int(state.last_action), state.current_player)
            planes[5, row, column] = 1.0
        planes[6, :, :] = min(state.ply_count / MAX_PLIES, 1.0)
        return planes

    def render(self, state: EclipticState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"White obelisks: {len(state.white_obelisks)} "
            f" Black obelisks: {len(state.black_obelisks)}",
            f"Legal placements: {len(self.legal_actions(state))}",
        ]
        if state.last_action is not None:
            rows.append(f"Last placement: {self.square_name(state.last_action)}")
        header = "      " + "   ".join(FILES)
        border = "   +" + "---+" * BOARD_SIZE
        rows.append(header)
        rows.append(border)
        white = set(state.white_obelisks)
        black = set(state.black_obelisks)
        legal = set(self.legal_actions(state))
        for rank_index in range(BOARD_SIZE - 1, -1, -1):
            cells = []
            for file_index in range(BOARD_SIZE):
                square = _square(file_index, rank_index)
                symbol = "."
                if square in white:
                    symbol = "W" if square == state.last_action else "w"
                elif square in black:
                    symbol = "B" if square == state.last_action else "b"
                elif square in legal:
                    symbol = "+"
                cells.append(f" {symbol} ")
            label = f"{rank_index + 1}"
            rows.append(f"{label:>2} |" + "|".join(cells) + f"| {label}")
            rows.append(border)
        rows.append(header)
        return "\n".join(rows)

    def action_to_string(self, state: EclipticState, action: int) -> str:
        del state
        return self.square_name(action)

    def parse_action(self, state: EclipticState, action_text: str) -> int:
        cleaned = action_text.strip().lower().replace("place", "").replace("obelisk", "").strip()
        action = self.square_index(cleaned)
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: EclipticState) -> dict[str, Any]:
        white_illumination = self._illumination_for_player(state, 0)
        black_illumination = self._illumination_for_player(state, 1)
        payload: dict[str, Any] = {
            "white_obelisks": list(state.white_obelisks),
            "black_obelisks": list(state.black_obelisks),
            "white_squares": [self.square_name(square) for square in state.white_obelisks],
            "black_squares": [self.square_name(square) for square in state.black_obelisks],
            "white_illumination": list(_squares_from_bitboard(white_illumination)),
            "black_illumination": list(_squares_from_bitboard(black_illumination)),
            "white_illuminated_squares": [
                self.square_name(square) for square in _squares_from_bitboard(white_illumination)
            ],
            "black_illuminated_squares": [
                self.square_name(square) for square in _squares_from_bitboard(black_illumination)
            ],
            "current_player": state.current_player,
            "last_action": state.last_action,
            "ply_count": state.ply_count,
        }
        if state.last_action is not None:
            payload["last_move"] = self.action_payload(state, state.last_action)
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> EclipticState:
        return EclipticState(
            white_obelisks=tuple(sorted(int(value) for value in payload["white_obelisks"])),
            black_obelisks=tuple(sorted(int(value) for value in payload["black_obelisks"])),
            current_player=int(payload["current_player"]),
            last_action=payload.get("last_action"),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: EclipticState, action: int) -> int:
        if state.current_player == 0:
            return int(action)
        return reflect_square(int(action))

    def decanonicalize_action(self, state: EclipticState, action: int) -> int:
        return self.canonicalize_action(state, action)

    def legal_actions_no_terminal(self, state: EclipticState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def square_name(self, square: int) -> str:
        square = int(square)
        if not 0 <= square < BOARD_CELLS:
            raise ValueError(f"Square index must be in [0, {BOARD_CELLS}), got {square}")
        return _square_name(square)

    def square_index(self, square_name: str) -> int:
        token = square_name.strip().lower()
        if len(token) != 2 or token[0] not in FILE_LOOKUP or token[1] not in "12345678":
            raise ValueError(f"Unknown square '{square_name}'")
        return _square(FILE_LOOKUP[token[0]], int(token[1]) - 1)

    def action_payload(self, state: EclipticState, action: int) -> dict[str, Any]:
        action = int(action)
        side = (
            "white"
            if action in state.white_obelisks
            else "black"
            if action in state.black_obelisks
            else None
        )
        return {
            "action": action,
            "square": self.square_name(action),
            "side": side,
        }

    def _player_obelisks(self, state: EclipticState, player: int) -> tuple[int, ...]:
        return state.white_obelisks if player == 0 else state.black_obelisks

    def _illumination_for_player(self, state: EclipticState, player: int) -> int:
        return self._illumination_cached(
            self._player_obelisks(state, player),
            _occupied_bitboard(state),
        )

    def _write_squares(
        self,
        plane: np.ndarray,
        squares: tuple[int, ...],
        current_player: int,
    ) -> None:
        for square in squares:
            row, column = self._observation_coords(square, current_player)
            plane[row, column] = 1.0

    def _write_bitboard(self, plane: np.ndarray, bitboard: int, current_player: int) -> None:
        for square in _squares_from_bitboard(bitboard):
            row, column = self._observation_coords(square, current_player)
            plane[row, column] = 1.0

    @staticmethod
    def _observation_coords(square: int, current_player: int) -> tuple[int, int]:
        if current_player == 1:
            square = reflect_square(square)
        rank_index, file_index = _coords(square)
        return BOARD_SIZE - 1 - rank_index, file_index

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _legal_actions_cached(state: EclipticState) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        player_obelisks = (
            state.white_obelisks if state.current_player == 0 else state.black_obelisks
        )
        illuminated = EclipticGame._illumination_cached(player_obelisks, occupied)
        return _squares_from_bitboard(illuminated & ~occupied)

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _illumination_cached(obelisks: tuple[int, ...], occupied: int) -> int:
        illuminated = 0
        for obelisk in obelisks:
            rank_index, file_index = _coords(obelisk)
            for rank_delta, file_delta in DIRECTIONS:
                rank = rank_index + rank_delta
                file = file_index + file_delta
                while _in_bounds(rank, file):
                    square = _square(file, rank)
                    if occupied & SQUARE_BITS[square]:
                        break
                    illuminated |= SQUARE_BITS[square]
                    rank += rank_delta
                    file += file_delta
        return illuminated


@lru_cache(maxsize=131_072)
def _squares_from_bitboard(bitboard: int) -> tuple[int, ...]:
    squares: list[int] = []
    remaining = int(bitboard)
    while remaining:
        least_bit = remaining & -remaining
        squares.append(least_bit.bit_length() - 1)
        remaining ^= least_bit
    return tuple(squares)
