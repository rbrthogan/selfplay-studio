from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 12
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
ACTION_SIZE = BOARD_CELLS
MAX_PLIES = BOARD_CELLS // 2

FILES = tuple(chr(ord("a") + index) for index in range(BOARD_SIZE))
FILE_LOOKUP = {name: index for index, name in enumerate(FILES)}
SQUARE_BITS = tuple(1 << square for square in range(BOARD_CELLS))
ORTHOGONAL_DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))

PERIMETER_SQUARES = tuple(
    rank * BOARD_SIZE + file
    for rank in range(BOARD_SIZE)
    for file in range(BOARD_SIZE)
    if rank in (0, BOARD_SIZE - 1) or file in (0, BOARD_SIZE - 1)
)
PERIMETER_BITBOARD = sum(SQUARE_BITS[square] for square in PERIMETER_SQUARES)


def _square(file_index: int, rank_index: int) -> int:
    return rank_index * BOARD_SIZE + file_index


def _coords(square: int) -> tuple[int, int]:
    return divmod(int(square), BOARD_SIZE)


def _square_name(square: int) -> str:
    rank_index, file_index = _coords(square)
    return f"{FILES[file_index]}{rank_index + 1}"


def _in_bounds(rank_index: int, file_index: int) -> bool:
    return 0 <= rank_index < BOARD_SIZE and 0 <= file_index < BOARD_SIZE


def _bitboard(squares: tuple[int, ...]) -> int:
    bitboard = 0
    for square in squares:
        bitboard |= SQUARE_BITS[int(square)]
    return bitboard


def reflect_square(square: int) -> int:
    square = int(square)
    if not 0 <= square < BOARD_CELLS:
        raise ValueError(f"Square index must be in [0, {BOARD_CELLS}), got {square}")
    return BOARD_CELLS - 1 - square


def _occupied_bitboard(state: ShadowPointState) -> int:
    return _bitboard(state.white_stones) | _bitboard(state.black_stones)


@dataclass(frozen=True, slots=True)
class ShadowPointState:
    white_stones: tuple[int, ...]
    black_stones: tuple[int, ...]
    current_player: int
    last_action: int | None = None
    ply_count: int = 0


class ShadowPointGame(Game[ShadowPointState]):
    name = "shadow_point"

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

    def initial_state(self) -> ShadowPointState:
        return ShadowPointState(white_stones=(), black_stones=(), current_player=0)

    def current_player(self, state: ShadowPointState) -> int:
        return state.current_player

    def legal_actions(self, state: ShadowPointState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: ShadowPointState, action: int) -> ShadowPointState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: ShadowPointState, action: int) -> ShadowPointState:
        action = int(action)
        if state.current_player == 0:
            white_stones = tuple(sorted((*state.white_stones, action)))
            black_stones = state.black_stones
        else:
            white_stones = state.white_stones
            black_stones = tuple(sorted((*state.black_stones, action)))
        return ShadowPointState(
            white_stones=white_stones,
            black_stones=black_stones,
            current_player=1 - state.current_player,
            last_action=action,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: ShadowPointState) -> bool:
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: ShadowPointState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        winner = 1 - state.current_player
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: ShadowPointState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_stones = self._player_stones(state, state.current_player)
        opponent_stones = self._player_stones(state, 1 - state.current_player)
        shadowed = self._shadowed_bitboard(_occupied_bitboard(state))

        self._write_squares(planes[0], own_stones, state.current_player)
        self._write_squares(planes[1], opponent_stones, state.current_player)
        self._write_bitboard(planes[2], shadowed, state.current_player)
        self._write_squares(
            planes[3],
            tuple(self.legal_actions_no_terminal(state)),
            state.current_player,
        )
        self._write_squares(planes[4], PERIMETER_SQUARES, state.current_player)
        if state.last_action is not None:
            row, column = self._observation_coords(state.last_action, state.current_player)
            planes[5, row, column] = 1.0
        planes[6, :, :] = min(state.ply_count / MAX_PLIES, 1.0)
        return planes

    def render(self, state: ShadowPointState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"White stones: {len(state.white_stones)}  Black stones: {len(state.black_stones)}",
            f"Legal placements: {len(self.legal_actions(state))}",
        ]
        if state.last_action is not None:
            rows.append(f"Last placement: {self.square_name(state.last_action)}")

        legal = set(self.legal_actions(state))
        white = set(state.white_stones)
        black = set(state.black_stones)
        shadowed = set(_squares_from_bitboard(self._shadowed_bitboard(_occupied_bitboard(state))))
        header = "      " + "   ".join(file_name.upper() for file_name in FILES)
        border = "   +" + "---+" * BOARD_SIZE
        rows.append(header)
        rows.append(border)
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
                elif square in shadowed:
                    symbol = "#"
                cells.append(f" {symbol} ")
            label = f"{rank_index + 1}"
            rows.append(f"{label:>2} |" + "|".join(cells) + f"| {label}")
            rows.append(border)
        rows.append(header)
        return "\n".join(rows)

    def action_to_string(self, state: ShadowPointState, action: int) -> str:
        del state
        return self.square_name(action)

    def parse_action(self, state: ShadowPointState, action_text: str) -> int:
        cleaned = action_text.strip().lower().replace("place", "").replace("stone", "").strip()
        action = self.square_index(cleaned)
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: ShadowPointState) -> dict[str, Any]:
        shadowed = _squares_from_bitboard(self._shadowed_bitboard(_occupied_bitboard(state)))
        payload: dict[str, Any] = {
            "white_stones": list(state.white_stones),
            "black_stones": list(state.black_stones),
            "white_squares": [self.square_name(square) for square in state.white_stones],
            "black_squares": [self.square_name(square) for square in state.black_stones],
            "shadowed": list(shadowed),
            "shadowed_squares": [self.square_name(square) for square in shadowed],
            "current_player": state.current_player,
            "current_player_name": self.player_name(state.current_player),
            "last_action": state.last_action,
            "ply_count": state.ply_count,
            "winner": 1 - state.current_player if self.is_terminal(state) else None,
        }
        payload["last_move"] = (
            self.action_payload(state, state.last_action) if state.last_action is not None else None
        )
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> ShadowPointState:
        return ShadowPointState(
            white_stones=tuple(sorted(int(square) for square in payload["white_stones"])),
            black_stones=tuple(sorted(int(square) for square in payload["black_stones"])),
            current_player=int(payload["current_player"]),
            last_action=payload.get("last_action"),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: ShadowPointState, action: int) -> int:
        if state.current_player == 0:
            return int(action)
        return reflect_square(int(action))

    def decanonicalize_action(self, state: ShadowPointState, action: int) -> int:
        return self.canonicalize_action(state, action)

    def legal_actions_no_terminal(self, state: ShadowPointState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def square_name(self, square: int) -> str:
        square = int(square)
        if not 0 <= square < BOARD_CELLS:
            raise ValueError(f"Square index must be in [0, {BOARD_CELLS}), got {square}")
        return _square_name(square)

    def square_index(self, square_name: str) -> int:
        token = square_name.strip().lower()
        if len(token) < 2 or token[0] not in FILE_LOOKUP or not token[1:].isdigit():
            raise ValueError(f"Unknown Shadow-Point square '{square_name}'")
        rank_index = int(token[1:]) - 1
        if not 0 <= rank_index < BOARD_SIZE:
            raise ValueError(f"Unknown Shadow-Point square '{square_name}'")
        return _square(FILE_LOOKUP[token[0]], rank_index)

    def action_payload(self, state: ShadowPointState, action: int) -> dict[str, Any]:
        action = int(action)
        side = (
            "white"
            if action in state.white_stones
            else "black"
            if action in state.black_stones
            else None
        )
        return {
            "action": action,
            "square": self.square_name(action),
            "opposite": self.square_name(reflect_square(action)),
            "side": side,
        }

    def _player_stones(self, state: ShadowPointState, player: int) -> tuple[int, ...]:
        return state.white_stones if player == 0 else state.black_stones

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
    def _shadowed_bitboard(occupied: int) -> int:
        shadowed = 0
        for square in _squares_from_bitboard(occupied):
            shadowed |= SQUARE_BITS[reflect_square(square)]
        return shadowed

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _adjacent_bitboard(stones: tuple[int, ...]) -> int:
        adjacent = 0
        for stone in stones:
            rank_index, file_index = _coords(stone)
            for rank_delta, file_delta in ORTHOGONAL_DELTAS:
                rank = rank_index + rank_delta
                file = file_index + file_delta
                if _in_bounds(rank, file):
                    adjacent |= SQUARE_BITS[_square(file, rank)]
        return adjacent

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _legal_actions_cached(state: ShadowPointState) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        shadowed = ShadowPointGame._shadowed_bitboard(occupied)
        available = ((1 << BOARD_CELLS) - 1) & ~occupied & ~shadowed
        player_stones = state.white_stones if state.current_player == 0 else state.black_stones
        if not player_stones:
            candidates = PERIMETER_BITBOARD
        else:
            candidates = ShadowPointGame._adjacent_bitboard(player_stones)
        return _squares_from_bitboard(candidates & available)


@lru_cache(maxsize=131_072)
def _squares_from_bitboard(bitboard: int) -> tuple[int, ...]:
    squares: list[int] = []
    remaining = int(bitboard)
    while remaining:
        least_bit = remaining & -remaining
        squares.append(least_bit.bit_length() - 1)
        remaining ^= least_bit
    return tuple(squares)
