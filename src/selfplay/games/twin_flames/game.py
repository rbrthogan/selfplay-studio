from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from selfplay.core.game import Game

SHORT_SIDE = 5
TOP_BOTTOM_SIDE = SHORT_SIDE + 1
ROWS = SHORT_SIDE * 2 - 1
COLUMNS = TOP_BOTTOM_SIDE + SHORT_SIDE - 1
ROW_LENGTHS = tuple(TOP_BOTTOM_SIDE + min(row, ROWS - 1 - row) for row in range(ROWS))
BOARD_CELLS = sum(ROW_LENGTHS)
DEFAULT_BLOCKERS = 4
BLACK = 1
WHITE = -1
COLOR_NAMES = {BLACK: "black", WHITE: "white"}
COLOR_LABELS = {BLACK: "B", WHITE: "W"}
FILES = tuple(chr(ord("a") + row) for row in range(ROWS))
FILE_LOOKUP = {name: index for index, name in enumerate(FILES)}
SINGLE_ACTIONS = BOARD_CELLS * 2
PAIR_ACTIONS = (BOARD_CELLS * (BOARD_CELLS - 1) // 2) * 4
ACTION_SIZE = SINGLE_ACTIONS
ACTION_PATTERN = re.compile(
    r"""
    (?P<color>black|white|b|w|1|2)
    \s*
    @?
    \s*
    (?P<cell>[a-i](?:10|[1-9]))
    """,
    re.IGNORECASE | re.VERBOSE,
)

DIRECTION_DELTAS = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)


def _row_start_q(row: int) -> int:
    return max(0, SHORT_SIDE - 1 - row)


def _row_q_bounds(row: int) -> tuple[int, int]:
    start = _row_start_q(row)
    return start, start + ROW_LENGTHS[row] - 1


def _is_valid_coords(row: int, col: int) -> bool:
    return 0 <= row < ROWS and 0 <= col < ROW_LENGTHS[row]


def _coords_to_square(row: int, col: int) -> int:
    if not _is_valid_coords(row, col):
        raise ValueError(f"Invalid Twin Flames coordinates row={row} col={col}")
    return sum(ROW_LENGTHS[:row]) + col


def _square_to_coords(square: int) -> tuple[int, int]:
    if not 0 <= int(square) < BOARD_CELLS:
        raise ValueError(f"Invalid Twin Flames square index {square}")
    remaining = int(square)
    for row, length in enumerate(ROW_LENGTHS):
        if remaining < length:
            return row, remaining
        remaining -= length
    raise ValueError(f"Invalid Twin Flames square index {square}")


def _coords_to_axial(row: int, col: int) -> tuple[int, int]:
    return _row_start_q(row) + col, row


def _axial_to_coords(q: int, r: int) -> tuple[int, int] | None:
    if not 0 <= r < ROWS:
        return None
    start, end = _row_q_bounds(r)
    if not start <= q <= end:
        return None
    return r, q - start


def _square_name(square: int) -> str:
    row, col = _square_to_coords(square)
    return f"{FILES[row]}{col + 1}"


def _build_valid_squares() -> tuple[int, ...]:
    return tuple(range(BOARD_CELLS))


def _build_neighbors() -> tuple[tuple[int | None, ...], ...]:
    table: list[tuple[int | None, ...]] = []
    for square in range(BOARD_CELLS):
        row, col = _square_to_coords(square)
        q, r = _coords_to_axial(row, col)
        entries: list[int | None] = []
        for dq, dr in DIRECTION_DELTAS:
            coords = _axial_to_coords(q + dq, r + dr)
            entries.append(None if coords is None else _coords_to_square(*coords))
        table.append(tuple(entries))
    return tuple(table)


VALID_SQUARES = _build_valid_squares()
NEIGHBORS = _build_neighbors()
EDGE_SQUARES = frozenset(
    square for square in VALID_SQUARES if any(neighbor is None for neighbor in NEIGHBORS[square])
)
INTERIOR_SQUARES = tuple(square for square in VALID_SQUARES if square not in EDGE_SQUARES)
PAIR_BY_INDEX = tuple(
    (first, second) for first in range(BOARD_CELLS - 1) for second in range(first + 1, BOARD_CELLS)
)
PAIR_INDEX = {pair: index for index, pair in enumerate(PAIR_BY_INDEX)}


def _piece_to_bit(piece: int) -> int:
    if int(piece) == BLACK:
        return 0
    if int(piece) == WHITE:
        return 1
    raise ValueError(f"Unknown Twin Flames piece {piece}")


def _bit_to_piece(bit: int) -> int:
    if int(bit) == 0:
        return BLACK
    if int(bit) == 1:
        return WHITE
    raise ValueError(f"Unknown Twin Flames color bit {bit}")


def encode_single_action(square: int, piece: int) -> int:
    square = int(square)
    if not 0 <= square < BOARD_CELLS:
        raise ValueError(f"square must be in [0, {BOARD_CELLS}), got {square}")
    return square * 2 + _piece_to_bit(piece)


def decode_single_action(action: int) -> tuple[int, int]:
    action = int(action)
    if not 0 <= action < SINGLE_ACTIONS:
        raise ValueError(f"single action must be in [0, {SINGLE_ACTIONS}), got {action}")
    square, bit = divmod(action, 2)
    return square, _bit_to_piece(bit)


def encode_pair_action(
    first_square: int,
    first_piece: int,
    second_square: int,
    second_piece: int,
) -> int:
    first_square = int(first_square)
    second_square = int(second_square)
    if not 0 <= first_square < BOARD_CELLS:
        raise ValueError(f"first_square must be in [0, {BOARD_CELLS}), got {first_square}")
    if not 0 <= second_square < BOARD_CELLS:
        raise ValueError(f"second_square must be in [0, {BOARD_CELLS}), got {second_square}")
    if first_square == second_square:
        raise ValueError("Twin Flames pair actions require two distinct squares")
    first_piece = int(first_piece)
    second_piece = int(second_piece)
    _piece_to_bit(first_piece)
    _piece_to_bit(second_piece)
    if second_square < first_square:
        first_square, second_square = second_square, first_square
        first_piece, second_piece = second_piece, first_piece
    pair_index = PAIR_INDEX[(first_square, second_square)]
    color_code = _piece_to_bit(first_piece) * 2 + _piece_to_bit(second_piece)
    return SINGLE_ACTIONS + pair_index * 4 + color_code


def decode_pair_action(action: int) -> tuple[tuple[int, int], tuple[int, int]]:
    action = int(action)
    pair_action_limit = SINGLE_ACTIONS + PAIR_ACTIONS
    if not SINGLE_ACTIONS <= action < pair_action_limit:
        raise ValueError(
            f"pair action must be in [{SINGLE_ACTIONS}, {pair_action_limit}), got {action}"
        )
    pair_offset, color_code = divmod(action - SINGLE_ACTIONS, 4)
    first_square, second_square = PAIR_BY_INDEX[pair_offset]
    first_bit, second_bit = divmod(color_code, 2)
    return (
        (first_square, _bit_to_piece(first_bit)),
        (second_square, _bit_to_piece(second_bit)),
    )


@dataclass(frozen=True, slots=True)
class TwinFlamesState:
    black_stones: tuple[int, ...]
    white_stones: tuple[int, ...]
    blockers: tuple[int, ...]
    current_player: int
    placements_remaining: int = 2
    last_action: int | None = None
    last_placements: tuple[tuple[int, int], ...] = ()
    ply_count: int = 0


class TwinFlamesGame(Game[TwinFlamesState]):
    name = "twin_flames"

    def __init__(
        self,
        *,
        seed: int | None = None,
        blockers: tuple[int | str, ...] | None = None,
        blocker_count: int = DEFAULT_BLOCKERS,
    ) -> None:
        self._rng = random.Random(seed) if seed is not None else random.Random()
        self._blocker_count = int(blocker_count)
        self._explicit_blockers = None if blockers is None else self._normalize_blockers(blockers)

    @property
    def player_names(self) -> tuple[str, str]:
        return ("black", "white")

    @property
    def default_human_player(self) -> int:
        return 0

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (8, ROWS, COLUMNS)

    @property
    def row_lengths(self) -> tuple[int, ...]:
        return ROW_LENGTHS

    @property
    def valid_squares(self) -> tuple[int, ...]:
        return VALID_SQUARES

    def initial_state(self) -> TwinFlamesState:
        return self._opening(self._rng)

    def seeded_initial_state(self, seed: int) -> TwinFlamesState:
        return self._opening(random.Random(int(seed)))

    def _opening(self, rng: random.Random) -> TwinFlamesState:
        blockers = (
            self._explicit_blockers
            if self._explicit_blockers is not None
            else self._generate_blockers(self._blocker_count, rng)
        )
        return TwinFlamesState(
            black_stones=(),
            white_stones=(),
            blockers=blockers,
            current_player=0,
            placements_remaining=1,
        )

    def current_player(self, state: TwinFlamesState) -> int:
        return state.current_player

    def bushnell_turn_index(self, state: TwinFlamesState, move_index: int) -> int:
        del move_index
        if state.ply_count == 0:
            return 0
        return 1 + ((state.ply_count - 1) // 2)

    def legal_actions(self, state: TwinFlamesState) -> list[int]:
        if self.is_terminal(state):
            return []
        empty = self._empty_squares(state)
        if state.ply_count == 0:
            return [encode_single_action(square, BLACK) for square in empty]
        return [encode_single_action(square, piece) for square in empty for piece in (BLACK, WHITE)]

    def next_state(self, state: TwinFlamesState, action: int) -> TwinFlamesState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: TwinFlamesState, action: int) -> TwinFlamesState:
        placement = self._placement_for_action(state, int(action))
        black_stones = set(state.black_stones)
        white_stones = set(state.white_stones)
        square, piece = placement
        if piece == BLACK:
            black_stones.add(square)
        else:
            white_stones.add(square)
        empty_after = BOARD_CELLS - len(state.blockers) - len(black_stones) - len(white_stones)
        turn_complete = state.ply_count == 0 or state.placements_remaining <= 1 or empty_after == 0
        previous_placements = (
            state.last_placements if state.ply_count > 0 and state.placements_remaining == 1 else ()
        )
        placements = (*previous_placements, placement)
        return TwinFlamesState(
            black_stones=tuple(sorted(black_stones)),
            white_stones=tuple(sorted(white_stones)),
            blockers=state.blockers,
            current_player=1 - state.current_player if turn_complete else state.current_player,
            placements_remaining=2 if turn_complete else max(state.placements_remaining - 1, 1),
            last_action=int(action),
            last_placements=placements,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: TwinFlamesState) -> bool:
        return len(self._empty_squares(state)) == 0

    def terminal_value(self, state: TwinFlamesState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        winner = 0 if self.score(state, 0) > self.score(state, 1) else 1
        return 1.0 if int(player) == winner else -1.0

    def encode_state(self, state: TwinFlamesState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_stones = self._player_stones(state, state.current_player)
        opponent_stones = self._player_stones(state, 1 - state.current_player)
        self._write_squares(planes[0], own_stones)
        self._write_squares(planes[1], opponent_stones)
        self._write_squares(planes[2], state.blockers)
        self._write_squares(planes[3], self._empty_squares(state))
        self._write_squares(planes[4], VALID_SQUARES)
        self._write_squares(
            planes[5],
            tuple(square for square, _piece in state.last_placements),
        )
        planes[6, :, :] = max(min(state.placements_remaining, 2), 1) / 2.0
        playable = max(BOARD_CELLS - len(state.blockers), 1)
        occupied = len(state.black_stones) + len(state.white_stones)
        planes[7, :, :] = min(occupied / playable, 1.0)
        return planes

    def render(self, state: TwinFlamesState) -> str:
        if state.ply_count == 0:
            turn_suffix = "opening placement"
        else:
            placement_number = 2 if state.placements_remaining == 1 else 1
            turn_suffix = f"placement {placement_number} of 2"
        rows = [
            f"To move: {self.player_name(state.current_player)} ({turn_suffix})",
            f"Scores: black={self.score(state, 0)} white={self.score(state, 1)}",
        ]
        if state.last_placements:
            rows.append(
                "Last move: "
                + " + ".join(
                    f"{COLOR_LABELS[piece]} {self.square_name(square)}"
                    for square, piece in state.last_placements
                )
            )
        black = set(state.black_stones)
        white = set(state.white_stones)
        blockers = set(state.blockers)
        last = {square for square, _piece in state.last_placements}
        for row, length in enumerate(ROW_LENGTHS):
            symbols: list[str] = []
            for col in range(length):
                square = _coords_to_square(row, col)
                symbol = "."
                if square in blockers:
                    symbol = "#"
                elif square in black:
                    symbol = "B" if square in last else "b"
                elif square in white:
                    symbol = "W" if square in last else "w"
                symbols.append(symbol)
            rows.append(f"{FILES[row].upper()}  " + "  ".join(symbols))
        return "\n".join(rows)

    def action_to_string(self, state: TwinFlamesState, action: int) -> str:
        square, piece = self._placement_for_action(state, int(action), validate_phase=False)
        return f"{COLOR_LABELS[piece]} {self.square_name(square)}"

    def parse_action(self, state: TwinFlamesState, action_text: str) -> int:
        cleaned = action_text.strip()
        if cleaned.isdigit():
            action = int(cleaned)
            self.validate_action(state, action)
            return action

        matches = list(ACTION_PATTERN.finditer(cleaned))
        if not matches:
            raise ValueError("Use placements like 'B a1' or 'B a2 + W a3'.")
        remainder = ACTION_PATTERN.sub("", cleaned)
        if remainder.strip(" \t\r\n,+&;") != "":
            raise ValueError("Use placements like 'B a1' or 'B a2 + W a3'.")
        if len(matches) > 1:
            raise ValueError("Twin Flames factored actions place one placement at a time")

        placement = (
            self.square_index(matches[0].group("cell")),
            self._parse_piece(matches[0].group("color")),
        )
        action = encode_single_action(*placement)
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: TwinFlamesState) -> dict[str, Any]:
        return {
            "black_stones": list(state.black_stones),
            "white_stones": list(state.white_stones),
            "blockers": list(state.blockers),
            "black_squares": [self.square_name(square) for square in state.black_stones],
            "white_squares": [self.square_name(square) for square in state.white_stones],
            "blocker_squares": [self.square_name(square) for square in state.blockers],
            "current_player": state.current_player,
            "current_player_name": self.player_name(state.current_player),
            "placements_remaining": state.placements_remaining,
            "last_action": state.last_action,
            "last_placements": [list(placement) for placement in state.last_placements],
            "last_move": [
                f"{COLOR_LABELS[piece]} {self.square_name(square)}"
                for square, piece in state.last_placements
            ],
            "ply_count": state.ply_count,
            "scores": {
                "black": self.score(state, 0),
                "white": self.score(state, 1),
            },
            "winner": self._winner(state) if self.is_terminal(state) else None,
        }

    def deserialize_state(self, payload: dict[str, Any]) -> TwinFlamesState:
        return TwinFlamesState(
            black_stones=tuple(int(square) for square in payload["black_stones"]),
            white_stones=tuple(int(square) for square in payload["white_stones"]),
            blockers=tuple(int(square) for square in payload["blockers"]),
            current_player=int(payload["current_player"]),
            placements_remaining=int(payload.get("placements_remaining", 2)),
            last_action=payload.get("last_action"),
            last_placements=tuple(
                (int(square), int(piece)) for square, piece in payload.get("last_placements", [])
            ),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def square_index(self, name: str) -> int:
        cleaned = name.strip().lower()
        if len(cleaned) < 2 or cleaned[0] not in FILE_LOOKUP:
            raise ValueError(f"Invalid Twin Flames square '{name}'")
        row = FILE_LOOKUP[cleaned[0]]
        try:
            col = int(cleaned[1:]) - 1
        except ValueError as exc:
            raise ValueError(f"Invalid Twin Flames square '{name}'") from exc
        if not _is_valid_coords(row, col):
            raise ValueError(f"Twin Flames square '{name}' is outside the board")
        return _coords_to_square(row, col)

    def square_name(self, square: int) -> str:
        return _square_name(int(square))

    def neighbors(self, square: int) -> tuple[int, ...]:
        self._validate_square(int(square))
        return tuple(neighbor for neighbor in NEIGHBORS[int(square)] if neighbor is not None)

    def is_edge_square(self, square: int) -> bool:
        self._validate_square(int(square))
        return int(square) in EDGE_SQUARES

    def island_sizes(self, state: TwinFlamesState, player: int) -> tuple[int, ...]:
        remaining = set(self._player_stones(state, int(player)))
        groups: list[int] = []
        while remaining:
            start = remaining.pop()
            size = 1
            stack = [start]
            while stack:
                square = stack.pop()
                for neighbor in self.neighbors(square):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
                        size += 1
            groups.append(size)
        return tuple(sorted(groups, reverse=True))

    def score(self, state: TwinFlamesState, player: int) -> int:
        sizes = self.island_sizes(state, int(player))
        if not sizes:
            return 0
        if len(sizes) == 1:
            return sizes[0]
        return sizes[0] * sizes[1]

    def _validate_square(self, square: int) -> None:
        if square not in VALID_SQUARES:
            raise ValueError(f"Invalid Twin Flames square index {square}")

    def _normalize_blockers(self, blockers: tuple[int | str, ...]) -> tuple[int, ...]:
        normalized = tuple(
            self.square_index(blocker) if isinstance(blocker, str) else int(blocker)
            for blocker in blockers
        )
        self._validate_blockers(normalized)
        return tuple(sorted(normalized))

    def _validate_blockers(self, blockers: tuple[int, ...]) -> None:
        if len(set(blockers)) != len(blockers):
            raise ValueError("Twin Flames blockers must be unique")
        blocker_set = set(blockers)
        for blocker in blockers:
            self._validate_square(blocker)
            if blocker in EDGE_SQUARES:
                raise ValueError(f"Blocker {self.square_name(blocker)} cannot be on an edge")
            if blocker_set.intersection(self.neighbors(blocker)):
                raise ValueError("Twin Flames blockers cannot be adjacent")

    def _generate_blockers(self, count: int, rng: random.Random) -> tuple[int, ...]:
        if count < 0:
            raise ValueError("blocker_count must be non-negative")
        available = list(INTERIOR_SQUARES)
        blockers: list[int] = []
        while len(blockers) < count:
            if not available:
                raise ValueError(f"Could not place {count} non-adjacent blockers")
            blocker = rng.choice(available)
            blockers.append(blocker)
            blocked = {blocker, *self.neighbors(blocker)}
            available = [square for square in available if square not in blocked]
        return tuple(sorted(blockers))

    def _parse_piece(self, value: str) -> int:
        normalized = value.strip().lower()
        if normalized in {"black", "b", "1"}:
            return BLACK
        if normalized in {"white", "w", "2"}:
            return WHITE
        raise ValueError(f"Unknown Twin Flames piece color '{value}'")

    def _player_stones(self, state: TwinFlamesState, player: int) -> tuple[int, ...]:
        if int(player) == 0:
            return state.black_stones
        if int(player) == 1:
            return state.white_stones
        raise ValueError(f"Unknown Twin Flames player {player}")

    def _winner(self, state: TwinFlamesState) -> int:
        return 0 if self.score(state, 0) > self.score(state, 1) else 1

    def _write_squares(self, plane: np.ndarray, squares: tuple[int, ...]) -> None:
        for square in squares:
            row, col = _square_to_coords(square)
            plane[row, col] = 1.0

    def _occupied_squares(self, state: TwinFlamesState) -> set[int]:
        return set(state.black_stones) | set(state.white_stones) | set(state.blockers)

    def _empty_squares(self, state: TwinFlamesState) -> tuple[int, ...]:
        occupied = self._occupied_squares(state)
        return tuple(square for square in VALID_SQUARES if square not in occupied)

    def _placement_for_action(
        self,
        state: TwinFlamesState,
        action: int,
        *,
        validate_phase: bool = True,
    ) -> tuple[int, int]:
        if 0 <= int(action) < SINGLE_ACTIONS:
            square, piece = decode_single_action(action)
            if validate_phase and state.ply_count == 0 and piece != BLACK:
                raise ValueError("Twin Flames opening move must place a black piece")
            return square, piece
        raise ValueError(f"single action must be in [0, {SINGLE_ACTIONS}), got {action}")
