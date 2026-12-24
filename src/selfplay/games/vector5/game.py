from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_RADIUS = 4
BOARD_DIAMETER = BOARD_RADIUS * 2 + 1
BOARD_CELLS = 61
DIR_COUNT = 6
ACTION_SIZE = BOARD_DIAMETER * BOARD_DIAMETER * DIR_COUNT
MAX_STONES_PER_PLAYER = 30
MAX_PLIES = 60

E = 0
NE = 1
NW = 2
W = 3
SW = 4
SE = 5

DIRECTION_LABELS = ("E", "NE", "NW", "W", "SW", "SE")
DIRECTION_DELTAS = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)
DIRECTION_ALIASES = {
    "e": E,
    "east": E,
    "r": E,
    "right": E,
    "ne": NE,
    "northeast": NE,
    "north-east": NE,
    "ur": NE,
    "nw": NW,
    "northwest": NW,
    "north-west": NW,
    "ul": NW,
    "w": W,
    "west": W,
    "l": W,
    "left": W,
    "sw": SW,
    "southwest": SW,
    "south-west": SW,
    "dl": SW,
    "se": SE,
    "southeast": SE,
    "south-east": SE,
    "dr": SE,
}
FILES = tuple(chr(ord("a") + index) for index in range(BOARD_DIAMETER))
FILE_LOOKUP = {name: index for index, name in enumerate(FILES)}
ACTION_PATTERN = re.compile(
    r"""
    ^
    (?P<entry>[a-i][1-9])
    \s*
    (?P<direction>
      north-?east|north-?west|south-?east|south-?west|
      east|west|ne|nw|se|sw|[ewrl]|ur|ul|dr|dl
    )
    (?:\s*(?:->|to)?\s*(?P<to>[a-i][1-9]))?
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _hex_radius(q: int, r: int) -> int:
    return max(abs(q), abs(r), abs(-q - r))


def _is_valid_axial(q: int, r: int) -> bool:
    return _hex_radius(q, r) <= BOARD_RADIUS


def _axial_to_square(q: int, r: int) -> int:
    return (r + BOARD_RADIUS) * BOARD_DIAMETER + (q + BOARD_RADIUS)


def _square_to_axial(square: int) -> tuple[int, int, int]:
    row, column = divmod(int(square), BOARD_DIAMETER)
    q = column - BOARD_RADIUS
    r = row - BOARD_RADIUS
    return q, r, -q - r


def _square_name(square: int) -> str:
    q, r, _ = _square_to_axial(square)
    return f"{FILES[q + BOARD_RADIUS]}{r + BOARD_RADIUS + 1}"


def _build_valid_squares() -> tuple[int, ...]:
    squares: list[int] = []
    for r in range(-BOARD_RADIUS, BOARD_RADIUS + 1):
        for q in range(-BOARD_RADIUS, BOARD_RADIUS + 1):
            if _is_valid_axial(q, r):
                squares.append(_axial_to_square(q, r))
    return tuple(squares)


VALID_SQUARES = _build_valid_squares()
VALID_SET = frozenset(VALID_SQUARES)
PERIMETER_SQUARES = tuple(
    square for square in VALID_SQUARES if _hex_radius(*_square_to_axial(square)[:2]) == BOARD_RADIUS
)
PERIMETER_SET = frozenset(PERIMETER_SQUARES)


def _build_neighbor_table() -> tuple[tuple[int | None, ...], ...]:
    table: list[tuple[int | None, ...]] = []
    for square in range(BOARD_DIAMETER * BOARD_DIAMETER):
        q, r, _ = _square_to_axial(square)
        entries: list[int | None] = []
        for dq, dr in DIRECTION_DELTAS:
            next_q = q + dq
            next_r = r + dr
            entries.append(
                _axial_to_square(next_q, next_r) if _is_valid_axial(next_q, next_r) else None
            )
        table.append(tuple(entries))
    return tuple(table)


NEIGHBORS = _build_neighbor_table()
INWARD_DIRECTIONS = {
    square: tuple(
        direction
        for direction, neighbor in enumerate(NEIGHBORS[square])
        if neighbor is not None and _hex_radius(*_square_to_axial(neighbor)[:2]) < BOARD_RADIUS
    )
    for square in PERIMETER_SQUARES
}


def _bitboard(squares: tuple[int, ...]) -> int:
    bitboard = 0
    for square in squares:
        bitboard |= 1 << int(square)
    return bitboard


def _occupied_bitboard(state: Vector5State) -> int:
    return _bitboard(state.black_stones) | _bitboard(state.white_stones)


def encode_action(entry_square: int, direction: int) -> int:
    if not 0 <= int(entry_square) < BOARD_DIAMETER * BOARD_DIAMETER:
        raise ValueError(f"entry_square must be in [0, {BOARD_DIAMETER * BOARD_DIAMETER})")
    if not 0 <= int(direction) < DIR_COUNT:
        raise ValueError(f"direction must be in [0, {DIR_COUNT}), got {direction}")
    return int(entry_square) * DIR_COUNT + int(direction)


def decode_action(action: int) -> tuple[int, int]:
    action = int(action)
    if not 0 <= action < ACTION_SIZE:
        raise ValueError(f"action must be in [0, {ACTION_SIZE}), got {action}")
    return divmod(action, DIR_COUNT)


@dataclass(frozen=True, slots=True)
class Vector5State:
    black_stones: tuple[int, ...]
    white_stones: tuple[int, ...]
    current_player: int
    last_action: int | None = None
    last_entry: int | None = None
    last_to: int | None = None
    ply_count: int = 0


class Vector5Game(Game[Vector5State]):
    name = "vector5"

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
        return (8, BOARD_DIAMETER, BOARD_DIAMETER)

    @property
    def valid_squares(self) -> tuple[int, ...]:
        return VALID_SQUARES

    @property
    def perimeter_squares(self) -> tuple[int, ...]:
        return PERIMETER_SQUARES

    def initial_state(self) -> Vector5State:
        return Vector5State(black_stones=(), white_stones=(), current_player=0)

    def current_player(self, state: Vector5State) -> int:
        return state.current_player

    def legal_actions(self, state: Vector5State) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: Vector5State, action: int) -> Vector5State:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: Vector5State, action: int) -> Vector5State:
        entry_square, direction = decode_action(action)
        destination = self.slide_destination(state, entry_square, direction)
        if destination is None:
            raise ValueError(f"Action {action} is not a legal Vector 5 slide")

        black_stones = set(state.black_stones)
        white_stones = set(state.white_stones)
        if state.current_player == 0:
            black_stones.add(destination)
        else:
            white_stones.add(destination)

        return Vector5State(
            black_stones=tuple(sorted(black_stones)),
            white_stones=tuple(sorted(white_stones)),
            current_player=1 - state.current_player,
            last_action=int(action),
            last_entry=entry_square,
            last_to=destination,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: Vector5State) -> bool:
        if self.has_exact_five(state, 0) or self.has_exact_five(state, 1):
            return True
        if state.ply_count >= MAX_PLIES:
            return True
        if len(state.black_stones) + len(state.white_stones) >= len(VALID_SQUARES):
            return True
        return not self.legal_actions_no_terminal(state)

    def terminal_value(self, state: Vector5State, player: int) -> float:
        black_wins = self.has_exact_five(state, 0)
        white_wins = self.has_exact_five(state, 1)
        if black_wins and not white_wins:
            return 1.0 if player == 0 else -1.0
        if white_wins and not black_wins:
            return 1.0 if player == 1 else -1.0
        return 0.0

    def encode_state(self, state: Vector5State) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_stones = self._player_stones(state, state.current_player)
        opponent_stones = self._player_stones(state, 1 - state.current_player)
        self._write_squares(planes[0], own_stones)
        self._write_squares(planes[1], opponent_stones)
        self._write_squares(planes[2], VALID_SQUARES)

        legal_actions = self.legal_actions_no_terminal(state) if not self.is_terminal(state) else []
        entries: set[int] = set()
        destinations: set[int] = set()
        for action in legal_actions:
            entry, direction = decode_action(action)
            entries.add(entry)
            destination = self.slide_destination(state, entry, direction)
            if destination is not None:
                destinations.add(destination)
        self._write_squares(planes[3], tuple(entries))
        self._write_squares(planes[4], tuple(destinations))
        if state.last_entry is not None:
            row, column = self._observation_coords(int(state.last_entry))
            planes[5, row, column] = 1.0
        if state.last_to is not None:
            row, column = self._observation_coords(int(state.last_to))
            planes[6, row, column] = 1.0
        planes[7, :, :] = min(state.ply_count / MAX_PLIES, 1.0)
        return planes

    def render(self, state: Vector5State) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"Black stones: {len(state.black_stones)}  White stones: {len(state.white_stones)}",
            f"Legal slides: {len(self.legal_actions(state))}",
        ]
        has_last_slide = (
            state.last_action is not None
            and state.last_entry is not None
            and state.last_to is not None
        )
        if has_last_slide:
            _, direction = decode_action(state.last_action)
            rows.append(
                f"Last slide: {self.square_name(state.last_entry)} "
                f"{DIRECTION_LABELS[direction]} -> {self.square_name(state.last_to)}"
            )

        legal_destinations = {
            destination
            for action in self.legal_actions(state)
            if (destination := self.slide_destination(state, *decode_action(action))) is not None
        }
        black = set(state.black_stones)
        white = set(state.white_stones)
        rows.append("      " + "   ".join(FILES))
        for r in range(BOARD_RADIUS, -BOARD_RADIUS - 1, -1):
            cells = []
            for q in range(-BOARD_RADIUS, BOARD_RADIUS + 1):
                if not _is_valid_axial(q, r):
                    cells.append("   ")
                    continue
                square = _axial_to_square(q, r)
                symbol = "."
                if square in black:
                    symbol = "B" if square == state.last_to else "b"
                elif square in white:
                    symbol = "W" if square == state.last_to else "w"
                elif square in legal_destinations:
                    symbol = "+"
                cells.append(f" {symbol} ")
            rows.append(f"{r + BOARD_RADIUS + 1:>2}  " + "|".join(cells))
        return "\n".join(rows)

    def action_to_string(self, state: Vector5State, action: int) -> str:
        entry_square, direction = decode_action(action)
        destination = self.slide_destination(state, entry_square, direction)
        suffix = self.square_name(destination).upper() if destination is not None else "blocked"
        return f"{self.square_name(entry_square).upper()} {DIRECTION_LABELS[direction]} -> {suffix}"

    def parse_action(self, state: Vector5State, action_text: str) -> int:
        match = ACTION_PATTERN.match(action_text.strip())
        if not match:
            raise ValueError("Use a Vector 5 slide like 'E1 SE' or 'E1 SE -> E9'.")
        entry = self.square_index(match.group("entry"))
        direction = DIRECTION_ALIASES[match.group("direction").lower().replace("-", "")]
        action = encode_action(entry, direction)
        requested_to = match.group("to")
        destination = self.slide_destination(state, entry, direction)
        if requested_to and destination != self.square_index(requested_to):
            actual = self.square_name(destination) if destination is not None else "blocked"
            raise ValueError(f"Slide from {match.group('entry')} stops at {actual}.")
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: Vector5State) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "black_stones": list(state.black_stones),
            "white_stones": list(state.white_stones),
            "black_squares": [self.square_name(square) for square in state.black_stones],
            "white_squares": [self.square_name(square) for square in state.white_stones],
            "valid_squares": list(VALID_SQUARES),
            "perimeter_squares": list(PERIMETER_SQUARES),
            "current_player": state.current_player,
            "current_player_name": self.player_name(state.current_player),
            "last_action": state.last_action,
            "last_entry": state.last_entry,
            "last_to": state.last_to,
            "ply_count": state.ply_count,
            "winner": self._winning_player(state),
        }
        has_last_slide = (
            state.last_action is not None
            and state.last_entry is not None
            and state.last_to is not None
        )
        if has_last_slide:
            _, direction = decode_action(state.last_action)
            payload["last_move"] = {
                "entry": self.square_name(state.last_entry),
                "to": self.square_name(state.last_to),
                "direction": DIRECTION_LABELS[direction],
            }
        else:
            payload["last_move"] = None
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> Vector5State:
        return Vector5State(
            black_stones=tuple(sorted(int(square) for square in payload["black_stones"])),
            white_stones=tuple(sorted(int(square) for square in payload["white_stones"])),
            current_player=int(payload["current_player"]),
            last_action=payload.get("last_action"),
            last_entry=payload.get("last_entry"),
            last_to=payload.get("last_to"),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: Vector5State, action: int) -> int:
        del state
        return int(action)

    def decanonicalize_action(self, state: Vector5State, action: int) -> int:
        del state
        return int(action)

    def legal_actions_no_terminal(self, state: Vector5State) -> list[int]:
        return list(self._legal_actions_cached(state))

    def slide_destination(
        self,
        state: Vector5State,
        entry_square: int,
        direction: int,
    ) -> int | None:
        return self._slide_destination_cached(
            int(entry_square),
            int(direction),
            _occupied_bitboard(state),
        )

    def has_exact_five(self, state: Vector5State, player: int) -> bool:
        return self._has_exact_five_cached(self._player_stones(state, player))

    def axial_coords(self, square: int) -> tuple[int, int, int]:
        self._validate_square_index(int(square))
        return _square_to_axial(int(square))

    def square_index(self, name: str) -> int:
        cleaned = name.strip().lower()
        if len(cleaned) != 2 or cleaned[0] not in FILE_LOOKUP or not cleaned[1].isdigit():
            raise ValueError(f"Invalid Vector 5 square '{name}'")
        q = FILE_LOOKUP[cleaned[0]] - BOARD_RADIUS
        r = int(cleaned[1]) - 1 - BOARD_RADIUS
        if not _is_valid_axial(q, r):
            raise ValueError(f"Vector 5 square '{name}' is outside the hex board")
        return _axial_to_square(q, r)

    def square_name(self, square: int) -> str:
        self._validate_square_index(int(square))
        return _square_name(int(square))

    def _validate_square_index(self, square: int) -> None:
        if square not in VALID_SET:
            raise ValueError(f"Invalid Vector 5 square index {square}")

    def _player_stones(self, state: Vector5State, player: int) -> tuple[int, ...]:
        return state.black_stones if player == 0 else state.white_stones

    def _winning_player(self, state: Vector5State) -> int | None:
        black = self.has_exact_five(state, 0)
        white = self.has_exact_five(state, 1)
        if black and not white:
            return 0
        if white and not black:
            return 1
        return None

    def _write_squares(self, plane: np.ndarray, squares: tuple[int, ...]) -> None:
        for square in squares:
            row, column = self._observation_coords(square)
            plane[row, column] = 1.0

    def _observation_coords(self, square: int) -> tuple[int, int]:
        q, r, _ = _square_to_axial(square)
        return BOARD_RADIUS - r, q + BOARD_RADIUS

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _slide_destination_cached(
        entry_square: int,
        direction: int,
        occupied: int,
    ) -> int | None:
        if entry_square not in PERIMETER_SET:
            return None
        if direction not in INWARD_DIRECTIONS[entry_square]:
            return None
        if (occupied >> entry_square) & 1:
            return None
        adjacent = NEIGHBORS[entry_square][direction]
        if adjacent is None:
            return None
        if (occupied >> adjacent) & 1:
            return entry_square
        destination = adjacent
        while True:
            next_square = NEIGHBORS[destination][direction]
            if next_square is None or ((occupied >> next_square) & 1):
                return destination
            destination = next_square

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _legal_actions_cached(state: Vector5State) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        if state.current_player == 0 and len(state.black_stones) >= MAX_STONES_PER_PLAYER:
            return ()
        if state.current_player == 1 and len(state.white_stones) >= MAX_STONES_PER_PLAYER:
            return ()
        actions: list[int] = []
        for entry_square in PERIMETER_SQUARES:
            if (occupied >> entry_square) & 1:
                continue
            for direction in INWARD_DIRECTIONS[entry_square]:
                actions.append(encode_action(entry_square, direction))
        return tuple(actions)

    @staticmethod
    @lru_cache(maxsize=1 << 14)
    def _has_exact_five_cached(stones: tuple[int, ...]) -> bool:
        stone_set = set(stones)
        if len(stone_set) < 5:
            return False
        forward_axes = (E, SE, SW)
        for square in stone_set:
            for direction in forward_axes:
                previous = NEIGHBORS[square][(direction + 3) % DIR_COUNT]
                if previous in stone_set:
                    continue
                run_length = 1
                current = square
                while True:
                    next_square = NEIGHBORS[current][direction]
                    if next_square not in stone_set:
                        break
                    run_length += 1
                    current = next_square
                if run_length == 5:
                    return True
        return False
