from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 9
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
DIR_COUNT = 4
ACTION_SIZE = BOARD_CELLS * DIR_COUNT
MAX_PLIES = 160

NORTH = 0
EAST = 1
SOUTH = 2
WEST = 3

FILES = tuple(chr(ord("a") + index) for index in range(BOARD_SIZE))
FILE_LOOKUP = {name: index for index, name in enumerate(FILES)}
DIRECTION_LABELS = ("N", "E", "S", "W")
DIRECTION_DELTAS = (
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
)
DIRECTION_ALIASES = {
    "n": NORTH,
    "north": NORTH,
    "u": NORTH,
    "up": NORTH,
    "e": EAST,
    "east": EAST,
    "r": EAST,
    "right": EAST,
    "s": SOUTH,
    "south": SOUTH,
    "d": SOUTH,
    "down": SOUTH,
    "w": WEST,
    "west": WEST,
    "l": WEST,
    "left": WEST,
}
ACTION_PATTERN = re.compile(
    r"""
    ^
    (?P<from>[a-i][1-9])
    \s*
    (?P<direction>north|south|east|west|up|down|left|right|[neswudrl])
    (?:\s*(?:->|to)?\s*(?P<to>[a-i][1-9]))?
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _square(file_index: int, rank_index: int) -> int:
    return rank_index * BOARD_SIZE + file_index


def _coords(square: int) -> tuple[int, int]:
    return divmod(int(square), BOARD_SIZE)


def _square_name(square: int) -> str:
    rank_index, file_index = _coords(square)
    return f"{FILES[file_index]}{rank_index + 1}"


def _in_bounds(rank_index: int, file_index: int) -> bool:
    return 0 <= rank_index < BOARD_SIZE and 0 <= file_index < BOARD_SIZE


def _step(square: int, direction: int) -> int | None:
    rank_index, file_index = _coords(square)
    rank_delta, file_delta = DIRECTION_DELTAS[direction]
    next_rank = rank_index + rank_delta
    next_file = file_index + file_delta
    if not _in_bounds(next_rank, next_file):
        return None
    return _square(next_file, next_rank)


def _bitboard(squares: tuple[int, ...]) -> int:
    bitboard = 0
    for square in squares:
        bitboard |= 1 << int(square)
    return bitboard


def _occupied_bitboard(state: BraceState) -> int:
    return _bitboard(state.white_stones) | _bitboard(state.black_stones) | _bitboard(state.pillars)


def encode_action(from_square: int, direction: int) -> int:
    if not 0 <= int(from_square) < BOARD_CELLS:
        raise ValueError(f"from_square must be in [0, {BOARD_CELLS}), got {from_square}")
    if not 0 <= int(direction) < DIR_COUNT:
        raise ValueError(f"direction must be in [0, {DIR_COUNT}), got {direction}")
    return int(from_square) * DIR_COUNT + int(direction)


def decode_action(action: int) -> tuple[int, int]:
    action = int(action)
    if not 0 <= action < ACTION_SIZE:
        raise ValueError(f"action must be in [0, {ACTION_SIZE}), got {action}")
    return divmod(action, DIR_COUNT)


def reflect_square(square: int) -> int:
    rank_index, file_index = _coords(square)
    return _square(file_index, BOARD_SIZE - 1 - rank_index)


def reflect_direction(direction: int) -> int:
    if direction == NORTH:
        return SOUTH
    if direction == SOUTH:
        return NORTH
    return direction


@dataclass(frozen=True, slots=True)
class BraceState:
    white_stones: tuple[int, ...]
    black_stones: tuple[int, ...]
    pillars: tuple[int, ...]
    current_player: int
    last_action: int | None = None
    last_from: int | None = None
    last_to: int | None = None
    captured: tuple[int, ...] = ()
    ply_count: int = 0


class BraceGame(Game[BraceState]):
    name = "brace"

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
        return (8, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> BraceState:
        return BraceState(
            white_stones=tuple(
                self.square_index(square) for square in ("b1", "c1", "d1", "f1", "g1", "h1")
            ),
            black_stones=tuple(
                self.square_index(square) for square in ("b9", "c9", "d9", "f9", "g9", "h9")
            ),
            pillars=tuple(
                self.square_index(square)
                for square in ("c3", "e3", "g3", "c5", "e5", "g5", "c7", "e7", "g7")
            ),
            current_player=0,
        )

    def current_player(self, state: BraceState) -> int:
        return state.current_player

    def legal_actions(self, state: BraceState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: BraceState, action: int) -> BraceState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: BraceState, action: int) -> BraceState:
        from_square, direction = decode_action(action)
        destination = self.slide_destination(state, from_square, direction)
        if destination is None:
            raise ValueError(f"Action {action} does not move a Brace piece")

        white_stones = set(state.white_stones)
        black_stones = set(state.black_stones)
        pillars = set(state.pillars)
        player_stones = white_stones if state.current_player == 0 else black_stones
        opponent_stones = black_stones if state.current_player == 0 else white_stones

        if from_square in pillars:
            pillars.remove(from_square)
            pillars.add(destination)
        elif from_square in player_stones:
            player_stones.remove(from_square)
            player_stones.add(destination)
        else:
            raise ValueError(
                f"Action {action} does not start from a {self.player_name(state.current_player)} "
                "stone or neutral pillar"
            )

        captured = self._captured_by_move(
            moved_to=destination,
            player_stones=player_stones,
            opponent_stones=opponent_stones,
            pillars=pillars,
        )
        opponent_stones.difference_update(captured)

        return BraceState(
            white_stones=tuple(sorted(white_stones)),
            black_stones=tuple(sorted(black_stones)),
            pillars=tuple(sorted(pillars)),
            current_player=1 - state.current_player,
            last_action=int(action),
            last_from=from_square,
            last_to=destination,
            captured=tuple(sorted(captured)),
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: BraceState) -> bool:
        if not state.white_stones or not state.black_stones:
            return True
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: BraceState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        if not state.white_stones and not state.black_stones:
            return 0.0
        if not state.white_stones:
            winner = 1
        elif not state.black_stones:
            winner = 0
        else:
            winner = 1 - state.current_player
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: BraceState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_stones = self._player_stones(state, state.current_player)
        opponent_stones = self._player_stones(state, 1 - state.current_player)

        self._write_squares(planes[0], own_stones, state.current_player)
        self._write_squares(planes[1], opponent_stones, state.current_player)
        self._write_squares(planes[2], state.pillars, state.current_player)
        legal_actions = self.legal_actions_no_terminal(state) if not self.is_terminal(state) else []
        legal_sources: set[int] = set()
        legal_destinations: set[int] = set()
        for action in legal_actions:
            from_square, direction = decode_action(action)
            legal_sources.add(from_square)
            destination = self.slide_destination(state, from_square, direction)
            if destination is not None:
                legal_destinations.add(destination)
        self._write_squares(planes[3], tuple(legal_sources), state.current_player)
        self._write_squares(planes[4], tuple(legal_destinations), state.current_player)
        if state.last_from is not None:
            row, column = self._observation_coords(int(state.last_from), state.current_player)
            planes[5, row, column] = 1.0
        if state.last_to is not None:
            row, column = self._observation_coords(int(state.last_to), state.current_player)
            planes[6, row, column] = 1.0
        planes[7, :, :] = min(state.ply_count / MAX_PLIES, 1.0)
        return planes

    def render(self, state: BraceState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"White stones: {len(state.white_stones)}  Black stones: {len(state.black_stones)}  "
            f"Pillars: {len(state.pillars)}",
            f"Legal slides: {len(self.legal_actions(state))}",
        ]
        has_last_slide = (
            state.last_action is not None
            and state.last_from is not None
            and state.last_to is not None
        )
        if has_last_slide:
            rows.append(
                f"Last slide: {self.square_name(state.last_from)} "
                f"{DIRECTION_LABELS[decode_action(state.last_action)[1]]} -> "
                f"{self.square_name(state.last_to)}"
            )
            if state.captured:
                rows.append(
                    "Captured: " + ", ".join(self.square_name(square) for square in state.captured)
                )

        legal_destinations = {
            destination
            for action in self.legal_actions(state)
            if (destination := self.slide_destination(state, *decode_action(action))) is not None
        }
        header = "      " + "   ".join(FILES)
        border = "   +" + "---+" * BOARD_SIZE
        rows.append(header)
        rows.append(border)
        white = set(state.white_stones)
        black = set(state.black_stones)
        pillars = set(state.pillars)
        for rank_index in range(BOARD_SIZE - 1, -1, -1):
            cells = []
            for file_index in range(BOARD_SIZE):
                square = _square(file_index, rank_index)
                symbol = "."
                if square in white:
                    symbol = "W" if square == state.last_to else "w"
                elif square in black:
                    symbol = "B" if square == state.last_to else "b"
                elif square in pillars:
                    symbol = "P" if square == state.last_to else "#"
                elif square in legal_destinations:
                    symbol = "+"
                cells.append(f" {symbol} ")
            label = f"{rank_index + 1}"
            rows.append(f"{label:>2} |" + "|".join(cells) + f"| {label}")
            rows.append(border)
        rows.append(header)
        return "\n".join(rows)

    def action_to_string(self, state: BraceState, action: int) -> str:
        from_square, direction = decode_action(action)
        destination = self.slide_destination(state, from_square, direction)
        from_label = self.square_name(from_square).upper()
        suffix = self.square_name(destination).upper() if destination is not None else "blocked"
        return f"{from_label} {DIRECTION_LABELS[direction]} -> {suffix}"

    def parse_action(self, state: BraceState, action_text: str) -> int:
        match = ACTION_PATTERN.match(action_text.strip())
        if not match:
            raise ValueError("Use a Brace slide like 'B1 N' or 'B1 north -> B8'.")
        from_square = self.square_index(match.group("from"))
        direction = DIRECTION_ALIASES[match.group("direction").lower()]
        action = encode_action(from_square, direction)
        destination = self.slide_destination(state, from_square, direction)
        requested_to = match.group("to")
        if requested_to and destination != self.square_index(requested_to):
            actual = self.square_name(destination) if destination is not None else "blocked"
            raise ValueError(f"Slide from {match.group('from')} stops at {actual}.")
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: BraceState) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "white_stones": list(state.white_stones),
            "black_stones": list(state.black_stones),
            "pillars": list(state.pillars),
            "white_squares": [self.square_name(square) for square in state.white_stones],
            "black_squares": [self.square_name(square) for square in state.black_stones],
            "pillar_squares": [self.square_name(square) for square in state.pillars],
            "current_player": state.current_player,
            "current_player_name": self.player_name(state.current_player),
            "last_action": state.last_action,
            "last_from": state.last_from,
            "last_to": state.last_to,
            "captured": list(state.captured),
            "captured_squares": [self.square_name(square) for square in state.captured],
            "ply_count": state.ply_count,
        }
        has_last_slide = (
            state.last_action is not None
            and state.last_from is not None
            and state.last_to is not None
        )
        if has_last_slide:
            _, direction = decode_action(state.last_action)
            payload["last_move"] = {
                "from": self.square_name(state.last_from),
                "to": self.square_name(state.last_to),
                "direction": DIRECTION_LABELS[direction],
                "captured": [self.square_name(square) for square in state.captured],
            }
        else:
            payload["last_move"] = None
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> BraceState:
        return BraceState(
            white_stones=tuple(sorted(int(square) for square in payload["white_stones"])),
            black_stones=tuple(sorted(int(square) for square in payload["black_stones"])),
            pillars=tuple(sorted(int(square) for square in payload["pillars"])),
            current_player=int(payload["current_player"]),
            last_action=payload.get("last_action"),
            last_from=payload.get("last_from"),
            last_to=payload.get("last_to"),
            captured=tuple(sorted(int(square) for square in payload.get("captured", ()))),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: BraceState, action: int) -> int:
        if state.current_player == 0:
            return int(action)
        from_square, direction = decode_action(action)
        return encode_action(reflect_square(from_square), reflect_direction(direction))

    def decanonicalize_action(self, state: BraceState, action: int) -> int:
        return self.canonicalize_action(state, action)

    def legal_actions_no_terminal(self, state: BraceState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def slide_destination(self, state: BraceState, from_square: int, direction: int) -> int | None:
        return self._slide_destination_cached(
            int(from_square),
            int(direction),
            _occupied_bitboard(state),
        )

    def square_index(self, name: str) -> int:
        cleaned = name.strip().lower()
        if len(cleaned) != 2 or cleaned[0] not in FILE_LOOKUP or not cleaned[1].isdigit():
            raise ValueError(f"Invalid Brace square '{name}'")
        rank_index = int(cleaned[1]) - 1
        if not 0 <= rank_index < BOARD_SIZE:
            raise ValueError(f"Invalid Brace square '{name}'")
        return _square(FILE_LOOKUP[cleaned[0]], rank_index)

    def square_name(self, square: int) -> str:
        if not 0 <= int(square) < BOARD_CELLS:
            raise ValueError(f"Invalid Brace square index {square}")
        return _square_name(int(square))

    def _player_stones(self, state: BraceState, player: int) -> tuple[int, ...]:
        return state.white_stones if player == 0 else state.black_stones

    def _captured_by_move(
        self,
        *,
        moved_to: int,
        player_stones: set[int],
        opponent_stones: set[int],
        pillars: set[int],
    ) -> set[int]:
        captured: set[int] = set()
        anvils = player_stones | pillars
        for direction in range(DIR_COUNT):
            adjacent = _step(moved_to, direction)
            if adjacent is None or adjacent not in opponent_stones:
                continue
            beyond = _step(adjacent, direction)
            if beyond is not None and beyond in anvils:
                captured.add(adjacent)
        return captured

    def _write_squares(
        self,
        plane: np.ndarray,
        squares: tuple[int, ...],
        perspective_player: int,
    ) -> None:
        for square in squares:
            row, column = self._observation_coords(square, perspective_player)
            plane[row, column] = 1.0

    def _observation_coords(self, square: int, perspective_player: int) -> tuple[int, int]:
        if perspective_player == 1:
            square = reflect_square(square)
        rank_index, file_index = _coords(square)
        return BOARD_SIZE - 1 - rank_index, file_index

    @staticmethod
    @lru_cache(maxsize=1 << 16)
    def _slide_destination_cached(
        from_square: int,
        direction: int,
        occupied: int,
    ) -> int | None:
        adjacent = _step(from_square, direction)
        if adjacent is None or ((occupied >> adjacent) & 1):
            return None
        destination = adjacent
        while True:
            next_square = _step(destination, direction)
            if next_square is None or ((occupied >> next_square) & 1):
                return destination
            destination = next_square

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _legal_actions_cached(state: BraceState) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        movable_sources = set(
            state.white_stones if state.current_player == 0 else state.black_stones
        ) | set(state.pillars)
        actions: list[int] = []
        for from_square in sorted(movable_sources):
            if not ((occupied >> from_square) & 1):
                continue
            for direction in range(DIR_COUNT):
                if (
                    BraceGame._slide_destination_cached(from_square, direction, occupied)
                    is not None
                ):
                    actions.append(encode_action(from_square, direction))
        return tuple(actions)
