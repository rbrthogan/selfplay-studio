from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 8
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
    (?P<from>[a-h][1-8])
    \s*
    (?P<direction>north|south|east|west|up|down|left|right|[neswudrl])
    (?:\s*(?:->|to)?\s*(?P<to>[a-h][1-8]))?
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


def _occupied_bitboard(state: MoraineState) -> int:
    return (
        _bitboard(state.white_light)
        | _bitboard(state.black_light)
        | _bitboard(state.white_heavy)
        | _bitboard(state.black_heavy)
    )


def _player_light_bitboard(state: MoraineState, player: int) -> int:
    return _bitboard(state.white_light if player == 0 else state.black_light)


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
class SlideOutcome:
    destination: int
    stop_square: int
    collision_square: int | None
    merge: bool


@dataclass(frozen=True, slots=True)
class MoraineState:
    white_light: tuple[int, ...]
    black_light: tuple[int, ...]
    white_heavy: tuple[int, ...]
    black_heavy: tuple[int, ...]
    current_player: int
    last_action: int | None = None
    last_from: int | None = None
    last_to: int | None = None
    last_stop: int | None = None
    last_collision: int | None = None
    last_merged: bool = False
    ply_count: int = 0


class MoraineGame(Game[MoraineState]):
    name = "moraine"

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
        return (9, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> MoraineState:
        return MoraineState(
            white_light=tuple(
                self.square_index(square)
                for square in ("a1", "c1", "e1", "g1", "b2", "d2", "f2", "h2")
            ),
            black_light=tuple(
                self.square_index(square)
                for square in ("a8", "c8", "e8", "g8", "b7", "d7", "f7", "h7")
            ),
            white_heavy=(),
            black_heavy=(),
            current_player=0,
        )

    def current_player(self, state: MoraineState) -> int:
        return state.current_player

    def legal_actions(self, state: MoraineState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: MoraineState, action: int) -> MoraineState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: MoraineState, action: int) -> MoraineState:
        from_square, direction = decode_action(action)
        outcome = self.slide_outcome(state, from_square, direction)
        if outcome is None:
            raise ValueError(f"Action {action} does not move a Moraine light disc")

        white_light = set(state.white_light)
        black_light = set(state.black_light)
        white_heavy = set(state.white_heavy)
        black_heavy = set(state.black_heavy)
        player_light = white_light if state.current_player == 0 else black_light
        player_heavy = white_heavy if state.current_player == 0 else black_heavy

        if from_square not in player_light:
            raise ValueError(
                f"Action {action} does not start from a "
                f"{self.player_name(state.current_player)} light disc"
            )
        player_light.remove(from_square)
        if outcome.merge:
            if outcome.collision_square not in player_light:
                raise ValueError(f"Action {action} does not collide with a friendly light disc")
            player_light.remove(outcome.collision_square)
            player_heavy.add(outcome.collision_square)
        else:
            player_light.add(outcome.destination)

        return MoraineState(
            white_light=tuple(sorted(white_light)),
            black_light=tuple(sorted(black_light)),
            white_heavy=tuple(sorted(white_heavy)),
            black_heavy=tuple(sorted(black_heavy)),
            current_player=1 - state.current_player,
            last_action=int(action),
            last_from=from_square,
            last_to=outcome.destination,
            last_stop=outcome.stop_square,
            last_collision=outcome.collision_square,
            last_merged=outcome.merge,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: MoraineState) -> bool:
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: MoraineState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        winner = 1 - state.current_player
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: MoraineState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_light = self._player_light(state, state.current_player)
        own_heavy = self._player_heavy(state, state.current_player)
        opponent_light = self._player_light(state, 1 - state.current_player)
        opponent_heavy = self._player_heavy(state, 1 - state.current_player)

        self._write_squares(planes[0], own_light, state.current_player)
        self._write_squares(planes[1], own_heavy, state.current_player)
        self._write_squares(planes[2], opponent_light, state.current_player)
        self._write_squares(planes[3], opponent_heavy, state.current_player)

        legal_actions = self.legal_actions_no_terminal(state) if not self.is_terminal(state) else []
        legal_sources: set[int] = set()
        legal_destinations: set[int] = set()
        for action in legal_actions:
            from_square, direction = decode_action(action)
            outcome = self.slide_outcome(state, from_square, direction)
            if outcome is None:
                continue
            legal_sources.add(from_square)
            legal_destinations.add(outcome.destination)
        self._write_squares(planes[4], tuple(legal_sources), state.current_player)
        self._write_squares(planes[5], tuple(legal_destinations), state.current_player)
        if state.last_from is not None:
            row, column = self._observation_coords(state.last_from, state.current_player)
            planes[6, row, column] = 1.0
        if state.last_to is not None:
            row, column = self._observation_coords(state.last_to, state.current_player)
            planes[7, row, column] = 1.0
        planes[8, :, :] = min(state.ply_count / MAX_PLIES, 1.0)
        return planes

    def render(self, state: MoraineState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"White light/heavy: {len(state.white_light)}/{len(state.white_heavy)}  "
            f"Black light/heavy: {len(state.black_light)}/{len(state.black_heavy)}",
            f"Legal slides: {len(self.legal_actions(state))}",
        ]
        if state.last_action is not None and state.last_from is not None:
            rows.append(f"Last slide: {self._stored_action_to_string(state)}")

        legal_destinations = {
            outcome.destination
            for action in self.legal_actions(state)
            if (outcome := self.slide_outcome(state, *decode_action(action))) is not None
        }
        header = "      " + "   ".join(FILES)
        border = "   +" + "---+" * BOARD_SIZE
        rows.append(header)
        rows.append(border)
        white_light = set(state.white_light)
        black_light = set(state.black_light)
        white_heavy = set(state.white_heavy)
        black_heavy = set(state.black_heavy)
        for rank_index in range(BOARD_SIZE - 1, -1, -1):
            cells = []
            for file_index in range(BOARD_SIZE):
                square = _square(file_index, rank_index)
                symbol = "."
                if square in white_light:
                    symbol = "W" if square == state.last_to else "w"
                elif square in black_light:
                    symbol = "B" if square == state.last_to else "b"
                elif square in white_heavy:
                    symbol = "H" if square == state.last_to else "h"
                elif square in black_heavy:
                    symbol = "X" if square == state.last_to else "x"
                elif square in legal_destinations:
                    symbol = "+"
                cells.append(f" {symbol} ")
            label = f"{rank_index + 1}"
            rows.append(f"{label:>2} |" + "|".join(cells) + f"| {label}")
            rows.append(border)
        rows.append(header)
        return "\n".join(rows)

    def action_to_string(self, state: MoraineState, action: int) -> str:
        from_square, direction = decode_action(action)
        outcome = self.slide_outcome(state, from_square, direction)
        suffix = self.square_name(outcome.destination).upper() if outcome else "blocked"
        merge = " merge" if outcome and outcome.merge else ""
        return (
            f"{self.square_name(from_square).upper()} "
            f"{DIRECTION_LABELS[direction]} -> {suffix}{merge}"
        )

    def parse_action(self, state: MoraineState, action_text: str) -> int:
        match = ACTION_PATTERN.match(action_text.strip())
        if not match:
            raise ValueError("Use a Moraine slide like 'A1 N' or 'A1 E -> C1'.")
        from_square = self.square_index(match.group("from"))
        direction = DIRECTION_ALIASES[match.group("direction").lower()]
        action = encode_action(from_square, direction)
        outcome = self.slide_outcome(state, from_square, direction)
        requested_to = match.group("to")
        if (
            requested_to
            and outcome is not None
            and outcome.destination != self.square_index(requested_to)
        ):
            raise ValueError(
                f"Slide from {match.group('from')} stops at "
                f"{self.square_name(outcome.destination)}."
            )
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: MoraineState) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "white_light": list(state.white_light),
            "black_light": list(state.black_light),
            "white_heavy": list(state.white_heavy),
            "black_heavy": list(state.black_heavy),
            "white_light_squares": [self.square_name(square) for square in state.white_light],
            "black_light_squares": [self.square_name(square) for square in state.black_light],
            "white_heavy_squares": [self.square_name(square) for square in state.white_heavy],
            "black_heavy_squares": [self.square_name(square) for square in state.black_heavy],
            "current_player": state.current_player,
            "current_player_name": self.player_name(state.current_player),
            "last_action": state.last_action,
            "last_from": state.last_from,
            "last_to": state.last_to,
            "last_stop": state.last_stop,
            "last_collision": state.last_collision,
            "last_merged": state.last_merged,
            "ply_count": state.ply_count,
            "winner": 1 - state.current_player if self.is_terminal(state) else None,
        }
        payload["last_move"] = (
            self._action_payload(state, state.last_action)
            if state.last_action is not None
            else None
        )
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> MoraineState:
        return MoraineState(
            white_light=tuple(sorted(int(square) for square in payload["white_light"])),
            black_light=tuple(sorted(int(square) for square in payload["black_light"])),
            white_heavy=tuple(sorted(int(square) for square in payload["white_heavy"])),
            black_heavy=tuple(sorted(int(square) for square in payload["black_heavy"])),
            current_player=int(payload["current_player"]),
            last_action=payload.get("last_action"),
            last_from=payload.get("last_from"),
            last_to=payload.get("last_to"),
            last_stop=payload.get("last_stop"),
            last_collision=payload.get("last_collision"),
            last_merged=bool(payload.get("last_merged", False)),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: MoraineState, action: int) -> int:
        if state.current_player == 0:
            return int(action)
        from_square, direction = decode_action(action)
        return encode_action(reflect_square(from_square), reflect_direction(direction))

    def decanonicalize_action(self, state: MoraineState, action: int) -> int:
        return self.canonicalize_action(state, action)

    def legal_actions_no_terminal(self, state: MoraineState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def slide_outcome(
        self,
        state: MoraineState,
        from_square: int,
        direction: int,
    ) -> SlideOutcome | None:
        player_light = _player_light_bitboard(state, state.current_player)
        return self._slide_outcome_cached(
            int(from_square),
            int(direction),
            _occupied_bitboard(state),
            player_light,
        )

    def square_index(self, name: str) -> int:
        cleaned = name.strip().lower()
        if len(cleaned) != 2 or cleaned[0] not in FILE_LOOKUP or not cleaned[1].isdigit():
            raise ValueError(f"Invalid Moraine square '{name}'")
        rank_index = int(cleaned[1]) - 1
        if not 0 <= rank_index < BOARD_SIZE:
            raise ValueError(f"Invalid Moraine square '{name}'")
        return _square(FILE_LOOKUP[cleaned[0]], rank_index)

    def square_name(self, square: int) -> str:
        if not 0 <= int(square) < BOARD_CELLS:
            raise ValueError(f"Invalid Moraine square index {square}")
        return _square_name(int(square))

    def _player_light(self, state: MoraineState, player: int) -> tuple[int, ...]:
        return state.white_light if player == 0 else state.black_light

    def _player_heavy(self, state: MoraineState, player: int) -> tuple[int, ...]:
        return state.white_heavy if player == 0 else state.black_heavy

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

    def _action_payload(self, state: MoraineState, action: int) -> dict[str, Any]:
        from_square, direction = decode_action(action)
        outcome = self.slide_outcome(state, from_square, direction)
        if outcome is None and state.last_action == action and state.last_to is not None:
            return {
                "from": self.square_name(state.last_from),
                "to": self.square_name(state.last_to),
                "stop": self.square_name(state.last_stop),
                "collision": (
                    None if state.last_collision is None else self.square_name(state.last_collision)
                ),
                "direction": DIRECTION_LABELS[direction],
                "merged": state.last_merged,
            }
        if outcome is None:
            return {
                "from": self.square_name(from_square),
                "to": None,
                "stop": None,
                "collision": None,
                "direction": DIRECTION_LABELS[direction],
                "merged": False,
            }
        return {
            "from": self.square_name(from_square),
            "to": self.square_name(outcome.destination),
            "stop": self.square_name(outcome.stop_square),
            "collision": (
                None
                if outcome.collision_square is None
                else self.square_name(outcome.collision_square)
            ),
            "direction": DIRECTION_LABELS[direction],
            "merged": outcome.merge,
        }

    def _stored_action_to_string(self, state: MoraineState) -> str:
        if state.last_action is None or state.last_from is None or state.last_to is None:
            return "unknown"
        _, direction = decode_action(state.last_action)
        merge = " merge" if state.last_merged else ""
        return (
            f"{self.square_name(state.last_from).upper()} "
            f"{DIRECTION_LABELS[direction]} -> "
            f"{self.square_name(state.last_to).upper()}{merge}"
        )

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _slide_outcome_cached(
        from_square: int,
        direction: int,
        occupied: int,
        player_light: int,
    ) -> SlideOutcome | None:
        if not ((player_light >> from_square) & 1):
            return None
        adjacent = _step(from_square, direction)
        if adjacent is None or ((occupied >> adjacent) & 1):
            return None

        current = adjacent
        while True:
            next_square = _step(current, direction)
            if next_square is None:
                return SlideOutcome(
                    destination=current,
                    stop_square=current,
                    collision_square=None,
                    merge=False,
                )
            if (occupied >> next_square) & 1:
                merge = bool((player_light >> next_square) & 1)
                return SlideOutcome(
                    destination=next_square if merge else current,
                    stop_square=current,
                    collision_square=next_square,
                    merge=merge,
                )
            current = next_square

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _legal_actions_cached(state: MoraineState) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        player_light = _player_light_bitboard(state, state.current_player)
        actions: list[int] = []
        for from_square in state.white_light if state.current_player == 0 else state.black_light:
            for direction in range(DIR_COUNT):
                if (
                    MoraineGame._slide_outcome_cached(
                        from_square,
                        direction,
                        occupied,
                        player_light,
                    )
                    is not None
                ):
                    actions.append(encode_action(from_square, direction))
        return tuple(actions)
