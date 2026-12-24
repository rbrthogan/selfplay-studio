from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_SIZE = 8
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
MAX_SLIDE_DISTANCE = BOARD_SIZE - 1
DIR_COUNT = 4
ACTION_SIZE = BOARD_CELLS * DIR_COUNT * MAX_SLIDE_DISTANCE + 1
SWAP_ACTION = ACTION_SIZE - 1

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
    "n": 0,
    "north": 0,
    "u": 0,
    "up": 0,
    "e": 1,
    "east": 1,
    "r": 1,
    "right": 1,
    "s": 2,
    "south": 2,
    "d": 2,
    "down": 2,
    "w": 3,
    "west": 3,
    "l": 3,
    "left": 3,
}
SQUARE_BITS = tuple(1 << square for square in range(BOARD_CELLS))
ACTION_PATTERN = re.compile(
    r"""
    ^
    (?P<from>[a-h][1-8])
    \s*
    (?P<direction>north|south|east|west|up|down|left|right|[neswudrl])
    \s*
    (?P<distance>[1-7])
    (?:\s*(?:to|->)?\s*(?P<to>[a-h][1-8]))?
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)
COMPACT_ACTION_PATTERN = re.compile(
    r"^(?P<from>[a-h][1-8])\s*(?P<direction>[nesw])(?P<distance>[1-7])(?:\s*(?P<to>[a-h][1-8]))?$",
    re.IGNORECASE,
)


def _square(file_index: int, rank_index: int) -> int:
    return rank_index * BOARD_SIZE + file_index


def _coords(square: int) -> tuple[int, int]:
    return divmod(square, BOARD_SIZE)


def _square_name(square: int) -> str:
    rank_index, file_index = _coords(square)
    return f"{FILES[file_index]}{rank_index + 1}"


def _advance(square: int, direction: int, distance: int) -> int:
    return STEP_TABLE[square][direction][distance - 1]


def _path(square: int, direction: int, distance: int) -> tuple[int, ...]:
    return STEP_TABLE[square][direction][:distance]


def _positions_bitboard(positions: tuple[int, int]) -> int:
    return SQUARE_BITS[positions[0]] | SQUARE_BITS[positions[1]]


def _build_step_table() -> tuple[tuple[tuple[int, ...], ...], ...]:
    table: list[tuple[tuple[int, ...], ...]] = []
    for square in range(BOARD_CELLS):
        rank_index, file_index = _coords(square)
        direction_entries: list[tuple[int, ...]] = []
        for rank_delta, file_delta in DIRECTION_DELTAS:
            stepped: list[int] = []
            for distance in range(1, MAX_SLIDE_DISTANCE + 1):
                target_rank = (rank_index + rank_delta * distance) % BOARD_SIZE
                target_file = (file_index + file_delta * distance) % BOARD_SIZE
                stepped.append(_square(target_file, target_rank))
            direction_entries.append(tuple(stepped))
        table.append(tuple(direction_entries))
    return tuple(table)


STEP_TABLE = _build_step_table()


def encode_action(from_square: int, direction: int, distance: int) -> int:
    if not 0 <= from_square < BOARD_CELLS:
        raise ValueError(f"from_square must be in [0, {BOARD_CELLS}), got {from_square}")
    if not 0 <= direction < DIR_COUNT:
        raise ValueError(f"direction must be in [0, {DIR_COUNT}), got {direction}")
    if not 1 <= distance <= MAX_SLIDE_DISTANCE:
        raise ValueError(f"distance must be in [1, {MAX_SLIDE_DISTANCE}], got {distance}")
    return (
        from_square * (DIR_COUNT * MAX_SLIDE_DISTANCE)
        + direction * MAX_SLIDE_DISTANCE
        + (distance - 1)
    )


def decode_action(action: int) -> tuple[int, int, int] | None:
    if int(action) == SWAP_ACTION:
        return None
    action = int(action)
    from_square, remainder = divmod(action, DIR_COUNT * MAX_SLIDE_DISTANCE)
    direction, distance_offset = divmod(remainder, MAX_SLIDE_DISTANCE)
    return from_square, direction, distance_offset + 1


@dataclass(frozen=True, slots=True)
class ContinuumState:
    white_positions: tuple[int, int]
    black_positions: tuple[int, int]
    obstacles: int
    current_player: int
    white_owner: int = 0
    swap_available: bool = False
    last_action: int | None = None
    ply_count: int = 0


class ContinuumGame(Game[ContinuumState]):
    name = "continuum"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("opener", "responder")

    @property
    def default_human_player(self) -> int:
        return 1

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (8, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> ContinuumState:
        return ContinuumState(
            white_positions=tuple(sorted((self.square_index("b2"), self.square_index("g7")))),
            black_positions=tuple(sorted((self.square_index("b7"), self.square_index("g2")))),
            obstacles=0,
            current_player=0,
        )

    def current_player(self, state: ContinuumState) -> int:
        return state.current_player

    def legal_actions(self, state: ContinuumState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: ContinuumState, action: int) -> ContinuumState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: ContinuumState, action: int) -> ContinuumState:
        if action == SWAP_ACTION:
            return ContinuumState(
                white_positions=state.white_positions,
                black_positions=state.black_positions,
                obstacles=state.obstacles,
                current_player=1 - state.current_player,
                white_owner=1 - state.white_owner,
                swap_available=False,
                last_action=SWAP_ACTION,
                ply_count=state.ply_count + 1,
            )

        decoded = decode_action(action)
        if decoded is None:
            raise ValueError("Swap action must be handled separately.")
        from_square, direction, distance = decoded
        to_square = _advance(from_square, direction, distance)

        white_positions = list(state.white_positions)
        black_positions = list(state.black_positions)
        if self.controls_white(state, state.current_player):
            positions = white_positions
        else:
            positions = black_positions

        try:
            piece_index = positions.index(from_square)
        except ValueError as exc:
            raise ValueError(
                f"Action {action} does not start from a "
                f"{self.player_name(state.current_player)} piece"
            ) from exc

        positions[piece_index] = to_square
        moved_positions = tuple(sorted(int(square) for square in positions))
        next_swap_available = (
            state.ply_count == 0
            and state.current_player == 0
            and state.white_owner == 0
            and not state.swap_available
        )
        if self.controls_white(state, state.current_player):
            next_white_positions = moved_positions
            next_black_positions = state.black_positions
        else:
            next_white_positions = state.white_positions
            next_black_positions = moved_positions

        return ContinuumState(
            white_positions=next_white_positions,
            black_positions=next_black_positions,
            obstacles=state.obstacles | SQUARE_BITS[from_square],
            current_player=1 - state.current_player,
            white_owner=state.white_owner,
            swap_available=next_swap_available,
            last_action=int(action),
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: ContinuumState) -> bool:
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: ContinuumState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        winner = 1 - state.current_player
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: ContinuumState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        current_positions = self.controlled_positions(state, state.current_player)
        opponent_positions = self.controlled_positions(state, 1 - state.current_player)

        for square in current_positions:
            row, column = self._observation_coords(square)
            planes[0, row, column] = 1.0
        for square in opponent_positions:
            row, column = self._observation_coords(square)
            planes[1, row, column] = 1.0
        for square in _squares_from_bitboard(state.obstacles):
            row, column = self._observation_coords(square)
            planes[2, row, column] = 1.0
        for square in state.white_positions:
            row, column = self._observation_coords(square)
            planes[3, row, column] = 1.0
        for square in state.black_positions:
            row, column = self._observation_coords(square)
            planes[4, row, column] = 1.0
        for action in self.legal_actions_no_terminal(state):
            if action == SWAP_ACTION:
                continue
            decoded = decode_action(action)
            if decoded is None:
                continue
            from_square, direction, distance = decoded
            target_square = _advance(from_square, direction, distance)
            row, column = self._observation_coords(target_square)
            planes[5, row, column] = 1.0
        if state.swap_available:
            planes[6, :, :] = 1.0
        planes[7, :, :] = min(state.ply_count / 64.0, 1.0)
        return planes

    def render(self, state: ContinuumState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)} "
            f"({self.controlled_color_name(state, state.current_player)})",
            (
                "Control: "
                f"opener={self.controlled_color_name(state, 0)}  "
                f"responder={self.controlled_color_name(state, 1)}"
            ),
            f"Obstacles: {state.obstacles.bit_count()}/60",
        ]
        if state.swap_available:
            rows.append("Pie rule: responder may choose SWAP instead of a standard move")
        if state.last_action is not None:
            rows.append(f"Last action: {self.action_to_string(state, state.last_action)}")
        rows.append("Wrap: top<->bottom and left<->right")
        header = "      " + "   ".join(name for name in FILES)
        border = "   +" + "---+" * BOARD_SIZE
        rows.append(header)
        rows.append(border)
        last_move = self.action_payload(state.last_action)
        last_from = last_move.get("from_square") if last_move else None
        last_to = last_move.get("to_square") if last_move else None
        obstacles = set(_squares_from_bitboard(state.obstacles))
        white_positions = set(state.white_positions)
        black_positions = set(state.black_positions)
        for rank_index in range(BOARD_SIZE - 1, -1, -1):
            cells = []
            for file_index in range(BOARD_SIZE):
                square = _square(file_index, rank_index)
                symbol = "."
                if square in obstacles:
                    symbol = "@" if square == last_from else "#"
                elif square in white_positions:
                    symbol = "W" if square == last_to else "w"
                elif square in black_positions:
                    symbol = "B" if square == last_to else "b"
                cells.append(f" {symbol} ")
            label = f"{rank_index + 1}"
            rows.append(f"{label:>2} |" + "|".join(cells) + f"| {label}")
            rows.append(border)
        rows.append(header)
        return "\n".join(rows)

    def action_to_string(self, state: ContinuumState, action: int) -> str:
        del state
        if int(action) == SWAP_ACTION:
            return "swap"
        decoded = decode_action(action)
        if decoded is None:
            return "swap"
        from_square, direction, distance = decoded
        to_square = _advance(from_square, direction, distance)
        return (
            f"{self.square_name(from_square)} "
            f"{DIRECTION_LABELS[direction]}{distance} "
            f"{self.square_name(to_square)}"
        )

    def parse_action(self, state: ContinuumState, action_text: str) -> int:
        cleaned = action_text.strip().lower()
        if cleaned in {"swap", "pie", "pie swap", "swap sides", "swap side", "switch"}:
            self.validate_action(state, SWAP_ACTION)
            return SWAP_ACTION

        match = ACTION_PATTERN.fullmatch(cleaned) or COMPACT_ACTION_PATTERN.fullmatch(cleaned)
        if not match:
            raise ValueError(
                f"Could not parse move '{action_text}'. Use forms like b2 n3, b2 west2, or swap."
            )
        from_square = self.square_index(match.group("from"))
        direction = DIRECTION_ALIASES[match.group("direction").lower()]
        distance = int(match.group("distance"))
        action = encode_action(from_square, direction, distance)
        target_text = match.groupdict().get("to")
        if target_text is not None:
            expected = self.square_name(_advance(from_square, direction, distance))
            if expected != target_text.lower():
                raise ValueError(
                    f"Move '{action_text}' points to {target_text}, "
                    f"but {DIRECTION_LABELS[direction]}{distance} from "
                    f"{self.square_name(from_square)} lands on {expected}."
                )
        self.validate_action(state, action)
        return action

    def serialize_state(self, state: ContinuumState) -> dict[str, Any]:
        obstacles = _squares_from_bitboard(state.obstacles)
        payload = {
            "white_positions": list(state.white_positions),
            "black_positions": list(state.black_positions),
            "white_squares": [self.square_name(square) for square in state.white_positions],
            "black_squares": [self.square_name(square) for square in state.black_positions],
            "obstacles": list(obstacles),
            "obstacle_squares": [self.square_name(square) for square in obstacles],
            "obstacle_count": state.obstacles.bit_count(),
            "current_player": state.current_player,
            "white_owner": state.white_owner,
            "swap_available": state.swap_available,
            "last_action": state.last_action,
            "ply_count": state.ply_count,
            "opener_color": self.controlled_color_name(state, 0),
            "responder_color": self.controlled_color_name(state, 1),
            "current_color": self.controlled_color_name(state, state.current_player),
        }
        last_move = self.action_payload(state.last_action)
        if last_move is not None:
            payload["last_move"] = last_move
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> ContinuumState:
        white_positions = tuple(int(value) for value in payload["white_positions"])
        black_positions = tuple(int(value) for value in payload["black_positions"])
        obstacle_payload = payload.get("obstacles", [])
        obstacles = 0
        for value in obstacle_payload:
            obstacles |= SQUARE_BITS[int(value)]
        return ContinuumState(
            white_positions=tuple(sorted(white_positions)),
            black_positions=tuple(sorted(black_positions)),
            obstacles=obstacles,
            current_player=int(payload["current_player"]),
            white_owner=int(payload.get("white_owner", 0)),
            swap_available=bool(payload.get("swap_available", False)),
            last_action=payload.get("last_action"),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def player_aliases(self) -> dict[str, int]:
        aliases = super().player_aliases()
        aliases.update(
            {
                "white": 0,
                "black": 1,
                "openingplayer": 0,
                "respondingplayer": 1,
                "opener": 0,
                "responder": 1,
            }
        )
        return aliases

    def legal_actions_no_terminal(self, state: ContinuumState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def square_name(self, square: int) -> str:
        return _square_name(int(square))

    def square_index(self, square_name: str) -> int:
        token = square_name.strip().lower()
        if len(token) != 2 or token[0] not in FILE_LOOKUP or token[1] not in "12345678":
            raise ValueError(f"Unknown square '{square_name}'")
        return _square(FILE_LOOKUP[token[0]], int(token[1]) - 1)

    def obstacle_bitboard(self, squares: list[str] | tuple[str, ...]) -> int:
        bitboard = 0
        for square_name in squares:
            bitboard |= SQUARE_BITS[self.square_index(square_name)]
        return bitboard

    def controlled_positions(self, state: ContinuumState, player: int) -> tuple[int, int]:
        return state.white_positions if state.white_owner == player else state.black_positions

    def controls_white(self, state: ContinuumState, player: int) -> bool:
        return state.white_owner == player

    def controlled_color_name(self, state: ContinuumState, player: int) -> str:
        return "white" if self.controls_white(state, player) else "black"

    def action_payload(self, action: int | None) -> dict[str, Any] | None:
        if action is None:
            return None
        if int(action) == SWAP_ACTION:
            return {
                "kind": "swap",
                "action": SWAP_ACTION,
                "label": "swap",
            }
        decoded = decode_action(action)
        if decoded is None:
            return None
        from_square, direction, distance = decoded
        path = _path(from_square, direction, distance)
        to_square = path[-1]
        return {
            "kind": "slide",
            "action": int(action),
            "label": self.action_to_string(self.initial_state(), int(action)),
            "from_square": from_square,
            "to_square": to_square,
            "from": self.square_name(from_square),
            "to": self.square_name(to_square),
            "direction": DIRECTION_LABELS[direction],
            "distance": distance,
            "path": list(path),
            "path_names": [self.square_name(square) for square in path],
            "placed_obstacle": from_square,
            "placed_obstacle_square": self.square_name(from_square),
        }

    @staticmethod
    @lru_cache(maxsize=131_072)
    def _legal_actions_cached(state: ContinuumState) -> tuple[int, ...]:
        occupied = (
            state.obstacles
            | _positions_bitboard(state.white_positions)
            | _positions_bitboard(state.black_positions)
        )
        actions: list[int] = []
        for from_square in sorted(
            state.white_positions
            if state.white_owner == state.current_player
            else state.black_positions
        ):
            for direction in range(DIR_COUNT):
                for distance, target_square in enumerate(
                    STEP_TABLE[from_square][direction], start=1
                ):
                    if occupied & SQUARE_BITS[target_square]:
                        break
                    actions.append(encode_action(from_square, direction, distance))
        if state.swap_available and state.current_player == 1:
            actions.append(SWAP_ACTION)
        return tuple(actions)

    @staticmethod
    def _observation_coords(square: int) -> tuple[int, int]:
        rank_index, file_index = _coords(square)
        return BOARD_SIZE - 1 - rank_index, file_index


@lru_cache(maxsize=131_072)
def _squares_from_bitboard(bitboard: int) -> tuple[int, ...]:
    squares: list[int] = []
    remaining = int(bitboard)
    while remaining:
        least_bit = remaining & -remaining
        squares.append(least_bit.bit_length() - 1)
        remaining ^= least_bit
    return tuple(squares)
