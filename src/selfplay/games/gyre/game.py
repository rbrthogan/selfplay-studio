from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game

BOARD_RADIUS = 4
BOARD_DIAMETER = BOARD_RADIUS * 2 + 1
BOARD_SLOTS = BOARD_DIAMETER * BOARD_DIAMETER
BOARD_CELLS = 61
DIR_COUNT = 6
MAX_TILES_PER_PLAYER = 10
MAX_OBSERVATION_PLIES = 220

DEPLOY_ACTION_SIZE = BOARD_SLOTS * DIR_COUNT
PIVOT_ACTION_SIZE = BOARD_SLOTS * DIR_COUNT * DIR_COUNT
ACTION_SIZE = DEPLOY_ACTION_SIZE + PIVOT_ACTION_SIZE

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

DEPLOY_PATTERN = re.compile(
    r"""
    ^
    (?:deploy|place)?\s*
    (?P<from>[a-i][1-9])
    (?:
      \s*(?P<direction>
        north-?east|north-?west|south-?east|south-?west|
        east|west|ne|nw|se|sw|[ewrl]|ur|ul|dr|dl
      )
      |
      \s*(?:-|,|to)?\s*(?P<to>[a-i][1-9])
    )
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)
PIVOT_PATTERN = re.compile(
    r"""
    ^
    (?:pivot|swing)?\s*
    (?P<anchor>[a-i][1-9])
    \s+
    (?P<start>
      north-?east|north-?west|south-?east|south-?west|
      east|west|ne|nw|se|sw|[ewrl]|ur|ul|dr|dl
    )
    \s*(?:->|to|,)?\s*
    (?P<target>
      north-?east|north-?west|south-?east|south-?west|
      east|west|ne|nw|se|sw|[ewrl]|ur|ul|dr|dl
    )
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


def _build_neighbor_table() -> tuple[tuple[int | None, ...], ...]:
    table: list[tuple[int | None, ...]] = []
    for square in range(BOARD_SLOTS):
        q, r, _ = _square_to_axial(square)
        neighbors: list[int | None] = []
        for dq, dr in DIRECTION_DELTAS:
            next_q = q + dq
            next_r = r + dr
            neighbors.append(
                _axial_to_square(next_q, next_r) if _is_valid_axial(next_q, next_r) else None
            )
        table.append(tuple(neighbors))
    return tuple(table)


NEIGHBORS = _build_neighbor_table()
EDGE_LABELS = ("q+", "q-", "r+", "r-", "s+", "s-")


def _bitboard(squares: tuple[int, ...]) -> int:
    bitboard = 0
    for square in squares:
        bitboard |= 1 << int(square)
    return bitboard


def _normalize_tile(a: int, b: int) -> tuple[int, int]:
    first = int(a)
    second = int(b)
    if first == second:
        raise ValueError("A Gyre tile must occupy two distinct hexes")
    return (first, second) if first < second else (second, first)


def _normalize_tiles(tiles: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(_normalize_tile(a, b) for a, b in tiles))


def _tile_hexes(tiles: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    hexes: list[int] = []
    for a, b in tiles:
        hexes.extend((a, b))
    return tuple(sorted(hexes))


def _occupied_bitboard(state: GyreState) -> int:
    return _bitboard(_tile_hexes(state.onyx_tiles)) | _bitboard(_tile_hexes(state.alabaster_tiles))


def _player_tiles(state: GyreState, player: int) -> tuple[tuple[int, int], ...]:
    return state.onyx_tiles if player == 0 else state.alabaster_tiles


def _edge_mask(square: int) -> int:
    q, r, s = _square_to_axial(square)
    mask = 0
    if q == BOARD_RADIUS:
        mask |= 1 << 0
    if q == -BOARD_RADIUS:
        mask |= 1 << 1
    if r == BOARD_RADIUS:
        mask |= 1 << 2
    if r == -BOARD_RADIUS:
        mask |= 1 << 3
    if s == BOARD_RADIUS:
        mask |= 1 << 4
    if s == -BOARD_RADIUS:
        mask |= 1 << 5
    return mask


def _direction_from_to(origin: int, neighbor: int) -> int | None:
    for direction, candidate in enumerate(NEIGHBORS[origin]):
        if candidate == neighbor:
            return direction
    return None


def _direction_token(value: str) -> int:
    return DIRECTION_ALIASES[value.lower().replace("-", "")]


def encode_deploy(from_square: int, direction: int) -> int:
    if not 0 <= int(from_square) < BOARD_SLOTS:
        raise ValueError(f"from_square must be in [0, {BOARD_SLOTS}), got {from_square}")
    if not 0 <= int(direction) < DIR_COUNT:
        raise ValueError(f"direction must be in [0, {DIR_COUNT}), got {direction}")
    return int(from_square) * DIR_COUNT + int(direction)


def decode_deploy(action: int) -> tuple[int, int]:
    action = int(action)
    if not 0 <= action < DEPLOY_ACTION_SIZE:
        raise ValueError(f"deploy action must be in [0, {DEPLOY_ACTION_SIZE}), got {action}")
    return divmod(action, DIR_COUNT)


def encode_pivot(anchor_square: int, start_direction: int, target_direction: int) -> int:
    if not 0 <= int(anchor_square) < BOARD_SLOTS:
        raise ValueError(f"anchor_square must be in [0, {BOARD_SLOTS}), got {anchor_square}")
    if not 0 <= int(start_direction) < DIR_COUNT:
        raise ValueError(f"start_direction must be in [0, {DIR_COUNT}), got {start_direction}")
    if not 0 <= int(target_direction) < DIR_COUNT:
        raise ValueError(f"target_direction must be in [0, {DIR_COUNT}), got {target_direction}")
    offset = (int(anchor_square) * DIR_COUNT + int(start_direction)) * DIR_COUNT
    return DEPLOY_ACTION_SIZE + offset + int(target_direction)


def decode_pivot(action: int) -> tuple[int, int, int]:
    action = int(action)
    if not DEPLOY_ACTION_SIZE <= action < ACTION_SIZE:
        raise ValueError(f"pivot action must be in [{DEPLOY_ACTION_SIZE}, {ACTION_SIZE})")
    offset = action - DEPLOY_ACTION_SIZE
    anchor_and_start, target_direction = divmod(offset, DIR_COUNT)
    anchor_square, start_direction = divmod(anchor_and_start, DIR_COUNT)
    return anchor_square, start_direction, target_direction


def decode_action(action: int) -> tuple[str, tuple[int, ...]]:
    action = int(action)
    if 0 <= action < DEPLOY_ACTION_SIZE:
        return "deploy", decode_deploy(action)
    if DEPLOY_ACTION_SIZE <= action < ACTION_SIZE:
        return "pivot", decode_pivot(action)
    raise ValueError(f"action must be in [0, {ACTION_SIZE}), got {action}")


@dataclass(frozen=True, slots=True)
class GyreState:
    onyx_tiles: tuple[tuple[int, int], ...]
    alabaster_tiles: tuple[tuple[int, int], ...]
    current_player: int
    last_action: int | None = None
    last_action_type: str | None = None
    last_anchor: int | None = None
    last_from: int | None = None
    last_to: int | None = None
    ply_count: int = 0


class GyreGame(Game[GyreState]):
    name = "gyre"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("onyx", "alabaster")

    @property
    def default_human_player(self) -> int:
        return 0

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (23, BOARD_DIAMETER, BOARD_DIAMETER)

    @property
    def valid_squares(self) -> tuple[int, ...]:
        return VALID_SQUARES

    @property
    def perimeter_squares(self) -> tuple[int, ...]:
        return PERIMETER_SQUARES

    def initial_state(self) -> GyreState:
        return GyreState(onyx_tiles=(), alabaster_tiles=(), current_player=0)

    def current_player(self, state: GyreState) -> int:
        return state.current_player

    def legal_actions(self, state: GyreState) -> list[int]:
        if self.is_terminal(state):
            return []
        return self.legal_actions_no_terminal(state)

    def next_state(self, state: GyreState, action: int) -> GyreState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: GyreState, action: int) -> GyreState:
        action_type, payload = decode_action(action)
        onyx_tiles = list(state.onyx_tiles)
        alabaster_tiles = list(state.alabaster_tiles)
        player_tiles = onyx_tiles if state.current_player == 0 else alabaster_tiles

        if action_type == "deploy":
            from_square, direction = payload
            to_square = NEIGHBORS[from_square][direction]
            if to_square is None:
                raise ValueError(f"Action {action} does not describe an adjacent Gyre tile")
            player_tiles.append(_normalize_tile(from_square, to_square))
            last_anchor = None
            last_from = from_square
            last_to = to_square
        else:
            anchor_square, start_direction, target_direction = payload
            start_square = NEIGHBORS[anchor_square][start_direction]
            target_square = NEIGHBORS[anchor_square][target_direction]
            if start_square is None or target_square is None:
                raise ValueError(f"Action {action} swings outside the Gyre board")
            tile = _normalize_tile(anchor_square, start_square)
            player_tiles.remove(tile)
            player_tiles.append(_normalize_tile(anchor_square, target_square))
            last_anchor = anchor_square
            last_from = start_square
            last_to = target_square

        return GyreState(
            onyx_tiles=_normalize_tiles(tuple(onyx_tiles)),
            alabaster_tiles=_normalize_tiles(tuple(alabaster_tiles)),
            current_player=1 - state.current_player,
            last_action=int(action),
            last_action_type=action_type,
            last_anchor=last_anchor,
            last_from=last_from,
            last_to=last_to,
            ply_count=state.ply_count + 1,
        )

    def is_terminal(self, state: GyreState) -> bool:
        if self.has_trilink(state, 0) or self.has_trilink(state, 1):
            return True
        return len(self.legal_actions_no_terminal(state)) == 0

    def terminal_value(self, state: GyreState, player: int) -> float:
        if not self.is_terminal(state):
            return 0.0
        onyx_wins = self.has_trilink(state, 0)
        alabaster_wins = self.has_trilink(state, 1)
        if onyx_wins and not alabaster_wins:
            winner = 0
        elif alabaster_wins and not onyx_wins:
            winner = 1
        else:
            winner = 1 - state.current_player
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: GyreState) -> np.ndarray:
        planes = np.zeros(self.observation_shape, dtype=np.float32)
        own_tiles = _player_tiles(state, state.current_player)
        opponent_tiles = _player_tiles(state, 1 - state.current_player)
        own_hexes = _tile_hexes(own_tiles)
        opponent_hexes = _tile_hexes(opponent_tiles)

        self._write_squares(planes[0], own_hexes)
        self._write_squares(planes[1], opponent_hexes)
        self._write_squares(planes[2], VALID_SQUARES)
        self._write_tile_links(planes, 3, own_tiles)
        self._write_tile_links(planes, 9, opponent_tiles)

        legal_actions = self.legal_actions_no_terminal(state) if not self.is_terminal(state) else []
        legal_deploy_sources: set[int] = set()
        legal_pivot_anchors: set[int] = set()
        legal_destinations: set[int] = set()
        for action in legal_actions:
            action_type, payload = decode_action(action)
            if action_type == "deploy":
                from_square, direction = payload
                to_square = NEIGHBORS[from_square][direction]
                legal_deploy_sources.add(from_square)
                if to_square is not None:
                    legal_destinations.add(to_square)
            else:
                anchor_square, _, target_direction = payload
                to_square = NEIGHBORS[anchor_square][target_direction]
                legal_pivot_anchors.add(anchor_square)
                if to_square is not None:
                    legal_destinations.add(to_square)
        self._write_squares(planes[15], tuple(legal_deploy_sources))
        self._write_squares(planes[16], tuple(legal_pivot_anchors))
        self._write_squares(planes[17], tuple(legal_destinations))
        if state.last_from is not None:
            row, column = self._observation_coords(int(state.last_from))
            planes[18, row, column] = 1.0
        if state.last_to is not None:
            row, column = self._observation_coords(int(state.last_to))
            planes[19, row, column] = 1.0
        planes[20, :, :] = (MAX_TILES_PER_PLAYER - len(own_tiles)) / MAX_TILES_PER_PLAYER
        planes[21, :, :] = (MAX_TILES_PER_PLAYER - len(opponent_tiles)) / MAX_TILES_PER_PLAYER
        planes[22, :, :] = min(state.ply_count / MAX_OBSERVATION_PLIES, 1.0)
        return planes

    def render(self, state: GyreState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"Onyx tiles: {len(state.onyx_tiles)}/10  "
            f"Alabaster tiles: {len(state.alabaster_tiles)}/10",
            f"Legal moves: {len(self.legal_actions(state))}",
        ]
        if state.last_action is not None and state.last_from is not None:
            rows.append(f"Last move: {self.action_to_string(state, state.last_action)}")

        legal_destinations = self._legal_destination_set(state)
        onyx_hexes = set(_tile_hexes(state.onyx_tiles))
        alabaster_hexes = set(_tile_hexes(state.alabaster_tiles))
        rows.append("      " + "   ".join(FILES))
        for r in range(BOARD_RADIUS, -BOARD_RADIUS - 1, -1):
            cells = []
            for q in range(-BOARD_RADIUS, BOARD_RADIUS + 1):
                if not _is_valid_axial(q, r):
                    cells.append("   ")
                    continue
                square = _axial_to_square(q, r)
                symbol = "."
                if square in onyx_hexes:
                    symbol = "O" if square == state.last_to else "o"
                elif square in alabaster_hexes:
                    symbol = "A" if square == state.last_to else "a"
                elif square in legal_destinations:
                    symbol = "+"
                cells.append(f" {symbol} ")
            rows.append(f"{r + BOARD_RADIUS + 1:>2}  " + "|".join(cells))
        return "\n".join(rows)

    def action_to_string(self, state: GyreState, action: int) -> str:
        action_type, payload = decode_action(action)
        if action_type == "deploy":
            from_square, direction = payload
            to_square = NEIGHBORS[from_square][direction]
            suffix = self.square_name(to_square).upper() if to_square is not None else "offboard"
            return f"Deploy {self.square_name(from_square).upper()}-{suffix}"

        anchor_square, start_direction, target_direction = payload
        start_square = NEIGHBORS[anchor_square][start_direction]
        target_square = NEIGHBORS[anchor_square][target_direction]
        route = self._pivot_route_label(state, anchor_square, start_direction, target_direction)
        start_label = (
            self.square_name(start_square).upper() if start_square is not None else "offboard"
        )
        target_label = (
            self.square_name(target_square).upper() if target_square is not None else "offboard"
        )
        return (
            f"Pivot {self.square_name(anchor_square).upper()}: "
            f"{start_label} -> {target_label} ({route})"
        )

    def parse_action(self, state: GyreState, action_text: str) -> int:
        text = action_text.strip()
        deploy_match = DEPLOY_PATTERN.match(text)
        if deploy_match:
            from_square = self.square_index(deploy_match.group("from"))
            if deploy_match.group("direction"):
                direction = _direction_token(deploy_match.group("direction"))
                to_square = NEIGHBORS[from_square][direction]
                if to_square is None:
                    action = encode_deploy(from_square, direction)
                elif from_square > to_square:
                    reverse_direction = _direction_from_to(to_square, from_square)
                    if reverse_direction is None:
                        raise ValueError("Deploy hexes must share a flat border.")
                    action = encode_deploy(to_square, reverse_direction)
                else:
                    action = encode_deploy(from_square, direction)
            else:
                to_square = self.square_index(deploy_match.group("to"))
                direction = _direction_from_to(from_square, to_square)
                if direction is None:
                    raise ValueError("Deploy hexes must share a flat border.")
                if from_square > to_square:
                    reverse_direction = _direction_from_to(to_square, from_square)
                    if reverse_direction is None:
                        raise ValueError("Deploy hexes must share a flat border.")
                    action = encode_deploy(to_square, reverse_direction)
                else:
                    action = encode_deploy(from_square, direction)
            self.validate_action(state, action)
            return action

        pivot_match = PIVOT_PATTERN.match(text)
        if pivot_match:
            anchor_square = self.square_index(pivot_match.group("anchor"))
            start_direction = _direction_token(pivot_match.group("start"))
            target_direction = _direction_token(pivot_match.group("target"))
            action = encode_pivot(anchor_square, start_direction, target_direction)
            self.validate_action(state, action)
            return action

        raise ValueError("Use a Gyre move like 'Deploy E5-F5' or 'Pivot E5 E -> NE'.")

    def serialize_state(self, state: GyreState) -> dict[str, Any]:
        onyx_hexes = _tile_hexes(state.onyx_tiles)
        alabaster_hexes = _tile_hexes(state.alabaster_tiles)
        payload: dict[str, Any] = {
            "onyx_tiles": [list(tile) for tile in state.onyx_tiles],
            "alabaster_tiles": [list(tile) for tile in state.alabaster_tiles],
            "onyx_hexes": list(onyx_hexes),
            "alabaster_hexes": list(alabaster_hexes),
            "onyx_tile_squares": [self._tile_names(tile) for tile in state.onyx_tiles],
            "alabaster_tile_squares": [self._tile_names(tile) for tile in state.alabaster_tiles],
            "onyx_squares": [self.square_name(square) for square in onyx_hexes],
            "alabaster_squares": [self.square_name(square) for square in alabaster_hexes],
            "valid_squares": list(VALID_SQUARES),
            "perimeter_squares": list(PERIMETER_SQUARES),
            "current_player": state.current_player,
            "current_player_name": self.player_name(state.current_player),
            "last_action": state.last_action,
            "last_action_type": state.last_action_type,
            "last_anchor": state.last_anchor,
            "last_from": state.last_from,
            "last_to": state.last_to,
            "ply_count": state.ply_count,
            "onyx_supply": MAX_TILES_PER_PLAYER - len(state.onyx_tiles),
            "alabaster_supply": MAX_TILES_PER_PLAYER - len(state.alabaster_tiles),
            "winner": self._winning_player(state),
        }
        payload["edge_contacts"] = {
            "onyx": sorted(self.edge_contacts(state, 0)),
            "alabaster": sorted(self.edge_contacts(state, 1)),
        }
        payload["last_move"] = (
            self._action_payload(state, state.last_action)
            if state.last_action is not None
            else None
        )
        return payload

    def deserialize_state(self, payload: dict[str, Any]) -> GyreState:
        return GyreState(
            onyx_tiles=_normalize_tiles(
                tuple(tuple(int(square) for square in tile) for tile in payload["onyx_tiles"])
            ),
            alabaster_tiles=_normalize_tiles(
                tuple(tuple(int(square) for square in tile) for tile in payload["alabaster_tiles"])
            ),
            current_player=int(payload["current_player"]),
            last_action=payload.get("last_action"),
            last_action_type=payload.get("last_action_type"),
            last_anchor=payload.get("last_anchor"),
            last_from=payload.get("last_from"),
            last_to=payload.get("last_to"),
            ply_count=int(payload.get("ply_count", 0)),
        )

    def canonicalize_action(self, state: GyreState, action: int) -> int:
        del state
        return int(action)

    def decanonicalize_action(self, state: GyreState, action: int) -> int:
        del state
        return int(action)

    def legal_actions_no_terminal(self, state: GyreState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def has_trilink(self, state: GyreState, player: int) -> bool:
        return self._has_trilink_cached(_player_tiles(state, player))

    def edge_contacts(self, state: GyreState, player: int) -> set[str]:
        return self._edge_contacts(_player_tiles(state, player))

    def pivot_routes(
        self,
        state: GyreState,
        anchor_square: int,
        start_direction: int,
        target_direction: int,
    ) -> tuple[str, ...]:
        return self._pivot_routes_cached(
            int(anchor_square),
            int(start_direction),
            int(target_direction),
            _occupied_bitboard(state),
        )

    def square_index(self, name: str) -> int:
        cleaned = name.strip().lower()
        if len(cleaned) != 2 or cleaned[0] not in FILE_LOOKUP or not cleaned[1].isdigit():
            raise ValueError(f"Invalid Gyre hex '{name}'")
        q = FILE_LOOKUP[cleaned[0]] - BOARD_RADIUS
        r = int(cleaned[1]) - 1 - BOARD_RADIUS
        if not _is_valid_axial(q, r):
            raise ValueError(f"Gyre hex '{name}' is outside the hex board")
        return _axial_to_square(q, r)

    def square_name(self, square: int) -> str:
        square = int(square)
        if square not in VALID_SET:
            raise ValueError(f"Invalid Gyre square index {square}")
        return _square_name(square)

    def axial_coords(self, square: int) -> tuple[int, int, int]:
        square = int(square)
        if square not in VALID_SET:
            raise ValueError(f"Invalid Gyre square index {square}")
        return _square_to_axial(square)

    def _legal_destination_set(self, state: GyreState) -> set[int]:
        destinations: set[int] = set()
        for action in self.legal_actions(state):
            action_type, payload = decode_action(action)
            if action_type == "deploy":
                from_square, direction = payload
                to_square = NEIGHBORS[from_square][direction]
            else:
                anchor_square, _, target_direction = payload
                to_square = NEIGHBORS[anchor_square][target_direction]
            if to_square is not None:
                destinations.add(to_square)
        return destinations

    def _write_squares(self, plane: np.ndarray, squares: tuple[int, ...]) -> None:
        for square in squares:
            row, column = self._observation_coords(square)
            plane[row, column] = 1.0

    def _write_tile_links(
        self,
        planes: np.ndarray,
        offset: int,
        tiles: tuple[tuple[int, int], ...],
    ) -> None:
        for a, b in tiles:
            direction = _direction_from_to(a, b)
            if direction is None:
                continue
            row, column = self._observation_coords(a)
            planes[offset + direction, row, column] = 1.0
            reverse = (direction + 3) % DIR_COUNT
            row, column = self._observation_coords(b)
            planes[offset + reverse, row, column] = 1.0

    def _observation_coords(self, square: int) -> tuple[int, int]:
        q, r, _ = _square_to_axial(square)
        return BOARD_RADIUS - r, q + BOARD_RADIUS

    def _tile_names(self, tile: tuple[int, int]) -> list[str]:
        return [self.square_name(square) for square in tile]

    def _action_payload(self, state: GyreState, action: int) -> dict[str, Any]:
        action_type, payload = decode_action(action)
        if action_type == "deploy":
            from_square, direction = payload
            to_square = NEIGHBORS[from_square][direction]
            return {
                "type": "deploy",
                "from": self.square_name(from_square),
                "to": self.square_name(to_square) if to_square is not None else None,
                "direction": DIRECTION_LABELS[direction],
            }
        anchor_square, start_direction, target_direction = payload
        start_square = NEIGHBORS[anchor_square][start_direction]
        target_square = NEIGHBORS[anchor_square][target_direction]
        return {
            "type": "pivot",
            "anchor": self.square_name(anchor_square),
            "from": self.square_name(start_square) if start_square is not None else None,
            "to": self.square_name(target_square) if target_square is not None else None,
            "start_direction": DIRECTION_LABELS[start_direction],
            "target_direction": DIRECTION_LABELS[target_direction],
            "routes": list(
                self.pivot_routes(state, anchor_square, start_direction, target_direction)
            ),
        }

    def _winning_player(self, state: GyreState) -> int | None:
        onyx = self.has_trilink(state, 0)
        alabaster = self.has_trilink(state, 1)
        if onyx and not alabaster:
            return 0
        if alabaster and not onyx:
            return 1
        if onyx and alabaster:
            return 1 - state.current_player
        return None

    def _pivot_route_label(
        self,
        state: GyreState,
        anchor_square: int,
        start_direction: int,
        target_direction: int,
    ) -> str:
        routes = self.pivot_routes(state, anchor_square, start_direction, target_direction)
        if not routes:
            return "blocked"
        return "/".join(routes)

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _legal_actions_cached(state: GyreState) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        player_tiles = _player_tiles(state, state.current_player)
        actions: list[int] = []

        if len(player_tiles) < MAX_TILES_PER_PLAYER:
            for from_square in VALID_SQUARES:
                if (occupied >> from_square) & 1:
                    continue
                for direction, to_square in enumerate(NEIGHBORS[from_square]):
                    if to_square is None or from_square > to_square:
                        continue
                    if (occupied >> to_square) & 1:
                        continue
                    actions.append(encode_deploy(from_square, direction))

        for anchor_square, start_square in GyreGame._oriented_player_tiles(player_tiles):
            start_direction = _direction_from_to(anchor_square, start_square)
            if start_direction is None:
                continue
            for target_direction in range(DIR_COUNT):
                if target_direction == start_direction:
                    continue
                target_square = NEIGHBORS[anchor_square][target_direction]
                if target_square is None:
                    continue
                if (occupied >> target_square) & 1:
                    continue
                routes = GyreGame._pivot_routes_cached(
                    anchor_square,
                    start_direction,
                    target_direction,
                    occupied,
                )
                if routes:
                    actions.append(encode_pivot(anchor_square, start_direction, target_direction))
        return tuple(actions)

    @staticmethod
    def _oriented_player_tiles(
        tiles: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, int], ...]:
        oriented: list[tuple[int, int]] = []
        for a, b in tiles:
            oriented.append((a, b))
            oriented.append((b, a))
        return tuple(oriented)

    @staticmethod
    @lru_cache(maxsize=1 << 16)
    def _pivot_routes_cached(
        anchor_square: int,
        start_direction: int,
        target_direction: int,
        occupied: int,
    ) -> tuple[str, ...]:
        if anchor_square not in VALID_SET or start_direction == target_direction:
            return ()
        start_square = NEIGHBORS[anchor_square][start_direction]
        target_square = NEIGHBORS[anchor_square][target_direction]
        if start_square is None or target_square is None:
            return ()
        if not ((occupied >> anchor_square) & 1) or not ((occupied >> start_square) & 1):
            return ()
        if (occupied >> target_square) & 1:
            return ()

        occupied_without_swing = occupied & ~(1 << start_square)
        routes: list[str] = []
        if GyreGame._path_clear(
            anchor_square,
            start_direction,
            target_direction,
            1,
            occupied_without_swing,
        ):
            routes.append("cw")
        if GyreGame._path_clear(
            anchor_square,
            start_direction,
            target_direction,
            -1,
            occupied_without_swing,
        ):
            routes.append("ccw")
        return tuple(routes)

    @staticmethod
    def _path_clear(
        anchor_square: int,
        start_direction: int,
        target_direction: int,
        step: int,
        occupied_without_swing: int,
    ) -> bool:
        direction = start_direction
        for _ in range(5):
            direction = (direction + step) % DIR_COUNT
            square = NEIGHBORS[anchor_square][direction]
            if square is None:
                return False
            if (occupied_without_swing >> square) & 1:
                return False
            if direction == target_direction:
                return True
        return False

    @staticmethod
    @lru_cache(maxsize=1 << 14)
    def _has_trilink_cached(tiles: tuple[tuple[int, int], ...]) -> bool:
        occupied = set(_tile_hexes(tiles))
        if not occupied:
            return False
        unvisited = set(occupied)
        while unvisited:
            stack = [unvisited.pop()]
            edge_mask = 0
            while stack:
                square = stack.pop()
                edge_mask |= _edge_mask(square)
                for neighbor in NEIGHBORS[square]:
                    if neighbor in unvisited:
                        unvisited.remove(neighbor)
                        stack.append(neighbor)
            if edge_mask.bit_count() >= 3:
                return True
        return False

    @staticmethod
    def _edge_contacts(tiles: tuple[tuple[int, int], ...]) -> set[str]:
        mask = 0
        for square in _tile_hexes(tiles):
            mask |= _edge_mask(square)
        return {EDGE_LABELS[index] for index in range(6) if (mask >> index) & 1}
