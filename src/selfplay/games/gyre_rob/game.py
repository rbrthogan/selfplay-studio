from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre.game import (
    BOARD_RADIUS,
    DIR_COUNT,
    MAX_TILES_PER_PLAYER,
    NEIGHBORS,
    PERIMETER_SQUARES,
    VALID_SQUARES,
    _axial_to_square,
    _bitboard,
    _direction_from_to,
    _is_valid_axial,
    _occupied_bitboard,
    _player_tiles,
    _square_to_axial,
    _tile_hexes,
    decode_action,
    encode_deploy,
    encode_pivot,
)

BLOCKED_CORNER_AXIALS = (
    (0, -BOARD_RADIUS),
    (BOARD_RADIUS, -BOARD_RADIUS),
    (BOARD_RADIUS, 0),
    (0, BOARD_RADIUS),
    (-BOARD_RADIUS, BOARD_RADIUS),
    (-BOARD_RADIUS, 0),
)
BLOCKED_CORNER_SQUARES = tuple(sorted(_axial_to_square(q, r) for q, r in BLOCKED_CORNER_AXIALS))
BLOCKED_CORNER_SET = frozenset(BLOCKED_CORNER_SQUARES)
BLOCKED_CORNER_BITBOARD = _bitboard(BLOCKED_CORNER_SQUARES)
PLAYABLE_SQUARES = tuple(square for square in VALID_SQUARES if square not in BLOCKED_CORNER_SET)
PLAYABLE_SET = frozenset(PLAYABLE_SQUARES)
PLAYABLE_PERIMETER_SQUARES = tuple(
    square for square in PERIMETER_SQUARES if square not in BLOCKED_CORNER_SET
)


class GyreRobGame(GyreGame):
    """Gyre with the six two-edge corner hexes blocked by permanent obstacles."""

    name = "gyre_rob"

    @property
    def replay_renderer(self) -> str:
        return "gyre"

    @property
    def valid_squares(self) -> tuple[int, ...]:
        return PLAYABLE_SQUARES

    @property
    def perimeter_squares(self) -> tuple[int, ...]:
        return PLAYABLE_PERIMETER_SQUARES

    @property
    def blocked_squares(self) -> tuple[int, ...]:
        return BLOCKED_CORNER_SQUARES

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["board_variant"] = "blocked_corners"
        metadata["board_variant_label"] = "Blocked Corners"
        metadata["blocked_squares"] = self._blocked_square_names()
        metadata["win_condition_detail"] = (
            "Normal Gyre Tri-Link scoring with all six two-edge corner hexes blocked."
        )
        return metadata

    def legal_actions_no_terminal(self, state: GyreState) -> list[int]:
        return list(self._legal_actions_cached(state))

    def pivot_routes(
        self,
        state: GyreState,
        anchor_square: int,
        start_direction: int,
        target_direction: int,
    ) -> tuple[str, ...]:
        return GyreGame._pivot_routes_cached(
            int(anchor_square),
            int(start_direction),
            int(target_direction),
            self._occupied_with_obstacles(state),
        )

    def encode_state(self, state: GyreState) -> np.ndarray:
        planes = super().encode_state(state)
        for square in self.blocked_squares:
            row, column = self._observation_coords(square)
            planes[2, row, column] = 0.0
        return planes

    def serialize_state(self, state: GyreState) -> dict[str, Any]:
        payload = super().serialize_state(state)
        payload["valid_squares"] = list(self.valid_squares)
        payload["perimeter_squares"] = list(self.perimeter_squares)
        payload["board_squares"] = list(VALID_SQUARES)
        payload["blocked_squares"] = list(self.blocked_squares)
        payload["blocked_square_names"] = self._blocked_square_names()
        return payload

    def render(self, state: GyreState) -> str:
        rows = [
            f"To move: {self.player_name(state.current_player)}",
            f"Onyx tiles: {len(state.onyx_tiles)}/10  "
            f"Alabaster tiles: {len(state.alabaster_tiles)}/10",
            f"Legal moves: {len(self.legal_actions(state))}",
            "Blocked corners: "
            + ", ".join(self.square_name(square).upper() for square in self.blocked_squares),
        ]
        if state.last_action is not None and state.last_from is not None:
            rows.append(f"Last move: {self.action_to_string(state, state.last_action)}")

        legal_destinations = self._legal_destination_set(state)
        onyx_hexes = set(_tile_hexes(state.onyx_tiles))
        alabaster_hexes = set(_tile_hexes(state.alabaster_tiles))
        rows.append("      " + "   ".join(self._files()))
        for r in range(BOARD_RADIUS, -BOARD_RADIUS - 1, -1):
            cells = []
            for q in range(-BOARD_RADIUS, BOARD_RADIUS + 1):
                if not _is_valid_axial(q, r):
                    cells.append("   ")
                    continue
                square = _axial_to_square(q, r)
                symbol = "."
                if square in BLOCKED_CORNER_SET:
                    symbol = "#"
                elif square in onyx_hexes:
                    symbol = "O" if square == state.last_to else "o"
                elif square in alabaster_hexes:
                    symbol = "A" if square == state.last_to else "a"
                elif square in legal_destinations:
                    symbol = "+"
                cells.append(f" {symbol} ")
            rows.append(f"{r + BOARD_RADIUS + 1:>2}  " + "|".join(cells))
        return "\n".join(rows)

    def neighbor(self, square: int, direction: int) -> int | None:
        return NEIGHBORS[int(square)][int(direction)]

    @staticmethod
    def _files() -> tuple[str, ...]:
        return tuple(chr(ord("a") + index) for index in range(BOARD_RADIUS * 2 + 1))

    def _blocked_square_names(self) -> list[str]:
        return sorted(self.square_name(square) for square in self.blocked_squares)

    @staticmethod
    def _occupied_with_obstacles(state: GyreState) -> int:
        return _occupied_bitboard(state) | BLOCKED_CORNER_BITBOARD

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _legal_actions_cached(state: GyreState) -> tuple[int, ...]:
        occupied = GyreRobGame._occupied_with_obstacles(state)
        player_tiles = _player_tiles(state, state.current_player)
        actions: list[int] = []

        if len(player_tiles) < MAX_TILES_PER_PLAYER:
            for from_square in PLAYABLE_SQUARES:
                if (occupied >> from_square) & 1:
                    continue
                for direction, to_square in enumerate(NEIGHBORS[from_square]):
                    if to_square is None or from_square > to_square:
                        continue
                    if to_square not in PLAYABLE_SET:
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
                if target_square is None or target_square not in PLAYABLE_SET:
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
            if to_square is not None and to_square in PLAYABLE_SET:
                destinations.add(to_square)
        return destinations

    def axial_coords(self, square: int) -> tuple[int, int, int]:
        square = int(square)
        if square not in PLAYABLE_SET and square not in BLOCKED_CORNER_SET:
            raise ValueError(f"Invalid Gyre Rob square index {square}")
        return _square_to_axial(square)
