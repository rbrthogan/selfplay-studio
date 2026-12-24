from __future__ import annotations

from functools import lru_cache
from typing import Any

from selfplay.games.gyre import GyreState
from selfplay.games.gyre.game import (
    DIR_COUNT,
    MAX_TILES_PER_PLAYER,
    NEIGHBORS,
    PERIMETER_SQUARES,
    VALID_SET,
    VALID_SQUARES,
    _direction_from_to,
    _occupied_bitboard,
    _player_tiles,
    encode_deploy,
    encode_pivot,
)
from selfplay.games.gyre_variant3.game import GyreVariant3Game

# Inland squares are those in VALID_SET that are not in PERIMETER_SQUARES
INLAND_SQUARES = VALID_SET - set(PERIMETER_SQUARES)


class GyreVariant4Game(GyreVariant3Game):
    """Gyre with kinetic scoring and inland-only deployments."""

    name = "gyre_variant4"

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["win_condition"] = "kinetic_inland"
        metadata["win_condition_label"] = "Kinetic Tri-Link + Inland Deployments"
        metadata["win_condition_detail"] = (
            "Connected group must first touch three edges because of a pivot. "
            "Tiles can only be deployed in the inland hexes (radius <= 3)."
        )
        return metadata

    def legal_actions_no_terminal(self, state: GyreState) -> list[int]:
        return list(self._legal_actions_cached_v4(state))

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _legal_actions_cached_v4(state: GyreState) -> tuple[int, ...]:
        occupied = _occupied_bitboard(state)
        player_tiles = _player_tiles(state, state.current_player)
        actions: list[int] = []

        if len(player_tiles) < MAX_TILES_PER_PLAYER:
            for from_square in VALID_SQUARES:
                # Deploy source must be inland
                if from_square not in INLAND_SQUARES:
                    continue
                if (occupied >> from_square) & 1:
                    continue
                for direction, to_square in enumerate(NEIGHBORS[from_square]):
                    if to_square is None or from_square > to_square:
                        continue
                    # Deploy target must be inland
                    if to_square not in INLAND_SQUARES:
                        continue
                    if (occupied >> to_square) & 1:
                        continue
                    actions.append(encode_deploy(from_square, direction))

        # Pivots are exactly the same as in the base game:
        for anchor_square, start_square in GyreVariant4Game._oriented_player_tiles(player_tiles):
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
                routes = GyreVariant4Game._pivot_routes_cached(
                    anchor_square,
                    start_direction,
                    target_direction,
                    occupied,
                )
                if routes:
                    actions.append(encode_pivot(anchor_square, start_direction, target_direction))
        return tuple(actions)
