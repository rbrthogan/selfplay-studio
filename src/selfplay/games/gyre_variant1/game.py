from __future__ import annotations

from functools import lru_cache
from typing import Any

from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre.game import NEIGHBORS, _edge_mask, _tile_hexes

WIDE_TRI_LINK_MASKS = (
    (1 << 0) | (1 << 2) | (1 << 4),  # q+, r+, s+
    (1 << 1) | (1 << 3) | (1 << 5),  # q-, r-, s-
)


def _has_wide_tri_link(mask: int) -> bool:
    return any((mask & target) == target for target in WIDE_TRI_LINK_MASKS)


class GyreVariant1Game(GyreGame):
    """Gyre with a wider Tri-Link requirement to prevent corner-rush wins."""

    name = "gyre_variant1"

    @property
    def replay_renderer(self) -> str:
        return "gyre"

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["win_condition"] = "wide_trilink"
        metadata["win_condition_label"] = "Wide Tri-Link"
        return metadata

    def has_wide_trilink(self, state: GyreState, player: int) -> bool:
        return self.has_trilink(state, player)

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
            if _has_wide_tri_link(edge_mask):
                return True
        return False
