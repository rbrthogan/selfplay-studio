from __future__ import annotations

from typing import Any

from selfplay.games.gyre import GyreGame, GyreState
from selfplay.games.gyre.game import _normalize_tile, _normalize_tiles


class GyreVariant3Game(GyreGame):
    """Gyre where the scoring pivot must create the Tri-Link."""

    name = "gyre_variant3"

    @property
    def replay_renderer(self) -> str:
        return "gyre"

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["win_condition"] = "created_kinetic_trilink"
        metadata["win_condition_label"] = "Created Kinetic Tri-Link"
        metadata["win_condition_detail"] = (
            "A connected group must first touch three edges because of the last pivot."
        )
        return metadata

    def has_trilink(self, state: GyreState, player: int) -> bool:
        if state.last_action_type != "pivot":
            return False
        if int(player) != 1 - int(state.current_player):
            return False

        player_tiles = self._player_tiles_for_rule(state, player)
        if not GyreGame._has_trilink_cached(player_tiles):
            return False

        previous_tiles = self._player_tiles_before_last_pivot(state, player_tiles)
        if previous_tiles is None:
            return False
        return not GyreGame._has_trilink_cached(previous_tiles)

    @staticmethod
    def _player_tiles_for_rule(
        state: GyreState,
        player: int,
    ) -> tuple[tuple[int, int], ...]:
        return state.onyx_tiles if int(player) == 0 else state.alabaster_tiles

    @staticmethod
    def _player_tiles_before_last_pivot(
        state: GyreState,
        player_tiles: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, int], ...] | None:
        if state.last_anchor is None or state.last_from is None or state.last_to is None:
            return None

        after_tile = _normalize_tile(int(state.last_anchor), int(state.last_to))
        before_tile = _normalize_tile(int(state.last_anchor), int(state.last_from))
        restored_tiles = list(player_tiles)
        try:
            restored_tiles.remove(after_tile)
        except ValueError:
            return None
        restored_tiles.append(before_tile)
        return _normalize_tiles(tuple(restored_tiles))
