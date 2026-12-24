from __future__ import annotations

from typing import Any

from selfplay.games.gyre import GyreGame, GyreState


class GyreVariant2Game(GyreGame):
    """Gyre where a Tri-Link only scores when completed by a pivot."""

    name = "gyre_variant2"

    @property
    def replay_renderer(self) -> str:
        return "gyre"

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata["win_condition"] = "kinetic_trilink"
        metadata["win_condition_label"] = "Kinetic Tri-Link"
        metadata["win_condition_detail"] = (
            "A connected group must touch three edges after that player's pivot move."
        )
        return metadata

    def has_trilink(self, state: GyreState, player: int) -> bool:
        if state.last_action_type != "pivot":
            return False
        if int(player) != 1 - int(state.current_player):
            return False
        return GyreGame._has_trilink_cached(tuple(self._player_tiles_for_rule(state, player)))

    @staticmethod
    def _player_tiles_for_rule(
        state: GyreState,
        player: int,
    ) -> tuple[tuple[int, int], ...]:
        return state.onyx_tiles if int(player) == 0 else state.alabaster_tiles
