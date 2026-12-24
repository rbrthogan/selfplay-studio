from __future__ import annotations

import importlib
import sys
from pathlib import Path

from selfplay.games import registry


def test_create_game_refreshes_stale_registry_cache_for_new_package(
    tmp_path: Path,
    monkeypatch,
) -> None:
    registry._game_factories.cache_clear()
    assert "latebound" not in registry.registered_games()

    package_dir = tmp_path / "latebound"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text(
        """
from __future__ import annotations

from typing import Any

import numpy as np

from selfplay.core.game import Game


class LateboundGame(Game[int]):
    name = "latebound"

    @property
    def action_size(self) -> int:
        return 1

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (1,)

    def initial_state(self) -> int:
        return 0

    def current_player(self, state: int) -> int:
        return state

    def legal_actions(self, state: int) -> list[int]:
        return [0]

    def next_state(self, state: int, action: int) -> int:
        return 1 - state

    def is_terminal(self, state: int) -> bool:
        return False

    def terminal_value(self, state: int, player: int) -> float:
        return 0.0

    def encode_state(self, state: int) -> np.ndarray:
        return np.zeros(self.observation_shape, dtype=np.float32)

    def render(self, state: int) -> str:
        return str(state)

    def action_to_string(self, state: int, action: int) -> str:
        return str(action)

    def parse_action(self, state: int, action_text: str) -> int:
        return int(action_text)

    def serialize_state(self, state: int) -> dict[str, Any]:
        return {"state": state}

    def deserialize_state(self, payload: dict[str, Any]) -> int:
        return int(payload["state"])
""",
        encoding="utf-8",
    )

    import selfplay.games as games_package

    monkeypatch.setattr(games_package, "__path__", [*games_package.__path__, str(tmp_path)])
    importlib.invalidate_caches()

    try:
        game = registry.create_game("latebound")
        assert game.name == "latebound"
        assert "latebound" in registry.registered_games()
    finally:
        registry._game_factories.cache_clear()
        sys.modules.pop("selfplay.games.latebound", None)
