from __future__ import annotations

import importlib
import inspect
import pkgutil
from functools import lru_cache

from selfplay.config.schema import ExperimentConfig
from selfplay.core.game import Game


def configured_game(config: ExperimentConfig) -> Game:
    """Reconstruct the exact game in an actor or from a portable checkpoint."""
    if config.game == "designed" and config.rules_js:
        from selfplay.studio.rules import DesignedGame

        game = DesignedGame(config.rules_js)
    else:
        game = create_game(config.game)
    if config.self_play.search_input_mode != "standard":
        from selfplay.search.inputs import configure_inputs

        configure_inputs(game, config.self_play.search_input_mode)
    return game


@lru_cache(maxsize=1)
def _game_factories() -> dict[str, type[Game]]:
    package = importlib.import_module("selfplay.games")
    factories: dict[str, type[Game]] = {}
    package_name = package.__name__
    for module_info in pkgutil.iter_modules(package.__path__):
        if not module_info.ispkg or module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{package_name}.{module_info.name}")
        game_classes = [
            obj
            for _, obj in inspect.getmembers(module, inspect.isclass)
            if issubclass(obj, Game)
            and obj is not Game
            and obj.__module__.startswith(f"{package_name}.{module_info.name}")
        ]
        if len(game_classes) != 1:
            raise RuntimeError(
                "Expected exactly one Game subclass in "
                f"{module.__name__}, found {len(game_classes)}"
            )
        game_class = game_classes[0]
        if not getattr(game_class, "name", ""):
            raise RuntimeError(f"Game class {game_class.__name__} must define a non-empty name")
        if game_class.name in factories:
            raise RuntimeError(f"Duplicate game name '{game_class.name}' discovered")
        factories[game_class.name] = game_class
    return factories


def registered_games() -> tuple[str, ...]:
    return tuple(sorted(_game_factories()))


def create_game(name: str) -> Game:
    try:
        return _game_factories()[name]()
    except KeyError as exc:
        _game_factories.cache_clear()
        try:
            return _game_factories()[name]()
        except KeyError:
            raise KeyError(f"Unknown game '{name}'. Available games: {registered_games()}") from exc
