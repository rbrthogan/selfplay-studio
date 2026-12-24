from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from selfplay.checkpoint_store import PUBLISHED_CHECKPOINTS_DIR
from selfplay.dashboard.play import DashboardPlayService
from selfplay.dashboard.repository import RunRepository, _is_curriculum_manifest
from selfplay.games import registered_games

BOT_ID_SEPARATOR = "::"
ARCADE_EXCLUDED_GAMES = {"continuum"}


@dataclass(slots=True, frozen=True)
class ResolvedBot:
    game: str
    run_id: str | None
    checkpoint_relative_path: str
    checkpoint_path: Path | None
    bot: dict[str, Any]


class PlayCatalogService:
    def __init__(self, repository: RunRepository) -> None:
        self.repository = repository

    def list_games(self) -> list[dict[str, Any]]:
        return self._scan_catalog()

    def list_bots(self, game_name: str) -> dict[str, Any]:
        record = self._get_game_record(game_name)
        return {
            "game": record["game"],
            "title": record["title"],
            "available": record["available"],
            "bot_count": record["bot_count"],
            "game_metadata": record["game_metadata"],
            "featured_bot": record["featured_bot"],
            "bots": record["bots"],
        }

    def resolve_bot(self, game_name: str, bot_id: str) -> ResolvedBot:
        record = self._get_game_record(game_name)
        for bot in record["bots"]:
            checkpoint_path = bot.get("checkpoint_path")
            if checkpoint_path and bot["bot_id"] == bot_id:
                return ResolvedBot(
                    game=record["game"],
                    run_id=None,
                    checkpoint_relative_path=str(bot["checkpoint"]["relative_path"]),
                    checkpoint_path=Path(str(checkpoint_path)).resolve(),
                    bot=bot,
                )
            if bot["bot_id"] == bot_id:
                run_id, checkpoint_relative_path = self._split_bot_id(bot_id)
                return ResolvedBot(
                    game=record["game"],
                    run_id=run_id,
                    checkpoint_relative_path=checkpoint_relative_path,
                    checkpoint_path=None,
                    bot=bot,
                )
        raise FileNotFoundError(f"Unknown bot '{bot_id}' for game '{game_name}'")

    def _get_game_record(self, game_name: str) -> dict[str, Any]:
        normalized = game_name.strip().lower()
        for record in self._scan_catalog():
            if str(record["game"]).lower() == normalized:
                return record
        raise FileNotFoundError(f"Unknown game '{game_name}'")

    def _scan_catalog(self) -> list[dict[str, Any]]:
        bots_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
        discovered_games: set[str] = set()

        for run_id in self.repository._discover_run_ids():
            run_dir = self.repository._resolve_run_id(run_id)
            manifest = self.repository._load_manifest(run_dir)
            game_name = str(manifest.get("game") or "unknown").strip().lower()
            if not game_name:
                game_name = "unknown"
            if game_name in ARCADE_EXCLUDED_GAMES:
                continue
            discovered_games.add(game_name)
            checkpoint = self.repository._featured_arcade_checkpoint(
                self._list_run_checkpoints(run_dir, manifest),
            )
            if checkpoint is None:
                continue
            bots_by_game[game_name].append(
                self._build_bot_record(
                    game_name=game_name,
                    run_id=run_id,
                    manifest=manifest,
                    checkpoint=checkpoint,
                )
            )

        for bot in self._discover_loose_checkpoint_bots():
            discovered_games.add(str(bot["game"]))
            bots_by_game[str(bot["game"])].append(bot)

        catalog: list[dict[str, Any]] = []
        for game_name in sorted(
            (set(registered_games()) | discovered_games) - ARCADE_EXCLUDED_GAMES
        ):
            bots = sorted(
                bots_by_game.get(game_name, []),
                key=self.repository._arcade_bot_sort_key,
            )
            game_metadata = self.repository._game_metadata(game_name)
            catalog.append(
                {
                    "game": game_name,
                    "title": self.repository._game_title(game_name),
                    "available": bool(bots),
                    "run_count": len({bot["run_id"] for bot in bots}),
                    "bot_count": len(bots),
                    "game_metadata": game_metadata,
                    "featured_bot": bots[0] if bots else None,
                    "featured_bot_id": bots[0]["bot_id"] if bots else None,
                    "bots": bots,
                }
            )
        catalog.sort(key=self.repository._arcade_game_sort_key)
        return catalog

    def _discover_loose_checkpoint_bots(self) -> list[dict[str, Any]]:
        checkpoints_root = self.repository.root_dir.parent / PUBLISHED_CHECKPOINTS_DIR
        if not checkpoints_root.exists():
            return []

        bots: list[dict[str, Any]] = []
        for checkpoint_path in sorted(checkpoints_root.rglob("*.pt")):
            try:
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            except Exception:
                continue

            config = payload.get("config") or {}
            if not isinstance(config, dict):
                continue

            game_name = str(config.get("game") or "").strip().lower()
            if not game_name or game_name in ARCADE_EXCLUDED_GAMES:
                continue

            relative_path = checkpoint_path.relative_to(self.repository.root_dir.parent)
            iteration = payload.get("iteration")
            normalized_iteration = (
                int(iteration)
                if isinstance(iteration, int)
                else int(iteration)
                if isinstance(iteration, float) and iteration.is_integer()
                else None
            )
            checkpoint_record = {
                "file": checkpoint_path.name,
                "relative_path": str(relative_path),
                "iteration": normalized_iteration,
                "is_latest": checkpoint_path.name == "latest.pt",
                "is_active": checkpoint_path.name == "latest.pt",
                "modified_at": checkpoint_path.stat().st_mtime,
            }
            run_id = self._loose_run_id(relative_path)
            experiment_name = str(config.get("experiment_name") or checkpoint_path.parent.name)
            bots.append(
                {
                    "bot_id": self._bot_id(run_id, str(relative_path)),
                    "game": game_name,
                    "run_id": run_id,
                    "run_kind": "published",
                    "experiment_name": experiment_name,
                    "status": "checkpoint",
                    "created_at": None,
                    "agent_family": "checkpoint",
                    "checkpoint": checkpoint_record,
                    "checkpoint_path": str(checkpoint_path.resolve()),
                    "label": self._bot_label(
                        run_id=run_id,
                        experiment_name=experiment_name,
                        checkpoint=checkpoint_record,
                    ),
                    "caption": self._bot_caption(checkpoint_record),
                    "compute": "server",
                }
            )

        return bots

    def _list_run_checkpoints(
        self,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if _is_curriculum_manifest(manifest):
            return self.repository._list_curriculum_checkpoint_records(run_dir, manifest)
        return self.repository._list_checkpoint_records(run_dir, manifest)

    def _build_bot_record(
        self,
        *,
        game_name: str,
        run_id: str,
        manifest: dict[str, Any],
        checkpoint: dict[str, Any],
    ) -> dict[str, Any]:
        checkpoint_record = dict(checkpoint)
        return {
            "bot_id": self._bot_id(run_id, str(checkpoint_record["relative_path"])),
            "game": game_name,
            "run_id": run_id,
            "run_kind": "curriculum" if _is_curriculum_manifest(manifest) else "standard",
            "experiment_name": manifest.get("experiment_name", run_id),
            "status": manifest.get("status", "unknown"),
            "created_at": manifest.get("created_at"),
            "agent_family": manifest.get("agent_family", "unknown"),
            "checkpoint": checkpoint_record,
            "label": self._bot_label(
                run_id=run_id,
                experiment_name=str(manifest.get("experiment_name") or run_id),
                checkpoint=checkpoint_record,
            ),
            "caption": self._bot_caption(checkpoint_record),
            "compute": "server",
        }

    def _bot_id(self, run_id: str, checkpoint_relative_path: str) -> str:
        return f"{run_id}{BOT_ID_SEPARATOR}{checkpoint_relative_path}"

    def _split_bot_id(self, bot_id: str) -> tuple[str, str]:
        try:
            return bot_id.split(BOT_ID_SEPARATOR, maxsplit=1)
        except ValueError as exc:
            raise FileNotFoundError(f"Invalid bot id '{bot_id}'") from exc

    def _loose_run_id(self, relative_path: Path) -> str:
        return f"checkpoint@{str(relative_path).replace('/', '__')}"

    def _bot_label(
        self,
        *,
        run_id: str,
        experiment_name: str,
        checkpoint: dict[str, Any],
    ) -> str:
        parts = [experiment_name or run_id]
        stage_tier = checkpoint.get("stage_tier")
        if stage_tier:
            parts.append(str(stage_tier))
        global_iteration = checkpoint.get("global_iteration")
        local_iteration = checkpoint.get("iteration")
        if isinstance(global_iteration, int):
            parts.append(f"global {global_iteration}")
        elif isinstance(local_iteration, int):
            parts.append(f"iter {local_iteration}")
        else:
            parts.append(str(checkpoint.get("file") or "checkpoint"))
        return " · ".join(parts)

    def _bot_caption(self, checkpoint: dict[str, Any]) -> str:
        parts = ["Server-backed search"]
        if isinstance(checkpoint.get("global_iteration"), int):
            parts.append(f"step {int(checkpoint['global_iteration'])}")
        elif isinstance(checkpoint.get("iteration"), int):
            parts.append(f"iter {int(checkpoint['iteration'])}")
        stage_tier = checkpoint.get("stage_tier")
        if stage_tier:
            parts.append(str(stage_tier))
        return " / ".join(parts)


class StandalonePlayService:
    def __init__(self, repository: RunRepository) -> None:
        self.catalog = PlayCatalogService(repository)
        self.sessions = DashboardPlayService(repository)

    def list_games(self) -> list[dict[str, Any]]:
        return self.catalog.list_games()

    def list_bots(self, game_name: str) -> dict[str, Any]:
        return self.catalog.list_bots(game_name)

    def create_session(
        self,
        *,
        game_name: str,
        bot_id: str,
        human_player: str | None,
    ) -> dict[str, Any]:
        resolved = self.catalog.resolve_bot(game_name, bot_id)
        if resolved.checkpoint_path is not None:
            payload = self.sessions.create_session_from_checkpoint_path(
                resolved.checkpoint_path,
                human_player,
                run_id=str(resolved.bot.get("run_id") or resolved.checkpoint_path.parent.name),
                checkpoint_relative_path=resolved.checkpoint_relative_path,
                checkpoint_label=str(resolved.bot.get("label") or resolved.checkpoint_path.name),
            )
        else:
            payload = self.sessions.create_session(
                str(resolved.run_id),
                resolved.checkpoint_relative_path,
                human_player,
            )
        payload["selected_bot_id"] = bot_id
        payload["selected_bot"] = resolved.bot
        return payload

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self.sessions.get_session(session_id)

    def apply_move(self, session_id: str, action: int) -> dict[str, Any]:
        return self.sessions.apply_human_move(session_id, action)

    def reset_session(self, session_id: str) -> dict[str, Any]:
        return self.sessions.reset_session(session_id)
