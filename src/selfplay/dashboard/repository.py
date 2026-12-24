from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from selfplay.games import create_game, registered_games

_ITERATION_PATTERN = re.compile(r"(?:^|_)iter_(\d+)", re.IGNORECASE)
_GCP_STATUS_OVERRIDE_NAME = ".gcp-status-override.json"
ARCADE_EXCLUDED_GAMES = {"continuum"}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _parse_iteration_tag(value: str | None) -> int | None:
    if not value:
        return None
    match = _ITERATION_PATTERN.search(value)
    if not match:
        return None
    return int(match.group(1))


def _resolve_game_iteration(path: Path, payload: dict[str, Any]) -> int | None:
    iteration = payload.get("iteration")
    if isinstance(iteration, int):
        return iteration
    if isinstance(iteration, float) and iteration.is_integer():
        return int(iteration)
    category_iteration = _parse_iteration_tag(str(payload.get("category") or ""))
    return category_iteration or _parse_iteration_tag(path.stem)


def _resolve_checkpoint_iteration(path: Path) -> int | None:
    if path.name == "bootstrap.pt":
        return 0
    return _parse_iteration_tag(path.stem)


def _normalize_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _copy_mapping(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return dict(value)
    return None


def _is_curriculum_manifest(manifest: dict[str, Any]) -> bool:
    return manifest.get("agent_family") == "alphazero_curriculum" or (
        "stages" in manifest and "recipe" in manifest
    )


def _is_excluded_run_path(relative_path: Path) -> bool:
    parts = relative_path.parts
    if not parts:
        return False
    if parts[0] == "benchmarks":
        return True
    return any(part.startswith(".") for part in parts)


def _resolve_manifest_path(base_dir: Path, value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = base_dir / path
        return path.resolve()
    if path.exists():
        return path.resolve()
    if base_dir.name in path.parts:
        base_index = path.parts.index(base_dir.name)
        localized = base_dir / Path(*path.parts[base_index + 1 :])
        if localized.exists():
            return localized.resolve()
    return path.resolve()


def _looks_like_run_dir(path: Path) -> bool:
    if (path / "run.json").exists():
        return True
    metrics_path = path / "metrics.jsonl"
    if metrics_path.exists() and metrics_path.stat().st_size > 0:
        return True
    if (path / "bootstrap.pt").exists():
        return True
    if any((path / "checkpoints").glob("*.pt")):
        return True
    return any(
        game_path.name != "games_index.jsonl" for game_path in (path / "games").glob("*.json")
    )


@dataclass(slots=True)
class CurriculumChunkRef:
    stage_index: int
    stage_tier: str
    stage_offset: int
    chunk_index: int
    run_dir: Path
    manifest: dict[str, Any]
    latest_iteration: int
    latest_evaluated_iteration: int


class RunRepository:
    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    def list_runs(self) -> list[dict[str, Any]]:
        runs = [self.load_run_summary(run_id) for run_id in self._discover_run_ids()]
        runs.sort(key=lambda run: run.get("created_at") or "", reverse=True)
        return runs

    def load_run_summary(self, run_id: str) -> dict[str, Any]:
        run_dir = self._resolve_run_id(run_id)
        manifest = self._load_manifest(run_dir)
        if _is_curriculum_manifest(manifest):
            return self._load_curriculum_run_summary(run_id, run_dir, manifest)
        metrics = _read_jsonl(run_dir / "metrics.jsonl")
        latest_by_stream: dict[str, dict[str, Any]] = {}
        for row in metrics:
            latest_by_stream[row["stream"]] = row

        checkpoints = sorted(
            (run_dir / "checkpoints").glob("*.pt"),
            key=lambda path: path.name,
        )
        games = sorted(
            (run_dir / "games").glob("*.json"),
            key=lambda path: path.name,
        )
        game_name = manifest.get("game", "unknown")

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "manifest": manifest,
            "run_kind": "standard",
            "created_at": manifest.get("created_at"),
            "status": manifest.get("status", "unknown"),
            "experiment_name": manifest.get("experiment_name", run_dir.name),
            "game": game_name,
            "game_metadata": self._game_metadata(game_name),
            "agent_family": manifest.get("agent_family", "unknown"),
            "device": manifest.get("device"),
            "latest_metrics": {
                stream: record["metrics"] for stream, record in latest_by_stream.items()
            },
            "checkpoint_files": [path.name for path in checkpoints],
            "checkpoints": self._list_checkpoint_records(run_dir, manifest),
            "game_count": len(games),
        }

    def load_run_detail(self, run_id: str) -> dict[str, Any]:
        run_dir = self._resolve_run_id(run_id)
        manifest = self._load_manifest(run_dir)
        if _is_curriculum_manifest(manifest):
            summary = self._load_curriculum_run_summary(run_id, run_dir, manifest)
            summary["metrics"] = self._stitch_curriculum_metrics(
                self._curriculum_chunks(run_dir, manifest),
                manifest,
            )
            return summary
        summary = self.load_run_summary(run_id)
        metrics = _read_jsonl(run_dir / "metrics.jsonl")
        summary["metrics"] = metrics
        return summary

    def list_games(
        self,
        run_id: str,
        limit: int = 0,
        offset: int = 0,
    ) -> dict[str, Any]:
        run_dir = self._resolve_run_id(run_id)
        manifest = self._load_manifest(run_dir)
        if _is_curriculum_manifest(manifest):
            records = self._load_curriculum_games(run_dir, manifest)
        else:
            records = self._load_games_from_index(run_dir)
            if records is None:
                records = self._load_games_from_files(run_dir)
        total = len(records)
        if offset:
            records = records[offset:]
        if limit:
            records = records[:limit]
        return {"games": records, "total": total}

    def _load_games_from_index(self, run_dir: Path) -> list[dict[str, Any]] | None:
        index_path = run_dir / "games" / "games_index.jsonl"
        if not index_path.exists():
            return None
        rows = _read_jsonl(index_path)
        rows.reverse()
        return rows

    def _load_games_from_files(self, run_dir: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        games_dir = run_dir / "games"
        if not games_dir.exists():
            return records
        for path in sorted(
            games_dir.glob("*.json"),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
            reverse=True,
        ):
            if path.name == "games_index.jsonl":
                continue
            payload = _read_json(path)
            records.append(
                {
                    "file": path.name,
                    "category": payload.get("category"),
                    "iteration": _resolve_game_iteration(path, payload),
                    "game_index": payload.get("game_index"),
                    "winner": payload.get("winner"),
                    "truncated": payload.get("truncated"),
                    "move_count": len(payload.get("moves", [])),
                    "modified_at": path.stat().st_mtime,
                }
            )
        return records

    def load_game(self, run_id: str, file_name: str) -> dict[str, Any]:
        run_dir = self._resolve_run_id(run_id)
        candidate_paths: list[Path] = []
        if "/" in file_name or "\\" in file_name:
            candidate_paths.append(run_dir / file_name)
        candidate_paths.append(run_dir / "games" / file_name)
        run_root = run_dir.resolve()
        for candidate in candidate_paths:
            resolved = candidate.resolve()
            if run_root not in resolved.parents and resolved != run_root:
                continue
            if resolved.exists():
                return _read_json(resolved)
        raise FileNotFoundError(f"Unknown game '{file_name}' for run '{run_id}'")

    def list_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        run_dir = self._resolve_run_id(run_id)
        manifest = self._load_manifest(run_dir)
        if _is_curriculum_manifest(manifest):
            return self._list_curriculum_checkpoint_records(run_dir, manifest)
        return self._list_checkpoint_records(run_dir, manifest)

    def list_arcade_games(self) -> list[dict[str, Any]]:
        arcade_bots_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
        discovered_games: set[str] = set()

        for run in self.list_runs():
            game_name = str(run.get("game") or "unknown")
            if game_name.strip().lower() in ARCADE_EXCLUDED_GAMES:
                continue
            discovered_games.add(game_name)
            checkpoint = self._featured_arcade_checkpoint(run.get("checkpoints") or [])
            if checkpoint is None:
                continue
            arcade_bots_by_game[game_name].append(
                {
                    "bot_id": f"{run['run_id']}::{checkpoint['relative_path']}",
                    "run_id": run["run_id"],
                    "run_kind": run.get("run_kind", "standard"),
                    "experiment_name": run.get("experiment_name", run["run_id"]),
                    "status": run.get("status", "unknown"),
                    "created_at": run.get("created_at"),
                    "agent_family": run.get("agent_family", "unknown"),
                    "checkpoint": checkpoint,
                }
            )

        catalog: list[dict[str, Any]] = []
        for game_name in sorted(
            (set(registered_games()) | discovered_games) - ARCADE_EXCLUDED_GAMES
        ):
            game_metadata = self._game_metadata(game_name)
            bots = sorted(
                arcade_bots_by_game.get(game_name, []),
                key=self._arcade_bot_sort_key,
            )
            catalog.append(
                {
                    "game": game_name,
                    "title": self._game_title(game_name),
                    "available": bool(bots),
                    "run_count": len({bot["run_id"] for bot in bots}),
                    "bot_count": len(bots),
                    "game_metadata": game_metadata,
                    "featured_bot": bots[0] if bots else None,
                    "bots": bots,
                }
            )
        catalog.sort(key=self._arcade_game_sort_key)
        return catalog

    def resolve_checkpoint_path(self, run_id: str, checkpoint_ref: str) -> Path:
        run_dir = self._resolve_run_id(run_id)
        candidate_paths: list[Path] = []
        if "/" in checkpoint_ref or "\\" in checkpoint_ref:
            candidate_paths.append(run_dir / checkpoint_ref)
        else:
            candidate_paths.append(run_dir / "checkpoints" / checkpoint_ref)
            candidate_paths.append(run_dir / checkpoint_ref)

        run_root = run_dir.resolve()
        for candidate in candidate_paths:
            resolved = candidate.resolve()
            if run_root not in resolved.parents and resolved != run_root:
                continue
            if resolved.exists():
                return resolved
        raise FileNotFoundError(f"Unknown checkpoint '{checkpoint_ref}' for run '{run_id}'")

    def _discover_run_ids(self) -> list[str]:
        if not self.root_dir.exists():
            return []

        manifest_dirs = {path.parent for path in self.root_dir.rglob("run.json")}
        metrics_dirs = {path.parent for path in self.root_dir.rglob("metrics.jsonl")}
        manifest_cache = {path: self._load_manifest(path) for path in manifest_dirs}
        curriculum_roots = {
            path for path, manifest in manifest_cache.items() if _is_curriculum_manifest(manifest)
        }

        run_dirs: list[Path] = []
        for path in sorted(manifest_dirs | metrics_dirs):
            relative_path = path.relative_to(self.root_dir)
            if _is_excluded_run_path(relative_path):
                continue
            if any(parent in curriculum_roots for parent in path.parents):
                continue
            if not _looks_like_run_dir(path):
                continue
            run_dirs.append(path)
        return [str(path.relative_to(self.root_dir)) for path in run_dirs]

    def _load_manifest(self, run_dir: Path) -> dict[str, Any]:
        manifest_path = run_dir / "run.json"
        if manifest_path.exists():
            manifest = _read_json(manifest_path)
        else:
            manifest = {
                "experiment_name": run_dir.name,
                "status": "legacy",
                "run_dir": str(run_dir),
            }
        override_path = run_dir / _GCP_STATUS_OVERRIDE_NAME
        if override_path.exists():
            manifest = {**manifest, **_read_json(override_path)}
        return manifest

    def _resolve_run_id(self, run_id: str) -> Path:
        path = (self.root_dir / run_id).resolve()
        root = self.root_dir.resolve()
        if root not in path.parents and path != root:
            raise ValueError(f"Run id '{run_id}' resolves outside of {root}")
        if not path.exists():
            raise FileNotFoundError(f"Unknown run '{run_id}'")
        return path

    def _list_checkpoint_records(
        self,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> list[dict[str, Any]]:
        latest_accepted = self._manifest_checkpoint_name(manifest, "latest_accepted_checkpoint")
        latest_candidate = self._manifest_checkpoint_name(manifest, "latest_candidate_checkpoint")
        latest_checkpoint = self._manifest_checkpoint_name(manifest, "latest_checkpoint")
        checkpoint_paths = list((run_dir / "checkpoints").glob("*.pt"))
        bootstrap_path = run_dir / "bootstrap.pt"
        if bootstrap_path.exists():
            checkpoint_paths.append(bootstrap_path)
        unique_paths = sorted(
            {path.resolve(): path for path in checkpoint_paths}.values(),
            key=self._checkpoint_sort_key,
        )
        return [
            {
                "file": path.name,
                "relative_path": str(path.relative_to(run_dir)),
                "iteration": _resolve_checkpoint_iteration(path),
                "global_iteration": _resolve_checkpoint_iteration(path),
                "is_bootstrap": path.name == "bootstrap.pt",
                "is_latest": path.name == latest_checkpoint,
                "is_latest_accepted": path.name == latest_accepted,
                "is_latest_candidate": path.name == latest_candidate,
                "is_active": path.name in {latest_checkpoint, latest_accepted},
                "modified_at": path.stat().st_mtime,
            }
            for path in unique_paths
        ]

    def _manifest_checkpoint_name(self, manifest: dict[str, Any], key: str) -> str | None:
        value = manifest.get(key)
        if not value:
            return None
        return Path(str(value)).name

    def _checkpoint_sort_key(self, path: Path) -> tuple[int, int, str]:
        iteration = _resolve_checkpoint_iteration(path)
        if iteration is None:
            return (1, 0, path.name.lower())
        return (0, -iteration, path.name.lower())

    def _featured_arcade_checkpoint(
        self,
        checkpoints: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not checkpoints:
            return None
        for field in ("is_active", "is_latest", "is_latest_accepted", "is_latest_candidate"):
            preferred = next(
                (checkpoint for checkpoint in checkpoints if checkpoint.get(field)), None
            )
            if preferred is not None:
                return preferred
        return checkpoints[0]

    def _arcade_bot_sort_key(self, bot: dict[str, Any]) -> tuple[int, int, int, int, float, str]:
        checkpoint = bot.get("checkpoint") or {}
        iteration = _normalize_int(
            checkpoint.get("global_iteration", checkpoint.get("iteration")),
        )
        modified_at = float(checkpoint.get("modified_at", 0.0) or 0.0)
        return (
            0 if bot.get("run_kind") == "published" else 1,
            0 if checkpoint.get("is_active") or checkpoint.get("is_latest") else 1,
            0 if iteration is not None else 1,
            -(iteration or 0),
            -modified_at,
            str(bot.get("run_id") or "").lower(),
        )

    def _arcade_game_sort_key(self, record: dict[str, Any]) -> tuple[int, int, float, str]:
        featured_bot = record.get("featured_bot") or {}
        checkpoint = featured_bot.get("checkpoint") or {}
        return (
            0 if record.get("available") else 1,
            -int(record.get("bot_count") or 0),
            -float(checkpoint.get("modified_at", 0.0) or 0.0),
            str(record.get("title") or record.get("game") or "").lower(),
        )

    def _game_title(self, game_name: str) -> str:
        overrides = {
            "connect4": "Connect 4",
            "go9x9": "Go 9x9",
            "gyre_rob": "Gyre Rob",
            "gyre_variant1": "Gyre Variant 1",
            "gyre_variant2": "Gyre Variant 2",
            "gyre_variant3": "Gyre Variant 3",
            "shadow_point": "Shadow-Point",
            "tictactoe": "Tic-Tac-Toe",
        }
        if game_name in overrides:
            return overrides[game_name]
        return game_name.replace("_", " ").title()

    def _game_metadata(self, game_name: str) -> dict[str, Any]:
        try:
            return create_game(game_name).metadata()
        except Exception:
            return {
                "name": game_name,
                "player_names": ["player 1", "player 2"],
                "default_human_player": 1,
                "default_human_side": "player 2",
                "replay_renderer": game_name,
            }

    def _curriculum_chunks(
        self,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> list[CurriculumChunkRef]:
        chunks: list[CurriculumChunkRef] = []
        stage_offset = 0
        seen_dirs: set[Path] = set()
        current_chunk = manifest.get("current_chunk") or {}
        current_run_dir = _resolve_manifest_path(run_dir, current_chunk.get("run_dir"))
        current_stage_index = _normalize_int(current_chunk.get("stage_index"))
        for stage_index, stage in enumerate(manifest.get("stages", [])):
            stage_tier = str(stage.get("tier") or f"stage-{stage_index + 1}")
            stage_chunks = stage.get("chunks") or []
            for default_chunk_index, chunk in enumerate(stage_chunks, start=1):
                child_run_dir = _resolve_manifest_path(run_dir, chunk.get("run_dir"))
                if child_run_dir is None or not child_run_dir.exists():
                    continue
                seen_dirs.add(child_run_dir)
                child_manifest = self._load_manifest(child_run_dir)
                chunk_index = _normalize_int(chunk.get("chunk_index")) or default_chunk_index
                latest_iteration = max(
                    _normalize_int(chunk.get("latest_iteration")) or 0,
                    _normalize_int(child_manifest.get("latest_iteration")) or 0,
                )
                latest_evaluated_iteration = max(
                    _normalize_int(chunk.get("latest_evaluated_iteration")) or 0,
                    _normalize_int(child_manifest.get("latest_evaluated_iteration")) or 0,
                )
                chunks.append(
                    CurriculumChunkRef(
                        stage_index=stage_index,
                        stage_tier=stage_tier,
                        stage_offset=stage_offset,
                        chunk_index=chunk_index,
                        run_dir=child_run_dir,
                        manifest=child_manifest,
                        latest_iteration=latest_iteration,
                        latest_evaluated_iteration=latest_evaluated_iteration,
                    )
                )
            if (
                current_stage_index == stage_index
                and current_run_dir is not None
                and current_run_dir.exists()
                and current_run_dir not in seen_dirs
            ):
                child_manifest = self._load_manifest(current_run_dir)
                chunk_index = _normalize_int(current_chunk.get("chunk_index")) or (
                    len(stage_chunks) + 1
                )
                latest_iteration = _normalize_int(child_manifest.get("latest_iteration")) or 0
                latest_evaluated_iteration = (
                    _normalize_int(child_manifest.get("latest_evaluated_iteration")) or 0
                )
                chunks.append(
                    CurriculumChunkRef(
                        stage_index=stage_index,
                        stage_tier=stage_tier,
                        stage_offset=stage_offset,
                        chunk_index=chunk_index,
                        run_dir=current_run_dir,
                        manifest=child_manifest,
                        latest_iteration=latest_iteration,
                        latest_evaluated_iteration=latest_evaluated_iteration,
                    )
                )
            stage_iterations = max(
                _normalize_int(stage.get("final_iteration")) or 0,
                max(
                    (
                        chunk.latest_iteration
                        for chunk in chunks
                        if chunk.stage_index == stage_index
                    ),
                    default=0,
                ),
            )
            stage_offset += stage_iterations
        return chunks

    def _curriculum_stage_markers(
        self,
        manifest: dict[str, Any],
        chunks: list[CurriculumChunkRef],
    ) -> list[dict[str, Any]]:
        markers: list[dict[str, Any]] = []
        stage_offset = 0
        for stage_index, stage in enumerate(manifest.get("stages", [])):
            stage_tier = str(stage.get("tier") or f"stage-{stage_index + 1}")
            stage_chunks = [chunk for chunk in chunks if chunk.stage_index == stage_index]
            stage_length = max(
                _normalize_int(stage.get("final_iteration")) or 0,
                max((chunk.latest_iteration for chunk in stage_chunks), default=0),
            )
            if stage_chunks or stage_length > 0:
                markers.append(
                    {
                        "stage_index": stage_index,
                        "tier": stage_tier,
                        "status": stage.get("status", "unknown"),
                        "chunk_count": len(stage_chunks),
                        "start_step": stage_offset + 1 if stage_length > 0 else stage_offset,
                        "end_step": stage_offset + stage_length,
                        "local_end_step": stage_length,
                        "wall_minutes": float(stage.get("wall_seconds", 0.0)) / 60.0,
                        "started_at": stage.get("started_at"),
                        "completed_at": stage.get("completed_at"),
                    }
                )
            stage_offset += stage_length
        return markers

    def _controller_match_metrics(
        self,
        match_payload: dict[str, Any] | None,
        *,
        prefix: str,
    ) -> dict[str, float]:
        if not isinstance(match_payload, dict):
            return {}
        raw_metrics = match_payload.get("metrics")
        if not isinstance(raw_metrics, dict):
            return {}
        metrics: dict[str, float] = {}
        for suffix in (
            "games",
            "wins",
            "draws",
            "losses",
            "decisive_games",
            "truncated_games",
            "win_rate",
            "draw_rate",
            "loss_rate",
            "decisive_rate",
            "truncated_rate",
            "avg_length",
        ):
            value = raw_metrics.get(f"lag_check_{suffix}")
            if isinstance(value, (int, float)):
                metrics[f"{prefix}_{suffix}"] = float(value)
        checkpoint_b = _copy_mapping(match_payload.get("checkpoint_b")) or {}
        reference_iteration = _normalize_int(checkpoint_b.get("iteration"))
        if reference_iteration is not None:
            metrics[f"{prefix}_reference_iteration"] = float(reference_iteration)
        return metrics

    def _controller_decision_chunk_index(
        self,
        stage_chunks: list[CurriculumChunkRef],
        *,
        iteration: int,
    ) -> int | None:
        exact = [chunk for chunk in stage_chunks if int(chunk.latest_iteration) == int(iteration)]
        if exact:
            return max(exact, key=lambda chunk: int(chunk.chunk_index)).chunk_index
        future = [chunk for chunk in stage_chunks if int(chunk.latest_iteration) >= int(iteration)]
        if future:
            return min(
                future,
                key=lambda chunk: (int(chunk.latest_iteration), int(chunk.chunk_index)),
            ).chunk_index
        past = [chunk for chunk in stage_chunks if int(chunk.latest_iteration) <= int(iteration)]
        if past:
            return max(
                past,
                key=lambda chunk: (int(chunk.latest_iteration), int(chunk.chunk_index)),
            ).chunk_index
        return None

    def _curriculum_controller_metric_rows(
        self,
        manifest: dict[str, Any],
        chunks: list[CurriculumChunkRef],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        stage_offsets = {int(chunk.stage_index): int(chunk.stage_offset) for chunk in chunks}
        chunks_by_stage: dict[int, list[CurriculumChunkRef]] = defaultdict(list)
        for chunk in chunks:
            chunks_by_stage[int(chunk.stage_index)].append(chunk)

        stages = list(manifest.get("stages") or [])
        for decision in manifest.get("decisions") or []:
            if not isinstance(decision, dict):
                continue
            stage_index = _normalize_int(decision.get("stage_index"))
            if stage_index is None or stage_index not in stage_offsets:
                continue
            stage = stages[stage_index] if 0 <= stage_index < len(stages) else {}
            stage_tier = str(
                stage.get("tier") or decision.get("tier") or f"stage-{stage_index + 1}"
            )
            short_lag = _normalize_int(decision.get("short_lag_iterations"))
            long_lag = _normalize_int(decision.get("long_lag_iterations"))
            short_match = _copy_mapping(decision.get("short_match"))
            long_match = _copy_mapping(decision.get("long_match"))
            current_iteration = None
            for match_payload in (short_match, long_match):
                checkpoint_a = _copy_mapping((match_payload or {}).get("checkpoint_a")) or {}
                current_iteration = _normalize_int(checkpoint_a.get("iteration"))
                if current_iteration is not None:
                    break
            if current_iteration is None:
                continue

            metrics: dict[str, float] = {}
            if short_lag is not None:
                metrics.update(
                    self._controller_match_metrics(
                        short_match,
                        prefix=f"vs_lag_{short_lag:03d}",
                    )
                )
            if long_lag is not None:
                metrics.update(
                    self._controller_match_metrics(
                        long_match,
                        prefix=f"vs_lag_{long_lag:03d}",
                    )
                )
            if not metrics:
                continue

            rows.append(
                {
                    "timestamp": decision.get("checked_at"),
                    "stream": "evaluation",
                    "step": stage_offsets[stage_index] + current_iteration,
                    "local_step": current_iteration,
                    "metrics": metrics,
                    "stage_index": stage_index,
                    "stage_tier": stage_tier,
                    "chunk_index": self._controller_decision_chunk_index(
                        chunks_by_stage.get(stage_index, []),
                        iteration=current_iteration,
                    ),
                    "chunk_run_dir": None,
                    "metric_source": "curriculum_controller",
                }
            )
        return rows

    def _merge_curriculum_metric_rows(
        self,
        incumbent: dict[str, Any],
        controller_row: dict[str, Any],
    ) -> dict[str, Any]:
        merged_metrics = dict(incumbent.get("metrics") or {})
        added = False
        for key, value in (controller_row.get("metrics") or {}).items():
            if key in merged_metrics:
                continue
            merged_metrics[key] = value
            added = True
        if not added:
            return incumbent
        merged = dict(incumbent)
        merged["metrics"] = merged_metrics
        return merged

    def _stitch_curriculum_metrics(
        self,
        chunks: list[CurriculumChunkRef],
        manifest: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        deduped_rows: dict[tuple[int, int | None, str], dict[str, Any]] = {}
        for chunk in chunks:
            for row in _read_jsonl(chunk.run_dir / "metrics.jsonl"):
                local_step = _normalize_int(row.get("step"))
                stitched = dict(row)
                stitched["local_step"] = local_step
                if local_step is not None:
                    stitched["step"] = chunk.stage_offset + local_step
                stitched["stage_index"] = chunk.stage_index
                stitched["stage_tier"] = chunk.stage_tier
                stitched["chunk_index"] = chunk.chunk_index
                stitched["chunk_run_dir"] = str(chunk.run_dir)
                dedupe_key = (
                    chunk.stage_index,
                    _normalize_int(stitched.get("step")),
                    str(stitched.get("stream") or ""),
                )
                existing = deduped_rows.get(dedupe_key)
                if existing is None or self._curriculum_metric_row_is_newer(stitched, existing):
                    deduped_rows[dedupe_key] = stitched
        if manifest is not None:
            for row in self._curriculum_controller_metric_rows(manifest, chunks):
                dedupe_key = (
                    int(row["stage_index"]),
                    _normalize_int(row.get("step")),
                    str(row.get("stream") or ""),
                )
                existing = deduped_rows.get(dedupe_key)
                if existing is None:
                    deduped_rows[dedupe_key] = row
                    continue
                deduped_rows[dedupe_key] = self._merge_curriculum_metric_rows(existing, row)
        rows = list(deduped_rows.values())
        rows.sort(
            key=lambda row: (
                _normalize_int(row.get("step")) or 0,
                str(row.get("stream") or ""),
                _normalize_int(row.get("stage_index")) or 0,
                _normalize_int(row.get("chunk_index")) or 0,
            )
        )
        return rows

    def _curriculum_metric_row_is_newer(
        self,
        candidate: dict[str, Any],
        incumbent: dict[str, Any],
    ) -> bool:
        candidate_chunk_index = _normalize_int(candidate.get("chunk_index")) or 0
        incumbent_chunk_index = _normalize_int(incumbent.get("chunk_index")) or 0
        if candidate_chunk_index != incumbent_chunk_index:
            return candidate_chunk_index > incumbent_chunk_index
        return str(candidate.get("timestamp") or "") >= str(incumbent.get("timestamp") or "")

    def _count_games(self, run_dir: Path) -> int:
        index_path = run_dir / "games" / "games_index.jsonl"
        if index_path.exists():
            return len(_read_jsonl(index_path))
        return len(
            [
                path
                for path in (run_dir / "games").glob("*.json")
                if path.name != "games_index.jsonl"
            ]
        )

    def _load_curriculum_games(
        self,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for chunk in self._curriculum_chunks(run_dir, manifest):
            chunk_records = self._load_games_from_index(chunk.run_dir)
            if chunk_records is None:
                chunk_records = self._load_games_from_files(chunk.run_dir)
            for record in chunk_records:
                relative_path = (
                    (chunk.run_dir / "games" / str(record["file"]))
                    .resolve()
                    .relative_to(run_dir.resolve())
                )
                local_iteration = _normalize_int(record.get("iteration"))
                records.append(
                    {
                        **record,
                        "file": str(relative_path),
                        "display_file": Path(str(record["file"])).name,
                        "local_iteration": local_iteration,
                        "iteration": (
                            None
                            if local_iteration is None
                            else chunk.stage_offset + local_iteration
                        ),
                        "stage_index": chunk.stage_index,
                        "stage_tier": chunk.stage_tier,
                        "chunk_index": chunk.chunk_index,
                    }
                )
        records.sort(
            key=lambda record: (
                -float(record.get("modified_at", 0.0)),
                str(record.get("file") or ""),
            )
        )
        return records

    def _list_curriculum_checkpoint_records(
        self,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> list[dict[str, Any]]:
        latest_checkpoint = _resolve_manifest_path(run_dir, manifest.get("latest_checkpoint"))
        by_path: dict[Path, dict[str, Any]] = {}

        def add_record(
            path: Path,
            *,
            chunk: CurriculumChunkRef,
            local_iteration: int | None,
            is_latest: bool = False,
        ) -> None:
            resolved = path.resolve()
            global_iteration = (
                None if local_iteration is None else chunk.stage_offset + int(local_iteration)
            )
            by_path[resolved] = {
                "file": path.name,
                "relative_path": str(resolved.relative_to(run_dir.resolve())),
                "iteration": local_iteration,
                "global_iteration": global_iteration,
                "is_bootstrap": path.name == "bootstrap.pt",
                "is_latest": is_latest,
                "is_latest_accepted": False,
                "is_latest_candidate": False,
                "is_active": is_latest,
                "modified_at": path.stat().st_mtime,
                "stage_index": chunk.stage_index,
                "stage_tier": chunk.stage_tier,
                "chunk_index": chunk.chunk_index,
            }

        for chunk in self._curriculum_chunks(run_dir, manifest):
            bootstrap_path = chunk.run_dir / "bootstrap.pt"
            if bootstrap_path.exists() and chunk.chunk_index == 1:
                add_record(bootstrap_path, chunk=chunk, local_iteration=0)
            for path in sorted((chunk.run_dir / "checkpoints").glob("*.pt")):
                add_record(
                    path,
                    chunk=chunk,
                    local_iteration=_resolve_checkpoint_iteration(path),
                )
            latest_path = _resolve_manifest_path(
                run_dir, chunk.manifest.get("latest_global_checkpoint")
            )
            if latest_path is None:
                latest_path = _resolve_manifest_path(
                    run_dir, chunk.manifest.get("latest_checkpoint")
                )
            if latest_path is None:
                latest_path = _resolve_manifest_path(run_dir, manifest.get("latest_checkpoint"))
            if latest_path is not None and latest_path.exists():
                add_record(
                    latest_path,
                    chunk=chunk,
                    local_iteration=chunk.latest_iteration,
                    is_latest=latest_checkpoint is not None
                    and latest_path.resolve() == latest_checkpoint,
                )

        return sorted(
            by_path.values(),
            key=lambda record: (
                1 if record["global_iteration"] is None else 0,
                0 if record.get("is_latest") else 1,
                -(record["global_iteration"] or 0),
                str(record["relative_path"]).lower(),
            ),
        )

    def _load_curriculum_run_summary(
        self,
        run_id: str,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> dict[str, Any]:
        chunks = self._curriculum_chunks(run_dir, manifest)
        metrics = self._stitch_curriculum_metrics(chunks, manifest)
        latest_by_stream: dict[str, dict[str, Any]] = {}
        for row in metrics:
            latest_by_stream[str(row.get("stream") or "")] = row
        checkpoints = self._list_curriculum_checkpoint_records(run_dir, manifest)
        game_name = manifest.get("game", "unknown")
        stage_markers = self._curriculum_stage_markers(manifest, chunks)
        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "manifest": manifest,
            "run_kind": "curriculum",
            "created_at": manifest.get("created_at"),
            "status": manifest.get("status", "unknown"),
            "experiment_name": manifest.get("experiment_name", run_dir.name),
            "game": game_name,
            "game_metadata": self._game_metadata(game_name),
            "agent_family": manifest.get("agent_family", "unknown"),
            "device": manifest.get("device") or manifest.get("recipe", {}).get("training_device"),
            "latest_metrics": {
                stream: record["metrics"] for stream, record in latest_by_stream.items()
            },
            "checkpoint_files": [record["relative_path"] for record in checkpoints],
            "checkpoints": checkpoints,
            "game_count": sum(self._count_games(chunk.run_dir) for chunk in chunks),
            "curriculum": self._curriculum_dashboard_state(manifest, stage_markers, chunks),
        }

    def _curriculum_dashboard_state(
        self,
        manifest: dict[str, Any],
        stage_markers: list[dict[str, Any]],
        chunks: list[CurriculumChunkRef],
    ) -> dict[str, Any]:
        current_stage_index = _normalize_int(manifest.get("current_stage_index")) or 0
        stages = list(manifest.get("stages") or [])
        current_stage = (
            stages[current_stage_index] if 0 <= current_stage_index < len(stages) else {}
        )
        current_chunk = _copy_mapping(manifest.get("current_chunk")) or {}
        latest_decision = (
            _copy_mapping((manifest.get("decisions") or [])[-1])
            if manifest.get("decisions")
            else None
        )
        recent_decisions = [
            _copy_mapping(decision) or {} for decision in (manifest.get("decisions") or [])[-5:]
        ]
        controller_state = _copy_mapping(manifest.get("controller_state"))
        current_stage_chunks = [
            chunk for chunk in chunks if int(chunk.stage_index) == int(current_stage_index)
        ]
        stage_chunk_iterations = [int(chunk.latest_iteration) for chunk in current_stage_chunks]
        stage_chunk_evaluated_iterations = [
            int(chunk.latest_evaluated_iteration) for chunk in current_stage_chunks
        ]
        stage_latest_iteration = max(
            _normalize_int(manifest.get("latest_iteration")) or 0,
            max(stage_chunk_iterations, default=0),
        )
        stage_latest_evaluated_iteration = max(
            _normalize_int(manifest.get("latest_evaluated_iteration")) or 0,
            max(stage_chunk_evaluated_iterations, default=0),
        )
        current_chunk_index = _normalize_int(current_chunk.get("chunk_index"))
        plateau_confirmations = _normalize_int(current_stage.get("consecutive_plateau_checks")) or 0
        plateau_confirmations_required = (
            _normalize_int(manifest.get("recipe", {}).get("plateau_confirmations_required")) or 0
        )
        if (
            latest_decision is not None
            and _normalize_int(latest_decision.get("consecutive_plateau_checks")) is not None
        ):
            plateau_confirmations = (
                _normalize_int(latest_decision.get("consecutive_plateau_checks")) or 0
            )

        return {
            "controller": manifest.get("recipe", {}).get("controller"),
            "current_stage_index": current_stage_index,
            "current_stage_tier": manifest.get("current_stage_tier"),
            "stage_tiers": list(manifest.get("stage_tiers") or []),
            "stage_markers": stage_markers,
            "stage_status": current_stage.get("status"),
            "stage_elapsed_minutes": float(current_stage.get("wall_seconds", 0.0)) / 60.0,
            "stage_latest_iteration": stage_latest_iteration,
            "stage_latest_evaluated_iteration": stage_latest_evaluated_iteration,
            "current_chunk_index": current_chunk_index,
            "current_chunk_started_at": current_chunk.get("started_at"),
            "controller_state": controller_state,
            "latest_decision": latest_decision,
            "recent_decisions": recent_decisions,
            "plateau_confirmations": plateau_confirmations,
            "plateau_confirmations_required": plateau_confirmations_required,
        }
