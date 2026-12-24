from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from selfplay.config.schema import ExperimentConfig
from selfplay.utils.publish import replace_shared


@dataclass(slots=True)
class ExperimentPaths:
    run_dir: Path
    manifest_path: Path
    metrics_path: Path
    events_path: Path
    games_dir: Path
    tensorboard_dir: Path
    run_checkpoint_dir: Path
    global_checkpoint_dir: Path


class ExperimentLogger:
    def __init__(self, config: ExperimentConfig) -> None:
        run_dir = Path(config.logging.root_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = Path(config.logging.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.paths = ExperimentPaths(
            run_dir=run_dir,
            manifest_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            events_path=run_dir / "events.jsonl",
            games_dir=run_dir / "games",
            tensorboard_dir=run_dir / "tensorboard",
            run_checkpoint_dir=run_dir / "checkpoints",
            global_checkpoint_dir=checkpoint_dir,
        )
        self.paths.games_dir.mkdir(parents=True, exist_ok=True)
        self.paths.run_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_file = self.paths.metrics_path.open("a", encoding="utf-8")
        self._events_file = self.paths.events_path.open("a", encoding="utf-8")
        self._writer = None
        if config.logging.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(self.paths.tensorboard_dir))
        self._flush_every = config.logging.flush_every
        self._pending_writes = 0
        self._closed = False

    def log_metrics(self, stream: str, step: int, metrics: dict[str, float]) -> None:
        if self._closed:
            raise RuntimeError("Cannot log metrics after logger is closed.")
        payload = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "stream": stream,
            "step": step,
            "metrics": metrics,
        }
        self._metrics_file.write(json.dumps(payload) + "\n")
        if self._writer is not None:
            for key, value in metrics.items():
                self._writer.add_scalar(f"{stream}/{key}", value, step)
        self._after_write(force_flush=True)

    def log_event(self, kind: str, payload: dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("Cannot log events after logger is closed.")
        record = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "kind": kind,
            "payload": payload,
        }
        self._events_file.write(json.dumps(record) + "\n")
        self._after_write(force_flush=True)

    def write_game_record(self, category: str, game_index: int, payload: dict[str, Any]) -> Path:
        path = self.paths.games_dir / f"{category}_{game_index:04d}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._append_game_index(path, category, game_index, payload)
        return path

    def _append_game_index(
        self,
        path: Path,
        category: str,
        game_index: int,
        payload: dict[str, Any],
    ) -> None:
        from selfplay.dashboard.repository import _resolve_game_iteration

        record = {
            "file": path.name,
            "category": payload.get("category", category),
            "iteration": _resolve_game_iteration(path, payload),
            "game_index": payload.get("game_index", game_index),
            "winner": payload.get("winner"),
            "truncated": payload.get("truncated"),
            "move_count": len(payload.get("moves", [])),
            "modified_at": path.stat().st_mtime,
        }
        index_path = self.paths.games_dir / "games_index.jsonl"
        with index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def checkpoint_path(self, name: str) -> Path:
        return self.paths.run_checkpoint_dir / name

    def write_manifest(self, payload: dict[str, Any]) -> None:
        # A forced stop must leave the previous checkpoint pointer readable.
        target = self.paths.manifest_path
        temp = target.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        replace_shared(temp, target)

    def update_manifest(self, **updates: Any) -> None:
        manifest: dict[str, Any] = {}
        if self.paths.manifest_path.exists():
            manifest = json.loads(self.paths.manifest_path.read_text(encoding="utf-8"))
        manifest.update(updates)
        self.write_manifest(manifest)

    def close(self) -> None:
        if self._closed:
            return
        self._flush()
        self._metrics_file.close()
        self._events_file.close()
        if self._writer is not None:
            self._writer.close()
        self._closed = True

    def _after_write(self, force_flush: bool = False) -> None:
        if self._closed:
            return
        self._pending_writes += 1
        if force_flush or self._pending_writes >= self._flush_every:
            self._flush()

    def _flush(self) -> None:
        if self._closed:
            return
        self._metrics_file.flush()
        self._events_file.flush()
        if self._writer is not None:
            self._writer.flush()
        self._pending_writes = 0
