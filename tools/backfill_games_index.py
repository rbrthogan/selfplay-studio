#!/usr/bin/env python3
"""Backfill games_index.jsonl for existing runs that don't have one.

Usage:
    python tools/backfill_games_index.py [runs_dir]

Defaults to ./runs if no argument is given.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from selfplay.dashboard.repository import _read_json, _resolve_game_iteration


def backfill_run(games_dir: Path) -> int:
    index_path = games_dir / "games_index.jsonl"
    if index_path.exists():
        return 0

    game_files = sorted(games_dir.glob("*.json"), key=lambda p: p.name)
    if not game_files:
        return 0

    records: list[str] = []
    for path in game_files:
        payload = _read_json(path)
        record = {
            "file": path.name,
            "category": payload.get("category"),
            "iteration": _resolve_game_iteration(path, payload),
            "game_index": payload.get("game_index"),
            "winner": payload.get("winner"),
            "truncated": payload.get("truncated"),
            "move_count": len(payload.get("moves", [])),
            "modified_at": path.stat().st_mtime,
        }
        records.append(json.dumps(record))

    index_path.write_text("\n".join(records) + "\n", encoding="utf-8")
    return len(records)


def main() -> None:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs")
    if not runs_dir.exists():
        print(f"Runs directory not found: {runs_dir}")
        sys.exit(1)

    total = 0
    for games_dir in sorted(runs_dir.rglob("games")):
        if not games_dir.is_dir():
            continue
        count = backfill_run(games_dir)
        if count:
            run_name = games_dir.parent.name
            print(f"  {run_name}: indexed {count} games")
            total += count

    print(f"Done. Indexed {total} games across all runs.")


if __name__ == "__main__":
    main()
