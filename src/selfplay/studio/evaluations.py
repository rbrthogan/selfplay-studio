"""Index final evaluation games for the interactive Bushnell plot.

The JSONL file is the source of truth. A point has a byte offset for random access
and the exact raw coordinates used by the aggregate, before normalization.
Serving a game never evaluates user-authored rules or loads a Torch checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from selfplay.bushnell.metrics import (
    aggregate_metrics,
    bushnell_turns,
    effective_game_length,
    turn_stakes_for_record,
)
from selfplay.games import create_game
from selfplay.studio.design import FENCED
from selfplay.studio.jobs import load
from selfplay.studio.replay import frame
from selfplay.studio.rules import DesignedGame
from selfplay.studio.runtime import MAX_SOURCE

# Older Studio versions only captured a few boards per evaluation. Deterministic
# built-ins can also be replayed from the raw actions recorded at that time.
RECONSTRUCT = {
    "canopy",
    "gobblet",
    "connect4",
    "go9x9",
    "othello",
    "tictactoe",
    "checkers",
    "chess",
}


def _bundled_rules(log: Path) -> str | None:
    """Reconstruct a legacy example only from a byte-matched packaged template."""
    file = log.with_name("rules.js")
    if file.is_symlink() or not file.is_file() or file.stat().st_size > MAX_SOURCE:
        return None
    expected = file.read_bytes()
    for template in Path(__file__).with_name("examples").glob("*.md"):
        blocks = FENCED.findall(template.read_text(encoding="utf-8"))
        if len(blocks) != 1:
            continue
        source = blocks[0]
        if source.encode() == expected:
            return source
        # Only run the bundled source. Accept exact Lanterns builds without
        # the layout hint, and the two versions preceding winningCells.
        if template.name == "lanterns-offline.md":
            legacy = source.removesuffix('spec.actionLayout = "cells";\n')
            if legacy.encode() == expected or hashlib.sha256(expected).hexdigest() in {
                "6b16f77bb700179c3ebb8a965374becfca08a0f0d2674608fac77acd72b5804b",
                "b4d03e2b41e9fc113caa8bf391ce3b778e6a4115b83e5cc05d8e051082180781",
            }:
                return source
    return None


def append_record(row, handle, digest) -> int:
    """Hash and store exactly the same bytes, including the final LF."""
    offset = handle.tell()
    # Board arrays and visit vectors dominate large reports. Omit whitespace
    # between tokens while retaining every value, label and indexed offset.
    data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    handle.write(data)
    handle.flush()
    digest.update(data)
    return offset


def point(row, offset, volume, tension, effective):
    return {
        "game": int(row["game_index"]) + 1,
        "volume": volume,
        "tension": tension,
        "turns": row["turn_count"],
        "effective_turns": effective,
        "moves": row["move_count"],
        "winner": row["winner"],
        "truncated": row["truncated"],
        "available": bool(row.get("positions")) or row["game"] in RECONSTRUCT,
        "offset": offset,
    }


def _stamp(path: Path) -> tuple:
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino


@lru_cache(maxsize=12)
def _log_sha256(log: Path, version: tuple) -> str:
    digest = hashlib.sha256()
    with log.open("rb") as handle:
        while chunk := handle.read(1024**2):
            digest.update(chunk)
    if _stamp(log) != version:
        raise ValueError("The evaluation log changed.")
    return digest.hexdigest()


def _read_index(log: Path, version: tuple, index_stamp: tuple) -> dict:
    path = log.with_name("evaluations.json")
    invalid = "The saved evaluation index is incomplete."
    if index_stamp[0] > 4 * 1024**2:  # Same limit as the offline report.
        raise ValueError(invalid)
    try:
        index = load(path)
    except (RecursionError, ValueError) as exc:
        raise ValueError(invalid) from exc
    if (
        _stamp(path) != index_stamp
        or not isinstance(index, dict)
        or type(index.get("bytes")) is not int
        or not isinstance(index.get("games"), list)
        or not index["games"]
        or not all(isinstance(item, dict) for item in index["games"])
    ):
        raise ValueError(invalid)
    if "sha256" in index:
        expected = index["sha256"]
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(invalid)
        if index["bytes"] != version[0] or expected != _log_sha256(log, version):
            raise ValueError("The evaluation log no longer matches its saved index.")
        previous = -1
        for number, item in enumerate(index["games"], 1):
            offset = item.get("offset")
            if (
                type(item.get("game")) is not int
                or item["game"] != number
                or type(offset) is not int
                or not previous < offset < version[0]
                or (number == 1 and offset != 0)
            ):
                raise ValueError(invalid)
            previous = offset
    return index


@lru_cache(maxsize=12)
def _load_index(log: Path, version: tuple, index_stamp: tuple | None) -> list:
    size = version[0]
    if index_stamp:
        index = _read_index(log, version, index_stamp)
        if index["bytes"] == size:
            points = index["games"]
            # Keep opening large old archives cheap. For smaller ones recover
            # the real cutoffs once, without rewriting the historical index.
            if points and "effective_turns" not in points[0] and size <= 64 * 1024**2:
                with log.open("rb") as handle:
                    for item, line in zip(points, handle, strict=True):
                        row = json.loads(line)
                        if row["game_index"] + 1 != item["game"]:
                            raise ValueError("The evaluation log changed.")
                        item["effective_turns"] = int(effective_game_length(bushnell_turns(row)))
            return points
    # Preserve old runs on disk. Stream their logs only when the chart is opened.
    result = []
    bundled = _bundled_rules(log)
    with log.open("rb") as handle:
        offset = 0
        for line in handle:
            row = json.loads(line)
            metrics = aggregate_metrics([row])
            item = point(
                row,
                offset,
                metrics["Mean_Effective_Decision_Volume"],
                metrics["Mean_Tension"],
                int(metrics["Mean_Effective_Game_Length"]),
            )
            if bundled and row["game"] == "designed":
                item["available"] = True
            result.append(item)
            offset += len(line)
    return result


def index_for(log: Path):
    index = log.with_name("evaluations.json")
    stamp = _stamp(index) if index.is_file() and not index.is_symlink() else None
    return _load_index(log, _stamp(log), stamp)


def _positions(row, log: Path | None = None):
    if row.get("positions"):
        return row["positions"]
    if row["game"] in RECONSTRUCT:
        game = create_game(row["game"])
    elif row["game"] == "designed" and log and (source := _bundled_rules(log)):
        game = DesignedGame(source)
    else:
        raise ValueError("This evaluation predates complete replays.")
    state = game.seeded_initial_state(row.get("game_seed", 7))
    positions = [frame(game, state)]
    for turn in row["turns"]:
        action = int(turn["action"])
        if row["game"] == "checkers" and state.repetition_history and game.is_terminal(state):
            # Archived games could legally continue past the third occurrence.
            state = replace(state, repetition_history=())
        if row["game"] == "go9x9" and state.ko_square == action and action in turn["legal_actions"]:
            # Some pre-position logs allowed an immediate recapture. Replay the
            # recorded history without changing the present-day game or score.
            state = replace(state, ko_square=None)
        state = game.next_state(state, action)
        positions.append(frame(game, state))
    return positions


class LineError(ValueError):
    """A displayable explanation when the lines cannot be shown."""


_LINE_LIMIT = 64 * 1024**2
# Count a repeated game once in storage, but bound the total work of walking
# every game in seed order, including duplicates and the initial positions.
MAX_STORED_FRAMES = 64_000
MAX_REPLAY_FRAMES = 2 * MAX_STORED_FRAMES
_TOO_LARGE = "This evaluation is too large to explore here. Export the game records instead."
_CHANGED = "The evaluation changed. Try again."


def move_lines(log: Path, *, digest=None) -> list:
    """One move list per recorded game, retaining repeated sequences in log order."""
    invalid = "The saved move sequences are incomplete."
    if log.stat().st_size > _LINE_LIMIT:
        raise LineError(_TOO_LARGE)
    lines = []
    unique = {}
    count = stored = 0
    with log.open("rb") as handle:
        for i, line in enumerate(handle):
            if digest is not None:
                digest.update(line)
            row = json.loads(line)
            turns = row["turns"]
            if row["game_index"] != i or row["move_count"] != len(turns):
                raise LineError(invalid)
            count += 1 + len(turns)
            if count > MAX_REPLAY_FRAMES:
                raise LineError(_TOO_LARGE)
            moves = []
            for t in turns:
                action, label, player = t["action"], t["action_label"], t["player"]
                if (
                    type(action) is not int
                    or not 0 <= action < 2**31
                    or type(player) is not int
                    or player not in (0, 1)
                    or not isinstance(label, str)
                ):
                    raise LineError(invalid)
                moves.append((action, label[:80], player))
            key = tuple(moves)
            if key not in unique:
                stored += 1 + len(moves)
                if stored > MAX_STORED_FRAMES:
                    raise LineError(_TOO_LARGE)
                unique[key] = moves
            lines.append(unique[key])
    return lines


@lru_cache(maxsize=2)
def _encoded_lines(log: Path, expected: bytes) -> bytes:
    # Only retain the compact public moves. Check that the parser saw exactly
    # what the cache key describes, even if the file changed between reads.
    digest = hashlib.sha256()
    moves = move_lines(log, digest=digest)
    if digest.digest() != expected:
        raise LineError(_CHANGED)
    return json.dumps(moves, ensure_ascii=False, separators=(",", ":")).encode()


def line_payload(log: Path) -> bytes:
    """Check the log on every open, skipping JSON parsing for repeated visits."""
    version = _stamp(log)
    if version[0] > _LINE_LIMIT:
        raise LineError(_TOO_LARGE)
    digest = hashlib.sha256()
    with log.open("rb") as handle:
        while chunk := handle.read(1024**2):
            digest.update(chunk)
            if handle.tell() > _LINE_LIMIT:
                raise LineError(_TOO_LARGE)
    payload = _encoded_lines(log, digest.digest())
    if _stamp(log) != version:
        raise LineError(_CHANGED)
    return payload


def evaluation_row(log: Path, number: int):
    points = index_for(log)
    if not 1 <= number <= len(points):
        raise IndexError(number)
    with log.open("rb") as handle:
        handle.seek(points[number - 1]["offset"])
        row = json.loads(handle.readline())
    if row["game_index"] + 1 != number:
        raise ValueError("The evaluation log changed.")
    return row


def replay_for(log: Path, number: int):
    return replay_record(log, number, evaluation_row(log, number))


_MAX_CHOICES = 64
MAX_DISTRIBUTION_ROWS = 524_288  # Enough for all 500 maximum-length Orrery games.


def valid_distribution(rows, frame):
    """Only share complete numeric choices consistent with the public replay."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_CHOICES:
        return False
    counts = {}
    for entry in rows:
        if not isinstance(entry, list) or len(entry) != 3:
            return False
        action, visits, value = entry
        if (
            type(action) is not int
            or not 0 <= action < 2**31
            or action in counts
            or type(visits) is not int
            or not 0 <= visits < 2**31
        ):
            return False
        if visits:
            if type(value) not in (int, float) or not abs(value) <= 1 + 1e-5:
                return False
        elif value is not None:
            return False
        counts[action] = visits
    # Sorting is stable. A tie at fifth place must select the same action.
    top = sorted(rows, key=lambda row: row[1], reverse=True)[:5]
    return (
        all(type(frame.get(k)) is int for k in ("action_id", "visits", "total_visits"))
        and counts.get(frame["action_id"]) == frame["visits"]
        and sum(counts.values()) == frame["total_visits"] < 2**31
        and (frame["visits"] > 0 or frame["total_visits"] == 0)
        and frame.get("candidates") == [{"id": a, "visits": n, "value": q} for a, n, q in top if n]
    )


def replay_record(log: Path, number: int, row, *, choice_budget=MAX_DISTRIBUTION_ROWS):
    """Build the same viewer frames for a seek or a sequential report export."""
    if int(row["game_index"]) + 1 != number:
        raise ValueError("The evaluation log changed.")
    # Only the aligned search arrays can supply choices, never a saved board hint.
    frames = [p.copy() for p in _positions(row, log)]
    for p in frames:
        p.pop("distribution", None)
    # Use the same complete search distributions and real turns as the report.
    # The five displayed candidates alone cannot reproduce a turn's stakes.
    stakes = {t["real_turn_index"]: turn_stakes_for_record(t) for t in bushnell_turns(row)}
    for position, turn in zip(frames[1:], row["turns"], strict=True):
        actions = turn["legal_actions"]
        visits = turn["mcts_visits"]
        best = sorted(range(len(actions)), key=visits.__getitem__, reverse=True)[:5]
        position.update(
            action=turn["action_label"],
            action_id=turn["action"],
            player=turn["player"],
            turn=turn["real_turn_index"] + 1,
            turn_stakes=stakes[turn["real_turn_index"]],
            value=turn["value"],
            visits=visits[actions.index(turn["action"])],
            total_visits=sum(visits),
            candidates=[
                {"id": actions[i], "visits": visits[i], "value": turn["q_values"][i]}
                for i in best
                if visits[i]
            ],
        )
        values = turn.get("q_values")
        if isinstance(values, list) and len(actions) == len(visits) == len(values) <= min(
            _MAX_CHOICES, choice_budget
        ):
            rows = [
                [a, n, q if n else None] for a, n, q in zip(actions, visits, values, strict=True)
            ]
            if valid_distribution(rows, position):
                position["distribution"] = rows
                choice_budget -= len(rows)
    frames[-1]["outcome"] = None if row["truncated"] else row["value_for_player_zero"]
    return {"game": number, "stage": "Evaluation", "done": True, "frames": frames}
