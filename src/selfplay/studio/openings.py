"""First decisions from a bounded sample of Studio's training replays."""

from __future__ import annotations

import json
import os
import stat
from bisect import insort
from contextlib import ExitStack
from itertools import chain, pairwise
from pathlib import Path

from selfplay.config.tiers import TIER_ORDER

_LIMIT = 128
_FILE_BYTES = 1024**2
_TOTAL_BYTES = 16 * _FILE_BYTES


def _integer(value, low=0, high=2**31 - 1):
    if type(value) is not int or not low <= value <= high:
        raise ValueError
    return value


def _identity(data, number, curriculum):
    if data["stage"] != "Training" or _integer(data.get("sample", number), 1) != number:
        raise ValueError
    tier = data.get("tier")
    if (tier is not None and tier not in TIER_ORDER) or (tier is None and curriculum):
        raise ValueError
    game = data["game"]
    if game is None:
        # A continuous actor cannot know the learner's eventual global game ID.
        # Its slot-local game_index restarts across chunks and cannot substitute.
        if tier is None or "sample" not in data:
            raise ValueError
        return None, tier, _integer(data["chunk"], 1), _integer(data["game_index"])
    return _integer(game, 1), tier, None, None


def _order(items):
    """Prioritize both ends and each side of promotions even under the byte cap."""
    last = len(items) - 1
    if last < 0:
        return
    anchors = {0, last}
    for i in range(1, last + 1):
        if items[i][1][1] != items[i - 1][1][1]:
            anchors.update((i - 1, i))
        if len(anchors) > _LIMIT // 2:
            anchors = {0, last}
            break
    chosen = sorted(anchors)
    yield 0
    if last:
        yield last
    yield from chosen[1:-1]
    # Extra slots let a missing/corrupt file give way to a nearby recording.
    while len(chosen) < min(len(items), 2 * _LIMIT):
        left, right = max(pairwise(chosen), key=lambda p: p[1] - p[0])
        mid = (left + right) // 2
        insort(chosen, mid)
        yield mid


def _layout(frame, game):
    board = frame["board"]
    if not isinstance(board, list) or not 1 <= len(board) <= 19:
        raise ValueError
    rows, cols = len(board), len(board[0])
    if not 1 <= cols <= 19 or any(not isinstance(row, list) or len(row) != cols for row in board):
        raise ValueError
    for row in board:
        for cell in row:
            _integer(cell, -1, 3)
    if game == "designed":
        if frame.get("action_layout") == "columns" and frame.get("board_layout") is None:
            return rows, cols, "columns"
        if frame.get("action_layout") != "cells" or rows * cols < 2:
            raise ValueError
        if frame.get("board_layout") == "rings" and rows <= 5 and 4 <= cols <= 16:
            return rows, cols, "rings"
        if frame.get("board_layout") is None:
            return rows, cols, "cells"
    elif frame.get("board_layout") is None:
        if game == "connect4" and (rows, cols) == (6, 7):
            return rows, cols, "columns"
        if game == "tictactoe" and (rows, cols) == (3, 3):
            return rows, cols, "cells"
    raise ValueError


def _opening(data, game):
    if "done" in data and type(data["done"]) is not bool:
        raise ValueError
    frames = data["frames"]
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError
    initial, move = frames[:2]
    rows, cols, layout = _layout(initial, game)
    if _layout(move, game) != (rows, cols, layout) or _integer(move.get("turn", 1)) != 1:
        raise ValueError
    spaces = cols if layout == "columns" else rows * cols
    player = _integer(move["player"], 0, 1)
    action = _integer(move["action_id"], 0, spaces - 1)
    if game != "designed":
        target = (rows - 1, action) if layout == "columns" else divmod(action, cols)
        if player or any(
            initial["board"][r][c] != 0 or move["board"][r][c] != int((r, c) == target)
            for r in range(rows)
            for c in range(cols)
        ):
            raise ValueError
    total = _integer(move["total_visits"], 1)
    played = _integer(move["visits"], 1, total)
    entries = move["candidates"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= 5:
        raise ValueError
    counts = {}
    last = total
    for item in entries:
        choice = _integer(item["id"], 0, spaces - 1)
        if choice in counts:
            raise ValueError
        counts[choice] = last = _integer(item["visits"], 1, last)
    # The five highest counts can omit the sampled action. Never count it twice
    # or distribute the residual among the unrecorded actions.
    known = counts.copy()
    if known.setdefault(action, played) != played:
        raise ValueError
    if game == "designed" and layout != "columns":
        missing = {i for i, cell in enumerate(chain.from_iterable(initial["board"])) if cell == 3}
        if missing.intersection(known):
            raise ValueError
        spaces -= len(missing)
    remaining = total - sum(known.values())
    if action not in counts and (len(counts) != 5 or played > last):
        raise ValueError
    if not 0 <= remaining <= (spaces - len(known)) * last or (remaining and len(counts) < 5):
        raise ValueError
    return dict(
        rows=rows,
        cols=cols,
        layout=layout,
        player=player,
        action_id=action,
        visits=played,
        total_visits=total,
        candidates=[dict(id=k, visits=v) for k, v in counts.items()],
    )


def _reparse(info):
    return bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _directory(folder, stack):
    fd = None
    if os.name == "posix":
        # Pin the path through the lifetime of the reads. Reject linked parents too.
        for part in folder.absolute().parts:
            fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            stack.callback(os.close, fd)
    elif any(p.is_symlink() or _reparse(p.lstat()) for p in (folder, *folder.parents)):
        raise ValueError
    return fd


def training_openings(folder: Path, run: dict) -> list[dict]:
    """Return only geometry, public recording IDs and first-move visit counts."""
    game, samples = run.get("game"), run.get("samples")
    if (
        game not in ("connect4", "tictactoe", "designed")
        or not isinstance(samples, list)
        or run.get("retest_of")
        or run.get("retest")
    ):
        return []
    curriculum = bool(run.get("curriculum"))
    items = []
    for number, item in enumerate(samples, 1):
        try:
            items.append((number, _identity(item, number, curriculum)))
        except (KeyError, TypeError, ValueError):
            continue
    if not items:
        return []
    results = []
    remaining = _TOTAL_BYTES
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with ExitStack() as stack:
        try:
            folder_fd = _directory(folder, stack)
        except (OSError, ValueError):
            return []
        for i in _order(items):
            number, ident = items[i]
            name = f"replay-{number}.json"
            target = name if folder_fd is not None else folder / name
            try:
                info = os.stat(target, dir_fd=folder_fd, follow_symlinks=False)
                if (
                    _reparse(info)
                    or not stat.S_ISREG(info.st_mode)
                    or not 0 < info.st_size <= min(remaining, _FILE_BYTES)
                ):
                    continue
                remaining -= info.st_size
                fd = os.open(target, flags, dir_fd=folder_fd)
                with os.fdopen(fd, "rb", buffering=0) as stream:
                    opened = os.fstat(fd)
                    if (
                        not os.path.samestat(info, opened)
                        or opened.st_size != info.st_size
                        or not stat.S_ISREG(opened.st_mode)
                    ):
                        continue
                    data = json.loads(stream.read(info.st_size))
                if _identity(data, number, curriculum) != ident:
                    continue
                opening = _opening(data, game)
                results.append(dict(sample=number, game=ident[0], tier=ident[1], **opening))
            except (OSError, KeyError, TypeError, ValueError, RecursionError):
                continue
            if len(results) >= _LIMIT or remaining == 0:
                break
    return sorted(results, key=lambda row: row["sample"])
