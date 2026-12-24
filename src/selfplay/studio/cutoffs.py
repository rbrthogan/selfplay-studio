"""Show how a saved game's score responds to a different decisiveness cutoff.

No search, network weights, user rules or training slot are needed. Both
normalizing references stay at their recorded values. This is a diagnostic,
never a score override.
"""

from __future__ import annotations

import json
import math
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from selfplay.bushnell.metrics import DECISIVE_THRESHOLD, aggregate_metrics, effective_lengths_at
from selfplay.studio import evaluations
from selfplay.studio.jobs import load
from selfplay.studio.reporting import _scale, _usable

_LIMIT = 64 * 1024**2
_LEVELS = np.arange(50, 101) / 100
_SLOT = threading.BoundedSemaphore(1)


class Cutoffs:
    """Accumulate whole-game contributions, including repeated sampled lines."""

    def __init__(self) -> None:
        self.games = 0
        self.length = np.zeros(len(_LEVELS), dtype=np.int64)
        self.decisive = np.zeros_like(self.length)
        self.volume = np.zeros_like(_LEVELS)
        self.tension = np.zeros_like(_LEVELS)

    def add(self, turns, entropy, stakes):
        lengths = effective_lengths_at(turns, _LEVELS)
        self.games += 1
        self.length += lengths
        self.decisive += lengths == 0
        self.volume += lengths * entropy
        self.tension += lengths * stakes

    def summary(self, saved: dict) -> list[dict]:
        n = self.games
        if not n or n != saved["games"]:
            raise ValueError("Incomplete evaluation")
        ref = saved.get("reference")
        scaled = isinstance(ref, dict) and _usable(ref)
        rows = []
        for i, level in enumerate(_LEVELS):
            x = float(self.volume[i] / n)
            y = float(self.tension[i] / n)
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Invalid axes")
            row = dict(
                cutoff=float(level),
                turns=float(self.length[i] / n),
                decisive=int(self.decisive[i]),
                volume=x,
                tension=y,
                index=_scale(x, y, ref)["bushnell_index"] if scaled else None,
            )
            if level == saved.get("decisive_threshold", DECISIVE_THRESHOLD):
                for key, name in [
                    ("turns", "Mean_Effective_Game_Length"),
                    ("volume", "Mean_Effective_Decision_Volume"),
                    ("tension", "Mean_Tension"),
                    ("index", "bushnell_index"),
                    ("decisive", "decisive_from_start"),
                ]:
                    if saved.get(name) is not None and (
                        row[key] is None
                        or not math.isclose(saved[name], row[key], rel_tol=1e-9, abs_tol=1e-10)
                    ):
                        raise ValueError("Game log and saved result disagree")
            rows.append(row)
        return rows


def _stamp(path: Path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a complete local evaluation")
    return evaluations._stamp(path)


def _version(log: Path, summary: Path):
    index = log.with_name("evaluations.json")
    stamp = _stamp(index) if index.is_file() and not index.is_symlink() else None
    return _stamp(log), _stamp(summary), stamp


@lru_cache(maxsize=12)
def _read(log: Path, summary: Path, version: tuple) -> list[dict]:
    saved = load(summary)
    if not 1 <= saved["games"] <= 10000:
        raise ValueError("Missing or invalid number of games")
    # A changed Q can move a different cutoff while leaving the saved score
    # untouched. Reuse the replay index's digest check where one is available.
    if version[2] is not None:
        index = evaluations._read_index(log, version[0], version[2])
        if "sha256" in index and len(index["games"]) != saved["games"]:
            raise ValueError("Incomplete evaluation index")
    result = Cutoffs()

    def games():
        with log.open("rb") as file:
            for i, line in enumerate(file):
                row = json.loads(line)
                if (
                    i >= saved["games"]
                    or row["game_index"] != i
                    or len(row["turns"]) != row["move_count"]
                ):
                    raise ValueError("Malformed game record")
                yield row

    aggregate_metrics(games(), on_turns=result.add)
    if _version(log, summary) != version:
        raise ValueError("Evaluation changed")
    return result.summary(saved)


def cutoff_profile(log: Path, summary: Path) -> list[dict]:
    version = _version(log, summary)
    if version[0][0] > _LIMIT or version[1][0] > 4 * 1024**2:
        raise ValueError("Evaluation too large")
    if not _SLOT.acquire(blocking=False):
        raise BlockingIOError("Another cutoff calculation is running")
    try:
        return _read(log, summary, version)
    finally:
        _SLOT.release()
