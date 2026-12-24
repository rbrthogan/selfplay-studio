"""Training loss and model changes share one cumulative optimizer-step axis."""

from __future__ import annotations

import json
import math
import threading
from array import array
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from selfplay.config.tiers import TIER_SPECS

SEARCH_BACKENDS = ("Metal Winograd FP32", "Metal hybrid FP32", "Metal FP16", "MPSGraph", "PyTorch")


def _count(value):
    return type(value) in (int, float) and 0 <= value < 2**53 and value == int(value)


def search_backend_counts(counts, games):
    """Keep only public backend names and valid numbers of finished games."""
    if not isinstance(counts, dict) or not _count(games):
        return {}
    result = {}
    for name in SEARCH_BACKENDS:
        n = counts.get(name, 0)
        if not _count(n):
            return {}
        if n:
            result[name] = int(n)
    return result if sum(result.values()) <= games else {}


def _finished_games(line):
    """Optional self-play counters precede their training and timing records."""
    try:
        entry = json.loads(line)
        m = entry["metrics"]
        if entry["stream"] == "self_play":
            counts = {
                name: m.get("games_finished_" + name.lower().replace(" ", "_"), 0)
                for name in SEARCH_BACKENDS
            }
            return entry["step"], m["games"], search_backend_counts(counts, m["games"])
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def start_scale(data: dict, tier: str, channels: int, blocks: int) -> None:
    """A new chunk or a resume on the same network is not a promotion."""
    scales = data.setdefault("scales", [])
    if not scales or scales[-1]["tier"] != tier:
        scales.append(
            dict(tier=tier, after_step=data["training_steps"], channels=channels, blocks=blocks)
        )


def record_loss(data: dict, value: float) -> None:
    losses = data["losses"]
    steps = data.setdefault("loss_steps", [])
    losses.append(value)
    steps.append(data["training_steps"])
    if len(losses) <= 600:
        return
    # Keep both extremes in each interval and the samples on either side of
    # promotions. Repeatedly halving just the oldest samples erases early tiers.
    boundaries = {item["after_step"] for item in data.get("scales", [])}
    keep = {0, len(steps) - 1}
    buckets: dict[int, list[int]] = {}
    for i, step in enumerate(steps):
        if step in boundaries:
            keep.update((i, min(i + 1, len(steps) - 1)))
        buckets.setdefault(step * 192 // max(1, steps[-1]), []).append(i)
    for indices in buckets.values():
        keep.add(min(indices, key=losses.__getitem__))
        keep.add(max(reversed(indices), key=losses.__getitem__))
    ordered = sorted(keep)
    data["loss_steps"] = [steps[i] for i in ordered]
    data["losses"] = [losses[i] for i in ordered]


@lru_cache(maxsize=256)
def _completed_steps(path: Path, chunks: int) -> int:
    """Read each already closed tier just once for runs predating scale markers."""
    total = 0
    for number in range(1, chunks + 1):
        with (path / f"chunk_{number:03d}" / "metrics.jsonl").open(encoding="utf-8") as source:
            for line in source:
                event = json.loads(line)
                if event["stream"] == "timing":
                    total += int(event["metrics"]["training_steps_executed"])
    return total


def restore_scales(path: Path, data: dict) -> None:
    """Backfill exact boundaries from closed chunks without modifying a running worker."""
    if data.get("scales") or not data.get("tier") or not data.get("curriculum_id"):
        return
    history = {"training_steps": 0}
    try:
        folder = (path / "curriculum" / data["curriculum_id"] / "stages").resolve()
        if not folder.is_relative_to(path.resolve()):
            return
        for stage in data["stages"]:
            tier = stage["tier"]
            spec = TIER_SPECS[tier]
            start_scale(history, tier, spec.channels, spec.residual_blocks)
            if tier == data["tier"]:
                if history["training_steps"] <= data["training_steps"]:
                    data["scales"] = history["scales"]
                return
            if stage["status"] != "completed" or not stage["chunks"]:
                return
            history["training_steps"] += _completed_steps(folder / tier.lower(), stage["chunks"])
    except (OSError, KeyError, ValueError, TypeError):
        # A partial archive can still show the loss curve without guessing a step.
        return


@dataclass(slots=True)
class _Range:
    group: tuple[int, bool]
    start: int
    end: int
    total: float
    low: float
    high: float
    timestamp: float | None

    def summary(self):
        return [self.start, self.end, self.total / (self.end - self.start + 1), self.low, self.high]


@dataclass
class _Time:
    """Deltas on one learner clock. Concurrent actor seconds are not additive."""

    tier: str
    updates: int = 0
    iterations: int = 0
    games: int = 0
    seconds: float = 0
    waiting: float = 0
    training: float = 0
    checkpoint: float = 0
    examples: int | None = 0
    search_backends: dict[str, int] = field(default_factory=dict)

    def summary(self):
        result = asdict(self)
        if self.examples is None:
            del result["examples"]
        if not self.search_backends:
            del result["search_backends"]
        return result

    def add(self, entry, step, updates, finished):
        m = entry["metrics"]
        elapsed = m["iteration_seconds"]
        waiting = m["learner_idle_seconds"]
        training = m["training_seconds"]
        checkpoint = m["checkpoint_seconds"]
        games = m["games_completed_since_last_step"]
        if (
            entry["stream"] != "timing"
            or entry["step"] != step
            or m["training_steps_executed"] != updates
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
                for v in (elapsed, waiting, training, checkpoint, games)
            )
            or elapsed <= 0
            or waiting + training + checkpoint > elapsed
            or games != int(games)
            or not math.isfinite(self.seconds + elapsed)
        ):
            raise ValueError("Inconsistent iteration timing")
        self.updates += updates
        self.iterations += 1
        self.games += int(games)
        self.seconds += elapsed
        self.waiting += waiting
        self.training += training
        self.checkpoint += checkpoint
        n = m.get("examples_added_since_last_step")
        if self.examples is not None:
            self.examples = self.examples + int(n) if _count(n) else None
        if finished and finished[:2] == (step, games):
            for name, count in finished[2].items():
                self.search_backends[name] = self.search_backends.get(name, 0) + count


class _Versions:
    """Map tier-local iterations to the global chart before the line is downsampled."""

    def __init__(self, step, timestamp):
        # Index zero is the bootstrap (or transfer). A check can arrive long
        # after its opponents' loss readings were merged into larger bins.
        self.steps = array("Q", [step])
        self.times = array("d", [timestamp]) if timestamp is not None else None
        self.complete = True

    def append(self, iteration, step, timestamp):
        if not self.complete or iteration != len(self.steps):
            # A missing or duplicate iteration makes subsequent offsets ambiguous.
            self.complete = False
            return
        self.steps.append(step)
        if self.times is not None and timestamp is not None:
            self.times.append(timestamp)
        else:
            self.times = None

    def locate(self, check, start):
        if not self.complete:
            return check
        result = check.copy()
        for prefix in ("", "short_", "long_"):
            iteration = check.get(prefix + "iteration")
            if type(iteration) is not int or not 0 <= iteration < len(self.steps):
                continue
            result[prefix + "step"] = self.steps[iteration]
            if start is not None and self.times is not None:
                result[prefix + "elapsed"] = self.times[iteration] - start
        return result


class _Curve:
    """Incremental log index with a bounded loss curve, built only for an open report."""

    def __init__(self, path: Path, resumed: bool):
        self.lock = threading.Lock()
        self.end = 0
        self.last = None
        self.chunk = (-1, 0)
        self.offset = 0
        self.width = 1
        self.bins: list[_Range] = []
        self.versions: dict[str, _Versions] = {}
        self.clock = not resumed
        self.times: dict[str, _Time] | None = {}
        self.pending = None
        self.limits = {}
        # A force stop can leave rows beyond the saved optimizer. They belong
        # to a discarded branch, even after the next chunk starts.
        if resumed:
            manifest = path / "run.json"
            if not manifest.resolve().is_relative_to(path):
                raise ValueError("Invalid curriculum archive")
            history = json.loads(manifest.read_bytes())
            self.limits = {
                (stage["tier"], c["chunk_index"]): c["latest_iteration"]
                for stage in history["stages"]
                for c in stage["chunks"]
                if "recovery" in c
            }

    def _group(self, row):
        # Keep the first point after a network transfer and never mix tiers.
        return row.group, (row.end - 1) // self.width

    def _timestamp(self, value):
        # A missing or backwards clock invalidates the whole time axis, even
        # when the offending reading is later merged into a larger interval.
        if self.clock and isinstance(value, str):
            try:
                date = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if date.tzinfo is not None:
                    stamp = date.timestamp()
                    if not self.bins or stamp > self.bins[-1].timestamp:
                        return stamp
            except (ValueError, OverflowError, OSError):
                pass
        self.clock = False
        return None

    def _add(self, row):
        if self.bins and self._group(self.bins[-1]) == self._group(row):
            tail = self.bins[-1]
            tail.end = row.end
            tail.timestamp = row.timestamp
            tail.total += row.total
            tail.low = min(tail.low, row.low)
            tail.high = max(tail.high, row.high)
        else:
            self.bins.append(row)

    def advance(self, folder, data):
        goal = int(data["training_steps"])
        while goal > self.width * 224:
            self.width *= 2
            old, self.bins = self.bins, []
            for row in old:
                self._add(row)
        for i, stage in enumerate(data["stages"]):
            if self.end >= goal and (not self.pending or i > self.chunk[0]):
                break
            tier = stage["tier"]
            if tier not in TIER_SPECS:
                return
            chunks = stage["chunks"]
            if tier == data["tier"]:
                chunks = max(chunks, data["chunk"])
            for number in range(1, chunks + 1):
                key = (i, number)
                if key < self.chunk:
                    continue
                if key != self.chunk:
                    if self.end >= goal:
                        return
                    if self.pending:
                        self.pending = self.times = None
                    self.chunk, self.offset = key, 0
                path = folder / "stages" / tier.lower() / f"chunk_{number:03d}" / "metrics.jsonl"
                if not path.resolve().is_relative_to(folder):
                    return
                limit = self.limits.get((tier, number), math.inf)
                with path.open("rb") as source:
                    source.seek(self.offset)
                    offset = self.offset
                    finished = None
                    for line in source:
                        offset += len(line)
                        if b'"self_play"' in line:
                            finished = (
                                _finished_games(line) if b'"games_finished_' in line else None
                            )
                            continue
                        # The timing record follows the accepted training event.
                        # Retry an unfinished line on the next live refresh.
                        if self.pending and b'"timing"' in line:
                            if not line.endswith(b"\n"):
                                return
                            try:
                                if tier not in self.times:
                                    self.times[tier] = _Time(tier)
                                self.times[tier].add(json.loads(line), *self.pending)
                            except (KeyError, ValueError, TypeError, OverflowError):
                                self.times = None
                            self.pending = None
                            self.offset = offset
                            if self.end >= goal:
                                return
                            continue
                        if b'"training"' not in line:
                            continue
                        entry = json.loads(line)
                        if entry["stream"] != "training" or entry["step"] > limit:
                            continue
                        metrics = entry["metrics"]
                        loss = float(metrics["total_loss"])
                        count = int(metrics["training_steps"])
                        if not math.isfinite(loss) or count < 1 or self.end + count > goal:
                            return
                        first = self.end == data["scales"][i]["after_step"]
                        timestamp = self._timestamp(entry.get("timestamp"))
                        if first:
                            previous = self.bins[-1].timestamp if self.bins else timestamp
                            self.versions[tier] = _Versions(self.end, previous)
                        if tier in self.versions:
                            self.versions[tier].append(entry["step"], self.end + count, timestamp)
                        self._add(
                            _Range(
                                (i, first),
                                self.end + 1,
                                self.end + count,
                                loss * count,
                                loss,
                                loss,
                                timestamp,
                            )
                        )
                        self.end += count
                        self.last = loss
                        self.offset = offset
                        if self.pending:
                            # Older logs can have loss readings with no timing.
                            self.pending = self.times = None
                        if self.times is not None:
                            self.pending = (entry["step"], count, finished)
                            finished = None
                        elif self.end == goal:
                            return


# A new resume timestamp invalidates the cursor even when the run ID is unchanged.
@lru_cache(maxsize=24)
def _cached_curve(folder: Path, resumed: float | None) -> _Curve:
    return _Curve(folder, bool(resumed))


def attach_loss_curve(path: Path, data: dict) -> None:
    """Provide update-weighted means and the actual range of iteration losses.

    Keep the worker's sparse samples for old clients and incomplete archives.
    This work runs entirely outside the optimizer and the run-list endpoint.
    """
    data.pop("loss_elapsed", None)
    if not data.get("scales") or not data.get("losses"):
        return
    try:
        folder = (path / "curriculum" / data["curriculum_id"]).resolve()
        if not folder.is_relative_to(path.resolve()):
            return
        curve = _cached_curve(folder, data.get("resumed"))
        with curve.lock:
            curve.advance(folder, data)
            if curve.end == data["training_steps"] and curve.last == data["losses"][-1]:
                if len(data["losses"]) >= 128:
                    data["loss_curve"] = [row.summary() for row in curve.bins]
                    if curve.clock and curve.bins:
                        # The first reading is kept separate even when rebinned.
                        # Use elapsed seconds only, excluding implementation time.
                        start = curve.bins[0].timestamp
                        data["loss_elapsed"] = [row.timestamp - start for row in curve.bins]
                if data.get("checks"):
                    start = curve.bins[0].timestamp if data.get("loss_elapsed") else None
                    data["checks"] = [
                        versions.locate(check, start)
                        if (versions := curve.versions.get(check.get("tier")))
                        else check
                        for check in data["checks"]
                    ]
                if curve.times and not curve.pending:
                    data["learner_times"] = [stage.summary() for stage in curve.times.values()]
    except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        # During rotation a final line may be incomplete. Never display a
        # partial average as the whole history.
        return
