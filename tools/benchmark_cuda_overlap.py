"""Evaluate CPU and GPU overlap on CUDA or ROCm with a trusted Studio checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import benchmark_studio_evaluation as evaluation
import numpy as np
import torch

sys.path.insert(0, str(evaluation.ROOT / "src"))

from selfplay.search import batch
from selfplay.studio import worker
from selfplay.studio.design import playable_markdown
from selfplay.studio.rules import DesignedGame

SRC = evaluation.ROOT / "src"


class Ahead(batch._Frontier):
    """Trial-only path for one frozen FIFO frontier, without other GPU users."""

    def add(self, i, move):
        if move.noise:
            raise RuntimeError("Evaluation only")
        self.actions = move.tree.game.action_size
        return super().add(i, move)

    def gather(self, flight=()):
        while self.ready and len(self.missing) < self.batch.width:
            task, prediction = self.ready.popleft()
            try:
                key, obs = task[2].send(prediction)
            except StopIteration as done:
                self._finish(task[0], task[1], done.value)
            else:
                if key in flight:
                    # In the control this would be a cache hit. Resume this tree first.
                    return task, key
                self.pending.setdefault(key, []).append(task)
                self.missing[key] = obs
        return None

    @torch.inference_mode()
    def advance(self, max_calls=None):
        b = self.batch
        if max_calls is not None or not b.width:
            raise RuntimeError("Expected unbounded evaluation with fixed tensor capacity")
        while not self.completed:
            self.gather()
            if self.completed:
                break
            missing, pending = self.missing, self.pending
            self.missing, self.pending = {}, {}
            key = next(reversed(missing))
            size = 5 * 6 * 7 * 4 if missing[key] is None else len(key)
            cost = size + 4 * self.actions + 256
            limit = getattr(batch, "_CACHE_LIMIT", 32 * 1024**2)
            evict = (len(b.cache) + len(missing)) * cost > limit
            blocked = None

            def during(missing=missing):
                nonlocal blocked
                blocked = self.gather(missing)

            if self.ready and not evict:
                b.during = during
            try:
                b._infer(missing)
                if b.during is not None:
                    raise RuntimeError("Missing eager hook")
            finally:
                b.during = None
            if blocked is not None:
                task, key = blocked
                self.ready.appendleft((task, b.cache[key]))
            for key, waiters in pending.items():
                pair = b.cache[key]
                if len(pair[0]) != self.actions:
                    raise RuntimeError("Wrong action width")
                for task in waiters:
                    self.ready.append((task, pair))
            if evict:
                b._evict_cache()
            if self.completed:
                # Match the ordinary frontier's gather boundary after a completion.
                self.gather()
        completed, self.completed = self.completed, {}
        return completed


def measured(options, checkpoint, folder, variant, audit):
    """Install both probes strictly within one throwaway evaluation process."""
    stats = dict(
        callbacks=0,
        native_tree=batch._puct is not None,
        native_connect4=(
            batch._puct is not None and batch._connect4_kernel() is not None
            if options["game"] == "connect4"
            else None
        ),
    )
    handles = []
    trace = hashlib.sha256()

    class Probe(batch.InferenceBatch):
        during = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            stats["histogram"] = [0] * (self.width + 1)
            if variant == "ahead":
                handles.append(self.model.register_forward_hook(self.submitted))

        def submitted(self, module, inputs, outputs):
            # The model has queued both GPU heads. The ordinary blocking readback
            # still protects the upload buffers and all cached output lifetimes.
            callback, self.during = self.during, None
            if callback is not None:
                stats["callbacks"] += 1
                try:
                    callback()
                except BaseException:
                    if self.device.type == "cuda":
                        torch.cuda.current_stream(self.device).synchronize()
                    raise

        def _predict(self, arrays, count):
            stats["histogram"][count] += 1
            if audit:
                trace.update(struct.pack("<I", count))
                trace.update(np.asarray(arrays, dtype=np.float32).tobytes())
            rows, values = super()._predict(arrays, count)
            if self.device.type == "cuda" and "pinned" not in stats:
                stats["pinned"] = self._upload.non_blocking and self._upload.host.is_pinned()
                if not stats["pinned"]:
                    raise RuntimeError("Upload fell back to pageable host memory")
            if audit:
                if not np.isfinite(rows).all() or not np.isfinite(values).all():
                    raise RuntimeError("Non-finite network output")
                trace.update(rows.tobytes())
                trace.update(np.asarray(values, dtype=np.float32).tobytes())
            return rows, values

    class Timed(worker.Run):
        def watch(self, *args, **kwargs):
            start = time.perf_counter()
            yield from super().watch(*args, **kwargs)
            stats["watch_seconds"] = time.perf_counter() - start

    text = Path(checkpoint).with_suffix(".md").read_bytes().decode()
    queue = Ahead if variant == "ahead" else batch._Frontier
    try:
        with (
            patch.object(evaluation, "DESIGN", text),
            patch.object(worker, "Run", Timed),
            patch.object(worker, "InferenceBatch", Probe),
            patch.object(batch, "_Frontier", queue),
        ):
            result = evaluation.worker("studio", str(SRC), checkpoint, folder, options)
    finally:
        for handle in handles:
            handle.remove()
    output = Path(result["output"])
    summary = json.loads((output / "summary.json").read_bytes())
    if summary["search_device"] != options["device"] or summary["game"] != options["game"]:
        raise RuntimeError("Changed game or device")
    evaluation.read_result(result, options)
    for k in (
        "bushnell_index",
        "normalized_decision_volume",
        "normalized_tension",
        "distinct_lines",
        "decisive_from_start",
        "reference",
    ):
        result["metrics"][k] = summary[k]
    records = (output / "games.jsonl").read_bytes()
    return dict(
        result,
        **stats,
        record_sha256=hashlib.sha256(records).hexdigest(),
        audit_digest=trace.hexdigest() if audit else None,
    )


def source_digest():
    h = hashlib.sha256()
    for path in (
        __file__,
        evaluation.__file__,
        batch.__file__,
        worker.__file__,
        SRC / "selfplay/models/policy_value.py",
    ):
        h.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return h.hexdigest()


def child(options, checkpoint, folder, variant, audit):
    if source_digest() != options["source_sha256"]:
        raise RuntimeError("Source changed during trial")
    device = torch.device(options["device"])
    if device.type != "cuda" or device.index is None:
        raise ValueError("Choose an explicit CUDA or ROCm device")
    with torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats(device)
        row = measured(options, checkpoint, folder, variant, audit)
        return dict(
            row,
            gpu=torch.cuda.get_device_name(device),
            peak_bytes=torch.cuda.max_memory_allocated(device),
        )


def prepare(source, common, simulations):
    raw = source.read_bytes()
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    cfg = data["config"]
    if cfg["game"] == "connect4":
        common.with_suffix(".md").write_text(evaluation.DESIGN, encoding="utf-8")
        opening = cfg["mcts"]["temperature_drop_move"]
    elif cfg["game"] == "designed" and cfg.get("rules_js"):
        design = playable_markdown(b"# Frozen checkpoint", cfg["rules_js"])
        if design is None:
            raise ValueError("Custom rules cannot round-trip in Studio Markdown")
        common.with_suffix(".md").write_bytes(design)
        opening = DesignedGame(cfg["rules_js"]).opening
    else:
        raise ValueError("Use a trusted Four in a Row or custom Studio checkpoint")
    torch.save({k: data[k] for k in ("config", "iteration", "model_state_dict")}, common)
    return dict(
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
        source_sha256=source_digest(),
        game=cfg["game"],
        model=cfg["model"],
        seed=7,
        baseline_workers=1,
        simulations=simulations or cfg["mcts"]["simulations"],
        max_moves=cfg["self_play"]["max_moves_per_game"],
        opening_moves=opening,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        hip=torch.version.hip,
        runtime="ROCm" if torch.version.hip else ("CUDA" if torch.version.cuda else None),
        forced_sync={
            k: os.environ[k]
            for k in ("CUDA_LAUNCH_BLOCKING", "HIP_LAUNCH_BLOCKING")
            if k in os.environ
        },
        python=sys.version,
    )


def compare(pairs):
    first = pairs[0]["eager"]
    keys = (
        "gpu",
        "native_tree",
        "native_connect4",
        "record_sha256",
        "actions_visits_sha256",
        "metrics",
        "inference",
        "moves",
        "evaluation_layout",
        "histogram",
        "evaluation_backend",
    )
    for i, pair in enumerate(pairs):
        order = ["eager", "ahead"] if i % 2 == 0 else ["ahead", "eager"]
        if list(pair) != order:
            raise ValueError("Unbalanced pair order")
        for name, row in pair.items():
            for key in keys:
                if row[key] != first[key]:
                    raise ValueError(f"Different {key} in pair {i} {name}")
            hist = row["histogram"]
            stats = row["inference"]
            if not (
                row["pinned"]
                and row["evaluation_backend"] == "PyTorch"
                and len(hist) == row["evaluation_layout"]["width"] + 1
                and hist[0] == 0
                and all(type(n) is int and n >= 0 for n in hist)
                and row["watch_seconds"] <= row["seconds"]
                and sum(hist) == stats["calls"] > 0
                and stats["searches"] == row["moves"]
                and sum(k * n for k, n in enumerate(hist)) == stats["unique"]
                and 0 <= row["callbacks"] <= hist[-1]
                and row["callbacks"] == (0 if name == "eager" else pairs[0]["ahead"]["callbacks"])
                and all(math.isfinite(row[k]) and row[k] > 0 for k in ("seconds", "watch_seconds"))
            ):
                raise ValueError("Missing work, pinned uploads or callback accounting")
            if row["audit_digest"] != (first["audit_digest"] if i == 0 else None):
                raise ValueError("Changed inputs or network heads")
    if (
        not isinstance(first["audit_digest"], str)
        or len(bytes.fromhex(first["audit_digest"])) != 32
    ):
        raise ValueError("Missing exact prediction audit")
    active = pairs[0]["ahead"]["callbacks"] > 0
    report = dict(active=active, exact=True, timed_pairs=len(pairs) - 1)
    if active and len(pairs) > 1:
        for field in ("seconds", "watch_seconds"):
            ratios = [p["eager"][field] / p["ahead"][field] for p in pairs[1:]]
            wins = sum(r > 1 for r in ratios)
            median = statistics.median(ratios)
            report[field] = dict(
                paired_ratios=ratios,
                paired_median=median,
                wins=wins,
                cleared=len(ratios) == 4 and wins >= 3 and median >= 1.05,
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--games", type=int, default=96)
    parser.add_argument("--simulations", type=int)
    parser.add_argument(
        "--timed", action="store_true", help="Add four balanced pairs after the audit"
    )
    args = parser.parse_args()
    if (
        not (torch.version.cuda or torch.version.hip)
        or not 0 <= args.gpu < torch.cuda.device_count()
    ):
        parser.error("Choose a visible NVIDIA CUDA or AMD ROCm device")
    if args.timed and any(
        os.environ.get(k) == "1" for k in ("CUDA_LAUNCH_BLOCKING", "HIP_LAUNCH_BLOCKING")
    ):
        parser.error("Use an environment without forced synchronous launches for timing")
    if os.getenv("SELFPLAY_OVERLAP") == "0":
        parser.error("Overlap disabled")
    if not 33 <= args.games <= 500 or (
        args.simulations is not None and not 2 <= args.simulations <= 4096
    ):
        parser.error("Use 33-500 games and 2-4096 simulations")
    program = (
        "import sys,json; sys.path[:0]=sys.argv[1:3]; "
        "from benchmark_cuda_overlap import child; "
        "print(json.dumps(child(*json.loads(sys.argv[3])),allow_nan=False))"
    )
    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        common = root / "checkpoint.pt"
        options = prepare(args.checkpoint, common, args.simulations)
        options.update(device=f"cuda:{args.gpu}", games=args.games)
        for i in range(5 if args.timed else 1):
            pair = {}
            for name in ("ahead", "eager") if i % 2 else ("eager", "ahead"):
                print(f"Pair {i} {name}", file=sys.stderr, flush=True)
                with tempfile.TemporaryDirectory(dir=root) as work:
                    payload = [options, str(common), work, name, i == 0]
                    cmd = [
                        sys.executable,
                        "-IB",
                        "-c",
                        program,
                        str(Path(__file__).parent.resolve()),
                        str(evaluation.ROOT / "tools"),
                        json.dumps(payload),
                    ]
                    pair[name] = json.loads(subprocess.check_output(cmd, cwd=root, text=True))
                print(
                    f"{pair[name]['moves']} moves, {pair[name]['callbacks']} callbacks",
                    file=sys.stderr,
                    flush=True,
                )
            pairs.append(pair)
            result = compare(pairs)
            if not result["active"]:
                break
    if source_digest() != options["source_sha256"]:
        raise RuntimeError("Source changed during trial")
    print(json.dumps(dict(options=options, pairs=pairs, report=result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
