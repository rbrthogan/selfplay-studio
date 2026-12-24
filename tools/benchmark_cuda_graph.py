"""Evaluate the same Four in a Row weights with eager CUDA and captured full batches.

Use a trusted Studio checkpoint and an idle NVIDIA GPU. Each side runs the existing
Studio evaluator in a clean process. The timer includes loading weights, graph
construction, comparison of the first two replays, and report writes. Training,
interpreter startup and post-run checks are excluded. There is no production hook.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from benchmark_studio_evaluation import ROOT, prepare, read_result, worker

WARM = 64


def heads(model, inputs):
    import torch

    logits, values = model(inputs)
    return torch.cat((logits, values[:, None]), dim=1)


def capture(model, inputs):
    import torch

    current = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(current)
    with torch.cuda.stream(side):
        for _ in range(3):
            heads(model, inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            outputs = heads(model, inputs)
    current.wait_stream(side)
    return graph, outputs


def child(options, checkpoint, folder, variant):
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from selfplay.studio import worker as studio

    stats = dict(full_calls=0, graph_calls=0)

    class Probe(studio.InferenceBatch):
        graph = None

        def _predict(self, arrays, count):
            if count != self.width:
                return super()._predict(arrays, count)
            stats["full_calls"] += 1
            if variant == "eager" or stats["full_calls"] <= WARM:
                return super()._predict(arrays, count)
            # Eager calls already set up the permanent upload allocation. The
            # copy returns a slice view. Capture its stable owner, never pad.
            inputs = self._upload.inputs
            view = self._upload.copy(arrays)
            if inputs.data_ptr() != view.data_ptr() or view.shape != inputs.shape:
                raise RuntimeError("The fixed input allocation changed")
            if self.graph is None:
                self.inputs = inputs
                self.graph, self.outputs = capture(self.model, inputs)
            if inputs is not self.inputs:
                raise RuntimeError("The input buffer changed after capture")
            self.graph.replay()
            result = self.outputs.cpu()  # Independent copy before the next replay.
            if stats["graph_calls"] < 2:
                expected = heads(self.model, inputs).cpu()
                if not torch.equal(result, expected) or not torch.isfinite(result).all():
                    raise RuntimeError("Captured and eager predictions differ")
            stats["graph_calls"] += 1
            matrix = result.numpy()
            return matrix[:, :-1], matrix[:, -1].tolist()

    # Capture requires exclusive CUDA use within this process. This worker
    # only loads a frozen checkpoint, plays games and exits, even on failure.
    with torch.cuda.device(options["device"]), patch.object(studio, "InferenceBatch", Probe):
        stats["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
        row = worker("studio", str(ROOT / "src"), checkpoint, folder, options)
        return dict(row, **stats, peak_allocated_bytes=torch.cuda.max_memory_allocated())


def trial(options, common, folder, variant):
    code = (
        "import sys,json; sys.path.insert(0,sys.argv[1]); "
        "from benchmark_cuda_graph import child; "
        "print(json.dumps(child(*json.loads(sys.argv[2]))))"
    )
    args = json.dumps([options, str(common), str(folder), variant])
    raw = subprocess.check_output(
        [sys.executable, "-I", "-B", "-c", code, str(ROOT / "tools"), args],
        cwd=folder.parent,
        text=True,
    )
    row = json.loads(raw)
    output = Path(row["output"])
    summary = json.loads((output / "summary.json").read_bytes())
    # Includes every move, legal action, visit, Q, root value, result and board.
    row["record_sha256"] = hashlib.sha256((output / "games.jsonl").read_bytes()).hexdigest()
    read_result(row, options)
    calls = row["inference"]["calls"]
    row["full_fraction"] = row["full_calls"] / calls if calls else 0
    row["replay_fraction"] = row["graph_calls"] / calls if calls else 0
    if summary["search_device"] != options["device"]:
        raise RuntimeError("The evaluation device changed")
    for k in (
        "bushnell_index",
        "normalized_decision_volume",
        "normalized_tension",
        "distinct_lines",
        "decisive_from_start",
        "reference",
    ):
        row["metrics"][k] = summary[k]
    return row


def compare(pairs):
    first = pairs[0]["eager"]
    keys = (
        "gpu",
        "record_sha256",
        "actions_visits_sha256",
        "inference",
        "evaluation_layout",
        "full_calls",
        "moves",
        "metrics",
    )
    differences = sorted(
        {k for pair in pairs for trial in pair.values() for k in keys if first[k] != trial[k]}
    )
    active = all(
        pair["eager"]["graph_calls"] == 0
        and pair["graph"]["graph_calls"] == pair["graph"]["full_calls"] - WARM
        and pair["graph"]["graph_calls"] > 2
        for pair in pairs
    )
    medians = {
        label: statistics.median(p[label]["seconds"] for p in pairs) for label in ("eager", "graph")
    }
    comparable = active and not differences
    return dict(
        comparable=comparable,
        differences=differences,
        graph_active=active,
        median_seconds=medians,
        speedup=medians["eager"] / medians["graph"] if comparable else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--games", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--simulations", type=int, help="Defaults to checkpoint settings")
    args = parser.parse_args()
    if not 8 <= args.games <= 500 or args.repeat < 1:
        parser.error("Choose 8 to 500 games and a positive repeat count")
    if args.simulations is not None and not 2 <= args.simulations <= 4096:
        parser.error("Choose 2 to 4096 simulations")

    import torch

    if not torch.version.cuda or torch.version.hip or not 0 <= args.gpu < torch.cuda.device_count():
        parser.error("Choose a visible NVIDIA device with a CUDA build of PyTorch")
    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        common = root / "common.pt"
        options = prepare(args.checkpoint, common, args.simulations)
        options.update(device=f"cuda:{args.gpu}", games=args.games, baseline_workers=1)
        options["cuda"] = torch.version.cuda
        for i in range(args.repeat):
            pair = {}
            for variant in ("graph", "eager") if i % 2 else ("eager", "graph"):
                print(f"Pair {i + 1}/{args.repeat} {variant}", file=sys.stderr, flush=True)
                pair[variant] = trial(options, common, root / f"{i}-{variant}", variant)
            pairs.append(pair)
    report = compare(pairs)
    report.update(options=options, pairs=pairs, scope="checkpoint load through saved evaluation")
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["comparable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
