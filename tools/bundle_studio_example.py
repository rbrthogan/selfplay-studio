"""Bundle the public Four in a Row preview for an empty Studio library."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from selfplay.studio.api import EXAMPLES, STATIC
from selfplay.studio.evaluations import index_for, replay_for
from selfplay.studio.jobs import load
from selfplay.studio.reporting import reference_values, rescore


def bundle(path: Path, output: Path):
    run = load(path / "status.json")
    expected = hashlib.sha256((EXAMPLES / "four-in-a-row.md").read_bytes()).hexdigest()
    if (run["status"], run["profile"], run["method"], run["digest"]) != (
        "completed",
        "preview",
        "builtin",
        expected,
    ):
        raise ValueError("Use a completed preview of the bundled Four in a Row design.")
    demo = {
        k: run[k]
        for k in (
            "title",
            "game",
            "profile",
            "status",
            "stage",
            "method",
            "device",
            "search_device",
            "training_steps",
            "steps",
            "elapsed_training",
            "games",
            "timing",
            "losses",
            "samples",
            "evaluated",
            "sample",
            "max_moves",
            "simulations",
            "evaluation_simulations",
            "evaluation_games",
            "notes",
            "opening",
            "validation_lengths",
        )
    }
    log = path / "games.jsonl"
    points = index_for(log)
    demo.update(
        id="demo",
        metrics={**run["metrics"], **rescore(run["metrics"], reference_values()), "id": "demo"},
        artifacts=[],
        points=points,
        replays=[load(path / f"replay-{i + 1}.json") for i in range(run["sample"])],
        evaluations=[replay_for(log, i + 1) for i in range(len(points))],
    )
    output.write_text(json.dumps(demo, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, default=STATIC / "studio-example.json")
    args = parser.parse_args()
    bundle(args.path, args.output)
