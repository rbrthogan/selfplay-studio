"""Time the two original CLI commands and the Studio offline design command.

Runs only a built-in Four in a Row preview. Each CLI starts a new Python process,
writes real checkpoints and publishes its own results in a temporary directory.
The original tree had no design importer, so give it a prepared matching TOML.
Neither side depends on a browser, a network call or a ChatGPT account.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import toml
from benchmark_studio_baseline import BASE, ROOT, compare, extract_baseline, preview_workload

ENTRY = """
import sys
from pathlib import Path
src = Path(sys.argv.pop(1))
sys.path.insert(0, str(src))
import selfplay
assert Path(selfplay.__file__).resolve().parent == src.resolve() / 'selfplay'
from selfplay.cli.main import app
app()
"""


def cli(src, cwd, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-I", "-c", ENTRY, src, *args],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:])
    return elapsed


def fingerprint(output: Path, summary: dict) -> dict:
    digest = hashlib.sha256()
    trace = hashlib.sha256()
    count = moves = 0
    simulations = summary["mcts_simulations"]
    with (output / "games.jsonl").open(encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            if record["game_index"] != count or record["move_count"] != len(record["turns"]):
                raise ValueError(f"Incorrect order or incomplete game {count + 1}")
            if not record["turns"] or any(
                sum(t["mcts_visits"]) != simulations - 1 for t in record["turns"]
            ):
                raise ValueError(f"Incorrect visit budget in game {count + 1}")
            trace.update(
                json.dumps(
                    [
                        record["game_index"],
                        record["winner"],
                        record["truncated"],
                        [(t["player"], t["legal_actions"]) for t in record["turns"]],
                    ]
                ).encode()
            )
            count += 1
            moves += len(record["turns"])
            game = [(turn["action"], turn["mcts_visits"]) for turn in record["turns"]]
            digest.update(json.dumps(game, sort_keys=True).encode())
    if not count or count != summary["games"]:
        raise ValueError("Incomplete evaluation game file")
    return {
        "games": count,
        "simulations": simulations,
        "opening": summary["opening_moves"],
        "rules_and_outcomes": trace.hexdigest(),
        "moves": moves,
        "actions_visits": digest.hexdigest(),
        **{k: summary[k] for k in sorted(summary) if k.startswith(("Mean_", "Average_"))},
    }


def trial(base, recipe, device, search):
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        if base:
            config = recipe["config"]
            config["experiment_name"] = "original"
            config["logging"].update(root_dir="run", checkpoint_dir="checkpoints")
            rounds = config["training"]["iterations"]
            config["training"].update(device=device, checkpoint_every=rounds)
            config["self_play"]["device"] = config["evaluation"]["device"] = search
            (cwd / "config.toml").write_text(toml.dumps(config), encoding="utf-8")
            train = cli(base, cwd, "train", "--config", "config.toml")
            (model,) = (cwd / "run").rglob(f"original_iter_{rounds:03}.pt")
            score = cli(
                base,
                cwd,
                "bushnell",
                "--checkpoint",
                model,
                "--output-dir",
                "result",
                "--games",
                str(config["evaluation"]["games_per_iteration"]),
                "--simulations",
                str(recipe["evaluation_simulations"]),
                "--opening-moves",
                str(config["mcts"]["temperature_drop_move"]),
                "--workers",
                "1",
                "--device",
                search,
                "--seed",
                str(config["seed"]),
            )
            output = cwd / "result"
            times = dict(train=train, bushnell=score, total=train + score)
        else:
            elapsed = cli(
                ROOT / "src",
                cwd,
                "design",
                ROOT / "examples/four-in-a-row.md",
                "--device",
                device,
                "--search-device",
                search,
            )
            (output,) = (cwd / "runs" / ".studio").glob("*/summary.json")
            output = output.parent
            times = dict(total=elapsed)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        data = fingerprint(output, summary)
        config = recipe["config"]
        wanted = {
            "games": config["evaluation"]["games_per_iteration"],
            "simulations": recipe["evaluation_simulations"],
            "opening": config["mcts"]["temperature_drop_move"],
        }
        for key, expected in wanted.items():
            if data[key] != expected:
                raise ValueError(f"Unexpected {key}, expected {expected}")
        if not base:
            rounds = config["training"]["iterations"]
            budget = {
                "training_games": rounds * config["self_play"]["games_per_iteration"],
                "training_steps": rounds * config["training"]["steps_per_epoch"],
                "training_simulations": config["mcts"]["simulations"],
            }
            for key, expected in budget.items():
                if summary[key] != expected:
                    raise ValueError(f"Unexpected {key}, expected {expected}")
            devices = {
                key: summary[key]
                for key in (
                    "training_device",
                    "search_device",
                    "evaluation_backend",
                    "torch_version",
                    "numpy_version",
                )
            }
            return dict(seconds=times, results=data, runtime=devices)
        return dict(seconds=times, results=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--search-device", default="same")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Choose at least one matched pair.")
    if args.device in ("auto", "gpu") or args.search_device in ("auto", "gpu"):
        parser.error("Choose the exact PyTorch device for the original CLI.")
    search = args.device if args.search_device == "same" else args.search_device
    recipe = preview_workload()
    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        archived = extract_baseline(Path(tmp))
        for i in range(args.repeat):
            pair = {}
            for side in ["studio", "baseline"] if i % 2 else ["baseline", "studio"]:
                base = archived if side == "baseline" else None
                row = pair[side] = trial(base, recipe, args.device, search)
                print(
                    f"{i + 1}/{args.repeat} {side} {row['seconds']['total']:.3f}s",
                    file=sys.stderr,
                    flush=True,
                )
            pair["differences"] = compare(pair["baseline"]["results"], pair["studio"]["results"])
            pairs.append(pair)
    times = {
        side: statistics.median(pair[side]["seconds"]["total"] for pair in pairs)
        for side in ("baseline", "studio")
    }
    matched = all(not pair["differences"] for pair in pairs)
    print(
        json.dumps(
            dict(
                baseline=BASE,
                config="Four in a Row offline preview",
                baseline_commands=["train", "bushnell"],
                studio_commands=["design"],
                device=args.device,
                search_device=search,
                python=sys.version.split()[0],
                comparable=matched,
                median_seconds=times,
                speedup=times["baseline"] / times["studio"] if matched else None,
                pairs=pairs,
            ),
            indent=2,
        )
    )
    if args.require_parity and not matched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
