"""Measure fixed-checkpoint Bushnell evaluation, excluding training and process startup.

Pass a trusted Four in a Row Studio checkpoint. Both fresh processes load the same
weights and write real game logs and summaries. Run on an otherwise idle device.
The default control is the original CLI's one worker. More baseline workers select
its existing concurrent evaluator. Both runs must match the games, visits and results.
Per-action values and position estimates must agree within 1e-5 absolute error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from benchmark_studio_baseline import BASE, ROOT, compare, extract_baseline

DESIGN = "# Four in a Row\n\n<!-- selfplay: connect4 -->"
SIDES = ("baseline", "studio")
VALUE_TOLERANCE = 1e-5


def prepare(path, common, simulations):
    """Adapt only the schema. Neither source tree nor the input is modified."""
    import numpy as np
    import torch

    payload = torch.load(path, weights_only=True, map_location="cpu")
    cfg = payload["config"]
    if cfg["game"] != "connect4" or cfg.pop("rules_js", None) is not None:
        raise ValueError("This benchmark requires a built-in Four in a Row checkpoint.")
    cfg["self_play"].pop("inference_batch_size", None)
    torch.save({k: payload[k] for k in ("config", "iteration", "model_state_dict")}, common)
    return dict(
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        iteration=payload["iteration"],
        model=cfg["model"],
        game=cfg["game"],
        seed=7,  # Historical CLI and Studio use 7 for evaluation regardless of training seed.
        simulations=simulations or cfg["mcts"]["simulations"],
        opening_moves=cfg["mcts"]["temperature_drop_move"],
        max_moves=cfg["self_play"]["max_moves_per_game"],
        c_puct=cfg["mcts"]["c_puct"],
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        python=platform.python_version(),
    )


def worker(side, src, checkpoint, folder, options):
    sys.path.insert(0, src)
    import torch

    import selfplay
    from selfplay.bushnell import generation
    from selfplay.utils.device import synchronize_torch_device

    if Path(selfplay.__file__).resolve().parent != Path(src).resolve() / "selfplay":
        raise RuntimeError("Unexpected source tree")
    torch.set_num_threads(1)
    device, games, seed = options["device"], options["games"], options["seed"]
    settings = generation.BushnellRunSettings(
        games=games,
        seed=seed,
        opening_moves=options["opening_moves"],
        workers=options["baseline_workers"],
        progress_interval=1 if games < 10 else 10,
    )
    kwargs = dict(checkpoint_path=checkpoint, device=device, simulations=options["simulations"])
    output = Path(folder)
    if side == "studio":
        from selfplay.studio.jobs import create
        from selfplay.studio.worker import SEED, Run

        if seed != SEED:
            raise ValueError(f"Studio uses seed {SEED}, checkpoint uses {seed}.")
        output = create(output, DESIGN, "preview", device=device, evaluation_games=games)
        run = Run(output)

    def report(progress):
        print(f"Baseline {int(progress['games_completed'])}/{games}", file=sys.stderr, flush=True)

    target = torch.device(device)
    synchronize_torch_device(target)
    start = time.perf_counter()
    if side == "baseline":
        generation.run_bushnell_checkpoint_evaluation(
            **kwargs, settings=settings, output_dir=output, progress_callback=report
        )
    else:
        bundle = generation.load_bushnell_checkpoint(
            **kwargs, opening_moves=options["opening_moves"]
        )
        run.data.update(
            game=bundle.game.name,
            max_moves=bundle.max_moves,
            opening=bundle.opening_moves,
            evaluation_simulations=bundle.mcts_config.simulations,
            notes="Fixed checkpoint",
        )
        pipeline = SimpleNamespace(
            game=bundle.game,
            config=bundle.config,
            model=bundle.model,
            device=bundle.device,
            self_play_device=bundle.device,
        )
        run.evaluate(bundle.game, pipeline, fixed_opening=settings.opening_moves)
    synchronize_torch_device(target)
    return dict(seconds=time.perf_counter() - start, output=str(output))


def read_result(result, options):
    output = Path(result.pop("output"))
    summary = json.loads((output / "summary.json").read_text())
    for key in ("games", "max_moves", "opening_moves", "mcts_simulations"):
        expected = options["simulations" if key == "mcts_simulations" else key]
        if summary[key] != expected:
            raise ValueError(f"{key} changed from {expected} to {summary[key]}")
    metrics = {k: v for k, v in summary.items() if k.startswith(("Mean_", "Average_", "P0_"))}
    metrics["average_game_length"] = summary["average_game_length"]
    records = list(map(json.loads, (output / "games.jsonl").read_text().splitlines()))
    if len(records) != options["games"]:
        raise ValueError("Incomplete evaluation")
    digest = hashlib.sha256()
    moves = 0
    for i, game in enumerate(records):
        if game["move_count"] != len(game["turns"]) or not game["turns"]:
            raise ValueError(f"Incomplete decision log for game {i}")
        seed = options["seed"] + 193 * i  # e689014 does not write game_seed.
        if game["game_index"] != i or game.get("game_seed", seed) != seed:
            raise ValueError(f"Unexpected game order or seed at index {i}")
        for move in game["turns"]:
            legal = move["legal_actions"]
            visits = move["mcts_visits"]
            values = move["q_values"]
            if (
                move["action"] not in legal
                or len(set(legal)) != len(legal)
                or len(values) != len(legal)
                or len(visits) != len(legal)
                or any(type(n) is not int or n < 0 for n in visits)
                or not math.isfinite(move["value"])
                or not all(map(math.isfinite, values))
            ):
                raise ValueError(f"Invalid decision log for game {i}")
            if sum(visits) != options["simulations"] - 1:
                raise ValueError("Visit budget changed (the first simulation expands the root)")
            digest.update(json.dumps([i, *decision(move)]).encode())
            moves += 1
    result.update(moves=moves, metrics=metrics, actions_visits_sha256=digest.hexdigest())
    for key in ("inference", "evaluation_layout", "evaluation_backend"):
        if key in summary:
            result[key] = summary[key]
    return records


def decision(move):
    return [move[k] for k in ("player", "legal_actions", "action", "mcts_visits")]


def diagnostics(left, right):
    """Compare only positions reached by the same actions, including the first split."""
    shared = actions = visits = outcomes = lengths = 0
    root_error = q_error = 0.0
    first = first_value = None
    for a, b in zip(left, right, strict=True):
        outcomes += (a["winner"], a["truncated"]) != (b["winner"], b["truncated"])
        lengths += len(a["turns"]) != len(b["turns"])
        for index, (x, y) in enumerate(zip(a["turns"], b["turns"], strict=False)):
            shared += 1
            same_actions = x["action"] == y["action"]
            same_board = x["player"] == y["player"] and x["legal_actions"] == y["legal_actions"]
            actions += not same_actions
            visits += not same_board or x["mcts_visits"] != y["mcts_visits"]
            if same_board:
                root_error = max(root_error, abs(x["value"] - y["value"]))
                for lq, rq in zip(x["q_values"], y["q_values"], strict=True):
                    q_error = max(q_error, abs(lq - rq))
            if first_value is None and max(root_error, q_error) > VALUE_TOLERANCE:
                first_value = dict(
                    game_index=a["game_index"], move_index=index, baseline=x, studio=y
                )
            if first is None and decision(x) != decision(y):
                first = dict(game_index=a["game_index"], move_index=index, baseline=x, studio=y)
            if not same_board or not same_actions:
                break
        if first is None and len(a["turns"]) != len(b["turns"]):
            index = min(len(a["turns"]), len(b["turns"]))
            first = dict(game_index=a["game_index"], move_index=index, reason="length")
    return dict(
        shared_positions=shared,
        action_mismatches=actions,
        visit_mismatches=visits,
        outcome_mismatches=outcomes,
        length_mismatches=lengths,
        first_difference=first,
        first_value_difference=first_value,
        max_abs_root_delta=root_error,
        max_abs_q_delta=q_error,
    )


def trial(folder, base, checkpoint, options, order):
    command = (
        "import sys, json; sys.path.insert(0,sys.argv[1]); "
        "from benchmark_studio_evaluation import worker; "
        "print(json.dumps(worker(*json.loads(sys.argv[2]))))"
    )
    pair, records = {}, {}
    for side in order:
        src = base if side == "baseline" else ROOT / "src"
        params = [side, str(src), str(checkpoint), str(folder / side), options]
        print(f"Starting {side} on {options['device']}", file=sys.stderr, flush=True)
        raw = subprocess.check_output(
            [sys.executable, "-I", "-c", command, str(ROOT / "tools"), json.dumps(params)],
            cwd=folder,
            text=True,
        )
        pair[side] = json.loads(raw)
        records[side] = read_result(pair[side], options)
        print(f"{side}: {pair[side]['seconds']:.3f}s", file=sys.stderr, flush=True)
    pair.update(diagnostics(records["baseline"], records["studio"]))
    pair["metric_differences"] = compare(pair["baseline"]["metrics"], pair["studio"]["metrics"])
    pair["comparable"] = not any(
        (
            pair["metric_differences"],
            pair["first_value_difference"],
            pair["baseline"]["actions_visits_sha256"] != pair["studio"]["actions_visits_sha256"],
            pair["length_mismatches"],
            pair["outcome_mismatches"],
        )
    )
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--simulations", type=int, help="Defaults to the checkpoint budget")
    parser.add_argument("--baseline-workers", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    if min(args.repeat, args.games, args.baseline_workers) < 1 or (
        args.simulations is not None and args.simulations < 1
    ):
        parser.error("Use positive counts")
    if args.baseline_workers > args.games or args.games > 10_000:
        parser.error("Choose at most 10,000 games and no more baseline workers than games")
    if not re.fullmatch(r"cpu|mps|cuda(:[0-9]+)?", args.device):
        parser.error("Choose an explicit cpu, mps or cuda device")
    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        base = extract_baseline(folder)
        checkpoint = folder / "common.pt"
        options = prepare(args.checkpoint, checkpoint, args.simulations)
        options.update(device=args.device, games=args.games, baseline_workers=args.baseline_workers)
        for i in range(args.repeat):
            run = folder / str(i)
            run.mkdir()
            order = SIDES if i % 2 == 0 else SIDES[::-1]
            pairs.append(trial(run, base, checkpoint, options, order))
    median = {s: statistics.median(row[s]["seconds"] for row in pairs) for s in SIDES}
    parity = all(row["comparable"] for row in pairs)
    report = dict(
        baseline=BASE,
        scope="checkpoint load through saved evaluation",
        value_tolerance=VALUE_TOLERANCE,
        **options,
        comparable=parity,
        median_seconds=median,
        speedup=median["baseline"] / median["studio"] if parity else None,
        pairs=pairs,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_parity and not parity:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
