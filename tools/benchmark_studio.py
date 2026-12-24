"""Fixed-work comparison of serial and batched search with the same networks and seeds.

Time generation, replay updates and Bushnell evaluation separately. Exclude imports,
model construction, logging setup and result comparison. Alternate the order to
reduce warm-cache bias. The one-thread CPU default makes an inexpensive parity test.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from selfplay.bushnell.generation import BushnellGameSettings, play_bushnell_game
from selfplay.bushnell.metrics import aggregate_metrics
from selfplay.config import load_experiment_config, load_experiment_config_from_mapping
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.training.pipeline import AlphaZeroPipeline
from selfplay.utils.device import synchronize_torch_device


def _fingerprints(examples, records):
    targets = hashlib.sha256()
    for sample in examples:
        for array in (sample.state_tensor, sample.policy_target, sample.action_mask):
            targets.update(array.tobytes())
        targets.update(np.asarray((sample.player, sample.value_target), dtype=np.float32).tobytes())
    traces = [[(turn["action"], turn["mcts_visits"]) for turn in game["turns"]] for game in records]
    return {
        "training_targets": targets.hexdigest(),
        "actions_and_visits": hashlib.sha256(json.dumps(traces).encode()).hexdigest(),
    }


def _equal(left, right):
    if left.keys() != right.keys():
        return False
    return all(
        a == right[key] if isinstance(a, str) else np.isclose(a, right[key], atol=1e-5, rtol=1e-5)
        for key, a in left.items()
    )


def benchmark(
    batched: bool,
    path: str,
    config: Path,
    games: int,
    steps: int,
    opening: int,
    device="cpu",
    search_device="cpu",
    *,
    historical=False,
    preview=None,
):
    if not historical:
        from selfplay.bushnell.generation import bushnell_steps
        from selfplay.search.batch import InferenceBatch, play_batch, serial

    if preview:
        cfg = load_experiment_config_from_mapping(preview["config"])
        rounds = cfg.training.iterations
        games = cfg.self_play.games_per_iteration
        opening = cfg.mcts.temperature_drop_move
        steps = cfg.training.steps_per_epoch
        evaluation_games = cfg.evaluation.games_per_iteration
        search = replace(cfg.mcts, simulations=preview["evaluation_simulations"])
    else:
        cfg = load_experiment_config(config)
        rounds = 1
        evaluation_games = games
        search = cfg.mcts
    cfg.logging.root_dir = cfg.logging.checkpoint_dir = path
    cfg.logging.tensorboard = False
    cfg.training.device = device
    cfg.self_play.device = cfg.evaluation.device = search_device
    cfg.self_play.workers = 1
    cfg.self_play.games_per_iteration = games
    cfg.self_play.keep_game_records = False
    p = AlphaZeroPipeline(cfg)
    settings = BushnellGameSettings(opening, cfg.self_play.max_moves_per_game, cfg.seed)
    inference_stats = {}

    def play(label, count, make_steps, iteration=0):
        model = p.model
        if batched:
            model = p.model.frozen_snapshot(p.self_play_device)
        elif p.self_play_device != p.device:
            model = copy.deepcopy(model).to(p.self_play_device)
        evaluator = TorchPolicyValueEvaluator(p.game, model, p.self_play_device)
        if historical:
            if label == "selfplay":
                return [
                    p._play_self_play_game(
                        iteration,
                        i,
                        evaluator,
                        p._self_play_replay_config(),
                        p._self_play_seed(iteration, i),
                    )
                    for i in range(count)
                ]
            return [
                play_bushnell_game(
                    game=p.game,
                    evaluator=evaluator,
                    mcts_config=search,
                    settings=settings,
                    game_index=i,
                )
                for i in range(count)
            ]
        tasks = [make_steps(evaluator, i) for i in range(count)]
        if not batched:
            return [serial(task) for task in tasks]
        cache = InferenceBatch(model, p.self_play_device, width=count)
        outputs = play_batch(tasks, cache)
        stats = inference_stats.setdefault(label, {})
        for key in ("calls", "positions", "unique", "searches", "reused"):
            stats[key] = stats.get(key, 0) + getattr(cache, key)
        return outputs

    try:
        synchronize_torch_device(p.device)
        examples = []
        losses = []
        timings = {"selfplay": 0.0, "training": 0.0}
        start = time.perf_counter()
        for iteration in range(1, rounds + 1):
            tick = time.perf_counter()
            results = play(
                "selfplay",
                games,
                lambda evaluator, i, n=iteration: p.self_play_steps(
                    n, i, evaluator, p._self_play_replay_config(), p._self_play_seed(n, i), p.game
                ),
                iteration,
            )
            batch = [example for result in results for example in result.examples]
            synchronize_torch_device(p.self_play_device)
            collected = time.perf_counter()
            timings["selfplay"] += collected - tick
            examples.extend(batch)
            if preview:
                for result in results:
                    p.replay_buffer.extend(result.examples)
            else:
                p.replay_buffer.extend(batch)
            losses.append(p._train_iteration(steps_override=steps)["total_loss"])
            synchronize_torch_device(p.device)
            trained = time.perf_counter()
            timings["training"] += trained - collected
        records = play(
            "bushnell",
            evaluation_games,
            lambda evaluator, i: bushnell_steps(
                game=p.game,
                evaluator=evaluator,
                mcts_config=search,
                settings=settings,
                game_index=i,
            ),
        )
        metrics = aggregate_metrics(records)
        synchronize_torch_device(p.self_play_device)
        end = time.perf_counter()
        timings.update(bushnell=end - trained, total=end - start)
        measured = {
            "examples": len(examples),
            "loss": losses[-1],
            **{f"round_{i + 1}_loss": loss for i, loss in enumerate(losses[:-1])},
            "moves": sum(g["move_count"] for g in records),
            **metrics,
            **_fingerprints(examples, records),
        }
        return timings, measured, inference_stats
    finally:
        p.logger.close()


def main():
    from selfplay.studio.devices import probe, select_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/connect4_small.toml"))
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--opening", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--search-device", default="same")
    parser.add_argument(
        "--require-parity",
        action="store_true",
        help="Return nonzero on any target, move, visit or metric mismatch.",
    )
    args = parser.parse_args()
    if min(args.games, args.repeat, args.steps) < 1 or args.opening < 0:
        parser.error("Use positive games, repeat and steps, and a nonnegative opening.")
    torch.set_num_threads(1)
    device = select_device(args.device)
    search = device if args.search_device == "same" else select_device(args.search_device)
    for selected in {device, search}:
        probe(selected)
    times = {"serial": [], "batch": []}
    pairs = []
    with tempfile.TemporaryDirectory() as path:
        for i in range(args.repeat):
            results = {}
            for mode in list(times) if i % 2 == 0 else list(reversed(times)):
                durations, result, stats = benchmark(
                    mode == "batch",
                    path,
                    args.config,
                    args.games,
                    args.steps,
                    args.opening,
                    device,
                    search,
                )
                times[mode].append(durations)
                results[mode] = result
                if stats:
                    results["inference"] = stats
            results["comparable"] = _equal(results["serial"], results["batch"])
            pairs.append(results)
    median = {
        mode: {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        for mode, rows in times.items()
    }
    passed = all(pair["comparable"] for pair in pairs)
    print(
        json.dumps(
            {
                "config": str(args.config),
                "torch": torch.__version__,
                "device": device,
                "search_device": search,
                "games_per_phase": args.games,
                "updates": args.steps,
                "opening": args.opening,
                "median_seconds": median,
                "speedup": {k: v / median["batch"][k] for k, v in median["serial"].items()}
                if passed
                else None,
                "comparable": passed,
                "seconds": times,
                "pairs": pairs,
            },
            indent=2,
        )
    )
    if args.require_parity and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
