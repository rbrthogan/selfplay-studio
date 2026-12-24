"""Short paired tests of CPU/GPU overlap with real search and weight updates.

    python tools/benchmark_gpu_sharing.py --game go9x9 --compare queue
    python tools/benchmark_gpu_sharing.py --game path/to/game.md --compare sharing

Use only trusted embedded rules. Each process owns a disposable seeded model.
The learner samples fixed legal examples independently of the search results.
Timing excludes fixture setup, warmup and output checks. No Studio files are used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
from contextlib import suppress
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from benchmark_learner import fixtures
from benchmark_search import fixture

from selfplay.config.schema import ExperimentConfig
from selfplay.config.tiers import TIER_SPECS, parse_tier
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import ActorSearch, Move
from selfplay.search.mcts import MCTS
from selfplay.studio.packed_adamw import PackedAdamW, use_packed_adamw
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.pipeline import TorchTrainerBackend
from selfplay.utils.device import synchronize_torch_device

WIDTH = 32
PASSES = 16


def _search(bundle, states, seed, *, width=None):
    game, device = bundle.game, bundle.device
    model = bundle.model.frozen_snapshot(device)
    evaluator = TorchPolicyValueEvaluator(game, model, device)
    if width is None:
        width = WIDTH

    def prepare():
        actor = ActorSearch(evaluator, width)
        batch = actor.batch
        # Prepare and verify the actual policy outside the timed interval.
        sample = game.encode_state(states[0])
        batch._infer({sample.tobytes(): sample})
        batch.cache.clear()
        if hasattr(getattr(game, "transition", None), "cache_clear"):
            game.transition.cache_clear()
        moves = [
            Move(
                MCTS(game, evaluator, bundle.mcts_config, np.random.default_rng(seed + i)),
                state,
                1.0,
                True,
            )
            for i, state in enumerate(states)
        ]
        return actor, moves

    def work(actor, moves):
        # Fill a vacant slot immediately, using the next independent position.
        index = min(width, len(moves))
        for i in range(index):
            actor.add(i, moves[i])
        waves = []
        while actor.moves:
            ready = actor.advance(8)
            waves.append((actor.batch.calls, ready))
            for _ in ready:
                if index == len(moves):
                    break
                actor.add(index, moves[index])
                index += 1
        return waves

    def check(actor, moves, waves):
        digest = hashlib.sha256()
        seen = set()
        for calls, ready in waves:
            digest.update(np.asarray((calls, len(ready)), dtype="<i8").tobytes())
            for i, (move, result) in ready.items():
                if i in seen or move is not moves[i] or not math.isfinite(result.root_value):
                    raise ValueError("Invalid search result")
                seen.add(i)
                digest.update(np.asarray((i, result.action), dtype="<i8").tobytes())
                digest.update(result.visit_counts.tobytes())
                digest.update(np.asarray((result.root_value, move.tree.rng.random())).tobytes())
        if len(seen) != len(states):
            raise ValueError("Incomplete search")
        b = actor.batch
        digest.update(np.asarray((b.unique, b.calls), dtype="<i8").tobytes())
        digest.update(b.backend.encode())
        return dict(
            sha256=digest.hexdigest(),
            decisions=len(seen),
            backend=b.backend,
            batches=b.calls - 1,
            predictions=b.unique - 1,
            split=b.split_calls,
            queue=getattr(b._metal, "queue_mode", "off"),
            simulations=bundle.mcts_config.simulations,
        )

    return prepare, work, check


def _learner(
    bundle, args, *, configure=None, replay_type=ReplayBuffer, warmup_steps=2, audit_steps=0
):
    game, device = bundle.game, bundle.device
    spec = TIER_SPECS[args.tier]
    steps = max(1, round(args.decisions * PASSES / spec.batch_size))
    cfg = ExperimentConfig(game=game.name, seed=args.seed)
    cfg.training.batch_size = spec.batch_size
    cfg.training.learning_rate = spec.learning_rate
    cfg.training.replay_sampling_strategy = "outcome_weighted"
    cfg.training.replay_draw_sampling_weight = 0.5
    cfg.training.replay_truncated_sampling_weight = 0.1
    budget = max(steps + 4, audit_steps)
    data = fixtures(game, max(768, budget * spec.batch_size // PASSES + 256), args.seed)

    def prepare():
        model = copy.deepcopy(bundle.model).to(device)
        if device.type == "mps":
            model.use_host_training_scalars()
        packed = use_packed_adamw(model, device, "curriculum", args.tier)
        trainer = TorchTrainerBackend(
            model,
            cfg,
            device,
            np.random.default_rng(args.seed),
            optimizer_factory=PackedAdamW if packed else None,
        )
        if configure is not None:
            configure(trainer)
        replay = replay_type(sum(g.example_count for g in data), max_replay_passes_per_game=PASSES)
        replay.extend_games(data)
        if warmup_steps:
            trainer.train_iteration(replay, steps_override=warmup_steps)
        return trainer, replay

    def work(trainer, replay):
        return [
            trainer.train_iteration(replay, steps_override=min(8, steps - start))
            for start in range(0, steps, 8)
        ]

    def check(trainer, replay, history):
        if sum(item["training_steps"] for item in history) != steps:
            raise ValueError("Incomplete learner workload")
        if sum(item["sampled_examples"] for item in history) != steps * spec.batch_size:
            raise ValueError("Learner sample count changed")
        losses = np.asarray([item["total_loss"] for item in history])
        if not np.isfinite(losses).all():
            raise ValueError("Non-finite loss")
        digest = hashlib.sha256(losses.tobytes())
        for value in trainer.model.state_dict().values():
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return dict(
            sha256=digest.hexdigest(),
            updates=steps,
            batch_size=spec.batch_size,
            optimizer=type(trainer.optimizer).__name__,
        )

    return prepare, work, check


def _worker(conn, role, args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    bundle, states = fixture(args.game, args.tier, args.decisions, args.seed, args.device)
    actor = role == "actor"
    prepare, work, check = _search(bundle, states, args.seed) if actor else _learner(bundle, args)
    with conn, torch.inference_mode(actor):
        while (variant := conn.recv()) is not None:
            os.environ["SELFPLAY_MPS_QUEUE"] = variant
            inputs = prepare()
            synchronize_torch_device(bundle.device)
            conn.send("ready")
            if conn.recv() != "start":
                return
            start = perf_counter()
            results = work(*inputs)
            synchronize_torch_device(bundle.device)
            conn.send((start, perf_counter()))
            # Avoid CPU copies and hashing while the other worker is timed.
            if conn.recv() != "check":
                return
            conn.send(check(*inputs, results))
            del results, inputs


def _receive(pipe):
    if not pipe.poll(180):
        raise TimeoutError("Benchmark worker exceeded three minutes without a response")
    return pipe.recv()


def _group(conns, variant, fingerprints):
    for pipe in conns.values():
        pipe.send(variant)
    for pipe in conns.values():
        if _receive(pipe) != "ready":
            raise RuntimeError("Unexpected worker message")
    for pipe in conns.values():
        pipe.send("start")
    times = {key: _receive(pipe) for key, pipe in conns.items()}
    for pipe in conns.values():
        pipe.send("check")
    result = {}
    for key, pipe in conns.items():
        stats = _receive(pipe)
        if fingerprints.setdefault(key, stats["sha256"]) != stats["sha256"]:
            raise ValueError(f"{key} results changed. Withholding speed comparison.")
        begin, end = times[key]
        result[key] = dict(seconds=end - begin, **stats)
    wall = max(t[1] for t in times.values()) - min(t[0] for t in times.values())
    return result, wall


def _trial(conns, variant, reverse, fingerprints):
    groups = [conns]
    if variant == "serial":
        groups = [{k: v} for k, v in conns.items()]
        if reverse:
            groups.reverse()
    result = {}
    elapsed = 0.0
    for group in groups:
        rows, duration = _group(group, "auto" if variant == "auto" else "off", fingerprints)
        result.update(rows)
        elapsed += duration
    return dict(variant=variant, elapsed=elapsed, **result)


def summarize(pairs):
    ratios = [a["elapsed"] / b["elapsed"] for a, b in pairs]
    before, after = zip(*pairs, strict=True)

    def stats(runs):
        return dict(
            variant=runs[0]["variant"],
            elapsed=median(r["elapsed"] for r in runs),
            actor=median(r["actor"]["seconds"] for r in runs),
            learner=median(r["learner"]["seconds"] for r in runs),
            split=sum(r["actor"]["split"] for r in runs),
        )

    old, new = stats(before), stats(after)
    changed = new["variant"] != "auto" or new["split"] > 0
    return dict(
        before=old,
        after=new,
        paired_ratio=median(ratios) if changed else None,
        wins=sum(r > 1 for r in ratios) if changed else None,
        pairs=len(pairs),
    )


def compare(args):
    ctx = mp.get_context("spawn")
    conns, children, fingerprints = {}, [], {}
    pairs = []
    variants = ("off", "auto") if args.compare == "queue" else ("serial", "shared")
    try:
        for role in ("actor", "learner"):
            master, peer = ctx.Pipe()
            child = ctx.Process(target=_worker, args=(peer, role, args))
            child.start()
            peer.close()
            conns[role] = master
            children.append(child)
        _trial(conns, variants[0], False, fingerprints)
        for i in range(args.pairs):
            reverse = i % 2 == 1
            pair = {}
            for variant in variants[::-1] if reverse else variants:
                result = _trial(conns, variant, reverse, fingerprints)
                pair[variant] = result
                print(
                    f"{i + 1} {variant} {result['elapsed']:.3f}s "
                    f"({result['actor']['split']} split batches)",
                    flush=True,
                )
            pairs.append([pair[v] for v in variants])
    finally:
        for pipe in conns.values():
            with suppress(OSError):
                pipe.send(None)
            pipe.close()
        for child in children:
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join()
    return dict(
        settings={k: v for k, v in vars(args).items() if k != "output"},
        summary=summarize(pairs),
        trials=pairs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", default="go9x9")
    parser.add_argument("--tier", type=parse_tier, default="Medium")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--compare", choices=["sharing", "queue"], default="queue")
    parser.add_argument("--decisions", type=int, default=128)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.decisions < 1 or args.pairs < 1:
        parser.error("Choose positive counts for decisions and pairs")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.compare == "queue" and args.device != "mps":
        parser.error("The ordered queue requires MPS")
    report = compare(args)
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
