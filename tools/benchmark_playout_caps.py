"""Paired, isolated Small-tier experiment for KataGo's randomized playout cap.

Use a Studio Small config JSON, not weights. Both learners start fresh. This
synchronous screen measures training and self-play, without Studio promotions.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.tiers import TIER_SPECS
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search import MCTS
from selfplay.search.batch import InferenceBatch, Move, play_stream
from selfplay.studio.packed_adamw import PackedAdamW, use_packed_adamw
from selfplay.training.buffer import ReplayReserve
from selfplay.training.continuous import ContinuousAlphaZeroPipeline
from selfplay.training.pipeline import ReplayCaptureConfig
from selfplay.training.value_guard import ValueHeadGuard
from selfplay.utils.device import synchronize_torch_device


def capped_game(steps, rng, fast, full_probability):
    """Use a separate RNG for cap choices. Leave game RNG and full turns alone."""
    kept = []
    reply = None
    while True:
        try:
            move = steps.send(reply)
        except StopIteration as done:
            result = done.value
            if len(result.examples) != len(kept):
                raise ValueError("This benchmark requires one target per turn") from None
            result.examples = [x for x, keep in zip(result.examples, kept, strict=True) if keep]
            return result
        full = rng.random() < full_probability
        kept.append(full)
        original = move.tree.config
        try:
            if not full:
                move.tree.config = replace(original, simulations=fast)
                move = Move(move.tree, move.state, 0.0, False)
            reply = yield move
            if int(reply.visit_counts.sum()) != move.tree.config.simulations - 1:
                raise RuntimeError("Search returned the wrong number of visits")
        finally:
            move.tree.config = original


def learner(raw, seed, folder, device):
    cfg = load_experiment_config_from_mapping(raw)
    if cfg.training.max_replay_passes_per_game <= 0 or cfg.training.backend != "torch":
        raise ValueError("Use a Studio torch config with a finite, positive replay budget")
    if cfg.training.epochs_per_iteration <= 0 or cfg.training.steps_per_epoch <= 0:
        raise ValueError("The training configuration needs at least one optimizer step")
    cfg.seed = seed
    cfg.logging.root_dir = str(folder)
    cfg.logging.checkpoint_dir = str(folder / "checkpoints")
    cfg.logging.jsonl_dir = str(folder / "logs")
    cfg.training.device = cfg.self_play.device = cfg.evaluation.device = device
    pipe = ContinuousAlphaZeroPipeline(cfg)
    if pipe.device.type != device:
        raise RuntimeError(f"Expected {device}, got {pipe.device}")
    if use_packed_adamw(pipe.model, pipe.device, "curriculum", "Small"):
        pipe.torch_trainer = pipe._make_trainer(optimizer_factory=PackedAdamW)
    pipe.torch_trainer.value_guard = ValueHeadGuard(version=3)
    pipe.replay_reserve = ReplayReserve.for_iteration(
        cfg, TIER_SPECS["Small"].replay_window_iterations
    )
    return pipe


def snapshot(pipe):
    model = pipe.model.frozen_snapshot(pipe.device)
    evaluator = TorchPolicyValueEvaluator(pipe.game, model, pipe.device)
    batch = InferenceBatch(model, pipe.device, width=pipe.config.self_play.inference_batch_size)
    return evaluator, batch


@torch.inference_mode()
def collect(pipe, generation, size, probability):
    cfg = pipe.config
    evaluator, batch = snapshot(pipe)
    fast = max(2, cfg.mcts.simulations // 5)
    capture = ReplayCaptureConfig(False, False, 0)

    def games():
        for i in range(generation * size, (generation + 1) * size):
            stream = np.random.SeedSequence([cfg.seed, i])
            steps = pipe.self_play_steps(
                generation + 1, i, evaluator, capture, int(stream.generate_state(1)[0]), pipe.game
            )
            yield capped_game(steps, np.random.default_rng(stream.spawn(1)[0]), fast, probability)

    moves = examples = capped = empty = 0
    for result in play_stream(games(), batch, width=size, capacity=size, allow_mixed_budgets=True):
        moves += result.move_count
        examples += len(result.examples)
        capped += int(result.truncated)
        empty += int(not result.examples)
        pipe.replay_buffer.extend(result.examples)
    return dict(
        games=size,
        moves=moves,
        targets=examples,
        truncated=capped,
        empty=empty,
        simulations=examples * cfg.mcts.simulations + (moves - examples) * fast,
        backend=batch.backend,
        calls=batch.calls,
        unique=batch.unique,
        reused=batch.reused,
    )


def train_round(pipe, generation, size, probability):
    synchronize_torch_device(pipe.device)
    start = time.perf_counter()
    row = collect(pipe, generation, size, probability)
    synchronize_torch_device(pipe.device)
    middle = time.perf_counter()
    steps = pipe._available_training_steps()
    metrics = {}
    while steps > 0:
        n = min(pipe._configured_training_steps(), steps)
        metrics = pipe._train_iteration(steps_override=n)
        if not np.isfinite(metrics["total_loss"]):
            raise ArithmeticError("Non-finite training loss")
        steps -= n
        row["updates"] = row.get("updates", 0) + n
    synchronize_torch_device(pipe.device)
    end = time.perf_counter()
    row.setdefault("updates", 0)
    row.update(
        selfplay_s=middle - start,
        learner_s=end - middle,
        total_s=end - start,
        replay_games=pipe.replay_buffer.game_count(),
        last_batch_metrics=metrics,
    )
    return row


def openings(game, count, plies, seed):
    """Unique legal start positions selected independently of the two models."""
    rng = np.random.default_rng([seed, 982401])
    seen, lines = set(), []
    for _ in range(100 * count):
        state = game.initial_state()
        moves = []
        for _ in range(plies):
            if game.is_terminal(state):
                break
            action = int(rng.choice(game.legal_actions(state)))
            moves.append(action)
            state = game.next_state(state, action)
        key = (game.current_player(state), game.encode_state(state).tobytes())
        if key in seen or game.is_terminal(state):
            continue
        seen.add(key)
        lines.append((state, moves))
        if len(lines) == count:
            return lines
    raise ValueError("Too few distinct openings")


@torch.inference_mode()
def match(models, lines, sims, seed):
    game = models["full"].game
    cfg = models["full"].config
    search = replace(cfg.mcts, simulations=sims)
    engines = {k: snapshot(v) for k, v in models.items()}
    active = {}
    for pair, (state, line) in enumerate(lines):
        for side in (0, 1):
            active[pair, side] = (state, line.copy())
    records = {}
    max_moves = cfg.evaluation.max_moves_per_game or cfg.self_play.max_moves_per_game
    for ply in range(len(lines[0][1]), max_moves):
        # Decide who acts from the current state, including passes and extra turns.
        groups = {"full": [], "caps": []}
        for key, (state, _) in active.items():
            groups["caps" if game.current_player(state) == key[1] else "full"].append(key)
        for label, keys in groups.items():
            if not keys:
                continue
            evaluator, batch = engines[label]
            moves = [
                Move(
                    MCTS(game, evaluator, search, np.random.default_rng([seed, i, ply])),
                    active[i, side][0],
                    0.0,
                    False,
                )
                for i, side in keys
            ]
            for key, reply in zip(keys, batch.search(moves), strict=True):
                if int(reply.visit_counts.sum()) != sims - 1:
                    raise RuntimeError("Unexpected evaluation search budget")
                state, history = active[key]
                history.append(int(reply.action))
                state = game.next_state(state, reply.action)
                if game.is_terminal(state):
                    records[key] = dict(
                        actions=history, value=float(game.terminal_value(state, key[1]))
                    )
                    del active[key]
                else:
                    active[key] = state, history
        if not active:
            break
    if active:
        raise RuntimeError("Unfinished comparison games")
    return [
        dict(opening=line, first=records[i, 0], second=records[i, 1])
        for i, (_, line) in enumerate(lines)
    ]


def score(pairs):
    values = np.array([[r[k]["value"] for k in ("first", "second")] for r in pairs])
    points = 0.5 * (1 + np.sign(values))
    return dict(
        wins=int((values > 0).sum()),
        draws=int((values == 0).sum()),
        losses=int((values < 0).sum()),
        score=float(points.mean()),
        as_first=float(points[:, 0].mean()),
        as_second=float(points[:, 1].mean()),
    )


def summary(
    rows,
    matches,
    *,
    fields=(
        "games",
        "moves",
        "targets",
        "updates",
        "simulations",
        "unique",
        "empty",
        "truncated",
        "selfplay_s",
        "learner_s",
        "total_s",
    ),
):
    totals = {
        arm: {k: sum(row[k] for row in rows if row["arm"] == arm) for k in fields}
        for arm in ("full", "caps")
    }
    rng = np.random.default_rng(34915)
    estimates = []
    for pairs in matches.values():
        points = np.array([score([p])["score"] for p in pairs])
        estimates.append(rng.choice(points, (10000, len(points))).mean(axis=1))
    interval = np.quantile(np.mean(estimates, axis=0), [0.025, 0.975])
    return dict(
        totals=totals,
        speedup=totals["full"]["total_s"] / totals["caps"]["total_s"],
        games_per_second_ratio=(totals["full"]["total_s"] * totals["caps"]["games"])
        / (totals["caps"]["total_s"] * totals["full"]["games"]),
        by_seed={s: score(p) for s, p in matches.items()},
        **score([pair for pairs in matches.values() for pair in pairs]),
        opening_ci95=interval.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="mps", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 71])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument(
        "--caps-multiplier",
        type=int,
        default=1,
        help="Play this many capped rounds for every full-search round.",
    )
    parser.add_argument("--probability", type=float, default=0.25)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--eval-sims", type=int, default=384)
    parser.add_argument("--opening", type=int, default=6)
    parser.add_argument("--monitor", type=Path)
    args = parser.parse_args()
    if not 0 < args.probability < 1:
        parser.error("The full-search probability must lie inside (0, 1).")
    if min(args.rounds, args.caps_multiplier, args.games, args.pairs) < 1:
        parser.error("Training rounds, game counts and multiplier must be positive.")
    if args.opening < 0 or args.eval_sims < 2:
        parser.error("Use a nonnegative opening length and at least two evaluation simulations.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Each training seed must be distinct.")
    torch.set_num_threads(1)
    raw = json.loads(args.config.read_text())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(
        json.dumps(dict(config=raw, args=vars(args)), default=str, indent=2)
    )
    monitor = None
    if args.monitor:
        for path in Path.cwd().glob(".codex-jobs/*/status.json"):
            if json.loads(path.read_text())["supervisor_pid"] == os.getppid():
                monitor = path.parent
                break

    def progress(phase, detail):
        print(time.strftime("%T"), phase, detail, flush=True)
        if monitor:
            subprocess.run(
                [
                    sys.executable,
                    str(args.monitor),
                    "update",
                    str(monitor),
                    "--phase",
                    phase,
                    "--message",
                    detail,
                ],
                stdout=subprocess.DEVNULL,
                check=False,
            )

    progress("Warm-up", "Discarding warm-up data and weights")
    warm = learner(raw, 99123, out / "warm", args.device)
    warm.config.mcts.simulations = 10
    train_round(warm, 0, args.games, 1.0)
    warm.logger.close()
    del warm
    rows, matches = [], {}
    for index, seed in enumerate(args.seeds):
        models = {k: learner(raw, seed, out / f"{seed}-{k}", args.device) for k in ("full", "caps")}
        for a, b in zip(
            models["full"].model.parameters(), models["caps"].model.parameters(), strict=True
        ):
            if not torch.equal(a, b):
                raise RuntimeError("Different initial weights")
        # Alternate block order and preserve the original sequence of seeds
        # and model publication cadence within each arm.
        completed = {"full": 0, "caps": 0}
        limits = {"full": args.rounds, "caps": args.rounds * args.caps_multiplier}
        for block_index in range(args.rounds):
            order = ["full"] + ["caps"] * args.caps_multiplier
            if (block_index + index) % 2:
                order.reverse()
            for arm in order:
                row = train_round(
                    models[arm],
                    completed[arm],
                    args.games,
                    1.0 if arm == "full" else args.probability,
                )
                completed[arm] += 1
                row.update(arm=arm, seed=seed, generation=completed[arm])
                rows.append(row)
                with (out / "rounds.jsonl").open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)
                progress(
                    f"Seed {seed} · {arm} · {completed[arm]}/{limits[arm]}",
                    f"{row['games']} games in {row['total_s']:.1f}s · {row['targets']} targets · "
                    f"{row['updates']} updates · {row['backend']}",
                )
        for arm, pipe in models.items():
            if not any(r["updates"] for r in rows if r["seed"] == seed and r["arm"] == arm):
                raise RuntimeError("No learning occurred")
            torch.save(
                dict(model_state_dict=pipe.model.state_dict(), config=asdict(pipe.config)),
                out / f"{seed}-{arm}.pt",
            )
            pipe.logger.close()
        pairs = matches[seed] = []
        lines = openings(models["full"].game, args.pairs, args.opening, seed)
        for start in range(0, args.pairs, 32):
            block = match(models, lines[start : start + 32], args.eval_sims, seed + start)
            pairs.extend(block)
            with (out / "matches.jsonl").open("a") as f:
                for p in block:
                    print(json.dumps(dict(seed=seed, **p)), file=f)
            progress(
                f"Seed {seed} · {len(pairs)}/{args.pairs} opening pairs",
                f"Random caps {score(pairs)['score']:.1%} · {args.eval_sims} simulations each",
            )
        result = summary(rows, matches)
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        progress(
            f"{index + 1}/{len(args.seeds)} seeds complete",
            f"Training {result['speedup']:.2f}x · random caps scored {result['score']:.1%}",
        )


if __name__ == "__main__":
    main()
