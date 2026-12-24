"""Measure the Studio learner in isolation with real model tiers and legal Connect 4 data.

Usage: python tools/benchmark_learner.py --device mps --tier Small Medium
For an isolated CUDA or ROCm upload trial, choose --device cuda:0 --variants async cuda_pinned.
The optional candidate stages distinct pinned rows until each synchronized window completes.
Alternate variants over equal step counts using the production training loop.
The full curriculum, self-play search and checkpoint IO are outside this timing.
First-step costs and forced-barrier profiling are excluded from steady-state rates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from selfplay.config.tiers import build_tier_config, parse_tier
from selfplay.core.types import TrainingExample
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.probe import GameProbe
from selfplay.training.buffer import _MAX_PENDING_BYTES, ReplayBuffer, ReplayGame
from selfplay.training.pipeline import TorchTrainerBackend
from selfplay.utils.device import resolve_torch_device, synchronize_torch_device

VARIANTS = (
    "four",
    "packed",
    "async",
    "nhwc",
    "nhwc_input",
    "nhwc_trunk",
    "foreach",
    "fused",
    "compile",
    "async_foreach",
    "cuda_pinned",
)


def fixtures(game, minimum, seed):
    """Use complete games with deterministic legal policy targets. No search in timing."""
    rng = np.random.default_rng(seed)
    games = []
    count = 0
    while count < minimum:
        state = game.initial_state()
        history = []
        while not game.is_terminal(state):
            actions = game.legal_actions(state)
            action = int(rng.choice(actions))
            mask = game.canonicalize_policy(state, game.legal_action_mask(state))
            target = np.zeros_like(mask)
            target[game.canonicalize_action(state, action)] = 1.0
            history.append((game.encode_state(state), target, game.current_player(state), mask))
            state = game.next_state(state, action)
        kind = "decisive" if game.terminal_value(state, 0) else "draw"
        examples = tuple(
            TrainingExample(
                obs,
                target,
                game.terminal_value(state, player),
                player,
                mask,
                {"outcome_kind": kind},
            )
            for obs, target, player, mask in history
        )
        n = len(examples)
        games.append(ReplayGame(len(games) + 1, 0, 0.0, n, n, kind, examples))
        count += n
    return games


class TrialReplay(ReplayBuffer):
    """Vary the transfer only, preserving the production budgeted sampler."""

    def __init__(self, variant, games):
        super().__init__(sum(game.example_count for game in games), max_replay_passes_per_game=8)
        self.extend_games(games)
        self.variant = variant

    def _transfer_batch(self, arrays, device, pending_sources=None):
        if self.variant == "four":
            return tuple(torch.from_numpy(a).to(device) for a in arrays)
        if self.variant in ("async", "async_foreach"):
            return super()._transfer_batch(arrays, device, pending_sources)
        if self.variant.startswith("nhwc"):
            states = arrays[0].transpose(0, 2, 3, 1)
            inputs = super()._transfer_batch((states, *arrays[1:]), device)
            return (inputs[0].permute(0, 3, 1, 2), *inputs[1:])
        return super()._transfer_batch(arrays, device)


class PinnedReplay(TrialReplay):
    """Reuse a bounded upload slab only after the benchmark's existing device fence."""

    def __init__(self, games, capacity):
        super().__init__("cuda_pinned", games)
        self.capacity = capacity
        self.slab = None
        self.owner = None
        self.issued = 0

    def _transfer_batch(self, arrays, device, pending_sources=None):
        if device.type != "cuda" or device.index is None or pending_sources is None:
            raise RuntimeError("Pinned trial needs an indexed CUDA or ROCm device and a queue")
        if (
            self.issued >= self.capacity
            or len(pending_sources) != self.issued
            or (self.owner is not None and pending_sources is not self.owner)
        ):
            raise RuntimeError("Cannot reuse a live upload window")
        shapes = tuple(a.shape for a in arrays)
        if self.slab is None:
            width = sum(a.size for a in arrays)
            if self.capacity * width * np.dtype(np.float32).itemsize > _MAX_PENDING_BYTES:
                raise RuntimeError("Pinned upload window exceeds replay limit. Reduce steps")
            with torch.cuda.device(device):
                slab = torch.empty(
                    (self.capacity, width), device="cpu", dtype=torch.float32, pin_memory=True
                )
                if not slab.is_pinned():
                    raise RuntimeError("Expected pinned host memory")
            self.slab, self.device, self.shapes = slab, device, shapes
        if device != self.device or shapes != self.shapes:
            raise RuntimeError("Upload device or batch shapes changed")
        source = self.slab[self.issued]
        np.concatenate([a.reshape(-1) for a in arrays], out=source.numpy(), casting="no")
        self.owner = pending_sources
        self.issued += 1
        pending_sources.append(source)
        packed = source.to(device, non_blocking=True)
        parts = packed.split([a.size for a in arrays])
        return tuple(part.view(shape) for part, shape in zip(parts, shapes, strict=True))

    def finish_window(self, device, count):
        if self.slab is None or self.issued != count or device != self.device:
            raise RuntimeError("Pinned transfer count or device changed")
        synchronize_torch_device(device)
        self.owner = None
        self.issued = 0


def profile_step(trainer, replay, device):
    """An extra diagnostic step with barriers. Never included in paired throughput."""
    phases = {}
    stamp = perf_counter()

    def mark(name):
        nonlocal stamp
        synchronize_torch_device(device)
        now = perf_counter()
        phases[name] = (now - stamp) * 1000
        stamp = now

    def timed(fn, before, after):
        def run(*args, **kwargs):
            if before:
                mark(before)
            out = fn(*args, **kwargs)
            mark(after)
            return out

        return run

    clip = torch.nn.utils.clip_grad_norm_
    optim = trainer.optimizer
    with (
        patch.object(replay, "sample_batch", timed(replay.sample_batch, None, "replay")),
        patch.object(
            torch.Tensor, "backward", timed(torch.Tensor.backward, "forward_loss", "backward")
        ),
        patch.object(torch.nn.utils, "clip_grad_norm_", timed(clip, None, "clip")),
        patch.object(optim, "step", timed(optim.step, None, "adamw")),
    ):
        synchronize_torch_device(device)
        stamp = perf_counter()
        trainer.train_iteration(replay, steps_override=1)
        mark("loss_sync_metrics")
    return phases


def trial(args, cfg, device, game, games, variant):
    torch.manual_seed(args.seed)
    model = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model).to(device)
    if variant == "nhwc":
        model.to(memory_format=torch.channels_last)
    if variant == "nhwc_trunk":
        model.stem.to(memory_format=torch.channels_last)
        model.blocks.to(memory_format=torch.channels_last)

        def channels_first(module, args):
            return args[0].contiguous()

        model.policy_head.register_forward_pre_hook(channels_first)
        model.value_head.register_forward_pre_hook(channels_first)
    if variant == "compile":
        if device.type != "cuda":
            raise ValueError("This compile experiment requires CUDA.")
        model.compile(mode="reduce-overhead", dynamic=False)
    trainer = TorchTrainerBackend(model, cfg, device, np.random.default_rng(args.seed))
    if variant in ("foreach", "fused", "async_foreach"):
        opt_key = "foreach" if variant.endswith("foreach") else "fused"
        trainer.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            **{opt_key: True},
        )
    replay = (
        PinnedReplay(games, max(args.warmup, args.steps))
        if variant == "cuda_pinned"
        else TrialReplay(variant, games)
    )
    initial_budget = replay.remaining_sample_budget()
    metrics = []

    def train(count):
        synchronize_torch_device(device)
        start = perf_counter()
        try:
            entry = trainer.train_iteration(replay, steps_override=count)
        except BaseException:
            # Drain any submitted copies while the benchmark still owns the slab.
            if isinstance(replay, PinnedReplay):
                synchronize_torch_device(device)
            raise
        if isinstance(replay, PinnedReplay):
            replay.finish_window(device, count)
        else:
            synchronize_torch_device(device)
        elapsed = (perf_counter() - start) * 1000
        if entry["sampled_examples"] != count * cfg.training.batch_size:
            raise RuntimeError("Training budget changed")
        metrics.append(entry)
        return elapsed

    warm = train(args.warmup)
    ms = train(args.steps) / args.steps
    budget = dict(replay._remaining_sample_budget_by_game)
    counted = (args.steps + args.warmup) * cfg.training.batch_size
    # Fully spent games leave the buffer and shrink len(replay) during a window.
    if sum(budget.values()) != initial_budget - counted:
        raise RuntimeError("Replay budget changed")
    model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt_state = {
        f"{i}.{key}": value.detach().cpu().clone()
        for i, values in trainer.optimizer.state_dict()["state"].items()
        for key, value in values.items()
    }
    phases = profile_step(trainer, replay, device) if args.profile else {}
    return (
        ms,
        warm,
        phases,
        replay.slab.nbytes if isinstance(replay, PinnedReplay) else 0,
        (metrics, budget, trainer.rng.bit_generator.state, model_state, opt_state),
    )


def compare(reference, result, *, strict=False):
    metrics, budget, rng, model, adam = result
    expected, old_budget, old_rng, old_model, old_adam = reference
    if budget != old_budget or rng != old_rng:
        raise RuntimeError("Replay budget or RNG changed")
    losses = ("total_loss", "policy_loss", "value_loss")
    if not all(math.isfinite(entry[k]) for entry in metrics for k in losses):
        raise RuntimeError("Non-finite training loss")
    delta = max(
        abs(now[k] - old[k]) for now, old in zip(metrics, expected, strict=True) for k in losses
    )
    if any(
        now[k] != old[k]
        for now, old in zip(metrics, expected, strict=True)
        for k in now
        if k not in losses
    ):
        raise RuntimeError("Training counters changed")

    def error(left, right):
        if left.keys() != right.keys():
            raise RuntimeError("State keys changed")
        if strict:
            for k, value in left.items():
                target = right[k]
                if (
                    value.dtype != target.dtype
                    or value.shape != target.shape
                    or not torch.equal(
                        value.reshape(-1).view(torch.uint8), target.reshape(-1).view(torch.uint8)
                    )
                ):
                    raise RuntimeError(f"Training state changed at {k}")
        return float(torch.stack([(left[k] - right[k]).abs().max() for k in left]).max())

    errors = {"loss": delta, "weights_bn": error(model, old_model), "adamw": error(adam, old_adam)}
    if not all(math.isfinite(x) for x in errors.values()):
        raise RuntimeError("Non-finite training output")
    if strict and metrics != expected:
        raise RuntimeError("Training metrics changed")
    return errors


def measure(args, tier, device):
    strict = "cuda_pinned" in args.variants
    game = create_game("connect4")
    probe = GameProbe(game, rollouts=32, seed=args.seed).run()
    cfg = build_tier_config(game.name, tier, probe, device=str(device), seed=args.seed)
    batch = cfg.training.batch_size
    if strict:
        fields = math.prod(game.observation_shape) + 2 * game.action_size + 1
        limit = _MAX_PENDING_BYTES // (fields * batch * np.dtype(np.float32).itemsize)
        if max(args.steps, args.warmup) > limit:
            raise ValueError(f"{tier} permits at most {limit} steps per pinned window")
    size = max(batch * 4, math.ceil(batch * (args.steps + args.warmup + 1) / 8))
    games = fixtures(game, size, args.seed)
    reference = None
    data = {v: [] for v in args.variants}
    for i in range(args.pairs):
        for variant in args.variants if i % 2 == 0 else reversed(args.variants):
            if data[variant] and "error" in data[variant][0]:
                continue
            try:
                ms, warm, phases, pinned_bytes, result = trial(
                    args, cfg, device, game, games, variant
                )
            except (RuntimeError, ValueError, NotImplementedError) as error:
                if strict or i or variant == args.variants[0]:
                    raise
                data[variant].append({"error": str(error)})
                print(variant, "FAILED", error, flush=True)
                continue
            if reference is None:
                reference = result
            errors = compare(reference, result, strict=strict)
            data[variant].append(dict(step_ms=ms, warm_ms=warm, phases_ms=phases, max_abs=errors))
            if strict:
                data[variant][-1]["pinned_bytes"] = pinned_bytes
            print(tier, i + 1, variant, round(ms, 3), "ms/step", errors, flush=True)
            del result
    base = args.variants[0]
    summary = {}
    for v, runs in data.items():
        if "error" in runs[0]:
            continue
        speed = median(a["step_ms"] / b["step_ms"] for a, b in zip(data[base], runs, strict=True))
        exact = all(not any(r["max_abs"].values()) for r in runs)
        breakdown = {
            k: round(median(r["phases_ms"][k] for r in runs), 3) for k in runs[0]["phases_ms"]
        }
        summary[v] = {
            "paired_speedup": speed,
            "exact": exact,
            "median_step_ms": median(r["step_ms"] for r in runs),
            "median_phases_ms": breakdown,
        }
        print(
            tier,
            v,
            round(speed, 3),
            "x paired",
            "exact" if exact else "DRIFT",
            breakdown,
            flush=True,
        )
    if strict:
        # Keep setup cost visible even if the steady state improves. Pair i
        # and pair i+1 run in reverse order but share the same initial state.
        paired = list(zip(data["async"], data["cuda_pinned"], strict=True))
        wins = sum(a["step_ms"] > b["step_ms"] for a, b in paired)
        timed = summary["cuda_pinned"]
        timed["wins"] = wins
        timed["including_warmup"] = median(
            (a["warm_ms"] + args.steps * a["step_ms"]) / (b["warm_ms"] + args.steps * b["step_ms"])
            for a, b in paired
        )
        timed["cleared"] = (
            len(paired) >= 6 and wins * 6 >= len(paired) * 5 and timed["paired_speedup"] >= 1.05
        )
    return dict(batch=batch, tier=tier, baseline=base, results=data, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="mps, cuda, cuda:0, or cpu")
    parser.add_argument("--tier", nargs="+", type=parse_tier, default=["Small"])
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS[:3]))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.pairs) <= 0 or len(set(args.variants)) != len(
        args.variants
    ):
        parser.error("Use positive counts and unique variants")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = resolve_torch_device(args.device)
    if device.type == "cpu" and set(args.variants) - {"packed", "foreach", "fused"}:
        parser.error("For CPU smoke tests, specify --variants packed foreach fused")
    print(torch.__version__, device, flush=True)
    report = dict(torch_version=torch.__version__, device=str(device), settings=vars(args), runs=[])
    if "cuda_pinned" in args.variants:
        if args.variants != ["async", "cuda_pinned"] or args.pairs % 2:
            parser.error("Use --variants async cuda_pinned with an even number of pairs")
        if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
            parser.error("Specify an available CUDA or ROCm card, e.g. --device cuda:0")
        report.update(
            gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda, hip=torch.version.hip
        )
    for tier in args.tier:
        report["runs"].append(measure(args, tier, device))
        if args.output:
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
