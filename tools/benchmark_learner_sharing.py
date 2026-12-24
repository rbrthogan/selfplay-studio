"""Measure actor contention and learner layouts on disposable, fixed-weight models.

Use --preflight to validate a trusted checkpoint on CPU. Normal trials never
publish weights. The device must be idle for meaningful sharing measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
from contextlib import contextmanager, suppress
from pathlib import Path
from statistics import median
from time import perf_counter

import benchmark_gpu_sharing as bench
import numpy as np
import torch

from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.tiers import TIER_SPECS
from selfplay.models.policy_value import load_model_state_dict
from selfplay.studio.packed_adamw import PackedAdamW
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.checkpoints import load_checkpoint_payload
from selfplay.training.value_guard import ValueHeadGuard
from selfplay.utils.device import synchronize_torch_device

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
LAYOUTS = ("nchw", "nhwc", "trunk", "input")
BASE = "fp32-nchw"


def fixture(args):
    bundle, states = bench.fixture(args.game, args.tier, args.decisions, args.seed, args.device)
    if args.checkpoint:
        digest = hashlib.sha256()
        with args.checkpoint.open("rb") as src:
            for block in iter(lambda: src.read(1048576), b""):
                digest.update(block)
        if digest.hexdigest() != args.sha256:
            raise ValueError("Checkpoint SHA-256 mismatch")
        chk = load_checkpoint_payload(args.checkpoint)
        cfg = load_experiment_config_from_mapping(chk["config"])
        if cfg.game != bundle.game.name or cfg.mcts.simulations != bundle.mcts_config.simulations:
            raise ValueError("Different game or simulation budget")
        load_model_state_dict(bundle.model, chk["model_state_dict"])
        bundle.mcts_config = cfg.mcts
        bundle.iteration = chk["iteration"]
    return bundle, states


class ChannelsLastReplay(ReplayBuffer):
    def sample_batch(self, *args, **kwargs):
        batch = super().sample_batch(*args, **kwargs)
        # ReplayBuffer bypasses _transfer_batch entirely for CPU tensors.
        if batch.states.device.type == "cpu":
            batch.states = batch.states.contiguous(memory_format=torch.channels_last)
        return batch

    @staticmethod
    def _transfer_batch(arrays, device, pending_sources=None):
        # The normal packed upload also materializes the transposed host view.
        packed = (arrays[0].transpose(0, 2, 3, 1), *arrays[1:])
        x, *targets = ReplayBuffer._transfer_batch(packed, device, pending_sources)
        return x.permute(0, 3, 1, 2), *targets


def _fp32(_module, _args, output):
    return output.float()


class MixedGuard(ValueHeadGuard):
    """Keep the original v3 loss, including both signed peaks, in float32."""

    def __init__(self, model, dtype, scale):
        super().__init__(version=3)
        self.model = model
        self.value_head = model.value_head
        self.dtype = dtype
        self.scale = scale
        for index in (1, 4):
            # Registered before the guard copies these outputs ahead of in-place ReLU.
            self.value_head[index].register_forward_hook(_fp32)
        if scale != 1:
            for param in model.parameters():
                param.register_hook(lambda grad: grad / scale)

    def __call__(self, states):
        with torch.autocast(states.device.type, dtype=self.dtype):
            logits, values = self.model(states)
        return logits.float(), values.float()

    def forward(self, model, states):
        logits, values, penalty, peaks = super().forward(self, states)
        if self.scale != 1:
            # Scale the three loss branches before backprop into low-precision ops.
            # Parameter hooks above unscale into FP32 before the production norm clip.
            for tensor in (logits, values, penalty):
                tensor.register_hook(lambda grad: grad * self.scale)
        return logits, values, penalty, peaks


def configure(trainer, variant, scale):
    precision, layout = variant.split("-")
    model = trainer.model
    if layout == "nhwc":
        model.to(memory_format=torch.channels_last)
    elif layout == "trunk":
        model.stem.to(memory_format=torch.channels_last)
        model.blocks.to(memory_format=torch.channels_last)
        # One shared conversion ahead of both heads.
        model.blocks.register_forward_hook(lambda _m, _a, out: out.contiguous())
    if layout != "nchw" and trainer.device.type == "mps":
        # NativeBatchNormBackward0 expects a view compatible with standard strides.
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.register_forward_pre_hook(lambda _m, args: args[0].contiguous())
    params = [p for group in trainer.optimizer.param_groups for p in group["params"]]
    if list(map(id, model.parameters())) != list(map(id, params)):
        raise ValueError("Layout conversion replaced optimizer parameters")
    trainer.value_guard = (
        ValueHeadGuard(version=3)
        if precision == "fp32"
        else MixedGuard(model, DTYPES[precision], scale if precision == "fp16" else 1)
    )


def learner(bundle, args, variant, *, audit=False):
    return bench._learner(
        bundle,
        args,
        configure=lambda trainer: configure(trainer, variant, args.scale),
        replay_type=ReplayBuffer if variant.endswith("-nchw") else ChannelsLastReplay,
        warmup_steps=0 if audit else 2,
        audit_steps=args.audit_steps,
    )


def check_optimizer(trainer):
    opt = trainer.optimizer
    if isinstance(opt, PackedAdamW) and (opt.disabled or opt.pack is None):
        raise ValueError("PackedAdamW fell back to stock AdamW")


def weights(model, *, gradients=False):
    tensors = (p.grad if gradients else p for p in model.parameters())
    return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in tensors])


def audit_variant(bundle, args, variant, initial, reference):
    """Untimed, independent rollouts. Reject broken arithmetic, report numerical drift."""
    prepare, _, _ = learner(bundle, args, variant, audit=True)
    trainer, replay = prepare()
    model = trainer.model
    precision, layout = variant.split("-")
    seen = {}

    def record(module, inputs, output):
        seen["input_nhwc"] = inputs[0].is_contiguous(memory_format=torch.channels_last)
        seen["conv_dtype"] = str(output.dtype)

    handle = model.stem[0].register_forward_hook(record)
    series = []
    for i in range(args.audit_steps):
        stats = trainer.train_iteration(replay, steps_override=1)
        if stats["sampled_examples"] != trainer.config.training.batch_size:
            raise ValueError("Incomplete audit update")
        if not i:
            handle.remove()
            # Compare directions before trajectories can diverge. These gradients
            # have been unscaled and clipped, and remain available after step().
            gradient = weights(model, gradients=True)
            if not np.isfinite(gradient).all() or not np.any(gradient):
                raise ValueError("Invalid first gradient")
            if seen["conv_dtype"] != str(DTYPES[precision]):
                raise ValueError(f"Unexpected convolution dtype {seen}")
            if layout != "nchw" and not seen["input_nhwc"]:
                raise ValueError("Requested channels-last input was lost")
        check_optimizer(trainer)
        reading = {
            k: stats[k]
            for k in (
                "total_loss",
                "policy_loss",
                "value_loss",
                "value_guard_loss",
                "gradient_norm_max_before_clip",
                "value_active_fraction",
                "value_hidden_active_fraction",
                "value_saturated_fraction",
            )
        }
        if (
            not all(math.isfinite(x) for x in reading.values())
            or reading["gradient_norm_max_before_clip"] <= 0
        ):
            raise ValueError(f"Invalid losses or gradients at update {i + 1}")
        series.append(reading)
    delta = weights(model) - initial
    norm = float(np.linalg.norm(delta))
    if not math.isfinite(norm) or not norm:
        raise ValueError("Invalid weight update")
    report = dict(
        **seen,
        optimizer=type(trainer.optimizer).__name__,
        updates=series,
        delta_l2=norm,
        unchanged_fraction=float(np.mean(delta == 0)),
        first_zero_gradient_fraction=float(np.mean(gradient == 0)),
    )
    if reference is not None:
        baseline, base_delta, base_gradient = reference
        report["first_gradient_cosine"] = float(
            np.dot(base_gradient, gradient)
            / (np.linalg.norm(base_gradient) * np.linalg.norm(gradient))
        )
        report["first_newly_zero_fraction"] = float(
            np.count_nonzero((base_gradient != 0) & (gradient == 0))
            / np.count_nonzero(base_gradient)
        )
        report["relative_update_error"] = (
            float(np.linalg.norm(delta - base_delta)) / baseline["delta_l2"]
        )
        report["max_abs_drift"] = {
            k: max(abs(a[k] - b[k]) for a, b in zip(series, baseline["updates"], strict=True))
            for k in series[0]
        }
    return report, delta, gradient


def audit(bundle, args):
    initial = weights(bundle.model)
    outcomes = {}
    reference = None
    for variant in args.variants:
        torch.manual_seed(args.seed)
        try:
            report, delta, gradient = audit_variant(bundle, args, variant, initial, reference)
            outcomes[variant] = report
            if variant == BASE:
                reference = report, delta, gradient
            del delta, gradient
            print(
                f"{variant} · {args.audit_steps} updates · {report['conv_dtype']} · "
                f"relative weight change error {report.get('relative_update_error', 0):.4g}",
                flush=True,
            )
        except (ValueError, RuntimeError, TypeError) as exc:
            if variant == BASE:
                raise
            outcomes[variant] = {"excluded": str(exc)}
            print(f"{variant} excluded · {exc}", flush=True)
    return outcomes


def trace_search(batch, trace, work, inputs):
    """Time synchronous logical calls only. A split queue requires different tracing."""
    original = batch._infer

    def timed(missing):
        start = perf_counter()
        original(missing)
        if missing:
            trace.append((start, perf_counter(), len(missing)))

    batch._infer = timed
    try:
        return work(*inputs)
    finally:
        del batch._infer


def worker(pipe, role, args):
    torch.set_num_threads(1)
    actor = role == "actor"
    bundle, states = fixture(args)
    methods = {}
    if actor:
        methods["actor"] = bench._search(bundle, states, args.seed, width=args.width)
    with pipe, torch.inference_mode(actor):
        while (variant := pipe.recv()) is not None:
            torch.manual_seed(args.seed)
            key = "actor" if actor else variant
            if key not in methods:
                methods[key] = learner(bundle, args, key)
            prepare, work, check = methods[key]
            inputs = prepare()
            trace = []
            synchronize_torch_device(bundle.device)
            pipe.send("ready")
            if pipe.recv() != "start":
                return
            start = perf_counter()
            result = trace_search(inputs[0].batch, trace, work, inputs) if actor else work(*inputs)
            synchronize_torch_device(bundle.device)
            end = perf_counter()
            pipe.send((start, end))
            if pipe.recv() != "check":
                return
            stats = check(*inputs, result)
            if actor:
                if stats["split"] or len(trace) != stats["batches"]:
                    raise ValueError("Incomplete batch trace or unsupported split queue")
                if args.device == "mps" and stats["backend"] != "Metal Winograd FP32":
                    raise ValueError(f"Unexpected actor backend {stats['backend']}")
                stats["trace"] = trace
            else:
                check_optimizer(inputs[0])
            pipe.send(dict(stats, start=start, end=end))
            del inputs, result, stats, trace


@contextmanager
def workers(args):
    ctx = mp.get_context("spawn")
    pipes = {}
    children = []
    try:
        for role in ("actor", "learner"):
            conn, remote = ctx.Pipe()
            child = ctx.Process(target=worker, args=(remote, role, args))
            child.start()
            remote.close()
            children.append(child)
            pipes[role] = conn
        yield pipes
    finally:
        for pipe in pipes.values():
            with suppress(OSError):
                pipe.send(None)
            pipe.close()
        for child in children:
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join()


def compare_trace(solo, concurrent):
    """Match by batch index and width. A call crossing either boundary stands alone."""
    learner_run = concurrent["learner"]
    groups = {name: [] for name in ("before", "during", "after", "boundary")}
    for control, trial in zip(solo["trace"], concurrent["actor"]["trace"], strict=True):
        t0, t1, width = trial
        if width != control[2]:
            raise ValueError("Actor batch mix changed")
        if t1 <= learner_run["start"]:
            phase = "before"
        elif t0 >= learner_run["end"]:
            phase = "after"
        elif t0 >= learner_run["start"] and t1 <= learner_run["end"]:
            phase = "during"
        else:
            phase = "boundary"
        groups[phase].append((control[1] - control[0], t1 - t0))
    result = {}
    for phase, rows in groups.items():
        if rows:
            solo_s, shared_s = map(sum, zip(*rows, strict=True))
            result[phase] = dict(
                calls=len(rows), solo_s=solo_s, shared_s=shared_s, ratio=shared_s / solo_s
            )
    return result


def measure(pipes, fingerprints, variant, mode):
    selected = {}
    if mode != "learner":
        selected["actor"] = pipes["actor"]
    # The actor must always match. Learner digests must match within each variant.
    label = "learner-" + variant
    if mode != "actor":
        selected[label] = pipes["learner"]
    results, wall = bench._group(selected, variant, fingerprints)
    if label in results:
        results["learner"] = results.pop(label)
    return dict(wall=wall, **results)


def summarize(rounds, variants):
    def ratio(xs):
        return dict(median=median(xs), above_one=sum(x > 1 for x in xs), pairs=len(xs))

    summary = {}
    for variant in variants:
        rows = [r[variant] for r in rounds]
        matched = {}
        for phase in ("during", "after"):
            times = [r["concurrent"]["phases"] for r in rows]
            ratios = [t[phase]["ratio"] for t in times if phase in t]
            matched[phase] = ratio(ratios) if ratios else None
        summary[variant] = dict(
            actor_shared_over_solo=ratio(
                [
                    r["concurrent"]["actor"]["seconds"] / pair["actor"]["wall"]
                    for r, pair in zip(rows, rounds, strict=True)
                ]
            ),
            learner_shared_over_solo=ratio(
                [r["concurrent"]["learner"]["seconds"] / r["learner"]["wall"] for r in rows]
            ),
            matched_inference=matched,
            learner_speedup=ratio(
                [r[BASE]["learner"]["wall"] / r[variant]["learner"]["wall"] for r in rounds]
            ),
            joint_speedup=ratio(
                [r[BASE]["concurrent"]["wall"] / r[variant]["concurrent"]["wall"] for r in rounds]
            ),
        )
    return summary


def save(path, report):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False) + "\n")
    tmp.replace(path)


def run_trials(args, report):
    variants = [v for v in args.variants if "excluded" not in report["audit"][v]]
    fingerprints = {}
    with workers(args) as pipes:
        for variant in variants:
            measure(pipes, fingerprints, variant, "concurrent")
        schedule = [(BASE, "actor")] + [
            (variant, mode) for variant in variants for mode in ("learner", "concurrent")
        ]
        for i in range(args.pairs):
            pair = {v: {} for v in variants}
            for variant, mode in schedule if i % 2 == 0 else schedule[::-1]:
                trial = measure(pipes, fingerprints, variant, mode)
                print(
                    f"{i + 1}/{args.pairs} · {mode} · {variant} · {trial['wall']:.3f}s", flush=True
                )
                if mode == "actor":
                    pair["actor"] = trial
                else:
                    pair[variant][mode] = trial
            for variant in variants:
                concurrent = pair[variant]["concurrent"]
                concurrent["phases"] = compare_trace(pair["actor"]["actor"], concurrent)
            report["rounds"].append(pair)
            report["summary"] = summarize(report["rounds"], variants)
            save(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    parser.add_argument("--game", default="go9x9")
    parser.add_argument("--tier", choices=TIER_SPECS, default="Nano")
    parser.add_argument("--decisions", type=int, default=64)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--audit-steps", type=int, default=16)
    parser.add_argument("--scale", type=float, default=128)
    parser.add_argument("--seed", type=int, default=801)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[f"{d}-{layout}" for d in DTYPES for layout in LAYOUTS],
        default=[BASE],
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.variants = list(dict.fromkeys([BASE, *args.variants]))
    if bool(args.checkpoint) != bool(args.sha256):
        parser.error("Supply both a trusted checkpoint path and its SHA-256")
    if min(args.width, args.decisions, args.pairs, args.audit_steps) < 1 or args.width > 16:
        parser.error("Use positive counts and at most 16 slots for synchronous tracing")
    if not math.isfinite(args.scale) or args.scale < 1:
        parser.error("Invalid static FP16 loss scale")
    if args.preflight and args.device != "cpu":
        parser.error("Preflight is CPU only")
    if not args.preflight and (not args.output or args.output.exists()):
        parser.error("Supply a new --output path")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    torch.set_num_threads(1)
    bundle, states = fixture(args)
    if args.preflight:
        with torch.inference_mode():
            x = torch.from_numpy(bundle.game.encode_state(states[0])).unsqueeze(0)
            if not all(t.isfinite().all() for t in bundle.model(x)):
                raise ValueError("Non-finite model output")
        print(
            args.game,
            args.tier,
            "iteration",
            getattr(bundle, "iteration", None),
            len(states),
            "decisions",
            bundle.mcts_config.simulations,
            "simulations",
        )
        return
    report = dict(
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        torch_version=str(torch.__version__),
        iteration=getattr(bundle, "iteration", None),
        rounds=[],
        audit=audit(bundle, args),
    )
    save(args.output, report)
    if not args.audit_only:
        del bundle, states
        if args.device == "mps":
            torch.mps.empty_cache()
        run_trials(args, report)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
