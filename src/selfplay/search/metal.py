"""Optional Apple silicon inference for immutable, folded board networks.

The native entry points accept only copied float32 bytes. Neither a tensor pointer
nor a mutable learner parameter is shared with the compiled graph.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings

import numpy as np
import torch

try:
    from selfplay.search import _metal
except ImportError:
    _metal = None


def _parameters(model):
    def convolution(layer, scale=1.0):
        # PyTorch OIHW -> Metal HWIO. Move a fixed residual multiplier into
        # the last affine projection, after folding batch normalization.
        weight = layer.weight.permute(2, 3, 1, 0)
        yield weight if scale == 1 else weight * scale
        yield layer.bias if scale == 1 else layer.bias * scale

    yield from convolution(model.stem)
    for block in model.blocks:
        yield from convolution(block.first)
        yield from convolution(block.second, block.scale)
    yield from convolution(model)
    # The policy projection has two planes. Its Metal input is interleaved by
    # cell instead of flattened by plane, so permute the dense weights once.
    yield model.policy.weight.T.reshape(2, -1, model.policy.out_features).transpose(0, 1)
    yield model.policy.bias
    for layer in (model.hidden, model.out):
        yield layer.weight.T
        yield layer.bias


# (batch, height, width, planes, actions, channels, residual blocks, value width).
# The native side independently checks both layouts and the exact packed byte count.
_PREVIEW_LAYOUTS = {
    (12, 6, 7, 5, 7, 24, 1, 64),
    (12, 3, 12, 6, 36, 24, 1, 64),
}


class PreviewLease:
    """One synchronous snapshot. Transfer its graph only after every search drains."""

    @classmethod
    def start(cls, profile, pipeline):
        if (
            profile != "preview"
            or sys.platform != "darwin"
            or os.getenv("SELFPLAY_MPS_PREVIEW_REUSE", "on") != "on"
            or os.getenv("SELFPLAY_NO_METAL") == "1"
            or torch.__version__.partition("+")[0] != "2.10.0"
            or pipeline.device.type != "mps"
            or pipeline.self_play_device.type != "mps"
            or pipeline.config.training.mode != "synchronous"
            or pipeline.config.self_play.workers != 1
            or not all(
                callable(getattr(_metal, name, None))
                for name in ("_create_preview", "_retire_preview", "_retarget_preview")
            )
        ):
            return None
        planes, height, width = pipeline.game.observation_shape
        model = pipeline.config.model
        layout = (
            pipeline.config.self_play.games_per_iteration,
            height,
            width,
            planes,
            pipeline.game.action_size,
            model.channels,
            model.residual_blocks,
            model.value_hidden_size,
        )
        return cls(layout) if layout in _PREVIEW_LAYOUTS else None

    def __init__(self, layout, ticket=None):
        self.layout, self.ticket = layout, ticket
        self.owner = threading.current_thread()
        self.consumed = False
        self.handle = None

    def create(self, *args):
        if self.consumed or self.owner is not threading.current_thread():
            raise ValueError("Invalid preview lease")
        self.consumed = True
        ticket, self.ticket = self.ticket, None
        # Compare the actual frozen model and tensor dimensions to the approved layout.
        if args[:-1] != self.layout:
            raise ValueError("Wrong preview layout")
        try:
            self.handle = (
                _metal._create_preview(*args)
                if ticket is None
                else _metal._retarget_preview(ticket, *args)
            )
        except OSError as exc:
            raise RuntimeError("Cannot create the preview graph") from exc
        return self.handle

    def discard(self):
        if self.owner is threading.current_thread():
            self.consumed = True
            self.handle = self.ticket = None

    def retire(self, policy):
        if policy is None:
            self.discard()
            return None
        if (
            self.owner is not threading.current_thread()
            or self.handle is None
            or policy.handle is not self.handle
            or policy.during is not None
        ):
            return None
        handle, self.handle = self.handle, None
        try:
            ticket = _metal._retire_preview(handle)
        except (RuntimeError, ValueError, OSError):
            warnings.warn("Cannot retain the Metal graph. Rebuilding next round.", stacklevel=2)
            return None
        return PreviewLease(self.layout, ticket)


def _probe(rng, width, shape):
    return rng.integers(0, 2, size=(width, *shape), dtype=np.int8).astype(np.float32)


def _reference(model, sample):
    logits, values = model(torch.from_numpy(sample).to(model.stem.weight.device))
    expected = torch.cat((logits, values[:, None]), dim=1).cpu().numpy()
    if not np.isfinite(expected).all():
        raise RuntimeError("Non-finite reference predictions")
    return expected


# Maximum change in the probability of any subset of legal moves and
# absolute error in the [-1, 1] estimate. These budgets apply per board.
_POLICY_TV_LIMIT = 2e-4
_VALUE_LIMIT = 2e-4


def _policy_tv_bound(reference, actual):
    """Bound softmax total variation for every possible legal-action mask.

    Interpolate the logits by adding t * error. For any event of probability p,
    its derivative is p*(1-p) times the difference in mean error inside and
    outside that event. This is at most a quarter of the error range. Integrate
    from 0 to 1. Restricting to legal moves can only shrink that range.
    """
    error = np.subtract(actual, reference, dtype=np.float64)
    # Round outwards even if subtracting very different magnitudes lost bits.
    high = np.nextafter(error.max(axis=1), np.inf)
    low = np.nextafter(error.min(axis=1), -np.inf)
    return (high - low) * 0.25


def _search_check(expected, actual):
    """Return a rejection reason and whether to sample more boards."""
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise RuntimeError("Invalid Metal predictions")
    policy = _policy_tv_bound(expected[:, :-1], actual[:, :-1]).max()
    value = np.abs(np.subtract(actual[:, -1], expected[:, -1], dtype=np.float64)).max()
    if np.any(np.abs(actual[:, -1]) > 1):
        return "position value outside [-1, 1]", False
    if policy > _POLICY_TV_LIMIT or value > _VALUE_LIMIT:
        return f"policy probability bound {policy:.3g}, value error {value:.3g}", False
    return None, policy > _POLICY_TV_LIMIT / 2 or value > _VALUE_LIMIT / 2


def _mismatch(expected, actual):
    """Retain the original FP32 comparison order and report each head separately."""
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise RuntimeError("Invalid Metal predictions")
    failed = ~np.isclose(expected, actual, rtol=2e-5, atol=2e-5)
    if failed.any():
        scores = int(failed[:, :-1].sum())
        values = int(failed[:, -1].sum())
        return (
            f"{scores} policy score{'s' if scores != 1 else ''} and "
            f"{values} value{'s' if values != 1 else ''} outside tolerance"
        )
    return None


class MetalPolicy:
    during = None
    winograd = False
    hybrid = False

    def __init__(
        self, model, batch, shape, *, lease=None, fp16=False, winograd=False, hybrid=False
    ):
        planes, height, width = shape
        self.fp16 = fp16
        self.winograd = winograd
        self.hybrid = hybrid
        self.actions = model.policy.out_features
        self.input = np.empty((batch, height, width, planes), dtype=np.float32)
        self.planes = self.input.transpose(0, 3, 1, 2)
        packed = torch.cat([part.reshape(-1) for part in _parameters(model)])
        args = (
            batch,
            height,
            width,
            planes,
            self.actions,
            model.stem.out_channels,
            len(model.blocks),
            model.hidden.out_features,
            packed.detach().cpu().numpy().tobytes(),
        )
        if winograd or hybrid:
            from selfplay.search.metal_kernels import WINOGRAD

            create = _metal._create_hybrid if hybrid else _metal._create_winograd
            self.handle = create(*args, WINOGRAD.encode("utf-8"))
        elif fp16:
            from selfplay.search.metal_kernels import POLICY

            self.handle = _metal._create_fp16(*args, POLICY.encode("utf-8"))
        else:
            create = _metal.create if lease is None else lease.create
            self.handle = create(*args)

    # A queue is optional even on Winograd. Older extensions and other model
    # layouts keep their original, synchronous prediction path.
    queue_mode = "off"

    def submit(self, arrays):
        count = len(arrays)
        self.planes[:count] = arrays
        _metal._queue_winograd(self.handle, self.input[:count].tobytes())

    def receive(self, count):
        data = _metal._queue_winograd(self.handle)
        out = np.frombuffer(data, np.float32).reshape(count, self.actions + 1)
        if not np.isfinite(out).all():
            raise RuntimeError("Non-finite queued Metal predictions")
        return out

    def drain(self):
        _metal._queue_winograd(self.handle, None)

    def _check_queue(self, sample, full):
        """Require the same raw policy and value bits on both buffers."""
        mode = os.getenv("SELFPLAY_MPS_QUEUE", "auto")
        if (
            mode not in ("auto", "on")
            or os.getenv("SELFPLAY_OVERLAP") == "0"
            or len(sample) != 32
            or not hasattr(_metal, "_queue_winograd")
        ):
            return
        try:
            self.submit(sample[:16])
            self.submit(sample[16:])
            first, second = self.receive(16), self.receive(16)
            if first.tobytes() + second.tobytes() == full.tobytes():
                self.queue_mode = mode
        except (RuntimeError, ValueError):
            # Failure of the optional queue does not invalidate the verified
            # full-width policy.
            self.queue_mode = "off"
        finally:
            self.drain()

    def predict(self, arrays):
        count = len(arrays)
        self.planes[:count] = arrays
        # Winograd pads the final tile matrix on device. A partial batch can
        # contain any positive number of boards, even for an odd-sized grid.
        rows = count if self.winograd or self.hybrid else len(self.input)
        self.input[count:rows].fill(0)
        data = self.input[:rows].tobytes()
        if self.during is not None and hasattr(_metal, "predict_during"):
            output = _metal.predict_during(self.handle, data, self.during)
        else:
            output = _metal.predict(self.handle, data)
        matrix = np.frombuffer(output, np.float32).reshape(rows, self.actions + 1)
        if not np.isfinite(matrix[:count]).all():
            raise RuntimeError("Non-finite Metal predictions")
        # A single cached row shouldn't keep a large, mostly empty output alive.
        return matrix[:count].copy() if count * 2 < len(matrix) else matrix[:count]

    @classmethod
    @torch.inference_mode()
    def prepare(
        cls, model, width, shape, *, lease=None, adaptive=False, ordered=False, observations=None
    ):
        """Validate one frozen snapshot before allowing it to serve search."""
        if _metal is None or os.environ.get("SELFPLAY_NO_METAL") == "1" or not 1 <= width <= 128:
            return None
        from selfplay.models.policy_value import _FrozenPolicy

        if not isinstance(model, _FrozenPolicy) or model.stem.weight.dtype != torch.float32:
            return None
        if lease is not None:
            candidate = cls._validated(model, width, shape, lease)
            if candidate is not None:
                return candidate
            # The ticket may already be spent. Drop it and retry once on a fresh
            # graph, before any game rows have been served by this snapshot.
            lease.discard()
            warnings.warn("Metal preview reuse failed. Rebuilding the graph.", stacklevel=2)
        if (
            lease is None
            and not adaptive
            and os.getenv("SELFPLAY_MPS_WINOGRAD", "auto") != "off"
            and _winograd_layout(model, width, shape)
            and not _large_layout(model, width, shape)
        ):
            return cls._verified_winograd(model, width, shape, ordered, observations)
        # Adaptive batches require byte-identical predictions at both widths.
        # The tuned half stack only has a 32-row kernel.
        if (
            lease is None
            and not adaptive
            and os.getenv("SELFPLAY_MPS_STACK", "fp16") == "fp16"
            and hasattr(_metal, "_create_fp16")
            and _large_layout(model, width, shape)
        ):
            candidate = cls._validated(model, width, shape, None, fp16=True)
            if candidate is not None:
                return candidate
            warnings.warn("FP16 stack verification failed. Trying FP32.", stacklevel=2)
        candidate = cls._validated(model, width, shape, None)
        if candidate is None:
            warnings.warn(
                "Metal graph verification failed. Using PyTorch on the GPU.", stacklevel=2
            )
        if (
            candidate is not None
            and adaptive
            and lease is None
            and _large_layout(model, width, shape)
        ):
            # Delay construction until enough small batches have been observed.
            @torch.inference_mode()
            def make():
                return cls._validated(model, 24, shape, None)

            return _LargeBatch(candidate, make, shape)
        return candidate

    @classmethod
    def _verified_winograd(cls, model, width, shape, ordered, observations):
        # Retry the exact failing inputs, including real observations, on
        # every fallback. References live only until this snapshot is ready.
        strict = os.getenv("SELFPLAY_MPS_WINOGRAD") == "strict"
        references = []
        checks = 2 if observations is not None else 1

        def verify(candidate):
            nonlocal checks
            # Regenerate the same inputs instead of retaining up to eight
            # full tensors for a large custom board.
            rng = np.random.default_rng(42)
            index = 0
            while index < checks:
                sample = _probe(rng, width, shape)
                if index == 1 and observations is not None:
                    sample[: len(observations)] = observations
                if index == len(references):
                    references.append(_reference(model, sample))
                expected = references[index]
                actual = candidate.predict(sample)
                if strict:
                    mismatch = _mismatch(expected, actual)
                    near_limit = not np.allclose(expected, actual, rtol=1e-5, atol=1e-5)
                else:
                    mismatch, near_limit = _search_check(expected, actual)
                if mismatch:
                    return mismatch
                if index == 0 and candidate.winograd and ordered:
                    queue_probe = sample, actual
                # Near the limit, one lucky batch can hide numerical drift.
                # This threshold only increases coverage, never the tolerance.
                if near_limit:
                    checks = 8
                index += 1
            if candidate.winograd and ordered:
                candidate._check_queue(*queue_probe)
            return None

        failure = "Winograd verification failed"
        try:
            candidate = cls(model, width, shape, winograd=True)
            reason = verify(candidate)
            if not reason:
                return candidate
            # Only try the hybrid on finite numerical mismatches. Release the
            # transformed filters before allocating another stack.
            del candidate
            if len(model.blocks) >= 8 and hasattr(_metal, "_create_hybrid"):
                failure += f" ({reason}). Hybrid verification failed"
                candidate = cls(model, width, shape, hybrid=True)
                checks = max(checks, 2)
                mismatch = verify(candidate)
                if not mismatch:
                    warnings.warn(
                        f"Winograd verification failed ({reason}). "
                        "Using verified Metal hybrid FP32.",
                        stacklevel=3,
                    )
                    return candidate
                reason = mismatch
        except (RuntimeError, ValueError, OverflowError) as exc:
            reason = f"{type(exc).__name__} {exc}"
        candidate = None
        warnings.warn(f"{failure} ({reason}). Trying MPSGraph.", stacklevel=3)
        try:
            candidate = cls(model, width, shape)
            reason = verify(candidate)
            if not reason:
                return candidate
        except (RuntimeError, ValueError, OverflowError) as exc:
            reason = f"{type(exc).__name__} {exc}"
        warnings.warn(
            f"Metal graph verification failed ({reason}). Using PyTorch on the GPU.",
            stacklevel=3,
        )
        return None

    @classmethod
    def _validated(cls, model, width, shape, lease, *, fp16=False):
        try:
            if fp16:
                candidate = cls(model, width, shape, fp16=True)
            elif lease is not None:
                candidate = cls(model, width, shape, lease=lease)
            else:
                candidate = cls(model, width, shape)
            # Fixed local randomness keeps the experiment RNG streams untouched.
            rng = np.random.default_rng(42)
            sample = _probe(rng, width, shape)
            actual = candidate.predict(sample)
            expected = _reference(model, sample)
            if fp16:
                # Check raw logits and bounded values separately. These are
                # numerical sanity limits, not a guarantee of matching moves.
                if (
                    np.isfinite(expected).all()
                    and np.allclose(expected[:, :-1], actual[:, :-1], rtol=0.01, atol=0.05)
                    and np.max(np.abs(expected[:, -1] - actual[:, -1])) <= 0.03
                ):
                    return candidate
            elif not _mismatch(expected, actual):
                return candidate
        except (RuntimeError, ValueError, OverflowError):
            pass
        return None


def winograd_support() -> str:
    """Check the installation before testing individual model layouts and weights."""
    if os.getenv("SELFPLAY_NO_METAL") == "1" or os.getenv("SELFPLAY_MPS_WINOGRAD") == "off":
        return "disabled"
    return _winograd_runtime()


def _winograd_runtime():
    if not hasattr(_metal, "_create_winograd"):
        return "missing"
    if torch.__version__.partition("+")[0] != "2.10.0":
        return "runtime"
    return "available"


def _winograd_layout(model, width, shape):
    """Match the native bounds for folded Small through XL board networks."""
    return (
        1 <= width <= 64
        and len(shape) == 3
        and 1 <= shape[0] <= 128
        and 1 <= shape[1] <= 19
        and 1 <= shape[2] <= 19
        and 1 <= model.policy.out_features <= 8192
        and _winograd_runtime() == "available"
        and model.stem.weight.device.type == "mps"
        and (model.stem.out_channels, len(model.blocks), model.hidden.out_features)
        in {(64, 4, 128), (128, 8, 256), (192, 12, 384), (256, 16, 512)}
    )


def _large_layout(model, width, shape):
    """Restrict specialized dispatch to the tested Large layouts and runtime."""
    return (
        width == 32
        and torch.__version__.split("+", 1)[0] == "2.10.0"
        and hasattr(_metal, "predict_during")
        and model.stem.weight.device.type == "mps"
        and model.stem.out_channels == 192
        and len(model.blocks) == 12
        and model.hidden.out_features == 384
        and (tuple(shape), model.policy.out_features) in (((5, 6, 7), 7), ((6, 3, 12), 36))
    )


class _DispatchError(ValueError):
    """A search callback failed or previous predictions are unsafe to publish."""


class _LargeBatch:
    """One optional second graph for an immutable policy. Never resize the game queue."""

    during = None

    def __init__(self, base, make, shape):
        self.base = base
        self.actions = base.actions
        self.make = make
        self.sample = np.zeros((60, *shape), dtype=np.float32)
        self.narrow = None
        self.pending = 128
        self.routed = 0
        self.checked = 0
        self.busy = False
        self.invalid = False

    @staticmethod
    def _same(left, right):
        return (
            left.shape == right.shape
            and left.dtype == right.dtype == np.float32
            and np.isfinite(left).all()
            and left.tobytes() == right.tobytes()
        )

    def _reference(self, arrays):
        # A failed reference could otherwise enter the PyTorch fallback and
        # bypass all subsequent checks after the smaller graph influenced play.
        try:
            values = self.base.predict(arrays)
            if (
                values.dtype != np.float32
                or values.shape != (len(arrays), self.base.actions + 1)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid reference")
            return values
        except _DispatchError:
            raise
        except (RuntimeError, ValueError, OverflowError, MemoryError, AttributeError) as exc:
            raise _DispatchError(
                "Cannot verify the reference Metal predictions. "
                "Start a new run without SELFPLAY_MPS_LARGE_BATCH."
            ) from exc

    def _prepare(self):
        make, sample = self.make, self.sample
        self.make = self.sample = None
        try:
            candidate = make()
            if candidate is None:
                return
            # Four disjoint sets of observations from this frozen policy.
            # Verification must never dispatch a peer or touch sampling state.
            for probe in np.split(sample, (1, 13, 36)):
                if not self._same(self._reference(probe), candidate.predict(probe)):
                    warnings.warn("Metal batch checks differ. Keeping 32 rows.", stacklevel=2)
                    return
            self.narrow = candidate
        except _DispatchError:
            raise
        except (RuntimeError, ValueError, OverflowError, MemoryError, AttributeError):
            warnings.warn("Extra Metal graph unavailable. Keeping 32 rows.", stacklevel=2)

    def predict(self, arrays):
        if self.invalid or self.busy:
            raise _DispatchError("Invalid or reentrant Metal dispatch")
        self.busy = True
        try:
            return self._predict(arrays)
        except _DispatchError:
            self.invalid = True
            raise
        finally:
            self.busy = False

    def _predict(self, arrays):
        peer = self.during
        called = False

        def once():
            nonlocal called
            if called:
                raise _DispatchError("Repeated peer search")
            called = True
            try:
                peer()
            except _DispatchError:
                raise
            except Exception as exc:
                # A rules failure must not look like a device failure eligible
                # for retry. The peer may already have advanced a search tree.
                raise _DispatchError("Paired search failed") from exc

        def submit(graph):
            dispatch = peer is not None and not called
            graph.during = once if dispatch else None
            try:
                output = self._reference(arrays) if graph is self.base else graph.predict(arrays)
                if dispatch and not called:
                    raise _DispatchError("Missing peer search")
                return output
            finally:
                graph.during = None

        if len(arrays) > 24:
            return submit(self.base)
        if self.pending:
            # Copy one row every other eligible call. A view of an upload buffer
            # would be overwritten by the next prediction.
            seen = 128 - self.pending
            if seen < 120 and not seen % 2:
                self.sample[seen // 2] = arrays[-1]
            self.pending -= 1
            if self.pending == 0:
                self._prepare()
        if self.narrow is None:
            return submit(self.base)
        try:
            values = submit(self.narrow)
            if (
                values.dtype != np.float32
                or values.shape != (len(arrays), self.base.actions + 1)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid predictions")
        except _DispatchError:
            raise
        except (RuntimeError, ValueError, OverflowError, MemoryError, AttributeError):
            self.narrow = None
            warnings.warn("Smaller Metal graph failed. Keeping 32 rows.", stacklevel=2)
            return submit(self.base)
        if self.routed % 256 == 0:
            control = submit(self.base)
            if not self._same(values, control):
                self.narrow = None
                if self.routed:
                    raise _DispatchError(
                        "Metal batch verification changed during play. "
                        "Start a new run without SELFPLAY_MPS_LARGE_BATCH."
                    )
                warnings.warn("Metal batch checks differ. Keeping 32 rows.", stacklevel=2)
                return control
            self.checked += 1
        self.routed += 1
        return values
