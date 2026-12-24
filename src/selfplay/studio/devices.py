"""Device discovery and strict selection for a local PyTorch worker."""

from __future__ import annotations

import re
from functools import lru_cache

import torch

from selfplay.utils.device import synchronize_torch_device

_DRIVER_ERRORS = (RuntimeError, AssertionError, torch.cuda.DeferredCudaCallError)


def accelerator_runtime(*targets: str) -> str | None:
    """Keep PyTorch's device IDs while identifying AMD and NVIDIA in saved reports."""
    if any(d == "cuda" or d.startswith("cuda:") for d in targets):
        return "ROCm" if torch.version.hip else "CUDA"
    return "MPS" if "mps" in targets else None


def _apple_gpu_name() -> str:
    """Let the installed MPS runtime identify the actual GPU when available."""
    lookup = getattr(torch.backends.mps, "get_name", None)
    if callable(lookup):
        try:
            name = lookup()
        except (*_DRIVER_ERRORS, AttributeError, OSError):
            pass
        else:
            if isinstance(name, str) and name.strip():
                return name.strip()
    return "Apple GPU"


@lru_cache(maxsize=1)
def devices() -> list[dict[str, str]]:
    available = []
    unverified = []
    if torch.cuda.is_available():
        backend = "ROCm" if torch.version.hip else "CUDA"
        for index in range(torch.cuda.device_count()):
            info = {"id": f"cuda:{index}", "backend": backend}
            try:
                info["name"] = torch.cuda.get_device_name(index)
            except _DRIVER_ERRORS:
                # A driver failure on one card must not prevent the use of
                # another. Keep the original index and require the worker probe.
                info["name"] = f"{backend} GPU {index} (driver check needed)"
                unverified.append(info)
            else:
                available.append(info)
    if torch.backends.mps.is_available():
        available.append({"id": "mps", "name": _apple_gpu_name(), "backend": "MPS"})
    available.extend(unverified)
    available.append({"id": "cpu", "name": "CPU", "backend": "CPU"})
    return available


def gpu_unavailable_message() -> str:
    """Distinguish a missing accelerator build from an inaccessible driver."""
    build = f"PyTorch {torch.__version__}"
    if torch.version.hip:
        hint = "Check your ROCm installation and AMD device access."
    elif torch.version.cuda:
        hint = f"Check your NVIDIA driver and CUDA {torch.version.cuda} device visibility."
    elif torch.backends.mps.is_built():
        hint = "Check macOS and Apple GPU support for MPS."
    else:
        hint = "This build lacks CUDA, ROCm and MPS. Install a compatible GPU build."
    return f"No GPU visible to {build}. {hint}"


def select_device(requested: str) -> str:
    if requested == "cpu":
        return requested
    available = devices()
    if requested == "auto":
        return available[0]["id"]
    if requested == "gpu":
        if available[0]["id"] != "cpu":
            return available[0]["id"]
        raise ValueError(gpu_unavailable_message())
    if requested == "cuda":
        requested = "cuda:0"
    if requested in {item["id"] for item in available}:
        return requested
    if requested == "mps":
        raise ValueError("Apple MPS unavailable. Check macOS and your PyTorch installation.")
    if re.fullmatch(r"cuda:[0-9]+", requested):
        raise ValueError(f"{requested} unavailable. Check the GPU index, driver and PyTorch build.")
    raise ValueError("Choose auto, gpu, mps, cuda, cuda:N or cpu.")


def _diagnostic_error(stage: str, exc: Exception) -> ValueError:
    # Include build and recovery guidance even when stderr is redirected by Studio.
    reason = str(exc).lower()
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in reason:
        hint = "Insufficient memory. Close other GPU jobs and try again."
    elif "no kernel image" in reason or "invalid device function" in reason:
        hint = "This GPU kernel is incompatible. Check the GPU architecture and PyTorch build."
    else:
        hint = "Check your PyTorch build and driver."
    return ValueError(f"{stage} with PyTorch {torch.__version__}. {hint}")


def probe(device: str):
    """Fail before generation if an advertised accelerator cannot compute gradients."""
    if device == "cpu":
        return
    try:
        x = torch.ones((2, 2), device=device, requires_grad=True)
        (x @ x).sum().backward()
        synchronize_torch_device(x.device)
        if x.grad is None or x.grad[0, 0].item() != 4:
            raise RuntimeError("Gradient check failed")
    except _DRIVER_ERRORS as exc:
        raise _diagnostic_error(f"Unable to train on {device}", exc) from exc


def _diagnostic_optimizer(parameters, target, *, standalone):
    # The worker must still exercise the full optimizer before consuming plan usage.
    if standalone and target.type == "mps" and torch.__version__.split("+", 1)[0] == "2.10.0":
        from selfplay.studio.preview import PreviewAdamW

        # Match AdamW's default decay for this one dense update.
        return PreviewAdamW(parameters, lr=1e-3, weight_decay=1e-2)
    return torch.optim.AdamW(parameters, lr=1e-3)


def diagnose(requested: str, search_device: str = "same", *, standalone: bool = False) -> dict:
    """Run an isolated, tiny update and an inference with the actual board network."""
    import numpy as np

    from selfplay.config import ModelConfig
    from selfplay.models import BoardGameNetwork
    from selfplay.search.batch import InferenceBatch

    selected = select_device(requested)
    search = selected if search_device == "same" else select_device(search_device)
    for device in dict.fromkeys((selected, search)):
        probe(device)
    target = torch.device(selected)
    inference = torch.device(search)
    torch.manual_seed(7)
    try:
        model = BoardGameNetwork(
            (5, 6, 7),
            7,
            ModelConfig(channels=8, residual_blocks=1, value_hidden_size=16, policy_hidden_size=16),
        ).to(target)
        optimizer = _diagnostic_optimizer(model.parameters(), target, standalone=standalone)
        inputs = torch.randn(4, 5, 6, 7, device=target)
        before = model.stem[0].weight.detach().clone()
        scores, values = model(inputs)
        loss = scores.square().mean() + values.square().mean()
        loss.backward()
        optimizer.step()
        snapshot = model.frozen_snapshot(inference)
        batch = InferenceBatch(snapshot, inference, width=len(inputs))
        samples = inputs.detach().cpu().numpy()
        with torch.inference_mode():
            batch._infer({row.tobytes(): row for row in samples})
        if (
            torch.equal(before, model.stem[0].weight)
            or len(batch.cache) != len(samples)
            or not all(np.isfinite(p).all() and np.isfinite(v) for p, v in batch.cache.values())
        ):
            raise RuntimeError("The training update did not produce finite outputs.")
    except _DRIVER_ERRORS as exc:
        raise _diagnostic_error(
            f"Training on {selected} or search on {search} failed", exc
        ) from exc
    return {
        "selected": selected,
        "search_device": search,
        "accelerator_runtime": accelerator_runtime(selected, search),
        "inference_backend": batch.backend,
        **_search_details(batch),
        "devices": devices(),
        "torch": str(torch.__version__),
        "training_update": True,
        "inference": True,
    }


def _search_details(batch) -> dict:
    """Report the tested upload and the native paths available for search."""
    from selfplay.search.batch import _connect4_kernel, _puct, native_othello_available
    from selfplay.search.metal import winograd_support

    mode = None
    if batch.device.type == "cuda":  # Includes ROCm. Only inspect the actual search buffer.
        upload = batch._upload
        mode = "unverified"
        if upload is not None and not upload.non_blocking:
            mode = "blocking"
        elif upload is not None:
            try:
                if upload.host.is_pinned():
                    mode = "pinned"
            except _DRIVER_ERRORS:
                pass  # The update and prediction still passed.
    return {
        "search_upload": mode,
        "native_tree_available": _puct is not None,
        "native_connect4_available": _puct is not None and _connect4_kernel() is not None,
        "native_othello_available": native_othello_available(),
        "native_grid_available": hasattr(_puct, "grid_groups"),
        "winograd_support": winograd_support() if batch.device.type == "mps" else None,
    }


def search_capacity(game, max_moves: int, simulations: int, *, training: bool = False):
    """Estimate separate 128 MiB allowances for pending games and search trees.

    Charge legal edges and recorded moves separately from the dense policy
    vectors. Only training actors can throttle new trees as branching grows.
    Evaluation always uses the conservative rules bound.
    """
    import math

    cells = math.prod(game.observation_shape[1:])
    actions = game.action_size
    legal = getattr(game, "max_legal_actions", actions)
    if type(legal) is not int or not 1 <= legal <= actions:
        legal = actions
    allowance = 128 * 1024**2
    if training:
        estimate = getattr(game, "_tree_legal_estimate", legal)
        if type(estimate) is int and 1 <= estimate <= legal:
            legal = estimate
        example_bytes = 4 * (2 * actions + math.prod(game.observation_shape))
        game_bytes = max_moves * (1024 + example_bytes)
    else:
        game_bytes = max_moves * (3072 + legal * 80 + cells * 12)
    # One FP32 logit for every label, edge storage only for legal moves.
    tree_bytes = max(1, simulations) * (1536 + actions * 4 + legal * 84 + cells * 16)
    return max(1, allowance // game_bytes), max(1, allowance // tree_bytes)


def failure_message(exc: Exception) -> str:
    """Give the designer a recovery path without silently changing the plan."""
    detail = str(exc).strip() or type(exc).__name__
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or (
        isinstance(exc, RuntimeError) and "out of memory" in detail.lower()
    ):
        return (
            "Insufficient memory. Close other GPU jobs, select a smaller maximum tier "
            "or try Preview before starting a new run. " + detail[:780]
        )
    return detail[:1000]


if __name__ == "__main__":
    import json
    import sys

    torch.set_num_threads(1)
    try:
        print(json.dumps(diagnose(sys.argv[1], sys.argv[2], standalone=True)))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)
