from __future__ import annotations

import os
import shutil
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from selfplay.config.schema import ExperimentConfig
from selfplay.models import load_model_state_dict
from selfplay.training.buffer import ReplayBuffer
from selfplay.utils.device import synchronize_torch_device


def _copy_state(value: Any, pending: dict[torch.device, list[torch.Tensor]]) -> Any:
    if isinstance(value, torch.Tensor):
        device = value.device
        if device.type not in ("mps", "cuda") or value.layout != torch.strided:
            return value.detach().cpu()
        # The input tree owns the sources. Hold every destination until the
        # fence, even if a later copy fails partway through a container.
        copies = pending.setdefault(device, [])
        result = value.detach().to("cpu", non_blocking=True)
        copies.append(result)
        return result
    if isinstance(value, OrderedDict):
        return OrderedDict((key, _copy_state(item, pending)) for key, item in value.items())
    if isinstance(value, dict):
        return {key: _copy_state(item, pending) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_state(item, pending) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_state(item, pending) for item in value)
    return value


def _cpu_checkpoint_payload(value: Any) -> Any:
    """Finish all state transfers before serialization, including on an error path."""
    pending: dict[torch.device, list[torch.Tensor]] = {}
    try:
        return _copy_state(value, pending)
    finally:
        for device in pending:
            synchronize_torch_device(device)


def _checkpoint_temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def load_checkpoint_payload(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    config: ExperimentConfig,
    iteration: int,
    optimizer: torch.optim.Optimizer | None = None,
    replay_buffer: ReplayBuffer | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = _checkpoint_temporary_path(path)
    if temporary_path.exists() or temporary_path.is_symlink():
        temporary_path.unlink()

    weights, optimizer_state = _cpu_checkpoint_payload(
        (model.state_dict(), optimizer.state_dict() if optimizer is not None else None)
    )
    payload = {
        "iteration": iteration,
        "model_state_dict": weights,
        "config": asdict(config),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer_state
    if replay_buffer is not None:
        payload["replay_buffer_state"] = replay_buffer.state_dict()
    try:
        # Coalesce small ZIP records into bounded writes. Close (and flush)
        # the file before publishing the replacement, including on failure.
        with temporary_path.open("wb", buffering=4 * 1024**2) as stream:
            torch.save(payload, stream)
        os.replace(temporary_path, path)
    except BaseException:
        try:
            if temporary_path.exists() or temporary_path.is_symlink():
                temporary_path.unlink()
        finally:
            raise


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    replay_buffer: ReplayBuffer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = load_checkpoint_payload(path, map_location=map_location)
    load_model_state_dict(model, checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if replay_buffer is not None and "replay_buffer_state" in checkpoint:
        replay_buffer.load_state_dict(checkpoint["replay_buffer_state"])
    return checkpoint


def update_latest_alias(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_destination = destination.with_name(f".{destination.name}.tmp")
    if temporary_destination.exists() or temporary_destination.is_symlink():
        temporary_destination.unlink()
    try:
        os.link(source, temporary_destination)
    except OSError:
        shutil.copyfile(source, temporary_destination)
    os.replace(temporary_destination, destination)
