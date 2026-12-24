from __future__ import annotations

import torch


def synchronize_torch_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_torch_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_inference_device(
    requested: str = "auto",
    training_device: torch.device | None = None,
) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if training_device is None:
        training_device = resolve_torch_device("auto")
    if training_device.type == "mps":
        return torch.device("cpu")
    return training_device
