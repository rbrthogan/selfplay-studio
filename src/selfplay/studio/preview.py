"""One fixed learning rate and no optimizer checkpoint in the short preview."""

from __future__ import annotations

import os

import torch
from torch.optim.adamw import adamw


def _layout(planes, cells, actions):
    """Parameter shapes in BoardGameNetwork order for the 24-channel preview."""
    stem = ((24, planes, 3, 3), (24,), (24,))
    residual = ((24, 24, 3, 3), (24,), (24,)) * 2
    policy = ((2, 24, 1, 1), (2,), (2,), (actions, cells * 2), (actions,))
    value = ((1, 24, 1, 1), (1,), (1,), (64, cells), (64,), (1, 64), (1,))
    return stem + residual + policy + value


# Only the two flat parameter layouts tested against the individual updates.
_LAYOUTS = {_layout(5, 42, 7), _layout(6, 36, 36)}


class PreviewAdamW:
    """Use PyTorch's AdamW kernel without loading the graph compiler on first use.

    Studio previews have one group of real, dense board-network parameters.
    The regular optimizer owns scheduling and saved state in every curriculum.
    """

    def __init__(self, parameters, *, lr: float, weight_decay: float) -> None:
        if not lr >= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not weight_decay >= 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        self.parameters = list(parameters)
        if not self.parameters:
            raise ValueError("optimizer got an empty parameter list")
        self.lr = lr
        self.weight_decay = weight_decay
        self.state = {}
        self.pack = None
        self._pack_device = (
            "mps"
            if self.parameters[0].device.type == "mps"
            and torch.__version__.split("+")[0] == "2.10.0"
            and os.getenv("SELFPLAY_MPS_PACKED_ADAMW", "copy") == "copy"
            and tuple(tuple(p.shape) for p in self.parameters) in _LAYOUTS
            and all(p.dtype == torch.float32 and p.device.type == "mps" for p in self.parameters)
            else None
        )

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for param in self.parameters:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.detach().zero_()

    def _packed_step(self, params):
        from selfplay.studio.packed_adamw import _PackedGroup, _supported

        group = dict(
            params=params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
            maximize=False,
        )
        if len(params) != len(self.parameters) or not _supported(group, self._pack_device):
            return False
        # Preview exposes tuples. Adapt them without constructing a stock optimizer.
        state = {
            p: {"exp_avg": m, "exp_avg_sq": v, "step": t} for p, (m, v, t) in self.state.items()
        }
        try:
            if self.pack is None:
                self.pack = _PackedGroup.create(params, state, include_tails=True)
                if self.pack is None:
                    return False
                # Publish the packed moment views even if preparation later fails.
                for p, s in state.items():
                    self.state[p] = s["exp_avg"], s["exp_avg_sq"], s["step"]
            elif not self.pack.valid(params, state):
                return False
            grad = self.pack.prepare()
        except RuntimeError:
            return False
        # Never retry an update that may have changed weights or counters.
        self.pack.update(group, grad)
        return True

    @torch.no_grad()
    def step(self) -> None:
        params = [p for p in self.parameters if p.grad is not None]
        if not params:
            return
        counter = torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32
        for p in params:
            if p.grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")
            if p not in self.state:
                # The default non-capturable optimizer keeps counters on the host.
                self.state[p] = (
                    torch.zeros_like(p),
                    torch.zeros_like(p),
                    torch.zeros((), device="cpu", dtype=counter),
                )
        if self._pack_device:
            if self._packed_step(params):
                return
            self.pack = self._pack_device = None
        means, squares, steps = zip(*(self.state[p] for p in params), strict=True)
        adamw(
            params,
            [p.grad for p in params],
            list(means),
            list(squares),
            [],
            list(steps),
            amsgrad=False,
            beta1=0.9,
            beta2=0.999,
            lr=self.lr,
            weight_decay=self.weight_decay,
            eps=1e-8,
            maximize=False,
        )
