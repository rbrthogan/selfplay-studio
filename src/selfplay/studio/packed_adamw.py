"""Coalesce aligned MPS AdamW updates after ordinary per-parameter clipping."""

from __future__ import annotations

import os

import torch
from torch.optim.adamw import adamw

from selfplay.models import BoardGameNetwork


def use_packed_adamw(model, device, profile, tier):
    """Only enable for the staged Studio configurations verified against stock."""
    return (
        device.type == "mps"
        and profile in ("extended", "curriculum")
        and tier in ("Small", "Medium")
        and torch.__version__.split("+")[0] == "2.10.0"
        and os.getenv("SELFPLAY_MPS_PACKED_ADAMW", "copy") == "copy"
        and type(model) is BoardGameNetwork
        and all(p.device.type == "mps" and p.dtype == torch.float32 for p in model.parameters())
    )


def _supported(group, device_type):
    flags = ("amsgrad", "fused", "capturable", "differentiable", "foreach")
    return (
        not any(group.get(k) for k in flags)
        and group.get("decoupled_weight_decay", True)
        and all(isinstance(v, (float, int)) for v in (group["lr"], *group["betas"]))
        and all(
            type(p) is torch.nn.Parameter
            and p.device.type == device_type
            and p.dtype == torch.float32
            and p.is_contiguous()
            and p.requires_grad
            and p.numel()
            and p.grad is not None
            and p.grad.layout == torch.strided
            for p in group["params"]
        )
    )


class _PackedGroup:
    """Only the moments share storage. Model weights and counters stay independent."""

    def __init__(self, tensors, tail, state):
        states = [state[p] for p in tensors]
        tail_states = [state[p] for p in tail]
        lengths = [p.numel() for p in tensors]
        self.params = tensors
        self.flat = tensors[0].new_empty(sum(lengths))

        def views(values):
            return [v.view_as(p) for v, p in zip(values.split(lengths), tensors, strict=True)]

        self.views = views(self.flat)
        self.steps = [s["step"] for s in states]
        self.counter = self.steps[0].clone()
        self.tail = tail
        self.counters = [self.counter, *(s["step"] for s in tail_states)]
        # Allocate everything before publishing any views to the public state.
        self.means, self.squares = (
            [torch.cat([s[k].flatten() for s in states]), *(s[k] for s in tail_states)]
            for k in ("exp_avg", "exp_avg_sq")
        )
        for s, m, v in zip(states, views(self.means[0]), views(self.squares[0]), strict=True):
            s["exp_avg"], s["exp_avg_sq"] = m, v

    @classmethod
    def create(cls, params, state, *, include_tails=False):
        # Keep irregular sizes separate by default. CPU SIMD tail dispatches
        # can round differently. Only verified MPS preview layouts opt in.
        aligned = [p for p in params if include_tails or p.numel() % 64 == 0]
        tail = [] if include_tails else [p for p in params if p.numel() % 64]
        if len(aligned) < 2 or any(p.device != aligned[0].device for p in params):
            return None
        if any(set(state[p]) != {"exp_avg", "exp_avg_sq", "step"} for p in params):
            return None
        steps = [state[p]["step"] for p in aligned]
        if any(t.device.type != "cpu" or not torch.equal(t, steps[0]) for t in steps):
            return None
        pack = cls(aligned, tail, state)
        pack.keys = pack.signature(params, state)
        return pack

    @staticmethod
    def signature(params, state):
        return [(id(p), *(id(v) for v in state.get(p, {}).values())) for p in params]

    def valid(self, params, state):
        return self.keys == self.signature(params, state) and all(
            torch.equal(t, self.counter) for t in self.steps
        )

    def prepare(self):
        torch.cat([p.view(-1) for p in self.params], out=self.flat)
        return torch.cat([p.grad.reshape(-1) for p in self.params])

    def update(self, group, grad):
        beta1, beta2 = group["betas"]
        adamw(
            [self.flat, *self.tail],
            [grad, *(p.grad for p in self.tail)],
            self.means,
            self.squares,
            [],
            self.counters,
            foreach=group.get("foreach"),
            fused=group.get("fused"),
            amsgrad=False,
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
        )
        for p, view in zip(self.params, self.views, strict=True):
            p.copy_(view)
        for t in self.steps:
            t.copy_(self.counter)


class PackedAdamW(torch.optim.AdamW):
    """Use one ordinary step to initialize or resume, then pack if compatible."""

    device_type = "mps"
    pack = None
    disabled = False

    # Optimizer wraps step on each class at first construction. The outer step
    # already dispatches hooks, including on the initial step and fallback.
    _stock_step = torch.optim.AdamW.step
    if getattr(_stock_step, "hooked", False):
        _stock_step = getattr(_stock_step, "__wrapped__", _stock_step)

    def load_state_dict(self, state_dict):
        self.pack = None
        self.disabled = False
        super().load_state_dict(state_dict)
        # Device transfer already copies MPS moments. Avoid retaining aliases
        # to any tensors that stay on the host, especially step counters.
        for s in self.state.values():
            for k, value in s.items():
                if torch.is_tensor(value) and value.device.type == "cpu":
                    s[k] = value.clone()

    def state_dict(self):
        # Independent, offset-zero tensors for CPU checkpoint transfer. A saved
        # counter must not drift when the next step mutates its host scalar.
        result = super().state_dict()
        result["state"] = {
            k: {n: t.detach().clone() if torch.is_tensor(t) else t for n, t in s.items()}
            for k, s in result["state"].items()
        }
        return result

    def _fallback(self, closure=None):
        self.pack = None
        self.disabled = True
        return self._stock_step(closure)

    def step(self, closure=None):
        if self.disabled or closure is not None or len(self.param_groups) != 1:
            return self._fallback(closure)
        group = self.param_groups[0]
        if not _supported(group, self.device_type):
            return self._fallback()
        if self.pack is None:
            out = self._stock_step()
            try:
                self.pack = _PackedGroup.create(group["params"], self.state)
            except RuntimeError:
                self.pack = None
            self.disabled = self.pack is None
            return out
        if not self.pack.valid(group["params"], self.state):
            return self._fallback()
        try:
            with torch.no_grad():
                grad = self.pack.prepare()
        except RuntimeError:
            return self._fallback()
        # Never retry once the PyTorch update has begun.
        with torch.no_grad():
            self.pack.update(group, grad)
        return None
