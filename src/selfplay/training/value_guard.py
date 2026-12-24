"""Preserve trainable paths through both ReLUs in the value head."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import torch

from selfplay.models import BoardGameNetwork


class ValueHeadGuard:
    """Regularize preactivations during learning without changing search or saved weights."""

    def __init__(self, *, version: int = 3):
        self.version = version

    def forward(self, model: BoardGameNetwork, states: torch.Tensor):
        captured = []

        def observe(_layer, _inputs, output):
            # The next ReLU is in-place. Preserve signed inputs for amax's backward.
            captured.append(output.clone().flatten(1).amax(1))

        norm = model.value_head[1]
        with ExitStack() as hooks:
            hooks.enter_context(norm.register_forward_hook(observe))
            if self.version >= 3:
                hooks.enter_context(model.value_head[4].register_forward_hook(observe))
            logits, values = model(states)

        scale = norm.weight.detach()[0].abs()
        if self.version == 2:
            # Preserve the previous objective on a resumed v2 curriculum.
            peaks = captured[0]
            penalty = (0.1 * scale - peaks.mean()).relu().square()
        else:
            # A large response on one board must not mask a dead path on
            # another. The signal bypasses the zero derivative of each ReLU.
            # Keep a nonzero margin even if the learned scale falls to zero.
            peaks = torch.stack(captured, dim=1)
            margin = 0.1 * scale.clamp_min(0.1)
            penalty = (margin - peaks).relu().square().sum(dim=1).mean()
        return logits, values, penalty, peaks.detach()

    @staticmethod
    @torch.no_grad()
    def readings(peaks, penalty, values, grad_norm):
        # Reuse the loss readback. Avoid synchronizing the device for every batch.
        first = peaks if peaks.ndim == 1 else peaks[:, 0]
        result = [
            first.amax().relu(),
            (first > 0).float().mean(),
            penalty.detach(),
            (values.abs() > 0.99).float().mean(),
        ]
        if peaks.ndim == 2:
            hidden = peaks[:, 1]
            result.extend([hidden.amax().relu(), (hidden > 0).float().mean()])
        if grad_norm is not None:
            result.append(grad_norm.detach())
        return result

    @staticmethod
    def summarize(readings: np.ndarray) -> dict[str, float]:
        if not np.isfinite(readings).all():
            raise ValueError("Non-finite value projection or gradient norm.")
        metrics = {
            "value_projection_peak": float(readings[:, 0].max()),
            "value_active_fraction": float(readings[:, 1].mean()),
            "value_guard_loss": float(readings[:, 2].mean()),
            "value_saturated_fraction": float(readings[:, 3].mean()),
        }
        if readings.shape[1] >= 6:
            metrics["value_hidden_peak"] = float(readings[:, 4].max())
            metrics["value_hidden_active_fraction"] = float(readings[:, 5].mean())
        if readings.shape[1] in (5, 7):
            metrics["gradient_norm_max_before_clip"] = float(readings[:, -1].max())
        return metrics
