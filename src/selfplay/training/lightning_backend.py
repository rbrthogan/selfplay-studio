from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as nnf
from torch.utils.data import DataLoader, Dataset

from selfplay.config.schema import ExperimentConfig
from selfplay.core.types import TrainingExample
from selfplay.models.policy_value import BoardGameNetwork

try:
    import pytorch_lightning as pl
except ImportError:  # pragma: no cover - optional dependency
    pl = None


class ReplayDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, examples: Sequence[TrainingExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        return (
            torch.from_numpy(example.state_tensor.astype(np.float32)),
            torch.from_numpy(example.policy_target.astype(np.float32)),
            torch.tensor(example.value_target, dtype=torch.float32),
            torch.from_numpy(example.action_mask.astype(np.float32)),
        )


@dataclass(slots=True)
class LightningTrainingSummary:
    total_loss: float
    policy_loss: float
    value_loss: float
    examples: int


if pl is not None:  # pragma: no branch

    class LightningPolicyValueModule(pl.LightningModule):  # type: ignore[misc]
        def __init__(self, model: BoardGameNetwork, config: ExperimentConfig) -> None:
            super().__init__()
            self.model = model
            self.config = config
            self.loss_totals = {"total": 0.0, "policy": 0.0, "value": 0.0, "steps": 0}

        def configure_optimizers(self) -> torch.optim.Optimizer:
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
            )

        def training_step(
            self,
            batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            batch_idx: int,
        ) -> torch.Tensor:
            del batch_idx
            states, policy_targets, value_targets, action_masks = batch
            logits, values = self.model(states)
            masked_logits = logits.masked_fill(action_masks <= 0, -1e9)
            log_probs = nnf.log_softmax(masked_logits, dim=1)
            policy_loss = -(policy_targets * log_probs).sum(dim=1).mean()
            value_loss = nnf.mse_loss(values, value_targets)
            total_loss = (
                self.config.training.policy_loss_weight * policy_loss
                + self.config.training.value_loss_weight * value_loss
            )

            self.loss_totals["total"] += float(total_loss.item())
            self.loss_totals["policy"] += float(policy_loss.item())
            self.loss_totals["value"] += float(value_loss.item())
            self.loss_totals["steps"] += 1
            return total_loss


def train_with_lightning(
    model: BoardGameNetwork,
    examples: Sequence[TrainingExample],
    config: ExperimentConfig,
    device: torch.device,
) -> LightningTrainingSummary:
    if pl is None:  # pragma: no cover - optional dependency
        raise RuntimeError("PyTorch Lightning is not installed. Install with `.[lightning]`.")
    dataset = ReplayDataset(examples)
    loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True)
    module = LightningPolicyValueModule(model, config)
    accelerator = "gpu" if device.type == "cuda" else device.type
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=config.training.epochs_per_iteration,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, train_dataloaders=loader)
    steps = max(1, module.loss_totals["steps"])
    return LightningTrainingSummary(
        total_loss=module.loss_totals["total"] / steps,
        policy_loss=module.loss_totals["policy"] / steps,
        value_loss=module.loss_totals["value"] / steps,
        examples=len(dataset),
    )
