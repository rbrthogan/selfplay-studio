from __future__ import annotations

import copy
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
import torch
from torch import nn

from selfplay.config.schema import ModelConfig
from selfplay.core.game import Game

StateT = TypeVar("StateT")


class ResidualBlock(nn.Module):
    _host_scale = False

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.register_buffer("residual_scale", torch.tensor(1.0, dtype=torch.float32))

    def set_residual_scale(self, scale: float) -> None:
        self.residual_scale.fill_(float(scale))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        outputs = self.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        scale = self.residual_scale
        if self._host_scale and scale.device.type == "cpu":
            # Never read back a device tensor. A loaded or edited scale is
            # authoritative, including fractional depth warmup after resume.
            if not torch.jit.is_tracing() and not scale.requires_grad and float(scale) == 1.0:
                return self.relu(outputs + residual)
            scale = scale.to(device=outputs.device)
        return self.relu((outputs * scale) + residual)


class BoardGameNetwork(nn.Module):
    def __init__(
        self,
        observation_shape: tuple[int, int, int],
        action_size: int,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        channels, height, width = observation_shape
        trunk_channels = config.channels
        self.stem = nn.Sequential(
            nn.Conv2d(channels, trunk_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(trunk_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *(ResidualBlock(trunk_channels) for _ in range(config.residual_blocks))
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(trunk_channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * height * width, action_size),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(trunk_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(height * width, config.value_hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.value_hidden_size, 1),
            nn.Tanh(),
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.blocks(self.stem(inputs))
        policy_logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return policy_logits, value

    def use_host_training_scalars(self) -> None:
        """Keep small accounting operations off the MPS command queue."""
        for block in self.blocks:
            block.residual_scale = block.residual_scale.cpu()
            block._host_scale = True
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d) and layer.num_batches_tracked is not None:
                # The counter does not participate in normalization at fixed momentum.
                layer.num_batches_tracked = layer.num_batches_tracked.cpu()

    def set_block_scales(self, scales_by_index: dict[int, float]) -> None:
        for index, block in enumerate(self.blocks):
            block.set_residual_scale(scales_by_index.get(index, 1.0))

    def reset_block_scales(self) -> None:
        self.set_block_scales({})

    @torch.no_grad()
    def frozen_snapshot(self, device: torch.device) -> nn.Module:
        """Take an independent, inference-only copy without changing learner state."""
        return (
            _FrozenPolicy(self)
            .eval()
            .requires_grad_(False)
            .to(device=device, memory_format=torch.channels_last)
        )


def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    # Construct only the convolution used in search, without copying the
    # whole residual network and every unused batch-norm buffer.
    result = copy.deepcopy(conv)
    result.weight, result.bias = nn.utils.fusion.fuse_conv_bn_weights(
        conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
    )
    return result


class _FrozenResidual(nn.Module):
    def __init__(self, source: ResidualBlock):
        super().__init__()
        self.first = _fold(source.conv1, source.bn1)
        self.second = _fold(source.conv2, source.bn2)
        self.scale = float(source.residual_scale)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.second(self.first(inputs).relu_())
        if self.scale != 1.0:
            residual.mul_(self.scale)
        return residual.add_(inputs).relu_()


class _FrozenPolicy(nn.Module):
    """Fold norm layers and compute the two 1x1 projections in a single pass."""

    def __init__(self, source: BoardGameNetwork):
        super().__init__()
        self.stem = _fold(source.stem[0], source.stem[1])
        self.blocks = nn.Sequential(*(_FrozenResidual(b) for b in source.blocks))
        policy = _fold(source.policy_head[0], source.policy_head[1])
        value = _fold(source.value_head[0], source.value_head[1])
        self.register_buffer("weight", torch.cat((policy.weight, value.weight)))
        self.register_buffer("bias", torch.cat((policy.bias, value.bias)))
        self.policy = copy.deepcopy(source.policy_head[4])
        self.hidden = copy.deepcopy(source.value_head[4])
        self.out = copy.deepcopy(source.value_head[7])

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.blocks(self.stem(inputs).relu_())
        projections = nn.functional.conv2d(features, self.weight, self.bias).relu_()
        policy = self.policy(projections[:, :2].flatten(1))
        hidden = self.hidden(projections[:, 2:].flatten(1)).relu_()
        return policy, self.out(hidden).tanh().squeeze(-1)


def load_model_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.endswith("residual_scale")]
    if missing or incompatible.unexpected_keys:
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {missing}")
        if incompatible.unexpected_keys:
            details.append(f"unexpected keys: {incompatible.unexpected_keys}")
        raise RuntimeError("Unable to load model state dict: " + "; ".join(details))


@dataclass(slots=True)
class TorchPolicyValueEvaluator(Generic[StateT]):
    game: Game[StateT]
    model: nn.Module
    device: torch.device

    def __post_init__(self) -> None:
        self.model.eval()

    def __call__(
        self,
        state: StateT,
        legal_actions: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, float]:
        observation = self.game.encode_state(state)
        tensor = torch.from_numpy(observation).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            policy_logits, value = self.model(tensor)
        logits = policy_logits.squeeze(0)
        if legal_actions is None:
            canonical_logits = logits.detach().cpu().numpy().astype(np.float32, copy=False)
            return (
                self.game.decanonicalize_policy(state, canonical_logits),
                float(value.item()),
            )

        if not legal_actions:
            return np.zeros(0, dtype=np.float32), float(value.item())

        canonical_actions = self.game.canonicalize_actions(state, legal_actions)
        legal_logits = torch.index_select(
            logits,
            dim=0,
            index=torch.as_tensor(canonical_actions, device=logits.device),
        )
        return (
            legal_logits.detach().cpu().numpy().astype(np.float32, copy=False),
            float(value.item()),
        )

    def close(self) -> None:
        return None


def default_batched_evaluator_batch_size(worker_count: int) -> int:
    """Return the preferred inference batch cap for shared non-CPU evaluators."""
    workers = max(1, int(worker_count))
    return max(2, min(32, max(8, workers * 2)))


def default_batched_evaluator_wait_ms(device: torch.device) -> float:
    """Return the wait budget used to gather concurrent MCTS leaf evaluations."""
    if device.type == "cpu":
        return 0.0
    if device.type == "mps":
        return 1.0
    return 0.25


@dataclass(slots=True)
class _EvaluationRequest(Generic[StateT]):
    state: StateT
    legal_actions: tuple[int, ...] | None
    done: threading.Event
    logits: np.ndarray | None = None
    value: float = 0.0
    error: BaseException | None = None


class BatchedPolicyValueEvaluator(Generic[StateT]):
    def __init__(
        self,
        game: Game[StateT],
        model: nn.Module,
        device: torch.device,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 1.0,
    ) -> None:
        self.game = game
        self.model = model
        self.device = device
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_seconds = max(0.0, float(max_wait_ms) / 1000.0)
        self.model.eval()
        self._closed = False
        self._requests: deque[_EvaluationRequest[StateT]] = deque()
        self._condition = threading.Condition()
        self._worker = threading.Thread(
            target=self._serve_loop,
            name="batched-policy-value",
            daemon=True,
        )
        self._worker.start()

    def __call__(
        self,
        state: StateT,
        legal_actions: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, float]:
        request = _EvaluationRequest(
            state=state,
            legal_actions=(
                None if legal_actions is None else tuple(int(action) for action in legal_actions)
            ),
            done=threading.Event(),
        )
        with self._condition:
            if self._closed:
                raise RuntimeError("BatchedPolicyValueEvaluator is closed.")
            self._requests.append(request)
            self._condition.notify()
        request.done.wait()
        if request.error is not None:
            raise RuntimeError("Batched policy/value evaluation failed.") from request.error
        assert request.logits is not None
        return request.logits, request.value

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        self._worker.join()

    def __enter__(self) -> BatchedPolicyValueEvaluator[StateT]:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()

    def _serve_loop(self) -> None:
        while True:
            batch = self._next_batch()
            if not batch:
                return
            try:
                self._process_batch(batch)
            except BaseException as exc:
                for request in batch:
                    request.error = exc
                    request.done.set()

    def _next_batch(self) -> list[_EvaluationRequest[StateT]]:
        with self._condition:
            while not self._requests and not self._closed:
                self._condition.wait()
            if not self._requests and self._closed:
                return []
            batch = [self._requests.popleft()]
            deadline = time.perf_counter() + self.max_wait_seconds
            while len(batch) < self.max_batch_size:
                if self._requests:
                    batch.append(self._requests.popleft())
                    continue
                if self._closed:
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
                if not self._requests and self._closed:
                    break
            while self._requests and len(batch) < self.max_batch_size:
                batch.append(self._requests.popleft())
            return batch

    def _process_batch(self, batch: list[_EvaluationRequest[StateT]]) -> None:
        observations = np.stack(
            [self.game.encode_state(request.state) for request in batch],
            axis=0,
        ).astype(np.float32, copy=False)
        tensor = torch.from_numpy(observations).to(self.device)
        with torch.inference_mode():
            policy_logits, values = self.model(tensor)
        logits_batch = policy_logits.detach().cpu().numpy().astype(np.float32, copy=False)
        values_batch = values.detach().cpu().numpy().astype(np.float32, copy=False)
        for index, request in enumerate(batch):
            logits = logits_batch[index]
            request.value = float(values_batch[index])
            if request.legal_actions is None:
                request.logits = self.game.decanonicalize_policy(request.state, logits)
                request.done.set()
                continue
            if not request.legal_actions:
                request.logits = np.zeros(0, dtype=np.float32)
                request.done.set()
                continue
            canonical_actions = self.game.canonicalize_actions(request.state, request.legal_actions)
            request.logits = logits[np.asarray(canonical_actions, dtype=np.int64)]
            request.done.set()
