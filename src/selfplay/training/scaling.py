from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from selfplay.config import load_experiment_config_from_mapping
from selfplay.models import BoardGameNetwork, ResidualBlock, load_model_state_dict
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.checkpoints import load_checkpoint_payload


@dataclass(slots=True)
class TransferSummary:
    source_iteration: int
    source_blocks: int
    target_blocks: int
    source_channels: int
    target_channels: int
    replay_examples: int
    added_block_indices: tuple[int, ...]


class ModelScaler:
    """Transfer a checkpoint into a larger model while preserving learned behavior."""

    @staticmethod
    def transfer_checkpoint(
        checkpoint_path: str | Path,
        *,
        game_name: str,
        observation_shape: tuple[int, int, int],
        action_size: int,
        target_model: BoardGameNetwork,
        target_replay_buffer: ReplayBuffer | None = None,
    ) -> TransferSummary:
        payload = load_checkpoint_payload(checkpoint_path, map_location="cpu")
        source_config = load_experiment_config_from_mapping(payload["config"])
        if source_config.game != game_name:
            raise ValueError(
                f"Checkpoint game mismatch for transfer: {source_config.game} vs {game_name}"
            )

        source_model = BoardGameNetwork(
            observation_shape=observation_shape,
            action_size=action_size,
            config=source_config.model,
        )
        load_model_state_dict(source_model, payload["model_state_dict"])
        ModelScaler.transfer_weights(source_model, target_model)

        replay_examples = 0
        replay_state = payload.get("replay_buffer_state")
        if target_replay_buffer is not None and replay_state is not None:
            target_replay_buffer.load_state_dict(replay_state)
            replay_examples = len(target_replay_buffer)

        return TransferSummary(
            source_iteration=int(payload.get("iteration", 0)),
            source_blocks=len(source_model.blocks),
            target_blocks=len(target_model.blocks),
            source_channels=source_model.stem[0].out_channels,
            target_channels=target_model.stem[0].out_channels,
            replay_examples=replay_examples,
            added_block_indices=tuple(range(len(source_model.blocks), len(target_model.blocks))),
        )

    @staticmethod
    def transfer_weights(source_model: BoardGameNetwork, target_model: BoardGameNetwork) -> None:
        with torch.no_grad():
            trunk_map = ModelScaler._build_widen_map(
                source_model.stem[0].out_channels,
                target_model.stem[0].out_channels,
            )
            trunk_counts = ModelScaler._duplication_counts(
                trunk_map,
                source_model.stem[0].out_channels,
            )
            identity_input_map = tuple(range(source_model.stem[0].in_channels))
            identity_input_counts = (1,) * source_model.stem[0].in_channels

            ModelScaler._widen_affine(
                source_model.stem[0],
                target_model.stem[0],
                output_map=trunk_map,
                input_map=identity_input_map,
                input_counts=identity_input_counts,
            )
            ModelScaler._widen_batch_norm(
                source_model.stem[1],
                target_model.stem[1],
                channel_map=trunk_map,
            )

            paired_blocks = min(len(source_model.blocks), len(target_model.blocks))
            for index in range(paired_blocks):
                ModelScaler._widen_residual_block(
                    source_model.blocks[index],
                    target_model.blocks[index],
                    channel_map=trunk_map,
                    channel_counts=trunk_counts,
                )
            for index in range(paired_blocks, len(target_model.blocks)):
                target_model.blocks[index].set_residual_scale(0.0)

            policy_output_map = tuple(range(source_model.policy_head[0].out_channels))
            ModelScaler._widen_affine(
                source_model.policy_head[0],
                target_model.policy_head[0],
                output_map=policy_output_map,
                input_map=trunk_map,
                input_counts=trunk_counts,
            )
            ModelScaler._widen_batch_norm(
                source_model.policy_head[1],
                target_model.policy_head[1],
                channel_map=policy_output_map,
            )
            policy_linear_input_map = tuple(range(source_model.policy_head[4].in_features))
            ModelScaler._widen_affine(
                source_model.policy_head[4],
                target_model.policy_head[4],
                output_map=tuple(range(source_model.policy_head[4].out_features)),
                input_map=policy_linear_input_map,
                input_counts=(1,) * source_model.policy_head[4].in_features,
            )

            value_conv_output_map = tuple(range(source_model.value_head[0].out_channels))
            ModelScaler._widen_affine(
                source_model.value_head[0],
                target_model.value_head[0],
                output_map=value_conv_output_map,
                input_map=trunk_map,
                input_counts=trunk_counts,
            )
            ModelScaler._widen_batch_norm(
                source_model.value_head[1],
                target_model.value_head[1],
                channel_map=value_conv_output_map,
            )

            value_hidden_map = ModelScaler._build_widen_map(
                source_model.value_head[4].out_features,
                target_model.value_head[4].out_features,
            )
            value_hidden_counts = ModelScaler._duplication_counts(
                value_hidden_map,
                source_model.value_head[4].out_features,
            )
            ModelScaler._widen_affine(
                source_model.value_head[4],
                target_model.value_head[4],
                output_map=value_hidden_map,
                input_map=tuple(range(source_model.value_head[4].in_features)),
                input_counts=(1,) * source_model.value_head[4].in_features,
            )
            ModelScaler._widen_affine(
                source_model.value_head[7],
                target_model.value_head[7],
                output_map=tuple(range(source_model.value_head[7].out_features)),
                input_map=value_hidden_map,
                input_counts=value_hidden_counts,
            )

    @staticmethod
    def _build_widen_map(source_size: int, target_size: int) -> tuple[int, ...]:
        if target_size <= source_size:
            return tuple(range(target_size))
        extras = [index % source_size for index in range(target_size - source_size)]
        return tuple(range(source_size)) + tuple(extras)

    @staticmethod
    def _duplication_counts(index_map: tuple[int, ...], source_size: int) -> tuple[int, ...]:
        counts = [0] * source_size
        for source_index in index_map:
            counts[source_index] += 1
        return tuple(max(1, count) for count in counts)

    @staticmethod
    def _widen_residual_block(
        source_block: ResidualBlock,
        target_block: ResidualBlock,
        *,
        channel_map: tuple[int, ...],
        channel_counts: tuple[int, ...],
    ) -> None:
        ModelScaler._widen_affine(
            source_block.conv1,
            target_block.conv1,
            output_map=channel_map,
            input_map=channel_map,
            input_counts=channel_counts,
        )
        ModelScaler._widen_batch_norm(
            source_block.bn1,
            target_block.bn1,
            channel_map=channel_map,
        )
        ModelScaler._widen_affine(
            source_block.conv2,
            target_block.conv2,
            output_map=channel_map,
            input_map=channel_map,
            input_counts=channel_counts,
        )
        ModelScaler._widen_batch_norm(
            source_block.bn2,
            target_block.bn2,
            channel_map=channel_map,
        )
        target_block.set_residual_scale(float(source_block.residual_scale.item()))

    @staticmethod
    def _widen_affine(
        source: nn.Conv2d | nn.Linear,
        target: nn.Conv2d | nn.Linear,
        *,
        output_map: tuple[int, ...],
        input_map: tuple[int, ...],
        input_counts: tuple[int, ...],
    ) -> None:
        # A checkpoint is loaded on CPU. Expand each entire parameter there
        # before uploading it, instead of synchronizing once per scalar/kernel.
        weight = source.weight
        outputs = torch.tensor(output_map, device=weight.device)
        inputs = torch.tensor(input_map, device=weight.device)
        if max(input_counts) > 1:
            counts = weight.new_tensor(input_counts).view(1, -1, *([1] * (weight.ndim - 2)))
            weight = weight / counts
        target.weight.copy_(weight.index_select(0, outputs).index_select(1, inputs))
        if target.bias is not None:
            if source.bias is None:
                target.bias.zero_()
            else:
                target.bias.copy_(source.bias.index_select(0, outputs))

    @staticmethod
    def _widen_batch_norm(
        source: nn.BatchNorm2d,
        target: nn.BatchNorm2d,
        *,
        channel_map: tuple[int, ...],
    ) -> None:
        indices = torch.tensor(channel_map, device=source.weight.device)
        target.weight.copy_(source.weight.index_select(0, indices))
        target.bias.copy_(source.bias.index_select(0, indices))
        target.running_mean.copy_(source.running_mean.index_select(0, indices))
        target.running_var.copy_(source.running_var.index_select(0, indices))
        target.num_batches_tracked.copy_(source.num_batches_tracked)
