"""Static dimensions and FP32 tensor sizes for Studio's staged training plans."""

from selfplay.config.tiers import TIER_SPECS

_FP32_BYTES = 4


def tier_specs() -> dict[str, dict[str, int]]:
    """Count a subset of residual-block tensors during one full learner batch.

    Multiply learner_bytes_per_cell by the observation height and width, then
    add learner_fixed_bytes for convolution weights and both AdamW moments.
    search_copy_bytes counts the convolution weights of one frozen policy on
    its search device. Add it only when search shares the learner's device.

    This excludes the stem, heads, normalization, biases, gradients, additional
    snapshots, workspaces and runtime overhead. Peak usage can be much higher.
    Preview and evaluation-only runs use different workloads.
    """
    rows = {}
    for tier, spec in TIER_SPECS.items():
        depth, channels = spec.residual_blocks, spec.channels
        # Each block has two 3x3 convolutions with the same input/output width.
        kernels = 2 * depth * 3 * 3 * channels**2 * _FP32_BYTES
        # Backpropagation retains both convolution outputs and both ReLU outputs.
        activations = 4 * depth * spec.batch_size * channels * _FP32_BYTES
        rows[tier] = {
            "channels": channels,
            "residual_blocks": depth,
            "simulations": spec.simulations,
            "batch_size": spec.batch_size,
            "learner_bytes_per_cell": activations,
            "learner_fixed_bytes": 3 * kernels,
            "search_copy_bytes": kernels,
        }
    return rows
