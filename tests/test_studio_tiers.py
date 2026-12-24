from dataclasses import replace

import torch

from selfplay.config import ModelConfig
from selfplay.config.tiers import TIER_SPECS
from selfplay.models import BoardGameNetwork
from selfplay.studio import tiers


def test_tier_specs_match_staged_settings():
    rows = tiers.tier_specs()
    assert list(rows) == list(TIER_SPECS)
    for name, spec in TIER_SPECS.items():
        for key in ("channels", "residual_blocks", "simulations", "batch_size"):
            assert rows[name][key] == getattr(spec, key)


def test_residual_subtotal_matches_cpu_tensors(monkeypatch):
    spec = replace(TIER_SPECS["Nano"], residual_blocks=2, channels=3, batch_size=2)
    monkeypatch.setattr(tiers, "TIER_SPECS", {"tiny": spec})
    row = tiers.tier_specs()["tiny"]
    model = BoardGameNetwork(
        (5, 2, 4), 4, ModelConfig(channels=spec.channels, residual_blocks=spec.residual_blocks)
    )
    frozen = model.frozen_snapshot(torch.device("cpu"))

    def kernel_bytes(network):
        return sum(p.numel() * p.element_size() for p in network.blocks.parameters() if p.ndim == 4)

    assert row["learner_fixed_bytes"] == 3 * kernel_bytes(model)
    assert row["search_copy_bytes"] == kernel_bytes(frozen)

    # Count distinct saved feature maps, excluding the input shared with the stem.
    features = torch.ones(spec.batch_size, spec.channels, 2, 4, requires_grad=True)
    maps = {}

    def record(tensor):
        if tensor.shape == features.shape and tensor.data_ptr() != features.data_ptr():
            maps[tensor.data_ptr()] = tensor.numel() * tensor.element_size()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        model.blocks(features)
    assert row["learner_bytes_per_cell"] * 2 * 4 == sum(maps.values())
