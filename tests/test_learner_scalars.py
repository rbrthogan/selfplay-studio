"""Small CPU exercises of the MPS learner's optional host scalar placement."""

from __future__ import annotations

import pytest
import torch

from selfplay.config import ModelConfig
from selfplay.models import BoardGameNetwork


def _model():
    return BoardGameNetwork((5, 6, 7), 7, ModelConfig(channels=8, residual_blocks=2))


@pytest.mark.parametrize("scale", [0.0, 0.125, 1.0])
def test_host_scalars_keep_buffers_and_gradients_after_restore(scale):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        old = _model()
        old.set_block_scales({1: scale})
        new = _model()
        new.use_host_training_scalars()
        new.load_state_dict(old.state_dict())
        x = torch.randn(4, 5, 6, 7)
        for model in [old, new]:
            policy, value = model(x)
            (policy.square().sum() + value.square().sum()).backward()
        for a, b in zip(old.parameters(), new.parameters(), strict=True):
            assert torch.equal(a.grad, b.grad)
        assert old.state_dict().keys() == new.state_dict().keys()
        assert all(torch.equal(value, new.state_dict()[k]) for k, value in old.state_dict().items())
        assert new.blocks[0].bn2.num_batches_tracked.item() == 1
        new.reset_block_scales()
        old.load_state_dict(new.state_dict())
        old.eval()
        new.eval()
        assert torch.equal(new(x)[1], old(x)[1])


@pytest.mark.filterwarnings("ignore:.*torch.jit.*:DeprecationWarning")
def test_scalar_update_after_trace_and_scale_gradient():
    model = _model().eval()
    model.use_host_training_scalars()
    block = model.blocks[0]
    x = torch.randn(2, 8, 6, 7)
    traced = torch.jit.trace(block, x)
    with torch.no_grad():
        traced.residual_scale.fill_(0.0)
    assert torch.equal(traced(x), torch.relu(x))
    block.set_residual_scale(1.0)
    block.residual_scale.requires_grad_(True)
    block(x).sum().backward()
    assert block.residual_scale.grad is not None
