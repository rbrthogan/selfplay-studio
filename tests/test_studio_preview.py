"""Check the exact AdamW states across ordinary, missing, and zero gradients."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from selfplay.config import ModelConfig
from selfplay.models import BoardGameNetwork
from selfplay.studio import preview
from selfplay.studio.preview import PreviewAdamW

_LAYOUTS = [((5, 6, 7), 7), ((6, 3, 12), 36)]
_ARGS = dict(lr=0.0007, weight_decay=0.0001)


def test_preview_matches_standard_adamw():
    _compare_updates("cpu")


def _compare_updates(device):
    sample = torch.Generator().manual_seed(7)
    a = [
        torch.nn.Parameter(torch.randn(shape, generator=sample).to(device))
        for shape in ((3, 5), (2,), ())
    ]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    actual = PreviewAdamW(a, **_ARGS)
    expected = torch.optim.AdamW(b, **_ARGS)
    for i in range(80):
        for opt in (expected, actual):
            opt.zero_grad(set_to_none=i != 4)
        for j, (left, right) in enumerate(zip(a, b, strict=True)):
            if (i - j) % 7 and i not in (4, 51):
                right.grad = torch.randn(right.shape, generator=sample).to(device)
                left.grad = right.grad.clone()
            if right.grad is None:
                assert left.grad is None
            else:
                assert torch.equal(left.grad, right.grad)
        actual.step()
        expected.step()
        for left, right in zip(a, b, strict=True):
            assert torch.equal(left, right)
            if right not in expected.state:
                assert left not in actual.state
                continue
            for key, tensor in zip(
                ("exp_avg", "exp_avg_sq", "step"), actual.state[left], strict=True
            ):
                gold = expected.state[right][key]
                assert tensor.dtype == gold.dtype and tensor.device == gold.device
                assert torch.equal(tensor, gold)


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_preview_invalid_hyperparameters(bad):
    p = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError):
        PreviewAdamW([p], lr=bad, weight_decay=0)
    with pytest.raises(ValueError):
        PreviewAdamW([p], lr=0, weight_decay=bad)
    with pytest.raises(ValueError):
        PreviewAdamW([], lr=0, weight_decay=0)


def _preview_params(shape, actions):
    config = ModelConfig(channels=24, residual_blocks=1, value_hidden_size=64)
    with torch.random.fork_rng(devices=[]):
        return list(BoardGameNetwork(shape, actions, config).parameters())


@pytest.mark.parametrize(("shape", "actions"), _LAYOUTS)
def test_preview_only_packs_verified_mps_layouts(monkeypatch, shape, actions):
    # Exercise the real network layout on CPU. Only the constructor sees fake device metadata.
    params = _preview_params(shape, actions)
    device = SimpleNamespace(type="mps")
    meta = [SimpleNamespace(device=device, shape=p.shape, dtype=p.dtype) for p in params]

    def enabled():
        return PreviewAdamW(meta, **_ARGS)._pack_device

    flag = "SELFPLAY_MPS_PACKED_ADAMW"
    monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(torch, "__version__", "2.10.0+build")
    assert PreviewAdamW(params, **_ARGS)._pack_device is None
    assert enabled() == "mps"
    monkeypatch.setenv(flag, "off")
    assert enabled() is None
    monkeypatch.setenv(flag, "copy")
    assert enabled() == "mps"
    monkeypatch.setattr(torch, "__version__", "2.10.1")
    assert enabled() is None
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    for field, bad in (
        ("device", torch.device("cpu")),
        ("dtype", torch.float16),
        ("shape", (1, 1)),
    ):
        with monkeypatch.context() as m:
            m.setattr(meta[-1], field, bad)
            assert enabled() is None
    meta[12].shape = (actions + 1, 2 * shape[1] * shape[2])
    assert enabled() is None


@pytest.mark.parametrize("reason", ["missing", "counter", "prepare", "update"])
def test_preview_pack_fallback_and_no_double_step(monkeypatch, reason):
    def make():
        return PreviewAdamW([torch.nn.Parameter(torch.ones(n)) for n in (64, 7)], **_ARGS)

    actual, expected = make(), make()
    actual._pack_device = "cpu"  # Exercise the adapter only. CPU tails can round differently.
    for opt in (expected, actual):
        for p in opt.parameters:
            p.grad = torch.zeros_like(p)
        opt.step()
    pack = actual.pack
    assert pack is not None and not pack.tail
    assert len({t.data_ptr() for t in pack.steps}) == 2

    if reason in ("prepare", "update"):
        update = pack.update

        def fail(*args):
            if reason == "update":
                update(*args)
            raise RuntimeError(reason)

        monkeypatch.setattr(pack, reason, fail)
    for opt in (expected, actual):
        first, last = opt.parameters
        first.grad.fill_(0.25)
        if reason == "missing":
            last.grad = None
        elif reason == "counter":
            opt.state[last][2].add_(1)
    expected.step()
    if reason == "update":
        with pytest.raises(RuntimeError, match="update"):
            actual.step()
    else:
        actual.step()
        assert actual.pack is actual._pack_device is None
    for p, q in zip(actual.parameters, expected.parameters, strict=True):
        assert torch.equal(p, q)
        for x, y in zip(actual.state[p], expected.state[q], strict=True):
            assert torch.equal(x, y)


def test_preview_pack_does_not_import_dynamo():
    # A previous stock AdamW construction can leave Dynamo loaded in pytest.
    script = """
import sys
import torch
from selfplay.studio.preview import PreviewAdamW
opt = PreviewAdamW([torch.nn.Parameter(torch.ones(n)) for n in (64, 7)], lr=.001, weight_decay=0.)
opt._pack_device = "cpu"
for p in opt.parameters:
    p.grad = torch.zeros_like(p)
opt.step()
assert opt.pack is not None and "torch._dynamo" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(preview.__file__).resolve().parents[2],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(("shape", "actions"), _LAYOUTS)
def test_preview_live_mps_packs_every_update(monkeypatch, shape, actions):
    if torch.__version__.split("+")[0] != "2.10.0" or not torch.backends.mps.is_available():
        pytest.skip("requires MPS and PyTorch 2.10.0")
    monkeypatch.delenv("SELFPLAY_MPS_PACKED_ADAMW", raising=False)
    sample = torch.Generator().manual_seed(7)
    a = [
        torch.nn.Parameter(torch.randn(p.shape, generator=sample).to("mps"))
        for p in _preview_params(shape, actions)
    ]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    actual, expected = PreviewAdamW(a, **_ARGS), torch.optim.AdamW(b, **_ARGS)

    def bits(values):
        # Compare FP32 bits in one readback per side, including signed zeros.
        return torch.cat([x.flatten() for x in values]).cpu().view(torch.int32)

    for step in range(1, 81):
        for p, q in zip(a, b, strict=True):
            q.grad = torch.randn(q.shape, generator=sample).to("mps")
            p.grad = q.grad.clone()
        actual.step()
        expected.step()
        assert actual.pack is not None and len(actual.pack.params) == 21 and not actual.pack.tail
        assert actual.pack.counter.item() == step
        left, right = [], []
        for p, q in zip(a, b, strict=True):
            m, v, t = actual.state[p]
            gold = expected.state[q]
            assert t.device.type == "cpu" and torch.equal(t, gold["step"])
            left.extend((p.detach(), p.grad, m, v))
            right.extend((q.detach(), q.grad, gold["exp_avg"], gold["exp_avg_sq"]))

        assert torch.equal(bits(left), bits(right)), step
