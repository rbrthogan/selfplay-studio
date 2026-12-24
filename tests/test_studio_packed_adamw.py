"""Synthetic CPU parity checks. Never dispatch the Studio fast path on CPU."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
import torch

from selfplay.studio import packed_adamw
from selfplay.studio.packed_adamw import PackedAdamW, use_packed_adamw
from selfplay.training.checkpoints import _cpu_checkpoint_payload


class _SyntheticAdamW(PackedAdamW):
    device_type = "cpu"


def _make(cls):
    # A matrix, an unaligned bias and a second eligible tensor.
    params = [
        torch.nn.Parameter(torch.linspace(-1, 1, n).view(-1, width))
        for n, width in ((128, 16), (13, 1), (64, 8))
    ]
    return cls(params, lr=0.003, weight_decay=0.02)


def _step(opt, i, *, skip=None, closure=None):
    params = opt.param_groups[0]["params"]
    for index, p in enumerate(params):
        p.grad = None if index == skip else torch.cos(p.detach() + (i + index) / 5)
    torch.nn.utils.clip_grad_norm_(params, 0.8)
    return opt.step(closure)


def _exact(a, b):
    for p, q in zip(a.param_groups[0]["params"], b.param_groups[0]["params"], strict=True):
        assert torch.equal(p, q)
        assert a.state[p].keys() == b.state[q].keys()
        for k, v in a.state[p].items():
            assert torch.equal(v, b.state[q][k])


def test_packed_matches_scheduler_and_ordinary_checkpoint():
    a, b = _make(torch.optim.AdamW), _make(_SyntheticAdamW)
    schedules = [torch.optim.lr_scheduler.StepLR(opt, 2, gamma=0.5) for opt in (a, b)]
    group = b.param_groups[0]
    pointers = [p.data_ptr() for p in group["params"]]
    for i in range(6):
        for opt, schedule in zip((a, b), schedules, strict=True):
            _step(opt, i)
            schedule.step()
        assert b.pack is not None and b.param_groups[0] is group
        assert [p.data_ptr() for p in group["params"]] == pointers
        _exact(a, b)
    saved = _cpu_checkpoint_payload(b.state_dict())
    assert len({s["step"].data_ptr() for s in saved["state"].values()}) == 3
    assert all(t.storage_offset() == 0 for s in saved["state"].values() for t in s.values())
    stream = io.BytesIO()
    torch.save(saved, stream)
    weights = [p.detach().clone() for p in group["params"]]
    _step(b, 6)
    assert all(s["step"].item() == 6 for s in saved["state"].values())
    stream.seek(0)
    a.load_state_dict(torch.load(stream, weights_only=True))
    for p, w in zip(group["params"], weights, strict=True):
        p.detach().copy_(w)
    stream.seek(0)
    unchanged = torch.load(stream, weights_only=True)
    b.load_state_dict(saved)
    assert b.pack is None
    for i in range(6, 9):
        _step(a, i)
        _step(b, i)
        _exact(a, b)
    assert b.pack is not None
    torch.testing.assert_close(saved, unchanged, rtol=0, atol=0)


@pytest.mark.parametrize("reason", ["missing", "closure", "changed", "allocation", "double"])
def test_unsupported_steps_fall_back_exactly_once(reason, monkeypatch):
    a, b = _make(torch.optim.AdamW), _make(_SyntheticAdamW)
    for opt in (a, b):
        _step(opt, 0)
        if reason == "changed":
            opt.state[opt.param_groups[0]["params"][0]]["step"].add_(1)
        if reason == "double":
            for p in opt.param_groups[0]["params"]:
                p.data = p.data.double()
                for key in ("exp_avg", "exp_avg_sq"):
                    opt.state[p][key] = opt.state[p][key].double()
    if reason == "allocation":

        def unsupported():
            raise RuntimeError("unavailable scratch")

        monkeypatch.setattr(b.pack, "prepare", unsupported)
    for opt in (a, b):
        closure = (lambda: 7) if reason == "closure" else None
        result = _step(opt, 1, skip=0 if reason == "missing" else None, closure=closure)
        assert result == (7 if closure else None)
        _step(opt, 2)
    assert b.pack is None
    _exact(a, b)


def test_enable_only_verified_studio_devices(monkeypatch):
    cpu = _make(PackedAdamW)
    _step(cpu, 0)
    assert cpu.pack is None
    mock = SimpleNamespace(device=SimpleNamespace(type="mps"), dtype=torch.float32)
    model = SimpleNamespace(parameters=lambda: [mock])
    monkeypatch.setattr(packed_adamw, "BoardGameNetwork", type(model))
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    monkeypatch.delenv("SELFPLAY_MPS_PACKED_ADAMW", raising=False)
    for device in ("cpu", "cuda", "mps"):
        assert use_packed_adamw(model, SimpleNamespace(type=device), "curriculum", "Small") == (
            device == "mps"
        )
    assert use_packed_adamw(model, mock.device, "extended", "Medium")
    assert not use_packed_adamw(model, mock.device, "preview", "Small")
    assert not use_packed_adamw(model, mock.device, "extended", "Large")
    mock.dtype = torch.float16
    assert not use_packed_adamw(model, mock.device, "extended", "Small")
    mock.dtype = torch.float32
    monkeypatch.setenv("SELFPLAY_MPS_PACKED_ADAMW", "off")
    assert not use_packed_adamw(model, mock.device, "extended", "Small")


def test_optimizer_hooks_run_once_per_public_step():
    opt = _make(_SyntheticAdamW)
    hits = []
    opt.register_step_pre_hook(lambda *_: hits.append("before"))
    opt.register_step_post_hook(lambda *_: hits.append("after"))
    _step(opt, 0)
    _step(opt, 1)
    _step(opt, 2, skip=0)
    assert hits == ["before", "after"] * 3


def test_resume_with_uneven_step_counts_keeps_ordinary_adamw():
    a, b = _make(torch.optim.AdamW), _make(_SyntheticAdamW)
    _step(a, 0, skip=0)
    _step(a, 1)
    b.load_state_dict(a.state_dict())
    for p, q in zip(a.param_groups[0]["params"], b.param_groups[0]["params"], strict=True):
        q.detach().copy_(p)
    _step(a, 2)
    _step(b, 2)
    assert b.pack is None
    _exact(a, b)
