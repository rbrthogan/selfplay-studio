"""Large search only. FP16 verification must not weaken FP32 checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.config.schema import ModelConfig
from selfplay.models import BoardGameNetwork
from selfplay.search import metal
from selfplay.search.batch import InferenceBatch


def test_fp16_layout_rejects_near_misses(monkeypatch):
    monkeypatch.setattr(metal, "_metal", SimpleNamespace(predict_during=True))
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    model = SimpleNamespace(
        stem=SimpleNamespace(out_channels=192, weight=SimpleNamespace(device=torch.device("mps"))),
        policy=SimpleNamespace(out_features=7),
        blocks=range(12),
        hidden=SimpleNamespace(out_features=384),
    )
    assert metal._large_layout(model, 32, (5, 6, 7))
    assert not metal._large_layout(model, 24, (5, 6, 7))
    assert not metal._large_layout(model, 32, (6, 3, 12))
    model.blocks = range(11)
    assert not metal._large_layout(model, 32, (5, 6, 7))


def test_fp16_rejects_bad_snapshot_and_retries_fp32(monkeypatch):
    device = torch.device("cpu")
    shape = (5, 6, 7)
    cfg = ModelConfig(channels=8, residual_blocks=1, value_hidden_size=16)
    model = BoardGameNetwork(shape, 7, cfg).frozen_snapshot(device)
    calls = []

    def predict(handle, data):
        x = np.frombuffer(data, np.float32).reshape(2, 6, 7, 5).copy()
        logits, values = model(torch.from_numpy(x).permute(0, 3, 1, 2))
        matrix = torch.cat((logits, values[:, None]), 1).numpy()
        calls.append(handle)
        if handle == "half":
            matrix[0, -1] += 0.1
        return matrix.tobytes()

    monkeypatch.setattr(
        metal,
        "_metal",
        SimpleNamespace(_create_fp16=lambda *_: "half", create=lambda *_: "full", predict=predict),
    )
    monkeypatch.setattr(metal, "_large_layout", lambda *_: True)
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.setenv("SELFPLAY_MPS_STACK", "fp16")
    with pytest.warns(UserWarning, match="Trying FP32"):
        policy = metal.MetalPolicy.prepare(model, 2, shape)
    assert calls == ["half", "full"] and not policy.fp16
    monkeypatch.setenv("SELFPLAY_MPS_STACK", "fp32")
    assert not metal.MetalPolicy.prepare(model, 2, shape).fp16
    assert calls == ["half", "full", "full"]


def test_nonfinite_half_result_does_not_enter_search_cache(monkeypatch):
    device = torch.device("cpu")
    shape = (5, 6, 7)
    cfg = ModelConfig(channels=8, residual_blocks=1, value_hidden_size=16)
    model = BoardGameNetwork(shape, 7, cfg).frozen_snapshot(device)
    bad = np.full((2, 8), np.nan, np.float32).tobytes()
    monkeypatch.setattr(
        metal, "_metal", SimpleNamespace(_create_fp16=lambda *_: None, predict=lambda *_: bad)
    )
    group = InferenceBatch(model, device, width=2)
    group._metal = metal.MetalPolicy(model, 2, shape, fp16=True)
    with torch.inference_mode(), pytest.warns(UserWarning, match="Continuing with PyTorch"):
        group._infer({b"test": np.ones(shape, np.float32)})
    scores, value = group.cache[b"test"]
    assert np.isfinite(scores).all() and np.isfinite(value)
    assert group.backend == "PyTorch"


def test_half_native_rejects_bad_shape_and_length():
    if not hasattr(metal._metal, "_create_fp16"):
        pytest.skip("Needs the native FP16 extension")
    dims = [32, 6, 7, 5, 7, 192, 12, 384]
    for i in range(len(dims)):
        changed = dims.copy()
        changed[i] -= 1
        with pytest.raises(ValueError, match="dimensions"):
            metal._metal._create_fp16(*changed, b"", b"")
    with pytest.raises(ValueError, match="model bytes"):
        metal._metal._create_fp16(*dims, b"wrong", b"")


@pytest.mark.parametrize(("shape", "actions"), [((5, 6, 7), 7), ((6, 3, 12), 36)])
@torch.inference_mode()
def test_large_half_matches_both_heads_and_handles_partial_batches(monkeypatch, shape, actions):
    if (
        not torch.backends.mps.is_available()
        or not hasattr(metal._metal, "_create_fp16")
        or torch.__version__.partition("+")[0] != "2.10.0"
    ):
        pytest.skip("Needs the validated Apple silicon runtime")
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_STACK", raising=False)
    device = torch.device("mps")
    torch.manual_seed(7)
    cfg = ModelConfig(channels=192, residual_blocks=12, value_hidden_size=384)
    network = BoardGameNetwork(shape, actions, cfg)
    network.blocks[2].set_residual_scale(0.35)
    for block in network.blocks:
        block.bn1.running_var.uniform_(0.6, 1.4)
        block.bn2.running_mean.uniform_(-0.2, 0.2)
    snapshot = network.frozen_snapshot(device)
    group = InferenceBatch(snapshot, device, width=32)
    rng = np.random.default_rng(42)
    for count in (32, 1, 23):
        x = rng.integers(0, 2, size=(count, *shape)).astype(np.float32)
        group._infer({row.tobytes(): row for row in x})
        assert group.backend == "Metal FP16"
        y = group._metal.predict(x)
        logits, values = snapshot(torch.from_numpy(x).to(device))
        np.testing.assert_allclose(y[:, :-1], logits.cpu().numpy(), atol=0.005, rtol=0.005)
        np.testing.assert_allclose(y[:, -1], values.cpu().numpy(), atol=0.005)
        called = []
        group._metal.during = lambda seen=called: seen.append(1)
        np.testing.assert_array_equal(group._metal.predict(x), y)
        assert called == [1]
        group._metal.during = None
    with pytest.raises(ValueError, match="Ineligible"):
        metal._metal._retire_preview(group._metal.handle)
    monkeypatch.setenv("SELFPLAY_MPS_STACK", "fp32")
    assert not metal.MetalPolicy.prepare(snapshot, 32, shape).fp16
