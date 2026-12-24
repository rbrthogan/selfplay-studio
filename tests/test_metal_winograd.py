"""Numerical, layout and fallback checks for frozen board policies."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.config.schema import ModelConfig
from selfplay.models import BoardGameNetwork
from selfplay.search import metal
from selfplay.search.batch import InferenceBatch

SHAPE = (6, 8, 8)


def test_dispatch_requires_a_supported_frozen_layout(monkeypatch):
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_WINOGRAD", raising=False)
    monkeypatch.setattr(metal, "_metal", SimpleNamespace(_create_winograd=True))
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    model = SimpleNamespace(
        stem=SimpleNamespace(out_channels=128, weight=SimpleNamespace(device=torch.device("mps"))),
        policy=SimpleNamespace(out_features=65),
        blocks=range(8),
        hidden=SimpleNamespace(out_features=256),
    )
    for shape in (SHAPE, (6, 8, 7), (8, 9, 9), (6, 3, 12)):
        assert metal._winograd_layout(model, 28, shape)
    assert not metal._winograd_layout(model, 65, SHAPE)
    assert not metal._winograd_layout(model, 32, (6, 20, 7))
    assert not metal._winograd_layout(model, 32, (0, 7, 7))
    model.policy.out_features = 8193
    assert not metal._winograd_layout(model, 32, SHAPE)
    model.policy.out_features = 4672
    assert metal._winograd_layout(model, 32, (22, 8, 8))
    model.blocks = range(7)
    assert not metal._winograd_layout(model, 32, SHAPE)
    model.blocks = range(8)
    monkeypatch.setattr(metal, "_metal", SimpleNamespace())
    assert not metal._winograd_layout(model, 32, SHAPE)


def test_policy_bound_covers_all_legal_subsets():
    # Test every nonempty mask, including cases where the dominant logit
    # disappears. A comparison of the unmasked distributions can miss these.
    rng = np.random.default_rng(885)
    x = rng.normal(size=(12, 6)).astype(np.float32)
    y = x + rng.normal(0, 0.0003, x.shape).astype(np.float32)
    bound = metal._policy_tv_bound(x, y)

    def softmax(z):
        z = z.astype(np.float64)
        weights = np.exp(z - z.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

    for mask in range(1, 1 << x.shape[1]):
        keep = (mask & (1 << np.arange(x.shape[1]))) != 0
        change = np.abs(softmax(x[:, keep]) - softmax(y[:, keep])).sum(axis=1) / 2
        assert np.all(change <= bound + 1e-14)


def test_sparse_legal_pair_cannot_hide_behind_illegal_high_score():
    # Only the final two labels are legal. Even a very small whole-policy
    # softmax difference can conceal a consequential error between them.
    reference = np.zeros((2, 4673), np.float32)
    reference[:, 0] = 50
    result = reference.copy()
    result[1, -3:-1] = (0.0005, -0.0005)
    reason, _ = metal._search_check(reference, result)
    assert "policy probability" in reason


def test_search_check_uses_relative_move_scores_and_separate_bounded_values():
    reference = np.zeros((2, 66), np.float32)
    actual = reference.copy()
    actual[:, :-1] = [[0.25], [-0.5]]
    actual[0, 1] += 0.0003
    actual[:, -1] = 0.00005
    assert metal._search_check(reference, actual) == (None, False)
    assert metal._mismatch(reference, actual)
    actual[0, -1] = 0.00015
    assert metal._search_check(reference, actual) == (None, True)
    actual[0, -1] = 0.00021
    assert "value error" in metal._search_check(reference, actual)[0]
    reference[0, -1] = 1
    actual[0, -1] = 1.00001
    assert "outside" in metal._search_check(reference, actual)[0]
    with pytest.raises(RuntimeError, match="Invalid"):
        metal._search_check(reference, actual[:, :-1])
    actual[0, 0] = np.inf
    with pytest.raises(RuntimeError, match="Invalid"):
        metal._search_check(reference, actual)


@pytest.mark.parametrize("bad_value", [np.nan, 0.001, 0.00025])
def test_bad_snapshot_uses_verified_graph_and_strict_mode_is_available(monkeypatch, bad_value):
    device = torch.device("cpu")
    cfg = ModelConfig(channels=8, residual_blocks=1, value_hidden_size=16)
    model = BoardGameNetwork(SHAPE, 65, cfg).frozen_snapshot(device)
    calls = []

    def predict(handle, data):
        x = np.frombuffer(data, np.float32).reshape(-1, 8, 8, 6).copy()
        logits, values = model(torch.from_numpy(x).permute(0, 3, 1, 2))
        matrix = torch.cat((logits, values[:, None]), 1).numpy()
        calls.append(handle)
        if handle == "fast":
            matrix[0, 0] += bad_value
        return matrix.tobytes()

    monkeypatch.setattr(
        metal,
        "_metal",
        SimpleNamespace(
            _create_winograd=lambda *_: "fast", create=lambda *_: "graph", predict=predict
        ),
    )
    monkeypatch.setattr(metal, "_winograd_layout", lambda *_: True)
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_WINOGRAD", raising=False)
    if bad_value == 0.00025:
        assert metal.MetalPolicy.prepare(model, 8, SHAPE).handle == "fast"
        assert calls == ["fast"]
        calls.clear()
        monkeypatch.setenv("SELFPLAY_MPS_WINOGRAD", "strict")
    with pytest.warns(UserWarning, match="Trying MPSGraph"):
        policy = metal.MetalPolicy.prepare(model, 8, SHAPE)
    assert policy.handle == "graph" and calls == ["fast", "graph"]
    monkeypatch.setenv("SELFPLAY_MPS_WINOGRAD", "off")
    assert metal.MetalPolicy.prepare(model, 8, SHAPE).handle == "graph"
    assert calls == ["fast", "graph", "graph"]


@pytest.mark.parametrize(
    ("fault", "expected_backend"),
    [
        ("policy", "Metal hybrid FP32"),
        ("value", "Metal hybrid FP32"),
        ("borderline", "Metal hybrid FP32"),
        ("live", "MPSGraph"),
        ("nonfinite", "MPSGraph"),
        ("device", "MPSGraph"),
        ("all", "PyTorch"),
    ],
)
def test_verified_recovery_rechecks_each_head_and_live_boards(monkeypatch, fault, expected_backend):
    device = torch.device("cpu")
    cfg = ModelConfig(channels=8, residual_blocks=8, value_hidden_size=16)
    model = BoardGameNetwork(SHAPE, 65, cfg).frozen_snapshot(device)
    calls = {"fast": [], "hybrid": [], "graph": []}
    live = np.full(SHAPE, 0.25, dtype=np.float32)

    def predict(handle, data):
        calls[handle].append(data)
        x = np.frombuffer(data, np.float32).reshape(-1, 8, 8, 6).copy()
        logits, values = model(torch.from_numpy(x).permute(0, 3, 1, 2))
        matrix = torch.cat((logits, values[:, None]), 1).numpy()
        if handle == "fast":
            if fault == "device":
                raise RuntimeError("Cannot compile")
            if fault == "nonfinite":
                matrix[0, 0] = np.nan
            elif fault == "borderline" and len(calls[handle]) < 3:
                matrix[0, 0] += 0.0006  # TV bound 0.00015 prompts a wider check.
            else:
                matrix[0, -1 if fault == "value" else 0] += 0.001
        elif (fault == "live" and handle == "hybrid" and x[0, 0, 0, 0] == 0.25) or fault == "all":
            matrix[0, -1] += 0.001
        return matrix.tobytes()

    monkeypatch.setattr(
        metal,
        "_metal",
        SimpleNamespace(
            _create_winograd=lambda *_: "fast",
            _create_hybrid=lambda *_: "hybrid",
            create=lambda *_: "graph",
            predict=predict,
        ),
    )
    monkeypatch.setattr(metal, "_winograd_layout", lambda *_: True)
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_WINOGRAD", raising=False)
    batch = InferenceBatch(model, device, width=4)
    with pytest.warns(UserWarning) as caught:
        batch._metal = metal.MetalPolicy.prepare(model, 4, SHAPE, ordered=True, observations=[live])
    assert batch.backend == expected_backend
    assert "verification failed" in str(caught[0].message)
    if fault == "value":
        assert "value error 0.001" in str(caught[0].message)
    if fault in ("nonfinite", "device"):
        assert not calls["hybrid"]
    else:
        assert calls["hybrid"][: len(calls["fast"])] == calls["fast"]
    if fault == "borderline":
        assert len(calls["fast"]) == 3 and len(calls["hybrid"]) == 8
    if fault == "live":
        assert len(calls["hybrid"]) == 2 and calls["hybrid"] == calls["graph"]
    if expected_backend == "Metal hybrid FP32":
        assert batch._metal.queue_mode == "off" and not calls["graph"]


@pytest.mark.parametrize(
    ("channels", "shape", "actions"),
    [(128, (8, 9, 9), 82), (192, (22, 8, 8), 4672), (256, (7, 5, 11), 260)],
)
@torch.inference_mode()
def test_hybrid_native_prefix_and_suffix(channels, shape, actions):
    if not torch.backends.mps.is_available() or not hasattr(metal._metal, "_create_hybrid"):
        pytest.skip("Needs the hybrid Apple silicon extension")
    torch.manual_seed(7)
    cfg = ModelConfig(
        channels=channels, residual_blocks=channels // 16, value_hidden_size=2 * channels
    )
    network = BoardGameNetwork(shape, actions, cfg)
    network.blocks[0].set_residual_scale(0.25)
    network.blocks[-1].set_residual_scale(0.75)
    model = network.frozen_snapshot(torch.device("mps"))
    x = np.random.default_rng(42).standard_normal((7, *shape), dtype=np.float32)
    policy = metal.MetalPolicy(model, 7, shape, hybrid=True)
    full = policy.predict(x)
    np.testing.assert_allclose(full, metal._reference(model, x), rtol=2e-5, atol=2e-5)
    for count in (1, 5, 7, 2):
        np.testing.assert_array_equal(policy.predict(x[:count]), full[:count])
    calls = []
    policy.during = lambda: calls.append(1)
    np.testing.assert_array_equal(policy.predict(x[:2]), full[:2])
    assert calls == [1]
    with pytest.raises(ValueError, match="Winograd"):
        policy.submit(x[:1])
    with pytest.raises(ValueError, match="dimensions"):
        metal._metal._create_hybrid(7, 8, 8, 6, 65, 64, 4, 128, b"", b"")
    with pytest.raises(ValueError, match="model bytes"):
        metal._metal._create_hybrid(7, 8, 8, 6, 65, 128, 8, 256, b"", b"")


def test_native_rejects_bad_dimensions_and_byte_counts():
    if not hasattr(metal._metal, "_create_winograd"):
        pytest.skip("Needs native Metal")
    dims = [32, 8, 8, 6, 65, 256, 16, 512]
    for i, invalid in enumerate((65, 20, 0, 129, 8193, 255, 15, 511)):
        changed = dims.copy()
        changed[i] = invalid
        with pytest.raises(ValueError, match="dimensions"):
            metal._metal._create_winograd(*changed, b"", b"")
    with pytest.raises(ValueError, match="model bytes"):
        metal._metal._create_winograd(*dims, b"wrong", b"")


@pytest.mark.parametrize(
    ("channels", "width", "shape", "actions"),
    [
        (64, 32, (5, 6, 7), 7),
        (64, 64, (6, 3, 12), 36),
        (64, 9, (8, 9, 9), 82),
        (128, 8, SHAPE, 65),
        (192, 32, SHAPE, 65),
        (256, 16, SHAPE, 65),
        (256, 32, SHAPE, 65),
        (128, 13, (8, 9, 9), 82),
        (128, 9, (6, 5, 5), 25),
        (128, 11, (3, 5, 6), 30),
        (192, 13, (8, 6, 9), 55),
        (192, 32, (8, 9, 9), 82),
        (256, 16, (8, 9, 9), 82),
        (128, 7, (22, 8, 8), 4672),
        (128, 11, (6, 3, 12), 36),
        (128, 5, (9, 10, 13), 260),
        (128, 5, (2, 19, 19), 362),
    ],
)
@torch.inference_mode()
def test_metal_matches_reference_and_short_batches(monkeypatch, channels, width, shape, actions):
    if (
        not torch.backends.mps.is_available()
        or not hasattr(metal._metal, "_create_winograd")
        or torch.__version__.partition("+")[0] != "2.10.0"
    ):
        pytest.skip("Needs the validated Apple silicon runtime")
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    monkeypatch.delenv("SELFPLAY_MPS_WINOGRAD", raising=False)
    device = torch.device("mps")
    torch.manual_seed(7)
    cfg = ModelConfig(
        channels=channels, residual_blocks=channels // 16, value_hidden_size=2 * channels
    )
    network = BoardGameNetwork(shape, actions, cfg)
    network.blocks[2].set_residual_scale(0.35)
    for block in network.blocks:
        block.bn1.running_var.uniform_(0.6, 1.4)
        block.bn2.running_mean.uniform_(-0.2, 0.2)
    snapshot = network.frozen_snapshot(device)
    batch = InferenceBatch(snapshot, device, width=width)
    x = np.random.default_rng(42).random((width, *shape), dtype=np.float32)
    batch._infer({row.tobytes(): row for row in x})
    assert batch.backend == "Metal Winograd FP32"
    policy = batch._metal
    reference = policy.predict(x)
    logits, values = snapshot(torch.from_numpy(x).to(device))
    expected = torch.cat((logits, values[:, None]), 1).cpu().numpy()
    np.testing.assert_allclose(reference, expected, rtol=2e-5, atol=2e-5)
    for n in (1, 4, 5, width - 1, width):
        np.testing.assert_array_equal(policy.predict(x[:n]), reference[:n])

    def nested():
        with pytest.raises(ValueError, match="pending"):
            metal._metal.predict(policy.handle, x.tobytes())

    policy.during = nested
    np.testing.assert_array_equal(policy.predict(x[:1]), reference[:1])
    for bad in (b"", x[:3].tobytes()[:-1], x.tobytes() + x[:1].tobytes()):
        with pytest.raises(ValueError, match="complete boards"):
            metal._metal.predict(policy.handle, bad)
