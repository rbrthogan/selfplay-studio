"""Boundary checks for the optional macOS FP32 inference extension."""

import numpy as np
import pytest
import torch

metal = pytest.importorskip("selfplay.search._metal")
SHAPE = (3, 5, 6, 4, 7, 8, 1, 16)


def test_native_metal_validates_dimensions_and_storage_before_allocating():
    for index, upper in enumerate((128, 19, 19, 128, 8192, 384, 24, 768)):
        for invalid in (-1 if index == 6 else 0, upper + 1):
            values = list(SHAPE)
            values[index] = invalid
            with pytest.raises(ValueError, match="dimensions"):
                metal.create(*values, b"")
    with pytest.raises(OverflowError):
        metal.create(1 << 60, *SHAPE[1:], b"")
    with pytest.raises(TypeError):
        metal.create(*SHAPE, bytearray(10))
    with pytest.raises(ValueError, match="model bytes"):
        metal.create(*SHAPE, b"\x00" * 7)
    with pytest.raises(ValueError):
        metal.predict(object(), b"")
    with pytest.raises(TypeError):
        metal.predict(None, memoryview(b""))


def test_native_metal_nhwc_bytes_match_cpu_convolutions_and_both_heads():
    if not torch.backends.mps.is_available():
        pytest.skip("No Metal GPU")
    # Independent reference, including rectangular boards, residual addition
    # and flattening the two policy channels in board-cell order.
    n, h, w, c, actions, channels, blocks, hidden = SHAPE
    rng = np.random.default_rng(42)
    parameters = []

    def data(*shape):
        return rng.uniform(-0.2, 0.2, size=shape).astype(np.float32)

    def layer(*shape):
        weight = data(*shape)
        bias = data(shape[-1])
        parameters.extend((weight.tobytes(), bias.tobytes()))
        if weight.ndim == 4:
            kernel = torch.from_numpy(weight).permute(3, 2, 0, 1)
            offset = torch.from_numpy(bias)
            return lambda x: torch.nn.functional.conv2d(x, kernel, offset, padding=shape[0] // 2)
        return lambda x: x @ weight + bias

    stem = layer(3, 3, c, channels)
    layers = [layer(3, 3, channels, channels) for _ in range(2 * blocks)]
    project = layer(1, 1, channels, 3)
    policy = layer(h * w * 2, actions)
    dense = layer(h * w, hidden)
    value = layer(hidden, 1)
    weights = b"".join(parameters)
    for wrong in (weights[:-4], weights + b"\x00"):
        with pytest.raises(ValueError, match="model bytes"):
            metal.create(*SHAPE, wrong)
    net = metal.create(*SHAPE, weights)
    del weights
    parameters.clear()
    with pytest.raises(ValueError, match="batch"):
        metal.predict(net, b"")
    with pytest.raises(ValueError, match="batch"):
        metal.predict(net, bytes(n * h * w * c * 4 + 1))
    first = None
    for _ in range(3):
        x = data(n, h, w, c)
        y = stem(torch.from_numpy(x).permute(0, 3, 1, 2)).relu()
        for i in range(0, len(layers), 2):
            y = (y + layers[i + 1](layers[i](y).relu())).relu()
        both = project(y).relu().permute(0, 2, 3, 1).numpy()
        logits = policy(both[..., :2].reshape(n, -1))
        score = np.tanh(value(np.maximum(dense(both[..., 2].reshape(n, -1)), 0)))
        expected = np.concatenate((logits, score), axis=1)
        result = metal.predict(net, x.tobytes())
        assert isinstance(result, bytes)
        if hasattr(metal, "predict_during"):
            with pytest.raises(TypeError):
                metal.predict_during(net, x.tobytes(), 4)

            def same_graph(board=x):
                metal.predict(net, board.tobytes())

            with pytest.raises(ValueError, match="pending"):
                metal.predict_during(net, x.tobytes(), same_graph)
            called = []
            paired = metal.predict_during(net, x.tobytes(), lambda seen=called: seen.append(1))
            assert called == [1]
            assert paired == result
        actual = np.frombuffer(result, dtype=np.float32).reshape(n, -1)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        if first is None:
            first = result, expected
    np.testing.assert_allclose(
        np.frombuffer(first[0], dtype=np.float32).reshape(n, -1), first[1], atol=1e-5, rtol=1e-5
    )
