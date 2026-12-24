"""Preview graph eligibility, isolated validation and single-use native handoff."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.models import BoardGameNetwork
from selfplay.search import metal

LAYOUTS = ((12, 6, 7, 5, 7, 24, 1, 64), (12, 3, 12, 6, 36, 24, 1, 64))


@pytest.fixture
def preview(monkeypatch):
    cfg = ExperimentConfig()
    cfg.training.mode = "synchronous"
    cfg.self_play.games_per_iteration = 12
    cfg.self_play.workers = 1
    cfg.model = ModelConfig(channels=24, residual_blocks=1, value_hidden_size=64)
    pipeline = SimpleNamespace(
        device=torch.device("mps"),
        self_play_device=torch.device("mps"),
        config=cfg,
        game=SimpleNamespace(observation_shape=(5, 6, 7), action_size=7),
    )
    api = Mock()
    monkeypatch.setattr(metal, "_metal", api)
    monkeypatch.setattr(metal, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    monkeypatch.delenv("SELFPLAY_MPS_PREVIEW_REUSE", raising=False)
    monkeypatch.delenv("SELFPLAY_NO_METAL", raising=False)
    return pipeline, api


def test_preview_only_on_supported_layouts_and_devices(preview, monkeypatch):
    pipeline, api = preview
    start = metal.PreviewLease.start
    assert start("preview", pipeline).layout == LAYOUTS[0]
    pipeline.game = SimpleNamespace(observation_shape=(6, 3, 12), action_size=36)
    assert start("preview", pipeline).layout == LAYOUTS[1]
    assert start("extended", pipeline) is None
    for target, key, value in (
        (pipeline.game, "observation_shape", (6, 12, 3)),
        (pipeline.game, "action_size", 37),
        (pipeline.config.self_play, "workers", 2),
        (pipeline.config.self_play, "games_per_iteration", 32),
        (pipeline.config.training, "mode", "continuous"),
        (pipeline.config.model, "channels", 32),
        (pipeline.config.model, "residual_blocks", 2),
        (pipeline.config.model, "value_hidden_size", 128),
        (pipeline, "device", torch.device("cpu")),
        (pipeline, "self_play_device", torch.device("cuda")),
        (torch, "__version__", "2.11.0"),
        (metal.sys, "platform", "linux"),
        (metal, "_metal", None),
        (api, "_retire_preview", None),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, key, value)
            assert start("preview", pipeline) is None
    for flag, value in (("SELFPLAY_MPS_PREVIEW_REUSE", "off"), ("SELFPLAY_NO_METAL", "1")):
        with monkeypatch.context() as patch:
            patch.setenv(flag, value)
            assert start("preview", pipeline) is None
    assert not api.mock_calls


def test_only_the_owner_can_transfer_a_drained_policy_once(preview):
    pipeline, api = preview
    lease = metal.PreviewLease.start("preview", pipeline)
    first = lease.create(*lease.layout, b"a")
    policy = SimpleNamespace(handle=first, during=None)
    assert lease.retire(SimpleNamespace(handle=object(), during=None)) is None
    policy.during = lambda: None
    assert lease.retire(policy) is None
    policy.during = None
    next_round = lease.retire(policy)
    assert lease.retire(policy) is None
    assert next_round.create(*lease.layout, b"b") is api._retarget_preview.return_value
    api._retarget_preview.assert_called_once_with(
        api._retire_preview.return_value, *lease.layout, b"b"
    )
    with pytest.raises(ValueError, match="lease"):
        next_round.create(*lease.layout, b"b")
    other = metal.PreviewLease.start("preview", pipeline)
    other.owner = object()
    with pytest.raises(ValueError, match="lease"):
        other.create(*lease.layout, b"a")


def test_failed_reuse_tries_fresh_graph_then_torch(preview):
    pipeline, api = preview
    shape = pipeline.game.observation_shape
    # A deterministic CPU reference. Only the graph API is replaced.
    model = BoardGameNetwork(shape, 7, pipeline.config.model).frozen_snapshot(torch.device("cpu"))
    for param in model.parameters():
        param.zero_()
    correct = bytes(12 * 8 * 4)
    wrong = np.ones((12, 8), dtype=np.float32).tobytes()
    api.predict.side_effect = [correct, wrong, correct, wrong]
    lease = metal.PreviewLease.start("preview", pipeline)
    policy = metal.MetalPolicy.prepare(model, 12, shape, lease=lease)
    next_round = lease.retire(policy)
    with pytest.warns(UserWarning, match="Rebuilding"):
        recovered = metal.MetalPolicy.prepare(model, 12, shape, lease=next_round)
    assert recovered.handle is api.create.return_value
    assert next_round.retire(recovered) is None
    api._retire_preview.assert_called_once()
    lease = metal.PreviewLease.start("preview", pipeline)
    api._create_preview.side_effect = OSError("native resource unavailable")
    with pytest.warns(UserWarning) as warnings:
        assert metal.MetalPolicy.prepare(model, 12, shape, lease=lease) is None
    assert any("Using PyTorch" in str(w.message) for w in warnings)
    assert api.predict.call_count == 4 and api.create.call_count == 2


@pytest.mark.parametrize("layout", LAYOUTS)
def test_native_preview_aliases_stay_dead_and_weights_match_a_fresh_graph(layout):
    api = metal._metal
    if not hasattr(api, "_create_preview") or not torch.backends.mps.is_available():
        pytest.skip("Needs the optional preview extension and an Apple GPU")
    batch, height, width, planes, actions, channels, blocks, hidden = layout
    cells = height * width
    count = (
        (9 * planes + 1) * channels
        + 2 * blocks * channels * (9 * channels + 1)
        + 3 * (channels + 1)
        + (2 * cells + 1) * actions
        + (cells + 2) * hidden
        + 1
    )
    rng = np.random.default_rng(42)
    a, b = [rng.uniform(-0.2, 0.2, count).astype(np.float32).tobytes() for _ in range(2)]
    data = rng.standard_normal((batch, height, width, planes)).astype(np.float32).tobytes()
    old = api._create_preview(*layout, a)
    first = api.predict(old, data)
    with pytest.raises(ValueError, match="synchronous"):
        api.predict_during(old, data, lambda: pytest.fail("unexpected callback"))
    ticket = api._retire_preview(old)
    with pytest.raises(ValueError):
        api._retarget_preview(ticket, *layout, b[:-4])
    current = api._retarget_preview(ticket, *layout, b)
    expected = api.predict(api.create(*layout, b), data)
    assert api.predict(current, data) == expected != first
    with pytest.raises(ValueError):
        api._retarget_preview(ticket, *layout, a)
    again = api._retarget_preview(api._retire_preview(current), *layout, a)
    assert api.predict(again, data) == first
    for stale in (old, ticket, current):
        with pytest.raises(ValueError):
            api.predict(stale, data)
