from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


@pytest.fixture
def sharing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_learner_sharing

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield benchmark_learner_sharing
    finally:
        torch.set_num_threads(threads)


def test_trace_uses_matched_batches_and_keeps_boundary_calls_separate(sharing):
    solo = {"trace": [(i, i + 1, i + 1) for i in range(5)]}
    shared = {
        "learner": dict(start=1.5, end=4.5),
        "actor": {"trace": [(0, 1, 1), (1, 2, 2), (2, 4, 3), (4, 5, 4), (5, 6, 5)]},
    }
    phases = sharing.compare_trace(solo, shared)
    assert phases["during"] == dict(calls=1, solo_s=1, shared_s=2, ratio=2)
    assert phases["boundary"]["calls"] == 2
    assert phases["before"]["calls"] == phases["after"]["calls"] == 1
    solo["trace"][0] = (0, 1, 2)
    with pytest.raises(ValueError, match="mix"):
        sharing.compare_trace(solo, shared)


def test_single_upload_preserves_every_field_and_channel_order(sharing):
    inputs = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    arrays = (inputs, inputs[:, 1, 2], inputs[:, 0, 0, 0], inputs[:, 2, 1])
    pending = []
    tensors = sharing.ChannelsLastReplay._transfer_batch(arrays, torch.device("cpu"), pending)
    assert len(pending) == 1
    assert tensors[0].is_contiguous(memory_format=torch.channels_last)
    for tensor, expected in zip(tensors, arrays, strict=True):
        np.testing.assert_array_equal(tensor.numpy(), expected)


def test_trunk_converts_once_before_both_heads(sharing):
    bundle, _ = sharing.bench.fixture("connect4", "Nano", 4, 801, "cpu")
    args = SimpleNamespace(tier="Nano", decisions=4, seed=801, audit_steps=16, scale=128)
    prepare, _, _ = sharing.learner(bundle, args, "fp32-trunk", audit=True)
    trainer, replay = prepare()
    received = []

    def capture(_m, inputs):
        received.append(inputs[0])

    for head in (trainer.model.policy_head, trainer.model.value_head):
        head.register_forward_pre_hook(capture)
    trainer.train_iteration(replay, steps_override=1)
    assert len(received) == 2
    assert received[0] is received[1] and received[0].is_contiguous()


@pytest.mark.parametrize("layout", ["nhwc", "trunk", "input"])
def test_mps_layout_trial_normalizes_batchnorm_strides_on_both_paths(sharing, layout):
    bundle, _ = sharing.bench.fixture("connect4", "Nano", 4, 801, "cpu")
    model = bundle.model
    trainer = SimpleNamespace(
        model=model, optimizer=torch.optim.AdamW(model.parameters()), device=torch.device("mps")
    )
    # Select the MPS hook on a CPU model so CI can check inputs, including both heads.
    sharing.configure(trainer, f"fp32-{layout}", 128)
    seen = []

    def observe(module, args):
        seen.append((module, args[0].is_contiguous()))

    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for norm in norms:
        norm.register_forward_pre_hook(observe)
    states = torch.randn(4, *bundle.game.observation_shape).contiguous(
        memory_format=torch.channels_last
    )
    logits, values = model(states)
    (logits.sum() + values.sum()).backward()
    assert len(seen) == len(norms)
    assert all(contiguous for _, contiguous in seen)
    assert model.stem[0].weight.is_contiguous() == (layout == "input")


def test_scaled_branches_unscale_before_clipping(sharing):
    # Execute scaling in full precision to isolate it from device-specific rounding.
    bundle, _ = sharing.bench.fixture("connect4", "Nano", 4, 801, "cpu")
    args = SimpleNamespace(tier="Nano", decisions=4, seed=801, audit_steps=16, scale=128)
    prepare, _, _ = sharing.learner(bundle, args, sharing.BASE, audit=True)
    regular, replay = prepare()
    trial, paired = prepare()
    trial.value_guard = sharing.MixedGuard(trial.model, torch.bfloat16, 128)
    with patch.object(torch, "autocast", return_value=nullcontext()):
        original = regular.train_iteration(replay, steps_override=1)
        result = trial.train_iteration(paired, steps_override=1)
    assert result == original
    np.testing.assert_array_equal(sharing.weights(regular.model), sharing.weights(trial.model))


def test_half_outputs_are_widened_before_mask_and_guard(sharing, monkeypatch):
    bundle, _ = sharing.bench.fixture("connect4", "Nano", 4, 801, "cpu")
    model = bundle.model
    guard = sharing.MixedGuard(model, torch.float16, 128)
    # Force half outputs even on machines without native half kernels.
    forward = model.forward
    monkeypatch.setattr(model, "forward", lambda x: tuple(t.half() for t in forward(x)))
    monkeypatch.setattr(torch, "autocast", lambda *_a, **_kw: nullcontext())
    states = torch.ones(3, *bundle.game.observation_shape)
    logits, values, penalty, peaks = guard.forward(model, states)
    assert peaks.shape == (3, 2)
    for item in (logits, values, penalty, peaks):
        assert item.dtype == torch.float32 and item.isfinite().all()
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, 0] = True
    assert logits.masked_fill(mask, -1e9).log_softmax(dim=1).isfinite().all()


def test_optimizer_fallback_fails_the_trial(sharing):
    opt = sharing.PackedAdamW([torch.nn.Parameter(torch.ones(4))])
    opt.disabled = True
    with pytest.raises(ValueError, match="fell back"):
        sharing.check_optimizer(SimpleNamespace(optimizer=opt))


def test_untrusted_or_changed_checkpoint_is_not_deserialized(sharing, tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"not a checkpoint")
    args = SimpleNamespace(
        game="connect4",
        tier="Nano",
        decisions=2,
        seed=801,
        device="cpu",
        checkpoint=path,
        sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sharing.fixture(args)


def test_summary_keeps_contention_separate_from_joint_speedup(sharing):
    def row(learner, actor):
        return {
            "learner": {"wall": learner},
            "concurrent": {
                "actor": {"seconds": actor},
                "learner": {"seconds": learner * 2},
                "wall": max(actor, learner * 2),
                "phases": {"during": {"ratio": 1.5}},
            },
        }

    pair = {"actor": {"wall": 6}, sharing.BASE: row(4, 9), "fp32-trunk": row(2, 8)}
    outcome = sharing.summarize([pair], ["fp32-trunk"])["fp32-trunk"]
    assert outcome["actor_shared_over_solo"]["median"] == 8 / 6
    assert outcome["learner_speedup"]["median"] == 2
    assert outcome["joint_speedup"]["median"] == 9 / 8
    assert outcome["matched_inference"]["during"]["median"] == 1.5
    assert outcome["matched_inference"]["after"] is None


def test_audit_compares_signed_gradients_and_updates(sharing):
    bundle, _ = sharing.bench.fixture("connect4", "Nano", 4, 801, "cpu")
    args = SimpleNamespace(
        tier="Nano",
        decisions=4,
        seed=801,
        audit_steps=3,
        scale=128,
        variants=[sharing.BASE, "fp32-trunk"],
    )
    results = sharing.audit(bundle, args)
    trial = results["fp32-trunk"]
    assert trial["input_nhwc"]
    assert len(trial["updates"]) == args.audit_steps
    assert trial["first_gradient_cosine"] == pytest.approx(1, abs=1e-4)
    assert 0 <= trial["first_newly_zero_fraction"] <= 1
    assert np.isfinite(trial["relative_update_error"])
