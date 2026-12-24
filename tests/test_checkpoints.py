from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
import torch

from selfplay.config.schema import ExperimentConfig
from selfplay.training import AlphaZeroPipeline, checkpoints
from selfplay.training.buffer import ReplayBuffer


def test_update_latest_alias_replaces_existing_destination(tmp_path: Path) -> None:
    first = tmp_path / "checkpoint-001.pt"
    second = tmp_path / "checkpoint-002.pt"
    latest = tmp_path / "latest.pt"

    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")

    checkpoints.update_latest_alias(first, latest)
    assert latest.read_text(encoding="utf-8") == "first"

    checkpoints.update_latest_alias(second, latest)
    assert latest.read_text(encoding="utf-8") == "second"


def test_cpu_checkpoint_payload_detaches_nested_tensors() -> None:
    tensor = torch.randn(2, 3, requires_grad=True)

    payload = checkpoints._cpu_checkpoint_payload(
        {
            "items": [tensor],
            "ordered": OrderedDict([("tensor", tensor)]),
        }
    )

    converted = payload["items"][0]
    assert converted.device.type == "cpu"
    assert not converted.requires_grad
    assert torch.equal(converted, tensor.detach())
    assert isinstance(payload["ordered"], OrderedDict)


def test_save_checkpoint_preserves_existing_file_when_torch_save_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"old checkpoint")

    def fail_save(_payload: object, destination: BinaryIO) -> None:
        destination.write(b"partial checkpoint")
        raise RuntimeError("save failed")

    monkeypatch.setattr(checkpoints.torch, "save", fail_save)

    with pytest.raises(RuntimeError, match="save failed"):
        checkpoints.save_checkpoint(
            checkpoint_path,
            torch.nn.Linear(2, 1),
            ExperimentConfig(),
            iteration=3,
        )

    assert checkpoint_path.read_bytes() == b"old checkpoint"
    assert list(tmp_path.glob(".checkpoint.pt.*.tmp")) == []


def test_save_checkpoint_replaces_target_only_after_success(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"old checkpoint")

    checkpoints.save_checkpoint(
        checkpoint_path,
        torch.nn.Linear(2, 1),
        ExperimentConfig(),
        iteration=7,
    )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert payload["iteration"] == 7
    assert list(tmp_path.glob(".checkpoint.pt.*.tmp")) == []


def _resume_pipeline(model: torch.nn.Module) -> AlphaZeroPipeline:
    # Exercise the actual resume path without starting a game or a logger.
    pipeline = object.__new__(AlphaZeroPipeline)
    pipeline.config = ExperimentConfig()
    pipeline.device = next(model.parameters()).device
    pipeline.model = model
    pipeline.rng = np.random.default_rng(42)
    pipeline.replay_buffer = ReplayBuffer(8)
    pipeline._reset_trainer()
    return pipeline


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
        ),
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm"),
        ),
    ],
)
def test_buffered_checkpoint_reloads_optimizer_and_next_step(tmp_path: Path, device: str) -> None:
    model = torch.nn.Linear(3, 2, device=device)
    optimizer = torch.optim.AdamW(model.parameters())
    inputs = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)

    def advance(network, opt):
        opt.zero_grad(set_to_none=True)
        network(inputs).square().sum().backward()
        opt.step()

    advance(model, optimizer)
    path = tmp_path / "resume.pt"
    checkpoints.save_checkpoint(path, model, ExperimentConfig(), iteration=17, optimizer=optimizer)
    restored = torch.nn.Linear(3, 2, device=device)
    pipeline = _resume_pipeline(restored)
    resumed = pipeline.torch_trainer.optimizer
    archived = path.read_bytes()
    rng = torch.get_rng_state()
    sampling_rng = pipeline.rng.bit_generator.state
    payload = pipeline.load_weights(path)
    assert torch.equal(torch.get_rng_state(), rng)
    assert pipeline.rng.bit_generator.state == sampling_rng
    assert payload["iteration"] == 17
    for state in resumed.state.values():
        assert state["step"].device.type == "cpu"
        assert state["exp_avg"].device.type == state["exp_avg_sq"].device.type == device
    advance(model, optimizer)
    advance(restored, resumed)
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(actual, expected)
    assert path.read_bytes() == archived


@pytest.mark.parametrize("group_flag", [None, "capturable", "fused"])
@pytest.mark.filterwarnings("ignore:.*copying from a non-meta parameter.*:UserWarning")
def test_resume_respects_adamw_counter_placement(tmp_path: Path, group_flag: str | None) -> None:
    # Meta simulates placement on a non-CPU device without requiring a GPU.
    pipeline = _resume_pipeline(torch.nn.Linear(2, 1, bias=False, device="meta"))
    optimizer = pipeline.torch_trainer.optimizer
    state = optimizer.state_dict()
    if group_flag:
        state["param_groups"][0][group_flag] = True
    state["state"][0] = {
        "step": torch.tensor(37.0),
        "exp_avg": torch.zeros(1, 2),
        "exp_avg_sq": torch.ones(1, 2),
    }
    path = tmp_path / "resume.pt"
    torch.save(
        {"model_state_dict": {"weight": torch.ones(1, 2)}, "optimizer_state_dict": state},
        path,
    )

    pipeline.load_weights(path)
    restored = optimizer.state[pipeline.model.weight]
    assert restored["step"].device.type == ("meta" if group_flag else "cpu")
    assert restored["exp_avg"].device.type == restored["exp_avg_sq"].device.type == "meta"


def test_snapshot_finishes_one_batch_per_accelerator_before_serializing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fake accelerator whose CPU values remain stale until the fence."""
    pending = []
    fences = []

    class Deferred(torch.Tensor):
        @property
        def device(self):
            return torch.device("mps")

        def to(self, target, *, non_blocking=False):
            assert target == "cpu" and non_blocking
            dest = torch.zeros(self.shape)
            pending.append((dest, self.as_subclass(torch.Tensor)))
            return dest

    def finish(device):
        fences.append((device, len(pending)))
        for dest, source in pending:
            dest.copy_(source)
        pending.clear()

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    moment = {"exp_avg": Deferred([3.5]), "step": torch.tensor(5.0)}
    weights = OrderedDict(weight=Deferred([1, 2]), bias=Deferred([0.75]))
    monkeypatch.setattr(model, "state_dict", lambda: weights)
    monkeypatch.setattr(optimizer, "state_dict", lambda: {"state": {0: moment}})
    monkeypatch.setattr(checkpoints, "synchronize_torch_device", finish)

    path = tmp_path / "snapshot.pt"
    checkpoints.save_checkpoint(path, model, ExperimentConfig(), iteration=8, optimizer=optimizer)
    payload = checkpoints.load_checkpoint_payload(path)
    assert fences == [(torch.device("mps"), 3)]
    assert payload["model_state_dict"]["weight"].tolist() == [1, 2]
    assert payload["model_state_dict"]["bias"].tolist() == [0.75]
    restored = payload["optimizer_state_dict"]["state"][0]
    assert restored["exp_avg"].tolist() == [3.5]
    assert restored["step"].item() == 5


def test_snapshot_keeps_earlier_destinations_alive_on_transfer_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weakref

    pending = []
    completed = []

    class Deferred(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:1")

        def to(self, target, *, non_blocking=False):
            if pending:
                raise RuntimeError("Copy failed")
            dest = torch.empty(self.shape)
            pending.append(weakref.ref(dest))
            return dest

    def finish(device):
        assert pending[0]() is not None
        completed.append(device)

    monkeypatch.setattr(checkpoints, "synchronize_torch_device", finish)
    with pytest.raises(RuntimeError, match="Copy failed"):
        checkpoints._cpu_checkpoint_payload([Deferred([1]), Deferred([2])])
    assert completed == [torch.device("cuda:1")]
