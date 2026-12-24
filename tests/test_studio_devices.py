"""Device selection tests for CUDA and ROCm without accelerator hardware."""

import json

import pytest
import torch

from selfplay.studio.devices import accelerator_runtime, devices, probe, select_device


@pytest.mark.parametrize(("hip", "runtime"), [(None, "CUDA"), ("7.1", "ROCm")])
def test_record_accelerator_for_mixed_devices(monkeypatch, hip, runtime):
    monkeypatch.setattr(torch.version, "hip", hip)
    assert accelerator_runtime("cuda:1", "cpu") == runtime
    assert accelerator_runtime("cpu", "cuda:0") == runtime
    assert accelerator_runtime("mps", "mps") == "MPS"
    assert accelerator_runtime("cpu", "cpu") is None


def test_launcher_gpu_check_does_not_open_studio(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from selfplay.cli.main import app

    def diagnose(requested, *, standalone):
        assert requested == "gpu" and standalone
        return {"training_update": True, "inference": True}

    def refuse_server(*args, **kwargs):
        pytest.fail("A diagnostic must exit before starting Studio.")

    monkeypatch.setattr("selfplay.studio.devices.diagnose", diagnose)
    monkeypatch.setattr("selfplay.studio.api.create_studio_app", refuse_server)
    args = ["studio", "--root", str(tmp_path), "--open", "--check-gpu"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0
    assert json.loads(result.stdout) == diagnose("gpu", standalone=True)
    assert not list(tmp_path.iterdir())

    def missing_gpu(requested, *, standalone):
        raise ValueError("No GPU visible")

    monkeypatch.setattr("selfplay.studio.devices.diagnose", missing_gpu)
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0 and "No GPU visible" in result.output


@pytest.mark.parametrize(
    ("hip", "cuda", "mps", "hint"),
    [
        ("7.1", None, False, "ROCm installation"),
        (None, "12.8", False, "NVIDIA driver"),
        (None, None, True, "Apple GPU"),
        (None, None, False, "Install a compatible GPU build"),
    ],
)
def test_missing_gpu_points_to_the_installed_build(monkeypatch, hip, cuda, mps, hint):
    monkeypatch.setattr("selfplay.studio.devices.devices", lambda: [{"id": "cpu"}])
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: mps)
    with pytest.raises(ValueError, match=hint) as error:
        select_device("gpu")
    assert str(torch.__version__) in str(error.value)
    assert select_device("auto") == "cpu"


@pytest.mark.parametrize(("hip", "backend"), [(None, "CUDA"), ("6.4", "ROCm")])
def test_one_broken_gpu_does_not_hide_other_devices(monkeypatch, hip, backend):
    def lookup(index):
        if index == 0:
            raise torch.cuda.DeferredCudaCallError("driver failure")
        return "Working card"

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lookup)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    devices.cache_clear()
    try:
        assert select_device("cpu") == "cpu"
        assert select_device("gpu") == select_device("auto") == "cuda:1"
        assert select_device("cuda") == "cuda:0"
        assert [d["id"] for d in devices()] == ["cuda:1", "cuda:0", "cpu"]
        assert devices()[0]["backend"] == devices()[1]["backend"] == backend
        assert "driver" in devices()[1]["name"]
    finally:
        devices.cache_clear()


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        (" Apple M2 Max ", "Apple M2 Max"),
        ("Apple M3", "Apple M3"),
        (None, "Apple GPU"),
        ("  ", "Apple GPU"),
        (RuntimeError("unavailable"), "Apple GPU"),
        (AttributeError("not built"), "Apple GPU"),
    ],
)
def test_mps_name_comes_from_driver_without_affecting_selection(monkeypatch, reported, expected):
    def lookup():
        if isinstance(reported, Exception):
            raise reported
        return reported

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    if reported is None:
        monkeypatch.delattr(torch.backends.mps, "get_name", raising=False)
    else:
        monkeypatch.setattr(torch.backends.mps, "get_name", lookup, raising=False)
    devices.cache_clear()
    try:
        assert select_device("gpu") == "mps"
        assert devices()[0] == {"id": "mps", "name": expected, "backend": "MPS"}
    finally:
        devices.cache_clear()


def test_explicit_cpu_does_not_initialize_gpu_driver(monkeypatch):
    def fail():
        raise AssertionError("unexpected driver query")

    monkeypatch.setattr("selfplay.studio.devices.devices", fail)
    assert select_device("cpu") == "cpu"


def test_gpu_probe_surfaces_delayed_driver_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise torch.cuda.DeferredCudaCallError("driver failure")

    monkeypatch.setattr(torch, "ones", fail)
    with pytest.raises(ValueError, match="Unable to train on cuda:0"):
        probe("cuda:0")


@pytest.mark.parametrize(
    ("failure", "advice"),
    [
        ("CUDA error: no kernel image is available", "architecture"),
        ("HIP error: invalid device function", "architecture"),
        ("CUDA out of memory", "memory"),
        ("driver failure", "driver"),
    ],
)
def test_gpu_probe_includes_build_and_useful_recovery_hint(monkeypatch, failure, advice):
    def fail(*args, **kwargs):
        raise RuntimeError(failure)

    monkeypatch.setattr(torch, "ones", fail)
    with pytest.raises(ValueError, match=advice) as error:
        probe("cuda:1")
    assert str(torch.__version__) in str(error.value)


@pytest.mark.parametrize(
    ("device", "search", "method", "resumed", "full_check"),
    [
        ("cuda:1", "cpu", "chatgpt", False, True),
        ("cpu", "cuda:0", "chatgpt", False, True),
        ("mps", "mps", "chatgpt", False, True),
        ("cuda:0", "cuda:0", "embedded", False, False),
        ("mps", "mps", "chatgpt", True, False),
        ("cpu", "cpu", "chatgpt", False, False),
    ],
)
def test_check_board_kernels_before_plan_use(
    tmp_path, monkeypatch, device, search, method, resumed, full_check
):
    from selfplay.studio import worker
    from selfplay.studio.jobs import save

    save(
        tmp_path / "status.json",
        dict(
            device=device,
            search_device=search,
            method=method,
            resumed=resumed,
            curriculum=False,
            timing={},
            detail="Starting worker",
        ),
    )
    checks = []

    def unsupported(*targets):
        checks.append(targets)
        raise ValueError("Board kernel unsupported")

    def implement(*args):
        raise ValueError("Implementation reached")

    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(worker, "diagnose", unsupported)
    monkeypatch.setattr(worker, "probe", lambda target: None)
    monkeypatch.setattr(worker, "implement", implement)
    reason = "Board kernel unsupported" if full_check else "Implementation reached"
    with pytest.raises(ValueError, match=reason):
        worker.Run(tmp_path).run()
    assert checks == ([(device, search)] if full_check else [])


def test_recovery_hint_preserves_gpu_error_and_other_errors():
    from selfplay.studio.devices import failure_message

    message = failure_message(RuntimeError("MPS backend out of memory while allocating weights"))
    assert "smaller maximum tier" in message and "MPS backend out of memory" in message
    assert "Insufficient memory" in failure_message(torch.OutOfMemoryError())
    assert failure_message(ValueError("Invalid game")) == "Invalid game"


@pytest.mark.parametrize(
    ("target", "version", "standalone", "light"),
    [
        ("mps", "2.10.0", True, True),
        ("mps", "2.10.0+local", True, True),
        ("mps", "2.10.0", False, False),
        ("mps", "2.9.0", True, False),
        ("mps", "2.11.0", True, False),
        ("cpu", "2.10.0", True, False),
        ("cuda:1", "2.10.0", True, False),
    ],
)
def test_diagnostic_optimizer_and_weight_decay(monkeypatch, target, version, standalone, light):
    from selfplay.studio.devices import _diagnostic_optimizer
    from selfplay.studio.preview import PreviewAdamW

    # Exercise selection on CPU. Zero gradients isolate the decoupled weight decay.
    a = torch.nn.Parameter(torch.tensor([2.0, -0.75]))
    b = torch.nn.Parameter(a.detach().clone())
    expected = torch.optim.AdamW([a], lr=1e-3)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "__version__", version)
        actual = _diagnostic_optimizer([b], torch.device(target), standalone=standalone)
    assert type(actual) is (PreviewAdamW if light else torch.optim.AdamW)
    for param in (a, b):
        param.grad = torch.zeros_like(param)
    expected.step()
    actual.step()
    assert a[0].item() < 2.0 and torch.equal(a, b)
