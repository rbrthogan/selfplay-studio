"""The download and the checked-in Python example must work without the SDK."""

import io
import json
import runpy
import sys
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "studio-file.py"
BASE = "http://127.0.0.1:8873/api/studio"
JOB = "1234" * 8


@pytest.fixture
def local_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    monkeypatch.setattr(time, "sleep", lambda _: None)
    calls, responses = [], []

    class LocalAPI:
        def open(self, request, timeout):
            assert timeout > 0
            calls.append(request)
            outcome = responses.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return io.BytesIO(json.dumps(outcome).encode())

    def build(proxy):
        assert proxy.proxies == {}
        return LocalAPI()

    monkeypatch.setattr(urllib.request, "build_opener", build)
    return calls, responses


@pytest.mark.parametrize("port", [None, 8875])
def test_example_gpu_request(local_api, capsys, port):
    base = BASE
    if port:
        sys.argv.extend(["--port", str(port)])
        base = f"http://127.0.0.1:{port}/api/studio"
    requests, responses = local_api
    content = b"# Demo\n\n***\n"
    Path("design.md").write_bytes(content)
    result = {"games": 32, "bushnell_index": 0.00842}
    responses.extend([{"id": JOB, "status": "running"}, {"status": "completed"}, result])
    runpy.run_path(str(SCRIPT))
    first, status, metrics = requests
    assert first.full_url == base + "/markdown?device=gpu&search_device=same&profile=preview"
    assert first.data == content
    assert first.get_header("Content-type") == "text/markdown"
    assert first.get_header("X-selfplay") == "studio"
    assert status.full_url == base + "/" + JOB
    assert metrics.full_url == status.full_url + "/metrics"
    assert status.data is metrics.data is None
    data = capsys.readouterr()
    assert json.loads(data.out) == result
    assert base.removesuffix("/api/studio") + "/#" + JOB in data.err


@pytest.mark.parametrize("port", ["0", "65536", "localhost:9000"])
def test_invalid_port_never_sends_the_file(local_api, port):
    requests, _ = local_api
    Path("design.md").write_text("# Test")
    sys.argv.extend(["--port", port])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT))
    assert exc.value.code == 2 and not requests


@pytest.mark.parametrize(
    ("check", "warning"),
    [
        ({"positions": 64, "policies": 1, "values": 64}, "initial move scores"),
        ({"positions": 257, "policies": 17, "values": 1}, "position values"),
        ({"positions": 512, "policies": 1, "values": 1}, "initial move scores and position values"),
        ({"positions": 63, "policies": 1, "values": 1}, None),
        ({"positions": 512, "policies": 512, "values": 511}, None),
        ({"positions": 64, "policies": True, "values": 1}, None),
        ({"positions": 512, "policies": 1, "values": 513}, None),
        ({"positions": None}, None),
    ],
)
@pytest.mark.parametrize("source", ["search", "replay"])
def test_provisional_warning_preserves_json(local_api, capsys, check, warning, source):
    _, responses = local_api
    Path("design.md").write_text("# Test")
    result = {"games": 500, "prediction_check": {"source": source, **check}}
    responses.extend([{"id": JOB, "status": "completed"}, result])
    runpy.run_path(str(SCRIPT))
    output = capsys.readouterr()
    assert json.loads(output.out) == result
    if warning:
        assert f"identical {warning} across {check['positions']} positions" in output.err
    else:
        assert "Provisional" not in output.err


@pytest.mark.parametrize("span", [1e-6, 1.0001e-6, 0.0, "1e-7"])
def test_small_value_range_warns_only_on_stderr(local_api, capsys, span):
    _, responses = local_api
    Path("design.md").write_text("# Test")
    sample = dict(source="replay", positions=64, policies=64, values=3, value_span=span)
    result = {"prediction_check": sample}
    responses.extend([{"id": JOB, "status": "completed"}, result])
    runpy.run_path(str(SCRIPT))
    output = capsys.readouterr()
    assert json.loads(output.out) == result
    assert ("nearly constant across 64 positions" in output.err) == (span == 1e-6)


@pytest.mark.parametrize("filename", ["missing.md", "notes.txt", "large.markdown"])
def test_example_rejects_bad_file_locally(local_api, filename):
    requests, _ = local_api
    sys.argv.append(filename)
    if filename != "missing.md":
        Path(filename).write_bytes(b"x" * (65537 if filename == "large.markdown" else 7))
    with pytest.raises(SystemExit) as err:
        runpy.run_path(str(SCRIPT))
    assert err.value.code == 2
    assert not requests


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (URLError("refused"), "Check that Studio is running"),
        (HTTPError(BASE, 422, "Invalid", {}, io.BytesIO(b"Review the rules")), "Review the rules"),
        ({"id": JOB, "status": "failed", "error": "No GPU"}, "No GPU"),
    ],
)
def test_example_keeps_errors_out_of_metrics(local_api, response, message, capsys):
    requests, responses = local_api
    sys.argv.append("new design.markdown")
    Path(sys.argv[-1]).write_text("# A new game")
    responses.append(response)
    with pytest.raises(SystemExit, match=message):
        runpy.run_path(str(SCRIPT))
    assert len(requests) == 1
    assert not capsys.readouterr().out
