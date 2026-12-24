"""Storage advice is observational. It never writes to the run library."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from selfplay.studio import storage
from selfplay.studio.api import BASE, create_studio_app
from selfplay.studio.chatgpt import ChatGPT

MIB = 1024**2


def test_checkpoint_examples_distinguish_terminal_and_nonterminal_tiers(tmp_path):
    cases = storage.storage_guide(tmp_path)["estimates"]
    # Medium is the largest example in a Small → Medium → Large benchmark.
    # Three dense 81-file windows, eight updates and five model/optimizer files.
    assert cases["extended"]["Large"] == {"tier": "Medium", "bytes": 266 * 9 * MIB}
    assert storage._copies("Medium", benchmark=True, final=True) == 18
    assert storage._copies("Small", benchmark=True, final=False) == 314
    assert cases["extended"]["XLarge"]["tier"] == "Large"
    # gcd(10, 40, 80) = 10, while gcd(10, 36, 72) = 2.
    for final in (True, False):
        assert storage._copies("Medium", benchmark=False, final=final) == 46
    assert cases["curriculum"]["XLarge"] == {"tier": "XLarge", "bytes": 133 * 72 * MIB}


def test_storage_checks_the_actual_volume_without_creating_a_library(tmp_path, monkeypatch):
    visits = []

    def usage(path):
        visits.append(path)
        if path != tmp_path:
            raise FileNotFoundError
        return SimpleNamespace(free=33 * MIB + 1023)

    monkeypatch.setattr(storage.shutil, "disk_usage", usage)
    root = tmp_path / "new"
    assert storage.storage_guide(root)["free_mib"] == 33
    assert visits == [root / ".studio", root, tmp_path]
    assert not root.exists()


def test_storage_endpoint_reports_fresh_numbers_only_and_handles_os_errors(tmp_path, monkeypatch):
    root = tmp_path / "private-library"
    (root / ".studio").mkdir(parents=True)
    values = iter([40, 0, None])

    def usage(path):
        assert path == root / ".studio"
        free = next(values)
        if free is None:
            raise PermissionError(str(path))
        return SimpleNamespace(free=free * MIB)

    app = create_studio_app(root, account=ChatGPT(tmp_path / "auth"))
    monkeypatch.setattr(storage.shutil, "disk_usage", usage)
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 27392)) as browser:
        endpoint = BASE + "/storage"
        assert browser.get(endpoint, headers={"Origin": "https://example.org"}).status_code == 403
        for expected in [40, 0, None]:
            reply = browser.get(endpoint)
            assert reply.status_code == 200 and reply.headers["Cache-Control"] == "no-store"
            assert str(tmp_path) not in reply.text and "private-library" not in reply.text
            assert set(reply.json()) == {"free_mib", "guard_mib", "estimates"}
            assert reply.json()["free_mib"] == expected
            assert reply.json()["guard_mib"] == 512
    assert list((root / ".studio").iterdir()) == []
