from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from selfplay.bushnell.generation import load_bushnell_checkpoint
from selfplay.bushnell.metrics import aggregate_metrics
from selfplay.studio.api import BASE, EXAMPLES, FILES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.design import implement, inspect_design
from selfplay.studio.devices import select_device
from selfplay.studio.jobs import BusyError, Jobs, create, describe, finish, load, save
from selfplay.studio.reporting import coordinates, reference_values
from selfplay.studio.rules import DesignedGame

ORIGIN = "http://127.0.0.1:8000"
HEADERS = {"X-Selfplay": "studio", "Origin": ORIGIN}
LAN = (EXAMPLES / "lanterns-offline.md").read_text()
PROSE = (EXAMPLES / "lanterns.md").read_text()
FOUR = (EXAMPLES / "four-in-a-row.md").read_text()
SOURCE = inspect_design(LAN, EXAMPLES).source


@pytest.fixture()
def browser(tmp_path):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 27392), headers=HEADERS)


@pytest.mark.parametrize(
    "text",
    [
        "",
        " \n",
        "a\x00",
        "á" * 32769,
        "<!-- selfplay: fake -->",
        FOUR + "unrelated text",
        LAN + LAN,
        LAN[:-4],
    ],
)
def test_rejects_bad_design(tmp_path, text):
    with pytest.raises(ValueError):
        inspect_design(text, tmp_path)


def test_rules_have_bounded_local_execution():
    assert DesignedGame(SOURCE).initial_state().player == 0
    with pytest.raises(Exception, match="interrupted"):
        DesignedGame("for(;;){}")
    with pytest.raises(Exception, match="not defined"):
        DesignedGame("require('fs')")
    with pytest.raises(Exception, match="undefined"):
        DesignedGame("performance.now(); " + SOURCE)
    with pytest.raises(Exception, match="Randomness"):
        DesignedGame("Math.random()")
    with pytest.raises(ValueError, match="mismatch"):
        DesignedGame(SOURCE.replace("outcome:null", "outcome:0")).initial_state()
    with pytest.raises(ValueError, match="integer"):
        DesignedGame(SOURCE.replace("actions:25", "actions:100000"))
    with pytest.raises(ValueError, match="counter"):
        game = DesignedGame(SOURCE.replace("s.turn++;", "s.turn+=2;"))
        game.next_state(game.initial_state(), 0)


def test_plan_requires_consent_and_caches_only_exact_validated_design(tmp_path, monkeypatch):
    calls = []

    def generate(_self, key, instructions, design, *, cancelled):
        assert not cancelled()
        calls.append((key, instructions, design))
        return ("not valid code!" if len(calls) == 1 else SOURCE, "fake")

    monkeypatch.setattr(ChatGPT, "implement", generate)
    monkeypatch.setattr(ChatGPT, "status", lambda self: {"active": "authorized"})
    with pytest.raises(ValueError, match="permission"):
        create(tmp_path, PROSE, "preview")
    with pytest.raises(ValueError, match="account changed"):
        create(tmp_path, PROSE, "preview", use_chatgpt=True, expected_connection="other")
    assert not calls
    path = create(tmp_path, PROSE, "preview", use_chatgpt=True)
    state = load(path / "status.json")

    def update(**fields):
        state.update(fields)
        save(path / "status.json", state)

    game, cap, _, _, lengths = implement(path, update)
    assert cap == 24 and len(lengths) == 6 and game.action_size == 25
    assert len(calls) == 2 and "Validation error" in calls[-1][-1]
    assert inspect_design(PROSE, tmp_path).method == "chatgpt"
    finish(path, "completed", "done")
    assert inspect_design(PROSE, tmp_path).method == "cached"
    (path / "rules.js").write_text("changed", encoding="utf-8")
    assert inspect_design(PROSE, tmp_path).method == "chatgpt"
    assert inspect_design(PROSE + "\n", tmp_path).method == "chatgpt"
    assert inspect_design(FOUR, tmp_path).builtin == "connect4"
    assert inspect_design(FOUR.replace("\n", "\r\n"), tmp_path).builtin == "connect4"
    assert inspect_design(LAN, tmp_path).method == "embedded"
    assert "connection" not in describe(path)


def test_strict_gpu_selection(monkeypatch):
    monkeypatch.setattr("selfplay.studio.devices.devices", lambda: [{"id": "cpu"}])
    assert select_device("auto") == "cpu"
    for requested in ("gpu", "mps", "cuda", "cuda:1", "unknown"):
        with pytest.raises(ValueError):
            select_device(requested)
    monkeypatch.setattr(
        "selfplay.studio.devices.devices",
        lambda: [{"id": "cuda:0"}, {"id": "cuda:1"}, {"id": "cpu"}],
    )
    assert select_device("auto") == select_device("gpu") == select_device("cuda") == "cuda:0"
    assert select_device("cuda:1") == "cuda:1"


def test_running_version_and_playtest_capability_match_schema(browser):
    from selfplay import __version__

    system = browser.get(BASE + "/system").json()
    schema = browser.get("/openapi.json").json()
    assert system["version"] == schema["info"]["version"] == __version__
    assert system["pause_after_build"] is True
    assert "post" in schema["paths"][BASE + "/{job}/train"]
    assert "post" in schema["paths"][BASE + "/{job}/try"]


def test_system_shows_build_guidance_when_no_gpu_is_visible(browser, monkeypatch):
    seen = [{"id": "cpu"}]
    monkeypatch.setattr("selfplay.studio.api.devices", lambda: seen)
    assert "PyTorch" in browser.get(BASE + "/system").json()["gpu_hint"]
    seen.insert(0, {"id": "cuda:0"})
    assert browser.get(BASE + "/system").json()["gpu_hint"] is None


def test_reproduce_historical_comparison_and_allow_custom_reference(tmp_path):
    ref = reference_values()
    assert ref["x_reference_game"] == "chess" and ref["y_reference_game"] == "go9x9"
    save(tmp_path / "reference.json", ref)
    row = {
        "Mean_Effective_Decision_Volume": 39.08543451556308,
        "Mean_Tension": 2.2767498478759176,
        "game": "connect4",
    }
    assert coordinates(tmp_path, row)["bushnell_index"] == pytest.approx(0.14514200577133396)
    save(tmp_path / "summary.json", row)
    save(tmp_path / "reference.json", reference_values(tmp_path / "summary.json"))
    assert coordinates(tmp_path, row)["bushnell_index"] == 1
    row["Mean_Tension"] = 0
    assert coordinates(tmp_path, row)["bushnell_index"] == 0
    save(tmp_path / "summary.json", row)
    with pytest.raises(ValueError, match="positive"):
        reference_values(tmp_path / "summary.json")


@pytest.mark.parametrize("winerror", [5, 32, 33, None])
def test_status_update_preserves_previous_report_if_reader_is_busy(tmp_path, monkeypatch, winerror):
    path = tmp_path / "status.json"
    save(path, {"step": 1})
    original = Path.replace
    delays = []
    calls = []

    def busy(self, destination):
        calls.append(destination)
        assert load(destination) == {"step": 1}
        if len(calls) <= 2:
            error = PermissionError("locked")
            if winerror is not None:
                error.winerror = winerror
            raise error
        return original(self, destination)

    monkeypatch.setattr(Path, "replace", busy)
    monkeypatch.setattr("selfplay.studio.jobs.time.sleep", delays.append)
    if winerror is None:
        with pytest.raises(PermissionError):
            save(path, {"step": 2})
        assert load(path) == {"step": 1} and delays == []
    else:
        save(path, {"step": 2})
        assert load(path) == {"step": 2} and delays == [0.005, 0.01]


def test_lifecycle_and_orphan_recovery(tmp_path):
    path = create(tmp_path, FOUR, "preview")
    with pytest.raises(BusyError):
        create(tmp_path, FOUR, "preview")
    state = load(path / "status.json")
    save(path / "status.json", dict(state, pid=1))
    assert describe(path)["status"] == "failed"
    jobs = Jobs(tmp_path)
    assert not jobs.stop(path.name)
    with pytest.raises(ValueError, match="interrupted"):
        jobs.resume(path.name)
    for value in ("..", ".", "0" * 32, "a" * 33, "../" + path.name):
        with pytest.raises(FileNotFoundError):
            jobs.folder(value)


def test_stop_is_idempotent_and_only_explicit_force_interrupts(tmp_path, monkeypatch):
    from unittest.mock import Mock

    path = create(tmp_path, FOUR, "extended", device="cpu")
    state = load(path / "status.json")
    save(path / "status.json", dict(state, stage="Training", curriculum_id="example"))
    jobs = Jobs(tmp_path)
    worker = jobs.workers[path.name] = Mock(pid=1234, poll=lambda: None)
    signal_group = Mock()
    monkeypatch.setattr("selfplay.studio.jobs.os.killpg", signal_group, raising=False)

    assert jobs.owns_worker(path.name)
    with pytest.raises(BusyError, match="pending stop"):
        jobs.stop(path.name, force=True)
    for _ in range(2):
        assert jobs.stop(path.name, attempt=state["created"])
    assert describe(path)["stopping"]
    signal_group.assert_not_called()
    worker.terminate.assert_not_called()

    assert jobs.stop(path.name, attempt=state["created"], force=True)
    assert signal_group.call_count + worker.terminate.call_count == 1


def test_stale_stop_does_not_affect_a_resumed_attempt(tmp_path, browser):
    path = create(tmp_path, FOUR, "extended", device="cpu")
    state = load(path / "status.json")
    resumed = state["created"] + 1
    save(path / "status.json", dict(state, resumed=resumed, curriculum_id="example"))
    url = BASE + "/" + path.name
    assert browser.post(url + "/stop", json={"attempt": state["created"]}).status_code == 409
    assert not (path / "stop").exists()
    assert browser.post(url + "/stop", json={"attempt": resumed}).json()["stopping"]
    assert browser.post(url + "/stop").json()["stopping"]
    assert not browser.get(url).json()["can_force_stop"]
    assert browser.post(url + "/stop", json={"force": True}).status_code == 409
    assert browser.post(url + "/stop", json={"force": "yes"}).status_code == 422


def test_agent_handoff_with_or_without_written_rules(browser):
    starter = browser.get(BASE + "/prompt").json()["prompt"]
    assert "ask me for my game idea" in starter
    assert "selfplay-js" in starter and "studio.targets" in starter
    assert "<design>" not in starter
    prompt = browser.post(BASE + "/prompt", json={"markdown": PROSE}).json()["prompt"]
    assert PROSE in prompt
    assert "ask me for my game idea" not in prompt
    assert browser.get(BASE).json() == []


def test_web_origin_limits_and_inspection(browser):
    assert browser.get("/").status_code == 200
    assert (
        "frame-ancestors 'none'"
        in browser.get("/static/studio.html").headers["content-security-policy"]
    )
    assert browser.get(BASE + "/system").json()["examples"]["lanterns"] == PROSE
    assert set(browser.get(BASE + "/system").json()["examples"]) == {
        "cairns-offline",
        "canopy",
        "cinder-run-offline",
        "gobblet",
        "chess",
        "relay-offline",
        "four-in-a-row",
        "lanterns",
        "lanterns-offline",
        "orrery",
        "orrery-offline",
        "orrery-ii",
        "orrery-ii-offline",
        "rules-review",
        "go9x9",
    }
    assert browser.get(BASE, headers={"Host": "example.test:8000"}).status_code == 403
    assert browser.get(BASE, headers={"Host": "127.0.0.1:9000"}).status_code == 403
    assert browser.get(BASE, headers={"Origin": "http://localhost:8000"}).status_code == 403
    assert browser.get(BASE, headers={"Origin": "https://127.0.0.1:8000"}).status_code == 403
    remote = TestClient(browser.app, base_url=ORIGIN, client=("10.10.3.5", 8000))
    assert remote.get(BASE).status_code == 403
    assert (
        browser.post(BASE, headers={"X-Selfplay": ""}, json={"markdown": FOUR}).status_code == 403
    )
    assert browser.post(BASE + "/inspect", json={"markdown": PROSE}).json()["method"] == "chatgpt"
    assert browser.post(BASE + "/inspect", json={"markdown": LAN}).json()["method"] == "embedded"
    assert (
        "selfplay-js" in browser.post(BASE + "/prompt", json={"markdown": PROSE}).json()["prompt"]
    )
    assert browser.post(BASE, json={"markdown": PROSE}).status_code == 400
    assert browser.post(BASE, json={"markdown": FOUR, "max_tier": "Nano"}).status_code == 400
    for extra in (
        {"reference": "/etc"},
        {"profile": "oops"},
        {"use_chatgpt": "false"},
        {"max_minutes": -3},
        {"evaluation_games": 0},
    ):
        assert browser.post(BASE, json={"markdown": FOUR, **extra}).status_code == 422
    assert browser.get(BASE).json() == []


def test_api_accepts_a_raw_utf8_file_with_the_same_authorization(browser, monkeypatch):
    endpoint = BASE + "/markdown"
    headers = {"Content-Type": "text/markdown; charset=UTF-8"}
    assert browser.post(endpoint, content=LAN).status_code == 415
    for data, code in [(b"", 400), (b"\xff", 400), (b"x" * 65_537, 413)]:
        assert browser.post(endpoint, content=data, headers=headers).status_code == code
    assert (
        browser.post(endpoint + "?use_chatgpt=true", content=PROSE, headers=headers).status_code
        == 403
    )
    assert (
        browser.post(endpoint + "?evaluation_games=0", content=LAN, headers=headers).status_code
        == 422
    )
    assert browser.post(endpoint + "?typo=1", content=LAN, headers=headers).status_code == 422
    assert browser.post(BASE, json={"markdown": LAN, "use_chatgpt": "true"}).status_code == 422
    monkeypatch.setattr(Jobs, "launch", lambda self, **options: options)
    options = dict(
        profile="extended",
        device="gpu",
        search_device="cpu",
        max_minutes=2.5,
        evaluation_games=5,
        seed=23,
        max_tier="Small",
    )
    response = browser.post(
        endpoint, params=options, content=("\ufeff" + LAN).encode(), headers=headers
    )
    assert response.status_code == 202, response.text
    assert response.json() == dict(
        text=LAN, use_chatgpt=False, build_mode="direct", reference=None, **options
    )
    assert response.json() == browser.post(BASE, json=dict(markdown=LAN, **options)).json()
    schema = browser.get("/openapi.json").json()["paths"][endpoint]["post"]
    assert "text/markdown" in schema["requestBody"]["content"]


def test_preview_first_replay_is_ready_before_optimizer_setup(tmp_path, monkeypatch):
    from dataclasses import replace

    import torch

    from selfplay.studio.jobs import PROFILES
    from selfplay.studio.worker import Run
    from selfplay.training.pipeline import AlphaZeroPipeline

    budget = replace(PROFILES["preview"], rounds=1, steps=1, evaluation_games=1)
    monkeypatch.setitem(PROFILES, "preview", budget)
    path = create(tmp_path, FOUR, "preview", device="cpu")
    build = AlphaZeroPipeline._make_trainer
    ready = []

    def make_trainer(self, **kwargs):
        from selfplay.studio.preview import PreviewAdamW

        ready.append(load(path / "replay-1.json")["done"])
        trainer = build(self, **kwargs)
        assert isinstance(trainer.optimizer, PreviewAdamW)
        return trainer

    monkeypatch.setattr(AlphaZeroPipeline, "_make_trainer", make_trainer)
    threads = torch.get_num_threads()
    try:
        Run(path).run()
    finally:
        torch.set_num_threads(threads)
    assert ready == [True]
    assert len(load(path / "status.json")["losses"]) == 1


def test_api_real_worker_replay_and_metrics(browser, tmp_path, monkeypatch):
    done = threading.Event()
    wait = Jobs._wait

    def complete(self, path, process, attempt):
        wait(self, path, process, attempt)
        done.set()

    monkeypatch.setattr(Jobs, "_wait", complete)
    submitted = browser.post(BASE, json={"markdown": LAN, "device": "cpu"})
    assert submitted.status_code == 202, submitted.text
    job = submitted.json()["id"]
    url = f"{BASE}/{job}"
    assert browser.post(BASE, json={"markdown": FOUR}).status_code == 409
    assert browser.get(url + "/metrics").status_code == 409
    assert done.wait(timeout=90)
    state = browser.get(url).json()
    path = tmp_path / ".studio" / job
    assert state["status"] == "completed", (path / "worker.log").read_text()
    assert state["games"] == 120 and state["training_steps"] == 80
    assert state["sample"] == len(state["samples"]) == 11
    replay = browser.get(url + "/replay/1").json()
    assert replay["done"] and replay["frames"][-1]["outcome"] in {0, 1, -1}
    assert 1 <= len(replay["frames"][1]["candidates"]) <= 5
    assert all(0 <= frame["action_id"] < 25 for frame in replay["frames"][1:])
    assert all(f["action_layout"] == "cells" for f in replay["frames"])
    assert browser.get(url + "/replay/999").status_code == 404
    assert browser.get(url + "/status.json").status_code == 404
    assert browser.get(url + "/unknown").status_code == 404
    assert set(state["artifacts"]).issubset(FILES)
    assert browser.get(url + "/design.md").content == LAN.encode()
    assert browser.get(url + "/rules.js").headers["content-disposition"].startswith("attachment")
    metrics = browser.get(url + "/metrics").json()
    games = [json.loads(row) for row in browser.get(url + "/games.jsonl").text.splitlines()]
    assert len(games) == metrics["games"] == 32
    cutoffs = browser.get(url + "/cutoffs").json()
    assert len(cutoffs) == 51 and cutoffs[35]["cutoff"] == metrics["decisive_threshold"]
    assert cutoffs[35]["index"] == pytest.approx(metrics["bushnell_index"])
    assert cutoffs[35]["decisive"] == metrics["decisive_from_start"]
    assert browser.get(url + "/metrics").json() == metrics
    assert browser.get(url + "/lines").json() == [
        [[t["action"], t["action_label"], t["player"]] for t in row["turns"]] for row in games
    ]
    assert metrics["python_version"] and metrics["numpy_version"] and metrics["torch_version"]
    points = browser.get(url + "/games").json()
    assert len(points) == 32
    assert sum(p["effective_turns"] for p in points) / 32 == metrics["Mean_Effective_Game_Length"]
    assert sum(p["effective_turns"] == 0 for p in points) == metrics["decisive_from_start"]
    # Older reports keep the same coordinates. Recover the cutoff from their
    # saved visit counts and Q values without modifying the original index.
    legacy = load(path / "evaluations.json")
    for row in legacy["games"]:
        row.pop("effective_turns")
    save(path / "evaluations.json", legacy)
    assert browser.get(url + "/games").json() == points
    assert load(path / "evaluations.json") == legacy
    assert sum(p["volume"] for p in points) / 32 == pytest.approx(
        metrics["Mean_Effective_Decision_Volume"]
    )
    assert sum(p["tension"] for p in points) / 32 == pytest.approx(metrics["Mean_Tension"])
    assert browser.get(url + "/games/0").status_code == 404
    assert browser.get(url + "/games/33").status_code == 404
    for n in (1, 12, 32):
        sample = browser.get(url + f"/games/{n}").json()
        assert len(sample["frames"]) == games[n - 1]["move_count"] + 1
        assert sample["frames"][-1]["outcome"] == games[n - 1]["value_for_player_zero"]
        assert sample["frames"][1]["action_id"] == games[n - 1]["turns"][0]["action"]
        assert sample["frames"][1]["candidates"]
        draws = np.random.default_rng(games[n - 1]["game_seed"]).random(metrics["opening_moves"])
        for i, frame in enumerate(sample["frames"][1:]):
            if i < len(draws):
                assert frame["opening_draw"] == draws[i]
            else:
                assert "opening_draw" not in frame
        for before, after in zip(sample["frames"][:-1], sample["frames"][1:], strict=True):
            assert before["action_layout"] == "cells"
            for candidate in after["candidates"]:
                y, x = divmod(candidate["id"], 5)
                assert before["board"][y][x] == 0
    assert metrics["rules_sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    for name, value in aggregate_metrics(games).items():
        assert metrics[name] == pytest.approx(value)
    assert state["metrics"]["bushnell_index"] == metrics["bushnell_index"]
    brief = browser.get(BASE + "?brief=true").json()[0]
    assert brief["id"] == job and brief["bushnell_index"] == metrics["bushnell_index"]
    assert brief["evaluation_games"] == 32 and "max_minutes" in brief and not brief["custom_budget"]
    assert "metrics" not in brief and "losses" not in brief
    assert brief["reference"]["x_reference_game"] == "chess"
    assert brief["reference"]["y_reference_game"] == "go9x9"
    assert not browser.post(url + "/stop").json()["stopping"]
    checkpoint = load_bushnell_checkpoint(path / "checkpoints" / "final.pt", device="cpu")
    assert checkpoint.game.name == "designed" and checkpoint.game.action_size == 25
    assert checkpoint.config.rules_js == SOURCE
    assert (path / "reference.json").is_file()
    assert browser.post(url + "/resume").status_code == 400


def test_packaged_examples_match_checkout_and_cli():
    from typer.testing import CliRunner

    from selfplay.cli.main import app

    cli = CliRunner()
    files = sorted(EXAMPLES.glob("*.md"))
    assert files and all(
        p.read_bytes() == (Path(__file__).parents[1] / "examples" / p.name).read_bytes()
        for p in files
    )
    assert cli.invoke(app, ["example", "--list"]).stdout.splitlines() == [p.stem for p in files]
    assert cli.invoke(app, ["example"]).stdout == LAN
    assert cli.invoke(app, ["example", "four-in-a-row"]).stdout == FOUR
    assert cli.invoke(app, ["example", "../README"]).exit_code == 2


def test_cli_plan_error_has_no_traceback(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from selfplay.cli.main import app
    from selfplay.studio.chatgpt import PlanError

    def denied(_):
        raise PlanError("Private file inaccessible")

    monkeypatch.setattr(ChatGPT, "status", denied)
    result = CliRunner().invoke(
        app,
        [
            "design",
            str(EXAMPLES / "lanterns.md"),
            "--use-chatgpt",
            "--device",
            "cpu",
            "--root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 2
    assert "Private file inaccessible" in result.output


def test_headless_imports_skip_servers_and_optional_training_backends():
    # Test in a clean process because this module itself uses the HTTP test client.
    script = """
import sys
import selfplay.cli.main
import selfplay.studio.worker
unneeded = {
    'fastapi', 'uvicorn', 'selfplay.dashboard.app', 'selfplay.play_app.app',
    'torch.utils.tensorboard', 'selfplay.training.lightning_backend',
}
loaded = unneeded.intersection(sys.modules)
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_cli_json_only_stdout(tmp_path, monkeypatch):
    # Simulate redirection to a file on a Windows machine with a legacy code page.
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    design = tmp_path / "design.md"
    design.write_text("# 四目並べ\n\n<!-- selfplay: connect4 -->\n", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "selfplay.cli.main",
        "design",
        str(design),
        "--device",
        "cpu",
        "--root",
        str(tmp_path),
        "--evaluation-games",
        "4",
    ]
    result = subprocess.run(command, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stderr
    parsed = json.loads(result.stdout)
    assert parsed["title"] == "四目並べ"
    assert parsed["game"] == "connect4" and parsed["games"] == 4
    assert parsed["training_device"] == parsed["search_device"] == "cpu"
    assert parsed["bushnell_index"] >= 0
    assert b"Run directory" in result.stderr


def test_saved_replay_stakes_use_all_visits_and_group_decisions_by_turn(tmp_path):
    from selfplay.studio.evaluations import replay_for

    def decision(turn, last_q):
        return {
            "real_turn_index": turn,
            "player": turn,
            "value": 0.0,
            "action": 0,
            "action_label": "A",
            "legal_actions": list(range(6)),
            "mcts_visits": [5, 4, 3, 2, 1, 1],
            "q_values": [0.8] * 5 + [last_q],
        }

    row = {
        "game_index": 0,
        "game": "designed",
        "turns": [decision(0, 0.0), decision(0, 0.0), decision(1, 0.8)],
        "positions": [{}] * 4,
        "winner": None,
        "truncated": False,
        "turn_count": 2,
        "move_count": 3,
        "value_for_player_zero": 0,
    }
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps(row) + "\n")
    frames = replay_for(log, 1)["frames"]
    # Only the omitted sixth action has a different Q. Each decision contributes 0.8/16.
    assert len(frames[1]["candidates"]) == 5
    assert [f["turn_stakes"] for f in frames[1:]] == pytest.approx([0.1, 0.1, 0.0])


def test_legacy_replay_can_display_recorded_go_ko_without_weakening_validation():
    from selfplay.studio.evaluations import _positions

    turns = [{"action": a, "legal_actions": [a]} for a in [1, 2, 9, 10, 19, 12, 80, 20, 11, 10]]
    row = {"game": "go9x9", "turns": turns}
    frames = _positions(row)
    assert frames[-1]["board"][1][1] == -1
    assert frames[-1]["board"][1][2] == 0
    turns[-1]["legal_actions"] = []
    with pytest.raises(ValueError, match="Illegal action"):
        _positions(row)


def test_legacy_custom_reconstruction_only_uses_exact_bundled_rules(tmp_path):
    from selfplay.studio.evaluations import _positions

    log = tmp_path / "games.jsonl"
    rules = tmp_path / "rules.js"
    row = {"game": "designed", "turns": [{"action": 0}]}
    rules.write_bytes(SOURCE.encode())
    assert _positions(row, log)[1]["board"][0][0] == 1
    original = SOURCE.removesuffix('spec.actionLayout = "cells";\n')
    assert original != SOURCE
    rules.write_bytes(original.encode())
    assert _positions(row, log)[1]["action_layout"] == "cells"
    rules.write_bytes((original + " ").encode())
    with pytest.raises(ValueError, match="predates"):
        _positions(row, log)
    rules.write_bytes(b"throw new Error('do not run this');")
    with pytest.raises(ValueError, match="predates"):
        _positions(row, log)


def test_strength_tab_follows_the_benchmark_after_bushnell_finishes(browser, tmp_path):
    path = create(tmp_path, FOUR, "extended", device="cpu")
    url = f"{BASE}/{path.name}"
    assert "strength" not in browser.get(url).json()
    (path / "strength").mkdir()
    save(path / "strength" / "snapshots.json", {"records": []})
    assert browser.get(url).json()["strength"]["pending"]
    finish(path, "completed", "Metrics saved")
    point = dict(stage_tier="Small", iteration=42, target_wall_minutes=5, games=32)
    report = dict(
        minutes=120,
        bot="connect4_depth5",
        baseline={"minutes": 120},
        checked=1,
        points=[
            dict(point, reference_score=0.25, checkpoint_path="/private/weights.pt"),
            {"target_wall_minutes": 10, "games": 32},
        ],
    )
    save(path / "strength.json", report)
    from filelock import FileLock

    assert not browser.get(url).json()["scoring"]["active"]
    with FileLock(str(path / "strength" / "score.lock")):
        row = browser.get(BASE + "?brief=true").json()[0]
        assert row["status"] == "completed"
        assert row["scoring"] == {"active": True, "checked": 1, "total": 2}
    assert not browser.get(url).json()["scoring"]["active"]
    partial = browser.get(url).json()["strength"]
    assert partial["total"] == 2 and partial["checked"] == 1
    assert partial["points"] == [dict(point, reference_score=0.25, wall_elapsed_minutes=5)]
    assert partial["normalized_auc"] is None
    report["points"][1]["reference_score"] = 0.4375
    report.update(normalized_auc=0.328, final_expected_score=0.4375, checked=2)
    save(path / "strength.json", report)
    assert "scoring" not in browser.get(url).json()
    strength = browser.get(url).json()["strength"]
    assert strength["final_expected_score"] == 0.4375
    assert strength["normalized_auc"] == 0.328


def test_studio_launch_opens_only_a_ready_local_listener(tmp_path, monkeypatch):
    import asyncio
    import webbrowser

    import uvicorn
    from typer.testing import CliRunner

    from selfplay.cli.main import app

    opened = threading.Event()
    launches = []
    ready = False

    def fake_open(url):
        launches.append(url)
        opened.set()

    async def startup(server, sockets):
        assert not server.config.access_log and not server.config.proxy_headers
        assert server.config.host == "127.0.0.1"
        server.started = ready

    monkeypatch.setattr(uvicorn.Server, "startup", startup)
    monkeypatch.setattr(uvicorn.Server, "run", lambda self: asyncio.run(self.startup()))
    monkeypatch.setattr(webbrowser, "open", fake_open)
    args = ["studio", "--root", str(tmp_path), "--port", "8879"]
    cli = CliRunner()
    assert cli.invoke(app, [*args, "--open"]).exit_code == 0
    ready = True
    assert cli.invoke(app, args).exit_code == 0
    assert not launches
    assert cli.invoke(app, [*args, "--open"]).exit_code == 0
    assert opened.wait(timeout=2)
    assert launches == ["http://127.0.0.1:8879/"]


def test_search_projection_requires_a_declared_cell_encoding():
    from selfplay.studio.replay import frame

    assert SOURCE
    game = DesignedGame(SOURCE)
    assert frame(game, game.initial_state())["action_layout"] == "cells"
    game = DesignedGame(SOURCE + "\ndelete spec.actionLayout;")
    assert "action_layout" not in frame(game, game.initial_state())
    game = DesignedGame(SOURCE + '\nspec.actions=26; spec.actionLayout = "cells";')
    assert "action_layout" not in frame(game, game.initial_state())


def test_static_modules_revalidate_after_upgrades(browser):
    assert browser.get("/").headers["cache-control"] == "no-store"
    for name in ("studio.js", "studio-board.js", "studio-report.css", "studio-rules.js"):
        url = f"/static/{name}"
        first = browser.get(url)
        assert first.status_code == 200 and first.headers["cache-control"] == "no-cache"
        again = browser.get(url, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"


def test_compute_check_uses_real_worker_without_creating_a_run(browser, tmp_path):
    url = BASE + "/devices/check"
    options = dict(device="cpu", search_device="same")
    assert browser.post(url, headers={"X-Selfplay": ""}, json=options).status_code == 403
    response = browser.post(url, headers=HEADERS, json=options)
    assert response.status_code == 200
    report = response.json()
    assert report["selected"] == report["search_device"] == "cpu"
    assert report["training_update"] and report["inference"]
    assert report["inference_backend"] == "PyTorch"
    assert isinstance(report["native_tree_available"], bool)
    assert isinstance(report["native_connect4_available"], bool)
    assert not report["native_connect4_available"] or report["native_tree_available"]
    assert report["search_upload"] is None
    assert browser.get(BASE).json() == []
    assert browser.post(url, headers=HEADERS, json={"device": "bad"}).status_code == 400
    assert browser.post(url, headers=HEADERS, json={"use_chatgpt": True}).status_code == 422
    create(tmp_path, FOUR, "preview", device="cpu")
    assert browser.post(url, headers=HEADERS, json=options).status_code == 409
