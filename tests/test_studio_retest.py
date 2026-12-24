"""Re-evaluate frozen Studio models entirely on CPU, without a service or account."""

from pathlib import Path

import pytest
import torch

from selfplay.studio import design, jobs, retest, variations, worker

EXAMPLES = Path(design.__file__).with_name("examples")
FINAL = "checkpoints/final.pt"
BUILTIN = "# Noughts and crosses\n\n<!-- selfplay: tictactoe -->\n"


@pytest.fixture
def train(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    budget = jobs.Budget(1, 2, 4, 1, 2, 4, 8, 1, curriculum=False)
    monkeypatch.setitem(jobs.PROFILES, "preview", budget)

    def launch(text=BUILTIN):
        path = jobs.create(tmp_path, text, "preview", device="cpu", use_chatgpt=True)
        status = jobs.load(path / "status.json")
        jobs.save(path / "status.json", dict(status, seed=41))
        assert worker.execute(path) == 0
        return path

    try:
        yield launch
    finally:
        torch.set_num_threads(threads)


def repeat(path, **options):
    return retest.create(path.parent.parent, path.name, search_device="cpu", **options)


@pytest.mark.parametrize("method", ["builtin", "embedded", "chatgpt"])
def test_repeat_and_branch_without_implementation_or_training(method, train, monkeypatch):
    text = BUILTIN
    if method != "builtin":
        text = (EXAMPLES / "lanterns-offline.md").read_text(encoding="utf-8")
    if method == "chatgpt":
        source = design.FENCED.findall(text)[0]
        text = (EXAMPLES / "lanterns.md").read_text(encoding="utf-8")
        monkeypatch.setattr(design.ChatGPT, "status", lambda _: {"active": "private-token"})
        monkeypatch.setattr(design.ChatGPT, "implement", lambda *a, **k: (source, "private-model"))
    original = train(text)
    before = {
        name: (original / name).read_bytes() for name in (FINAL, "summary.json", "status.json")
    }

    def forbidden(*args, **kwargs):
        pytest.fail("A frozen evaluation cannot sign in, implement or train.")

    monkeypatch.setattr(worker, "implement", forbidden)
    monkeypatch.setattr(worker, "AlphaZeroPipeline", forbidden)
    monkeypatch.setattr(design.ChatGPT, "status", forbidden)
    monkeypatch.setattr(design.ChatGPT, "implement", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    path = repeat(original)
    pending = jobs.describe(path)
    assert pending["status"] == "running" and pending["stage"] == "Evaluation"
    assert pending["retest_of"] == original.name and pending["losses"] == []
    assert pending["training_seed"] == pending["seed"] == 41
    assert not (path / FINAL).samefile(original / FINAL)
    assert worker.execute(path) == 0
    data = jobs.describe(path)
    result = jobs.load(path / "summary.json")
    assert result["seconds"]["training"] == result["seconds"]["self_play"] == 0
    assert result["inference_scope"] == "evaluation" and result["inference"]["calls"] > 0
    assert result["reference"]["reference_run"] == "human-games-20260813"
    assert "source" not in result["reference"]
    assert result["training_games"] == 2 and result["training_steps"] == 1
    assert result["bushnell_index"] == jobs.load(original / "summary.json")["bushnell_index"]
    assert (path / "games.jsonl").read_bytes() == (original / "games.jsonl").read_bytes()
    assert jobs.load(path / "replay-1.json")["stage"] == "Evaluation"
    assert {name: (original / name).read_bytes() for name in before} == before
    for name in ("config.json", "status.json", "summary.json", "reference.json"):
        raw = (path / name).read_text(encoding="utf-8")
        assert "private-" not in raw and str(path.parent) not in raw
    assert "connection" not in jobs.load(path / "status.json")
    if method == "chatgpt":
        assert data["method"] == "cached" and (path / "game.md").is_file()
    monkeypatch.setattr(
        variations, "_child", lambda request, **k: variations.variation(**request["variation"])
    )
    line = variations.play_from(
        path / "games.jsonl", result, data, path / FINAL, path / "rules.js", 1, 0, [], True
    )
    assert line["reply"]["simulations"] == 4

    changed = repeat(path, seed=0, simulations=2, evaluation_games=3, opening_moves=0)
    assert worker.execute(changed) == 0
    again = repeat(changed)
    assert worker.execute(again) == 0
    summary = jobs.load(again / "summary.json")
    assert summary["retest_of"] == changed.name and summary["training_seed"] == 41
    assert summary["opening_moves"] == 0
    assert summary["standard_opening_moves"] == result["opening_moves"] > 0
    assert summary["opening_limit"] == result["opening_limit"]
    assert summary["opening_median_moves"] == result["opening_median_moves"]
    assert {name: (original / name).read_bytes() for name in before} == before
    assert summary["seed"] == 0 and summary["games"] == 3 and summary["mcts_simulations"] == 2
    assert (again / "games.jsonl").read_bytes() == (changed / "games.jsonl").read_bytes()


def test_only_completed_owned_models_and_valid_settings(train):
    original = train((EXAMPLES / "lanterns-offline.md").read_text(encoding="utf-8"))
    for options in (
        dict(evaluation_games=0),
        dict(evaluation_games=10_001),
        dict(simulations=1),
        dict(opening_moves=True),
        dict(opening_moves=-1),
        dict(opening_moves=1.5),
        dict(opening_moves=25),
        dict(simulations=4097),
        dict(seed=True),
        dict(seed=-1),
        dict(seed=2**31),
    ):
        with pytest.raises(ValueError):
            repeat(original, **options)
    with pytest.raises(ValueError):
        retest.create(original.parent.parent, "../" + original.name, search_device="cpu")
    for name in ("design.md", "rules.js", "summary.json", "config.json", FINAL):
        file = original / name
        saved = file.rename(file.with_suffix(".backup"))
        file.symlink_to(saved)
        with pytest.raises(ValueError):
            repeat(original)
        file.unlink()
        file.write_text("{}", encoding="utf-8")
        if name != FINAL:
            with pytest.raises(ValueError):
                repeat(original)
        saved.replace(file)
    assert list(jobs.run_folders(original.parent.parent)) == [original]
    path = repeat(original)
    with pytest.raises(jobs.BusyError):
        repeat(original)
    # The worker must check its own copies again before loading the model.
    (path / "rules.js").write_text("changed", encoding="utf-8")
    assert worker.execute(path) == 1
    assert not jobs.describe(path)["can_resume"]
    with pytest.raises(ValueError):
        repeat(path)


def test_wrong_final_weights_never_start_evaluation(train, monkeypatch):
    a, b = train(), train()
    # Same design, architecture and seed do not make a checkpoint interchangeable.
    (a / FINAL).write_bytes((b / FINAL).read_bytes())
    monkeypatch.setattr(worker.Run, "evaluate", lambda *args: pytest.fail("wrong model"))
    path = repeat(a)
    assert worker.execute(path) == 1
    assert not (path / "games.jsonl").exists()
    assert "checkpoint" in jobs.describe(path)["detail"]


def test_api_reserves_one_new_job_without_sending_the_design(train, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from selfplay.studio.api import BASE, create_studio_app
    from selfplay.studio.chatgpt import ChatGPT
    from selfplay.studio.portable import snapshot
    from selfplay.studio.reporting import comparison

    parent = train()
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    monkeypatch.setattr(jobs.Jobs, "_start", lambda self, path: jobs.load(path / "status.json"))
    path = f"{BASE}/{parent.name}/retest"
    options = dict(seed=0, evaluation_games=3, simulations=4, opening_moves=2, search_device="cpu")
    with TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 27392),
        headers={"X-Selfplay": "studio"},
    ) as client:
        for bad in (
            dict(use_chatgpt=True),
            dict(seed=True),
            dict(simulations="4"),
            dict(opening_moves=True),
            dict(opening_moves=-1),
            dict(evaluation_games=0),
            dict(seed=2**31),
            dict(simulations=4097),
        ):
            assert client.post(path, json={**options, **bad}).status_code == 422
        assert client.post(f"{BASE}/demo/retest", json=options).status_code == 404
        assert client.post(path, json={"search_device": "unknown"}).status_code == 400
        created = client.post(path, json=options)
        assert created.status_code == 202, created.text
        row = created.json()
        assert row["retest_of"] == parent.name and row["id"] != parent.name
        assert row["training_seed"] == 41 and row["seed"] == 0 and row["stage"] == "Evaluation"
        assert client.post(path, json=options).status_code == 409
        child = parent.parent / row["id"]
        assert worker.execute(child) == 0
        record = jobs.load(child / "status.json")
        public = snapshot(record, child / "games.jsonl")
        assert public["retest"] and public["training_seed"] == 41 and public["seed"] == 0
        assert parent.name not in str(public) and child.name not in str(public)
        points = comparison(public, [])["selected"]
        assert points["retest"] and points["seed"] == 0 and points["training_seed"] == 41
        result = client.get(f"{BASE}/{child.name}/metrics").json()
        assert result["retest_of"] == parent.name and result["games"] == 3
        assert result["training_seed"] == 41 and result["seed"] == 0
        assert result["opening_moves"] == public["metrics"]["opening_moves"] == 2
        assert result["standard_opening_moves"] == 1 and result["opening_median_moves"] == 8.5
        assert client.get(f"{BASE}/{child.name}").json()["retest_standard_opening"] == 1
        assert points["opening"] == 2


def test_retest_cli_emits_json_including_seed_zero(train, tmp_path):
    import json

    from typer.testing import CliRunner

    from selfplay.cli.main import app

    parent = train()
    result = CliRunner().invoke(
        app,
        [
            "retest",
            parent.name,
            "--root",
            str(tmp_path),
            "--device",
            "cpu",
            "--games",
            "2",
            "--simulations",
            "5",
            "--opening-moves",
            "0",
            "--seed",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["retest_of"] == parent.name
    assert (report["games"], report["mcts_simulations"], report["seed"]) == (2, 5, 0)
    assert report["training_seed"] == 41
    assert report["opening_moves"] == 0 and report["standard_opening_moves"] == 1
    assert report["inference_scope"] == "evaluation"


@pytest.mark.parametrize(
    "text", [BUILTIN, (EXAMPLES / "orrery-ii-offline.md").read_text(encoding="utf-8")]
)
def test_prediction_sample_and_offline_check_preserve_scores_and_reuse(train, text):
    from selfplay.studio.inspect_predictions import audit

    path = train(text)
    metrics = jobs.load(path / "summary.json")
    live = metrics.pop("prediction_check")
    assert live["source"] == "search"
    assert 1 <= live["policies"] <= live["positions"] <= 512
    assert 1 <= live["values"] <= live["positions"]
    with pytest.raises(ValueError, match="already includes a model check"):
        audit(path, save=True)
    # Simulate a run from before prediction checks were available.
    jobs.save(path / "summary.json", metrics)
    status = jobs.load(path / "status.json")
    status["metrics"] = metrics
    jobs.save(path / "status.json", status)
    before = {
        n: (path / n).read_bytes() for n in ("status.json", "summary.json", "games.jsonl", FINAL)
    }
    rng = torch.get_rng_state()
    report = audit(path)
    assert not (path / "prediction-check.json").exists()
    assert report["source"] == "replay"
    assert 1 <= report["policies"] <= report["positions"] <= 512
    assert 1 <= report["values"] <= report["positions"]
    assert report == audit(path, save=True)
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(FileExistsError):
        audit(path, save=True)
    assert jobs.describe(path)["metrics"]["prediction_check"]["source"] == "replay"
    assert all((path / name).read_bytes() == content for name, content in before.items())
    # Extra replay observations must never break regular re-evaluation.
    assert repeat(path, evaluation_games=2, seed=19).is_dir()
