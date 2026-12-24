"""One base seed flows from Studio launch to the saved model and Bushnell games."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.curriculum import StudioRunner, recipe
from selfplay.studio.jobs import MAX_SEED, PROFILES, Jobs, create, load
from selfplay.studio.worker import Run

FOUR = EXAMPLES / "four-in-a-row.md"


def test_seed_options_are_strict_before_any_worker_or_plan(tmp_path, monkeypatch):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    monkeypatch.setattr(Jobs, "launch", lambda self, **options: options)
    text = FOUR.read_text()
    with TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 27392),
        headers={"X-Selfplay": "studio"},
    ) as client:
        assert client.post(BASE, json={"markdown": text}).json()["seed"] == 7
        for seed in [0, MAX_SEED]:
            assert client.post(BASE, json={"markdown": text, "seed": seed}).json()["seed"] == seed
        for invalid in [True, False, None, "8", 1.0, -1, MAX_SEED + 1]:
            response = client.post(BASE, json={"markdown": text, "seed": invalid})
            assert response.status_code == 422
            with pytest.raises(ValueError, match="seed"):
                create(tmp_path, text, "preview", device="cpu", seed=invalid)
        for arg in ["1.0", "true", "-1", "3&seed=0", str(MAX_SEED + 1)]:
            response = client.post(
                BASE + "/markdown?seed=" + arg,
                content=text,
                headers={"Content-Type": "text/markdown"},
            )
            assert response.status_code == 422


def test_cli_seed_is_used_for_training_and_sampling(tmp_path, monkeypatch):
    from selfplay.cli import main
    from selfplay.training.pipeline import AlphaZeroPipeline

    monkeypatch.setitem(
        PROFILES,
        "preview",
        replace(
            PROFILES["preview"],
            rounds=1,
            batch=2,
            simulations=4,
            steps=1,
            evaluation_games=2,
            evaluation_simulations=4,
        ),
    )
    paths = []
    observed = []
    original = AlphaZeroPipeline._self_play_seed

    def capture(self, *args):
        observed.append(original(self, *args))
        return observed[-1]

    monkeypatch.setattr(AlphaZeroPipeline, "_self_play_seed", capture)
    monkeypatch.setattr(main, "_execute_design", paths.append)
    cli = CliRunner()
    args = ["design", str(FOUR), "--root", str(tmp_path), "--device", "cpu", "--seed"]
    for bad in ["-1", "false", str(MAX_SEED + 1)]:
        assert cli.invoke(main.app, [*args, bad]).exit_code == 2
    assert not paths
    result = cli.invoke(main.app, [*args, str(MAX_SEED)])
    assert result.exit_code == 0, result.output
    (path,) = paths
    assert load(path / "status.json")["seed"] == MAX_SEED
    threads = torch.get_num_threads()
    try:
        Run(path).run()
    finally:
        torch.set_num_threads(threads)
    assert observed == [MAX_SEED * 1_000_003 + 20_011 + i * 193 + 17 for i in range(2)]
    assert load(path / "config.json")["seed"] == MAX_SEED
    assert load(path / "summary.json")["seed"] == MAX_SEED
    records = [json.loads(row) for row in (path / "games.jsonl").read_text().splitlines()]
    assert [row["game_seed"] for row in records] == [MAX_SEED, MAX_SEED + 193]


@pytest.mark.parametrize("profile", ["extended", "curriculum"])
def test_staged_seed_zero_survives_reload_and_next_chunk(tmp_path, profile):
    path = create(tmp_path, FOUR.read_text(), profile, seed=0, device="cpu")
    run = Run(path)
    run.data["game"] = "connect4"
    assert recipe(run).seed == 0
    runner = StudioRunner.create(recipe(run), link_latest=False)
    runner = StudioRunner.resume(runner.run_dir)
    runner.studio = run
    assert runner.settings().seed == 0
    if profile == "extended":
        assert runner.lag_seed(0) == 0
    cfg = runner.build_chunk_config(
        tier=runner.manifest["stage_tiers"][0],
        probe=runner.manifest["probe"],
        experiment_name="fixture",
        run_dir=tmp_path / "runs",
        checkpoint_dir=tmp_path / "snapshots",
        chunk_minutes=10,
    )
    assert cfg.seed == 0
    run.data.pop("seed")
    assert recipe(run).seed == 7
