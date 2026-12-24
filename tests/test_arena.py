from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from selfplay.config.schema import ExperimentConfig
from selfplay.evaluation import ArenaSettings, load_checkpoint_bundle, run_checkpoint_match
from selfplay.evaluation.arena import (
    _arena_device,
    _build_match_config,
    _limit_cpu_torch_threads_for_parallel_match,
    _make_policy_value_evaluator,
    _run_tasks_in_threads,
    _summarize,
)
from selfplay.games import create_game
from selfplay.models import BatchedPolicyValueEvaluator, BoardGameNetwork
from selfplay.training.checkpoints import save_checkpoint
from selfplay.training.curriculum import arena_expected_score, expected_score


def _write_checkpoint(path: Path, game_name: str, *, device: str = "cpu") -> None:
    config = ExperimentConfig()
    config.game = game_name
    config.training.device = device
    config.evaluation.device = device
    config.evaluation.max_moves_per_game = 12
    config.evaluation.random_opening_moves = 1
    config.mcts.simulations = 4
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16
    config.model.policy_hidden_size = 16
    game = create_game(game_name)
    model = BoardGameNetwork(game.observation_shape, game.action_size, config.model)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    save_checkpoint(path, model, config, iteration=1)


def test_arena_resolves_current_cuda_index_without_replacing_explicit_devices(monkeypatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert _arena_device("auto") == _arena_device("cuda") == torch.device("cuda:2")
    assert _arena_device("cuda:1") == torch.device("cuda:1")
    assert _arena_device("cpu") == torch.device("cpu")


def test_arena_reuses_models_on_the_default_apple_gpu(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "model.pt"
    _write_checkpoint(path, "connect4")
    transfers = []

    def simulate_mps(model, device):
        transfers.append(device)
        # A tensor exposes the physical index even when placement omitted it.
        model.parameters = lambda: iter([SimpleNamespace(device=torch.device("mps:0"))])
        return model

    monkeypatch.setattr(BoardGameNetwork, "to", simulate_mps)
    report = arena_expected_score(path, path, games=0, workers=1, seed=7, device="mps")
    assert transfers == [torch.device("mps")] * 2
    assert report["settings"]["device"] == "mps"


def test_arena_places_loaded_parameters_and_buffers_once(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "model.pt"
    _write_checkpoint(path, "connect4")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["model_state_dict"]
    state["stem.0.weight"] = state["stem.0.weight"].double().fill_(0.125)
    state["stem.1.running_mean"].fill_(0.25)
    state["stem.1.num_batches_tracked"].fill_(9)
    state["blocks.0.residual_scale"].fill_(0.5)
    torch.save(payload, path)
    transfers = []

    def observe(model, device):
        transfers.append(device)
        assert model.stem[0].weight.dtype == torch.get_default_dtype()
        for key, tensor in model.state_dict().items():
            assert tensor.device.type == "cpu"
            assert torch.equal(tensor, state[key].to(dtype=tensor.dtype)), key
        return model

    monkeypatch.setattr(BoardGameNetwork, "to", observe)
    bundle = load_checkpoint_bundle(path, "cuda:3")
    assert transfers == [torch.device("cuda:3")]
    assert not bundle.model.training


def test_arena_loads_foreign_checkpoint_directly_on_requested_device(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "foreign.pt"
    _write_checkpoint(path, "connect4", device="cuda:77")

    def only_cpu(model, device):
        assert device == torch.device("cpu")
        return model

    monkeypatch.setattr(BoardGameNetwork, "to", only_cpu)
    result = arena_expected_score(path, path, games=1, workers=1, seed=7, device="cpu")
    assert result["metrics"]["lag_check_games"] == 1


def test_run_checkpoint_match_smoke(tmp_path: Path) -> None:
    checkpoint_a_path = tmp_path / "a.pt"
    checkpoint_b_path = tmp_path / "b.pt"
    _write_checkpoint(checkpoint_a_path, "connect4")
    _write_checkpoint(checkpoint_b_path, "connect4")

    checkpoint_a = load_checkpoint_bundle(checkpoint_a_path, torch.device("cpu"))
    checkpoint_b = load_checkpoint_bundle(checkpoint_b_path, torch.device("cpu"))
    payload = run_checkpoint_match(
        checkpoint_a,
        checkpoint_b,
        ArenaSettings(
            games=2,
            workers=2,
            seed=11,
            device="cpu",
            random_opening_moves=1,
            max_moves_per_game=12,
            temperature=0.0,
            simulations=4,
        ),
        prefix="candidate_vs_opponent",
    )

    metrics = payload["metrics"]
    assert payload["settings"]["workers"] == 2
    assert metrics["candidate_vs_opponent_games"] == 2.0
    assert (
        metrics["candidate_vs_opponent_wins"]
        + metrics["candidate_vs_opponent_draws"]
        + metrics["candidate_vs_opponent_losses"]
        == 2.0
    )
    assert (
        metrics["candidate_vs_opponent_truncated_games"] <= metrics["candidate_vs_opponent_draws"]
    )


def test_arena_match_config_uses_checkpoint_simulations_unless_overridden() -> None:
    config = ExperimentConfig()
    config.mcts.simulations = 13

    default_config = _build_match_config(config, ArenaSettings())
    override_config = _build_match_config(config, ArenaSettings(simulations=21))

    assert default_config.mcts.simulations == 13
    assert override_config.mcts.simulations == 21


def test_parallel_cpu_arena_temporarily_clamps_torch_intraop_threads(monkeypatch) -> None:
    calls: list[int] = []
    current_threads = 8

    def fake_get_num_threads() -> int:
        return current_threads

    def fake_set_num_threads(value: int) -> None:
        nonlocal current_threads
        current_threads = int(value)
        calls.append(current_threads)

    monkeypatch.setattr(torch, "get_num_threads", fake_get_num_threads)
    monkeypatch.setattr(torch, "set_num_threads", fake_set_num_threads)

    with _limit_cpu_torch_threads_for_parallel_match(torch.device("cpu"), worker_count=4):
        assert current_threads == 1

    assert current_threads == 8
    assert calls == [1, 8]


def test_arena_summary_scores_truncated_games_as_draws() -> None:
    metrics = _summarize(
        "candidate_vs_opponent",
        [
            {"candidate_value": 1.0, "moves": 11, "truncated": 0.0},
            {"candidate_value": -1.0, "moves": 12, "truncated": 0.0},
            {"candidate_value": 0.0, "moves": 13, "truncated": 0.0},
            {"candidate_value": 0.0, "moves": 14, "truncated": 1.0},
        ],
    )

    assert metrics["candidate_vs_opponent_games"] == 4.0
    assert metrics["candidate_vs_opponent_wins"] == 1.0
    assert metrics["candidate_vs_opponent_losses"] == 1.0
    assert metrics["candidate_vs_opponent_draws"] == 2.0
    assert metrics["candidate_vs_opponent_truncated_games"] == 1.0
    assert metrics["candidate_vs_opponent_win_rate"] == 0.25
    assert metrics["candidate_vs_opponent_draw_rate"] == 0.5
    assert expected_score(metrics, prefix="candidate_vs_opponent") == 0.5


def test_run_tasks_reports_match_progress_as_games_finish() -> None:
    progress: list[dict[str, float]] = []

    results = _run_tasks_in_threads(
        2,
        3,
        lambda game_index: {
            "candidate_value": 0.0,
            "moves": game_index + 2,
            "truncated": 1.0 if game_index == 1 else 0.0,
        },
        progress_callback=progress.append,
    )

    assert len(results) == 3
    assert [item["completed_games"] for item in progress] == [1.0, 2.0, 3.0]
    assert progress[-1]["total_games"] == 3.0
    assert progress[-1]["avg_length"] == 3.0
    assert progress[-1]["truncated_games"] == 1.0


def test_run_checkpoint_match_rejects_game_mismatch(tmp_path: Path) -> None:
    checkpoint_a_path = tmp_path / "a.pt"
    checkpoint_b_path = tmp_path / "b.pt"
    _write_checkpoint(checkpoint_a_path, "connect4")
    _write_checkpoint(checkpoint_b_path, "checkers")

    checkpoint_a = load_checkpoint_bundle(checkpoint_a_path, torch.device("cpu"))
    checkpoint_b = load_checkpoint_bundle(checkpoint_b_path, torch.device("cpu"))

    try:
        run_checkpoint_match(checkpoint_a, checkpoint_b, ArenaSettings(games=1, device="cpu"))
    except ValueError as exc:
        assert "Checkpoint game mismatch" in str(exc)
    else:
        raise AssertionError("Expected mismatched games to raise ValueError.")


def test_arena_mps_evaluator_uses_larger_batches() -> None:
    game = create_game("tictactoe")
    config = ExperimentConfig()
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16
    model = BoardGameNetwork(game.observation_shape, game.action_size, config.model)

    evaluator = _make_policy_value_evaluator(game, model, torch.device("mps"), worker_count=16)

    assert isinstance(evaluator, BatchedPolicyValueEvaluator)
    assert evaluator.max_batch_size == 32
    assert evaluator.max_wait_seconds == 0.001
    evaluator.close()
