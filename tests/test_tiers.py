from __future__ import annotations

from selfplay.config import load_experiment_config, load_experiment_config_from_mapping
from selfplay.config.tiers import (
    TIER_ORDER,
    TIER_SPECS,
    build_tier_config,
    save_tier_config,
    tier_normalized_checkpoint_lags,
)
from selfplay.probe import ProbeResult


def make_probe(avg_game_length: float) -> ProbeResult:
    return ProbeResult(
        game_name="connect4",
        num_rollouts=256,
        avg_branching_factor=6.0,
        avg_game_length=avg_game_length,
        draw_rate=0.1,
        truncation_rate=0.0,
        log10_state_space=12.0,
        recommended_tier="Small",
        recommended_dirichlet_alpha=1.5,
    )


def test_checkers_has_room_for_long_endgames_without_extending_exploration() -> None:
    probe = make_probe(70.33)
    config = build_tier_config("checkers", "XLarge", probe)
    assert config.self_play.max_moves_per_game == config.evaluation.max_moves_per_game == 512
    assert config.mcts.temperature_drop_move == config.self_play.sample_move_cutoff == 52
    assert build_tier_config("connect4", "XLarge", probe).self_play.max_moves_per_game == 175


def test_build_tier_config_calibrates_replay_budget_from_probe_length() -> None:
    short = build_tier_config("connect4", "Small", make_probe(6.0), iterations=100, device="cpu")
    long = build_tier_config("connect4", "Small", make_probe(24.0), iterations=100, device="cpu")

    assert short.training.epochs_per_iteration == 1
    assert long.training.epochs_per_iteration == 1
    assert short.self_play.replay_buffer_size % short.training.batch_size == 0
    assert long.self_play.replay_buffer_size % long.training.batch_size == 0
    assert long.self_play.replay_buffer_size > short.self_play.replay_buffer_size
    assert long.training.steps_per_epoch > short.training.steps_per_epoch


def test_load_experiment_config_from_partial_mapping_preserves_nested_defaults() -> None:
    config = load_experiment_config_from_mapping({"game": "go9x9"})

    assert config.game == "go9x9"
    assert config.evaluation.enabled is True
    assert config.training.mode == "continuous"


def test_saved_curriculum_uses_utf8_for_rules_and_paths(tmp_path, monkeypatch) -> None:
    config = load_experiment_config_from_mapping({"game": "designed"})
    config.rules_js = "// Place a 灯 on the board."
    config.logging.root_dir = "Expériences/灯"
    path = tmp_path / "chunk.toml"
    original_write = type(path).write_text

    def windows_write(self, data, encoding=None, **kwargs):
        return original_write(self, data, encoding=encoding or "cp1252", **kwargs)

    monkeypatch.setattr(type(path), "write_text", windows_write)
    save_tier_config(config, path)
    restored = load_experiment_config(path)
    assert restored.rules_js == config.rules_js
    assert restored.logging.root_dir == config.logging.root_dir


def test_build_tier_config_uses_sparse_monitoring_defaults() -> None:
    config = build_tier_config("connect4", "Medium", make_probe(20.0), iterations=250, device="cpu")

    assert config.training.checkpoint_every == 100
    assert config.training.overlap_self_play is True
    assert 1 <= config.self_play.workers <= 4
    assert config.evaluation.reference_bot == "auto"
    assert config.evaluation.wall_clock_interval_minutes == 5.0
    assert config.evaluation.compare_with_bootstrap is False
    assert config.evaluation.compare_with_checkpoint_lags == [40, 80]
    assert config.evaluation.compare_with_checkpoint_lag_interval == 10


def test_tier_search_ladder_uses_search_heavier_defaults() -> None:
    simulations = [TIER_SPECS[tier].simulations for tier in TIER_ORDER]

    assert simulations == [64, 96, 160, 256, 384, 384, 768]


def test_xlarge_scales_model_capacity_without_increasing_search_load() -> None:
    large = TIER_SPECS["Large"]
    xlarge = TIER_SPECS["XLarge"]

    assert xlarge.residual_blocks > large.residual_blocks
    assert xlarge.channels > large.channels
    assert xlarge.value_hidden_size > large.value_hidden_size
    assert xlarge.simulations == large.simulations
    assert xlarge.games_per_iteration == large.games_per_iteration


def test_tier_normalized_checkpoint_lags_follow_replay_window() -> None:
    assert tier_normalized_checkpoint_lags("Small") == [48, 96]
    assert tier_normalized_checkpoint_lags("Medium") == [40, 80]
