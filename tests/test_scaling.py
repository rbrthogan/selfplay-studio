from __future__ import annotations

from pathlib import Path

import torch

from selfplay.config.schema import ExperimentConfig, ModelConfig
from selfplay.core.types import TrainingExample
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.probe import ProbeResult
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.checkpoints import save_checkpoint
from selfplay.training.scaling import ModelScaler


def make_example() -> TrainingExample:
    game = create_game("tictactoe")
    state = game.initial_state()
    action_mask = game.canonicalize_policy(
        state,
        game.legal_action_mask(state),
    ).astype("float32")
    policy_target = action_mask / action_mask.sum()
    return TrainingExample(
        state_tensor=game.encode_state(state).astype("float32"),
        policy_target=policy_target,
        value_target=0.0,
        player=game.current_player(state),
        action_mask=action_mask,
        metadata={"outcome_kind": "draw", "truncated": False},
    )


def test_model_scaler_preserves_source_behavior_and_replay_buffer(tmp_path: Path) -> None:
    game = create_game("tictactoe")
    source_model_config = ModelConfig(
        channels=8,
        residual_blocks=1,
        value_hidden_size=16,
        policy_hidden_size=16,
        dropout=0.0,
    )
    target_model_config = ModelConfig(
        channels=16,
        residual_blocks=3,
        value_hidden_size=32,
        policy_hidden_size=32,
        dropout=0.0,
    )

    torch.manual_seed(7)
    source_model = BoardGameNetwork(game.observation_shape, game.action_size, source_model_config)
    for parameter in source_model.parameters():
        parameter.data.normal_()
    source_model.eval()

    config = ExperimentConfig()
    config.game = "tictactoe"
    config.model = source_model_config
    source_buffer = ReplayBuffer(8)
    source_buffer.extend([make_example()])

    checkpoint_path = tmp_path / "source.pt"
    save_checkpoint(
        checkpoint_path,
        source_model,
        config,
        iteration=5,
        replay_buffer=source_buffer,
    )

    target_model = BoardGameNetwork(game.observation_shape, game.action_size, target_model_config)
    target_buffer = ReplayBuffer(16)
    summary = ModelScaler.transfer_checkpoint(
        checkpoint_path,
        game_name="tictactoe",
        observation_shape=game.observation_shape,
        action_size=game.action_size,
        target_model=target_model,
        target_replay_buffer=target_buffer,
    )
    target_model.eval()

    sample = torch.randn(4, *game.observation_shape)
    with torch.inference_mode():
        source_policy, source_value = source_model(sample)
        target_policy, target_value = target_model(sample)

    assert torch.allclose(source_policy, target_policy, atol=1e-5, rtol=1e-5)
    assert torch.allclose(source_value, target_value, atol=1e-5, rtol=1e-5)
    assert len(target_buffer) == 1
    assert summary.source_iteration == 5
    assert summary.source_blocks == 1
    assert summary.target_blocks == 3
    assert summary.replay_examples == 1
    assert summary.added_block_indices == (1, 2)


def test_widening_copies_unequal_multiplicities_and_batch_norm_exactly() -> None:
    def network(size):
        config = ModelConfig(channels=size, residual_blocks=1, value_hidden_size=size)
        return BoardGameNetwork((5, 6, 7), 7, config)

    # Uneven expansion repeats the first channel three times, the rest twice.
    torch.manual_seed(7)
    source, target = network(3), network(7)
    norm = source.blocks[0].bn2
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
        norm.running_mean.normal_()
        norm.running_var.uniform_(0.1, 1)
        norm.num_batches_tracked.fill_(17)
    source.set_block_scales({0: 0.125})
    before = {key: value.clone() for key, value in source.state_dict().items()}

    ModelScaler.transfer_weights(source, target)

    sizes = [3, 2, 2]
    for i, out in enumerate([0, 1, 2, 0, 1, 2, 0]):
        for j, channel in enumerate([0, 1, 2, 0, 1, 2, 0]):
            actual = target.blocks[0].conv2.weight[i, j]
            expected = source.blocks[0].conv2.weight[out, channel] / float(sizes[channel])
            assert torch.equal(actual, expected)
        for key in ("weight", "bias", "running_mean", "running_var"):
            assert torch.equal(getattr(target.blocks[0].bn2, key)[i], getattr(norm, key)[out])
        assert torch.equal(target.value_head[4].bias[i], source.value_head[4].bias[out])
        assert torch.equal(
            target.value_head[7].weight[0, i], source.value_head[7].weight[0, out] / sizes[out]
        )
    assert target.blocks[0].bn2.num_batches_tracked.item() == 17
    assert target.blocks[0].residual_scale.item() == 0.125
    for key, value in source.state_dict().items():
        assert torch.equal(value, before[key])


def test_model_scaler_widened_channels_receive_gradient(tmp_path: Path) -> None:
    game = create_game("tictactoe")
    source_model_config = ModelConfig(
        channels=8,
        residual_blocks=1,
        value_hidden_size=16,
        policy_hidden_size=16,
        dropout=0.0,
    )
    target_model_config = ModelConfig(
        channels=12,
        residual_blocks=1,
        value_hidden_size=24,
        policy_hidden_size=24,
        dropout=0.0,
    )

    torch.manual_seed(11)
    source_model = BoardGameNetwork(game.observation_shape, game.action_size, source_model_config)
    for parameter in source_model.parameters():
        parameter.data.normal_()
    source_model.eval()

    config = ExperimentConfig()
    config.game = "tictactoe"
    config.model = source_model_config
    checkpoint_path = tmp_path / "source-wide.pt"
    save_checkpoint(checkpoint_path, source_model, config, iteration=3)

    target_model = BoardGameNetwork(game.observation_shape, game.action_size, target_model_config)
    ModelScaler.transfer_checkpoint(
        checkpoint_path,
        game_name="tictactoe",
        observation_shape=game.observation_shape,
        action_size=game.action_size,
        target_model=target_model,
    )

    sample = torch.randn(4, *game.observation_shape)
    policy_logits, value = target_model(sample)
    loss = policy_logits.square().mean() + value.square().mean()
    loss.backward()

    stem_grad = target_model.stem[0].weight.grad
    assert stem_grad is not None
    assert torch.count_nonzero(stem_grad[8:]).item() > 0

    value_grad = target_model.value_head[4].weight.grad
    assert value_grad is not None
    assert torch.count_nonzero(value_grad[16:]).item() > 0


def test_sweep_carries_forward_previous_checkpoint(monkeypatch, tmp_path: Path) -> None:
    from selfplay.cli import main as main_module

    class FakeProbe:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def run(self) -> ProbeResult:
            return ProbeResult(
                game_name="tictactoe",
                num_rollouts=100,
                avg_branching_factor=4.0,
                avg_game_length=5.0,
                draw_rate=0.0,
                truncation_rate=0.0,
                log10_state_space=3.0,
                recommended_tier="Micro",
                recommended_dirichlet_alpha=2.5,
            )

    calls: list[str | None] = []

    class FakePipeline:
        def __init__(self, config) -> None:
            self.config = config

        def run(self, initial_checkpoint=None, transfer_checkpoint=None):
            del initial_checkpoint
            calls.append(None if transfer_checkpoint is None else str(transfer_checkpoint))
            checkpoint_path = tmp_path / f"{self.config.experiment_name}.pt"
            checkpoint_path.write_text("checkpoint", encoding="utf-8")
            return {"checkpoint": str(checkpoint_path)}

    monkeypatch.setattr(main_module, "GameProbe", FakeProbe)
    monkeypatch.setattr(main_module, "create_pipeline", FakePipeline)

    main_module.sweep(
        game="tictactoe",
        tiers="nano,micro,small",
        iterations=1,
        rollouts=100,
        probe_max_moves=10,
        device="cpu",
        config_dir=tmp_path / "configs",
        run_root=str(tmp_path / "runs"),
        carry_forward=True,
        dry_run=False,
        seed=7,
    )

    assert calls == [
        None,
        str(tmp_path / "tictactoe-nano.pt"),
        str(tmp_path / "tictactoe-micro.pt"),
    ]


def test_sweep_can_continue_from_checkpoint(monkeypatch, tmp_path: Path) -> None:
    from selfplay.cli import main as main_module

    class FakeProbe:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def run(self) -> ProbeResult:
            return ProbeResult(
                game_name="tictactoe",
                num_rollouts=100,
                avg_branching_factor=4.0,
                avg_game_length=5.0,
                draw_rate=0.0,
                truncation_rate=0.0,
                log10_state_space=3.0,
                recommended_tier="Micro",
                recommended_dirichlet_alpha=2.5,
            )

    calls: list[str | None] = []

    class FakePipeline:
        def __init__(self, config) -> None:
            self.config = config

        def run(self, initial_checkpoint=None, transfer_checkpoint=None):
            del initial_checkpoint
            calls.append(None if transfer_checkpoint is None else str(transfer_checkpoint))
            checkpoint_path = tmp_path / f"{self.config.experiment_name}.pt"
            checkpoint_path.write_text("checkpoint", encoding="utf-8")
            return {"checkpoint": str(checkpoint_path)}

    continue_checkpoint = tmp_path / "medium.pt"
    continue_checkpoint.write_text("checkpoint", encoding="utf-8")

    monkeypatch.setattr(main_module, "GameProbe", FakeProbe)
    monkeypatch.setattr(main_module, "create_pipeline", FakePipeline)

    main_module.sweep(
        game="tictactoe",
        tiers="large,xlarge",
        iterations=1,
        rollouts=100,
        probe_max_moves=10,
        device="cpu",
        config_dir=tmp_path / "configs",
        run_root=str(tmp_path / "runs"),
        continue_from_checkpoint=continue_checkpoint,
        carry_forward=True,
        dry_run=False,
        seed=7,
    )

    assert calls == [
        str(continue_checkpoint),
        str(tmp_path / "tictactoe-large.pt"),
    ]


def test_sweep_continue_requires_explicit_tiers(monkeypatch, tmp_path: Path) -> None:
    import pytest
    import typer

    from selfplay.cli import main as main_module

    class FakeProbe:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def run(self) -> ProbeResult:
            return ProbeResult(
                game_name="tictactoe",
                num_rollouts=100,
                avg_branching_factor=4.0,
                avg_game_length=5.0,
                draw_rate=0.0,
                truncation_rate=0.0,
                log10_state_space=3.0,
                recommended_tier="Micro",
                recommended_dirichlet_alpha=2.5,
            )

    continue_checkpoint = tmp_path / "medium.pt"
    continue_checkpoint.write_text("checkpoint", encoding="utf-8")

    monkeypatch.setattr(main_module, "GameProbe", FakeProbe)

    with pytest.raises(
        typer.BadParameter, match=r"Specify --tiers when using --continue-from-checkpoint\."
    ):
        main_module.sweep(
            game="tictactoe",
            tiers=None,
            iterations=1,
            rollouts=100,
            probe_max_moves=10,
            device="cpu",
            config_dir=tmp_path / "configs",
            run_root=str(tmp_path / "runs"),
            continue_from_checkpoint=continue_checkpoint,
            carry_forward=True,
            dry_run=False,
            seed=7,
        )


def test_sweep_uses_custom_checkpoint_root(monkeypatch, tmp_path: Path) -> None:
    from selfplay.cli import main as main_module

    class FakeProbe:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def run(self) -> ProbeResult:
            return ProbeResult(
                game_name="tictactoe",
                num_rollouts=100,
                avg_branching_factor=4.0,
                avg_game_length=5.0,
                draw_rate=0.0,
                truncation_rate=0.0,
                log10_state_space=3.0,
                recommended_tier="Micro",
                recommended_dirichlet_alpha=2.5,
            )

    checkpoint_dirs: list[str] = []

    class FakePipeline:
        def __init__(self, config) -> None:
            checkpoint_dirs.append(config.logging.checkpoint_dir)
            self.config = config

        def run(self, initial_checkpoint=None, transfer_checkpoint=None):
            del initial_checkpoint, transfer_checkpoint
            checkpoint_path = tmp_path / f"{self.config.experiment_name}.pt"
            checkpoint_path.write_text("checkpoint", encoding="utf-8")
            return {"checkpoint": str(checkpoint_path)}

    monkeypatch.setattr(main_module, "GameProbe", FakeProbe)
    monkeypatch.setattr(main_module, "create_pipeline", FakePipeline)

    main_module.sweep(
        game="tictactoe",
        tiers="large",
        iterations=1,
        rollouts=100,
        probe_max_moves=10,
        device="cpu",
        config_dir=tmp_path / "configs",
        run_root=str(tmp_path / "runs"),
        checkpoint_root=str(tmp_path / "checkpoints"),
        carry_forward=True,
        dry_run=False,
        seed=7,
    )

    assert checkpoint_dirs == [str(tmp_path / "checkpoints" / "tictactoe" / "large")]
