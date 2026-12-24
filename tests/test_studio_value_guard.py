"""An inactive value projection must not pass Studio's plateau test."""

import json

import numpy as np
import pytest
import torch

from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.core.types import TrainingExample
from selfplay.models import BoardGameNetwork
from selfplay.studio import curriculum, jobs, portable, worker
from selfplay.studio.predictions import ValueCheckPauseError, check_cache
from selfplay.training.buffer import ReplayBuffer
from selfplay.training.curriculum import empty_stage_manifest
from selfplay.training.pipeline import TorchTrainerBackend
from selfplay.training.value_guard import ValueHeadGuard


@pytest.fixture
def learner():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            config = ExperimentConfig(
                model=ModelConfig(channels=4, residual_blocks=1, value_hidden_size=8)
            )
            config.training.batch_size = 64
            config.training.weight_decay = 0
            net = BoardGameNetwork((3, 3, 3), 9, config.model)
            trainer = TorchTrainerBackend(
                net, config, torch.device("cpu"), np.random.default_rng(7)
            )
            trainer.value_guard = ValueHeadGuard(version=2)
            rng = np.random.default_rng(31)
            buffer = ReplayBuffer(256)
            buffer.extend(
                [
                    TrainingExample(
                        state_tensor=rng.normal(size=(3, 3, 3)).astype(np.float32),
                        policy_target=np.full(9, 1 / 9, np.float32),
                        action_mask=np.ones(9, np.float32),
                        value_target=float((-1) ** i),
                        player=0,
                    )
                    for i in range(128)
                ]
            )
            yield trainer, buffer
    finally:
        torch.set_num_threads(previous)


def test_closed_channel_regains_gradient_without_resetting_optimizer(learner):
    trainer, buffer = learner
    conv, norm = trainer.model.value_head[:2]
    with torch.no_grad():
        norm.bias.fill_(-20)
    first = trainer.train_iteration(buffer, steps_override=2)
    assert first["value_projection_peak"] == 0 and "value_bias_after" not in first
    assert first["value_active_fraction"] == 0 and first["value_guard_loss"] > 0
    assert first["gradient_norm_max_before_clip"] > trainer.config.training.gradient_clip_norm
    assert conv.weight.grad.norm() > 0
    assert -20 < norm.bias.item() < -19.9  # No direct parameter rewrite.
    assert trainer.optimizer.state[conv.weight]["step"] == 2
    grad = torch.cat([p.grad.flatten() for p in trainer.model.parameters() if p.grad is not None])
    assert grad.norm() <= trainer.config.training.gradient_clip_norm + 1e-5


@pytest.mark.parametrize("version", [2, 3])
def test_active_channel_updates_are_identical_and_leave_no_hook(learner, version):
    enabled, buffer = learner
    enabled.value_guard = ValueHeadGuard(version=version)
    if version == 3:
        # Keep *every* board above both margins for the identity check.
        with torch.no_grad():
            enabled.model.value_head[1].bias.fill_(2.0)
            enabled.model.value_head[4].weight[0].fill_(0.1)
            enabled.model.value_head[4].bias[0].fill_(0.5)
    copy = BoardGameNetwork((3, 3, 3), 9, enabled.config.model)
    copy.load_state_dict(enabled.model.state_dict())
    baseline = TorchTrainerBackend(
        copy, enabled.config, torch.device("cpu"), np.random.default_rng(7)
    )
    for _ in range(3):
        guarded = enabled.train_iteration(buffer, steps_override=2)
        assert guarded.pop("value_projection_peak") > 0
        assert guarded.pop("value_guard_loss") == 0
        assert guarded.pop("value_active_fraction") > 0
        if version == 3:
            assert guarded.pop("value_hidden_peak") > 0
            assert guarded.pop("value_hidden_active_fraction") == 1
        assert 0 <= guarded.pop("value_saturated_fraction") <= 1
        assert guarded.pop("gradient_norm_max_before_clip") > 0
        assert guarded == baseline.train_iteration(buffer, steps_override=2)
    assert not enabled.model.value_head[1]._forward_hooks
    assert not enabled.model.value_head[4]._forward_hooks
    for name, value in enabled.model.state_dict().items():
        assert torch.equal(value, copy.state_dict()[name])


@pytest.mark.parametrize("scale", [0.5, -0.5])
def test_penalty_acts_before_closure_without_changing_predictions(learner, scale):
    trainer, _ = learner
    guard, net = trainer.value_guard, trainer.model
    x = torch.randn(64, 3, 3, 3)
    norm = net.value_head[1]
    with torch.no_grad():
        norm.weight.fill_(scale)
        _, _, _, peaks = guard.forward(net, x)
        norm.bias.add_(0.025 - peaks.mean())
        expected_logits, expected_values = net(x)
    logits, values, loss, peaks = guard.forward(net, x)
    assert torch.equal(logits, expected_logits) and torch.equal(values, expected_values)
    assert peaks.max() > 0 and loss.item() == pytest.approx(0.025**2, abs=1e-6)
    loss.backward()
    assert norm.bias.grad.item() < 0 and net.value_head[0].weight.grad.norm() > 0


def test_unclipped_training_and_nonfinite_diagnostics(learner):
    trainer, buffer = learner
    trainer.config.training.gradient_clip_norm = 0
    metrics = trainer.train_iteration(buffer, steps_override=1)
    assert "gradient_norm_max_before_clip" not in metrics
    assert metrics["value_guard_loss"] == 0
    with pytest.raises(ValueError, match="Non-finite"):
        trainer.value_guard.summarize(np.array([[np.nan, 0, 0, 0]]))


def test_second_relu_can_recover_when_the_projection_is_active(learner):
    trainer, buffer = learner
    trainer.value_guard = ValueHeadGuard()
    hidden = trainer.model.value_head[4]
    with torch.no_grad():
        hidden.weight.zero_()
        hidden.bias.fill_(-0.02)
    first = trainer.train_iteration(buffer, steps_override=1)
    assert first["value_active_fraction"] > 0
    assert first["value_hidden_active_fraction"] == first["value_hidden_peak"] == 0
    assert first["value_guard_loss"] > 0
    assert hidden.weight.grad.norm() > 0 and hidden.bias.grad.max() < 0
    recovered = trainer.train_iteration(buffer, steps_override=40)
    assert recovered["value_hidden_active_fraction"] > 0.5
    with torch.no_grad():
        _, values = trainer.model(torch.randn(32, 3, 3, 3))
    assert values.unique().numel() > 1


def test_v3_penalizes_each_board_without_changing_inference(learner):
    trainer, _ = learner
    net = trainer.model
    x = torch.randn(64, 3, 3, 3)
    with torch.no_grad():
        norm = net.value_head[1]
        norm.weight.fill_(1)
        norm.bias.fill_(-1)
        expected = net(x)
    logits, values, loss, peaks = ValueHeadGuard().forward(net, x)
    assert torch.equal(logits, expected[0]) and torch.equal(values, expected[1])
    assert peaks.shape == (64, 2)
    assert peaks[:, 0].min() < 0 < peaks[:, 0].max()
    assert loss.item() == pytest.approx((0.1 - peaks).relu().square().sum(1).mean().item())
    assert loss.item() > (0.1 - peaks.mean(0)).relu().square().sum().item()
    assert not net.value_head[1]._forward_hooks and not net.value_head[4]._forward_hooks


def test_guard_version_pinned_across_resume_and_report(tmp_path):
    runner = runner_for(tmp_path)
    runner.manifest.pop("value_guard")
    runner.enable_value_guard()
    assert runner.manifest["value_guard"] == 3
    saved = portable._training(
        dict(
            value_guard=3,
            replay_games=51,
            replay_examples=401,
            mean_games_per_batch=14.5,
            min_games_per_batch=10,
        )
    )
    assert saved["value_guard"] == 3 and saved["replay_games"] == 51
    assert saved["replay_examples"] == 401 and saved["mean_games_per_batch"] == 14.5
    assert saved["min_games_per_batch"] == 10
    runner.manifest["value_guard"] = 2
    runner.enable_value_guard()
    assert runner.manifest["value_guard"] == 2


def candidate(check=None):
    if check is None:
        check = dict(source="search", positions=512, policies=512, values=1)
    return dict(
        stage_index=1,
        short_match=dict(checkpoint_a=dict(prediction_check=check), expected_score=0.5),
        long_match=dict(expected_score=0.21875),
        promote=False,
        stop=False,
    )


def runner_for(path):
    stage = empty_stage_manifest("Large")
    stage.update(status="running", consecutive_plateau_checks=2)
    return curriculum.StudioRunner(
        path,
        dict(
            recipe=dict(
                game="custom",
                plateau_confirmations_required=3,
                post_transfer_warmup_checks=3,
                plateau_expected_score_threshold=0.6,
                run_forever_at_max_tier=False,
            ),
            stages=[{}, stage],
            current_stage_index=1,
            decisions=[],
            value_guard=1,
            latest_checkpoint="latest.pt",
            latest_global_checkpoint="latest.pt",
        ),
    )


@pytest.mark.parametrize("final", [False, True])
def test_four_flat_checks_pause_before_advancement_even_across_resume(tmp_path, monkeypatch, final):
    runner = runner_for(tmp_path)
    stage = runner.current_stage()
    first = candidate()
    runner._apply_comparison(stage, first, is_final_stage=final)
    assert not first["pause"] and stage["consecutive_plateau_checks"] == 0
    runner.record_decision(stage, first)
    runner = curriculum.StudioRunner(tmp_path, json.loads((tmp_path / "run.json").read_text()))

    def decide(stage_index):
        stage = runner.current_stage()
        assert stage_index == 1 and len(stage["decisions"]) < 4
        decision = candidate()
        runner._apply_comparison(stage, decision, is_final_stage=final)
        assert not decision["promote"] and not decision["stop"]
        runner.record_decision(stage, decision)
        return decision

    monkeypatch.setattr(runner, "run_chunk", lambda **kwargs: None)
    monkeypatch.setattr(runner, "decide_stage_action", decide)
    result = runner.run()
    assert result["status"] == "interrupted" and result["stop_reason"] == "flat_values"
    saved = json.loads((tmp_path / "run.json").read_text())
    assert saved["latest_global_checkpoint"] == "latest.pt" and saved["current_stage_index"] == 1
    assert saved["stages"][1]["status"] == "running"
    assert [d["pause"] for d in saved["decisions"]] == [False, False, False, True]


def test_transient_flat_checks_can_clear_and_promote_after_fresh_streak(tmp_path):
    runner = runner_for(tmp_path)
    stage = runner.current_stage()
    sample = dict(source="search", positions=512, policies=1, values=350)
    for i in range(6):
        decision = candidate(None if i < 3 else sample)
        runner._apply_comparison(stage, decision, is_final_stage=False)
        runner.record_decision(stage, decision)
        assert not decision.get("pause")
        assert decision["promote"] is (i == 5)
        assert stage["consecutive_plateau_checks"] == max(0, i - 2)


def test_only_measured_search_values_can_block_a_check(tmp_path):
    scores = np.ones(3, np.float32)
    check = check_cache({i: (scores, (i % 2) * 1e-7) for i in range(64)})
    assert curriculum.flat_value_check(candidate(check))
    for extra in [dict(positions=63), dict(source="replay"), dict(value_span=0.01)]:
        assert not curriculum.flat_value_check(candidate(dict(check, **extra)))
    runner = runner_for(tmp_path)
    del runner.manifest["value_guard"]
    decision = candidate()
    runner._apply_comparison(runner.current_stage(), decision, is_final_stage=False)
    assert decision["reason"] == "transfer_warmup"


def test_legacy_flat_result_cannot_carry_over_to_a_promotion(tmp_path):
    runner = runner_for(tmp_path)
    del runner.manifest["value_guard"]
    stage = runner.current_stage()
    stage["decisions"] = [dict(candidate(), reason="lag_plateau")] * 2
    runner.enable_value_guard()
    assert stage["consecutive_plateau_checks"] == 0
    assert stage["decisions"][-1]["reason"] == "lag_plateau"


def test_worker_reports_a_reviewable_stop(tmp_path, monkeypatch):
    def pause(self):
        raise ValueCheckPauseError("Review the saved checkpoint.")

    path = jobs.create(tmp_path, "# C4\n<!-- selfplay: connect4 -->", "curriculum", device="cpu")
    monkeypatch.setattr(worker.Run, "run", pause)
    assert worker.execute(path) == 130
    status = jobs.load(path / "status.json")
    assert status["status"] == "stopped" and status["detail"] == "Review the saved checkpoint."


def test_report_records_only_public_repair_facts():
    repair = dict(tier="Large", iteration=42, before=-0.8, after=-0.5)
    result = portable._training(dict(value_guard=1, value_repairs=[dict(repair, private="local")]))
    assert result["value_guard"] == 1 and result["value_repairs"] == [repair]
    event = dict(tier="Large", iteration=42, guard_loss=0.012)
    result = portable._training(dict(value_guard=2, value_repairs=[dict(event, private="local")]))
    assert result["value_guard"] == 2 and result["value_repairs"] == [event]
