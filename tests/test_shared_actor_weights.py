"""Small CPU learner with in-process actor control and a prefilled replay buffer."""

from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from selfplay.config import ExperimentConfig
from selfplay.core.types import TrainingExample
from selfplay.training import continuous
from selfplay.training.checkpoints import load_checkpoint_payload


def _learner(tmp_path, monkeypatch):
    cfg = ExperimentConfig(game="tictactoe", experiment_name="both")
    cfg.logging.root_dir = str(tmp_path / "run")
    cfg.logging.checkpoint_dir = str(tmp_path / "latest")
    cfg.logging.tensorboard = False
    cfg.training.device = cfg.self_play.device = cfg.evaluation.device = "cpu"
    cfg.model.channels = cfg.model.value_hidden_size = 4
    cfg.model.residual_blocks = 1
    cfg.self_play.workers = cfg.training.batch_size = cfg.training.replay_warmup_examples = 1
    cfg.training.epochs_per_iteration = cfg.training.steps_per_epoch = 1
    cfg.training.iterations = 4
    cfg.training.actor_sync_interval = 2
    cfg.training.checkpoint_every = 3
    cfg.evaluation.managed_externally = True
    cfg.evaluation.compare_with_checkpoint_lags = [1, 2]
    cfg.evaluation.compare_with_checkpoint_lag_interval = 1
    pipeline = continuous.ContinuousAlphaZeroPipeline(cfg)
    # A single game already supplies more than four learner steps.
    game = pipeline.game
    policy = np.full(game.action_size, 1 / game.action_size, dtype=np.float32)
    pipeline.replay_buffer.extend(
        [
            TrainingExample(
                game.encode_state(game.initial_state()), policy, 1.0, 0, np.ones_like(policy)
            )
        ]
    )

    class Process:
        def __init__(self, **kwargs):
            self.pid = None
            self.exitcode = 0

        def start(self):
            self.pid = 123

        def join(self, **kwargs):
            pass

        def is_alive(self):
            return False

    ctx = SimpleNamespace(Queue=Queue, Process=Process)
    manager = SimpleNamespace(dict=dict, shutdown=lambda: None)
    monkeypatch.setattr(continuous, "mp", SimpleNamespace(get_context=lambda _: ctx))
    monkeypatch.setattr(continuous, "start_control_manager", lambda _: manager)
    return pipeline


@pytest.mark.parametrize("share", [True, False])
def test_coincident_publications_keep_both_paths_and_distinct_resume(tmp_path, monkeypatch, share):
    pipeline = _learner(tmp_path, monkeypatch)
    pipeline.share_actor_references = share
    saved = []
    save = continuous.save_checkpoint

    def counted(path, *args, **kwargs):
        save(path, *args, **kwargs)
        saved.append(path)

    monkeypatch.setattr(continuous, "save_checkpoint", counted)
    result = pipeline.run()
    assert len(saved) == 8 + (0 if share else 2)  # bootstrap pair, 4 references, 2 resumes
    for version, step in [(1, 2), (2, 4)]:
        actor = pipeline._actor_snapshot_path(version, step)
        ref = pipeline._reference_snapshot_path(step)
        policy = load_checkpoint_payload(actor)
        assert policy["metadata"]["policy_version"] == version
        assert policy["metadata"]["published_iteration"] == step
        assert policy["iteration"] == step
        assert "optimizer_state_dict" not in policy
        assert (actor in saved) != share
        actor.unlink()  # Studio trims actor filenames before the reference history.
        snapshot = load_checkpoint_payload(ref)
        assert snapshot["metadata"]["checkpoint_kind"] == "reference"
        assert snapshot["metadata"]["continuous"]["policy_version"] == version
        for key, tensor in policy["model_state_dict"].items():
            assert torch.equal(tensor, snapshot["model_state_dict"][key])
    latest = Path(result["checkpoint"])
    assert not latest.samefile(pipeline._reference_snapshot_path(4))
    state = load_checkpoint_payload(latest)
    assert state["iteration"] == 4
    assert state["optimizer_state_dict"]["state"] and state["replay_buffer_state"]["games"]


def test_interrupted_alias_keeps_previous_resume_and_removes_unpublished_reference(
    tmp_path, monkeypatch
):
    from selfplay.studio.curriculum import StudioRunner
    from selfplay.training.curriculum import empty_stage_manifest

    pipeline = _learner(tmp_path, monkeypatch)
    pipeline.share_actor_references = True
    target = pipeline._actor_snapshot_path(2, 4)
    publish = continuous.update_latest_alias

    def interrupt(source, destination):
        if destination == target:
            raise OSError("actor link failed")
        publish(source, destination)

    monkeypatch.setattr(continuous, "update_latest_alias", interrupt)
    with pytest.raises(OSError, match="actor link failed"):
        pipeline.run()
    # Iteration four wrote weights, then failed before publication. The previous
    # resume contains both the previous policy version and its optimizer.
    latest = pipeline.logger.paths.global_checkpoint_dir / "latest.pt"
    state = load_checkpoint_payload(latest)
    assert state["iteration"] == 3
    assert state["metadata"]["continuous"]["policy_version"] == 1
    assert state["optimizer_state_dict"]["state"] and state["replay_buffer_state"]["games"]
    assert not target.exists()
    assert pipeline._reference_snapshot_path(4).is_file()
    stage = empty_stage_manifest("Small")
    stage["chunks"].append(dict(latest_iteration=3, recovery={}))
    StudioRunner(tmp_path, {})._update_stage_history(stage, pipeline.logger.paths.run_dir)
    assert not pipeline._reference_snapshot_path(4).exists()
    assert pipeline._reference_snapshot_path(2).is_file()
    assert latest.is_file()
