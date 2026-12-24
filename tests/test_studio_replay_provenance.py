"""One recorded slot is a sample, not the global order of training games."""

from queue import Queue

import torch

from selfplay.config import ExperimentConfig
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.studio.jobs import load, merge_live
from selfplay.studio.replay import ActorReplay
from selfplay.training import continuous


def test_single_game_actor_records_frozen_replay_across_resume_and_promotion(tmp_path):
    cfg = ExperimentConfig(game="connect4", seed=7)
    cfg.self_play.device = cfg.training.device = cfg.evaluation.device = "cpu"
    cfg.model.channels, cfg.model.residual_blocks = 8, 1
    cfg.self_play.workers = cfg.self_play.inference_batch_size = 1
    cfg.logging.root_dir = cfg.logging.checkpoint_dir = str(tmp_path)
    cfg.mcts.simulations = 3
    cfg.self_play.max_moves_per_game = 10
    game = create_game(cfg.game)
    net = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
    weight_path = tmp_path / "policy.pt"
    cpu = torch.device("cpu")
    payload = continuous._worker_payload(cfg, cpu, cpu)
    status = {"sample": 0, "curriculum": True, "samples": []}
    first = None

    class Results(Queue):
        def put(self, result):
            super().put(result)
            self.control["stop"] = True

    for sample, (tier, chunk, iteration, version) in enumerate(
        [("Small", 1, 32, 2), ("Small", 2, 32, 2), ("Medium", 1, 0, 0)], 1
    ):
        continuous.save_checkpoint(weight_path, net, cfg, iteration=iteration)
        offset = 14 if chunk == 2 else 0
        control = dict(
            policy_version=version,
            policy_iteration=iteration,
            policy_checkpoint=str(weight_path),
            slot_offsets={0: offset},
        )

        results = Results()
        results.control = control
        recorder = ActorReplay(tmp_path, status["samples"].copy(), chunk, 10, tier)
        continuous._continuous_actor_main(payload, control, results, 0, recorder)
        row = results.get_nowait()
        merge_live(tmp_path, status)
        assert status["sample"] == sample
        assert status["sample_game"] is None
        entry = status["samples"][-1]
        assert entry["tier"] == tier and entry["chunk"] == chunk
        assert entry["done"] and entry["sample"] == sample
        assert entry["game_index"] == row["game_index"] == offset
        assert entry["policy_version"] == row["policy_version"] == version
        assert entry["source_iteration"] == row["source_iteration"] == iteration
        assert entry["game_seed"] == cfg.seed * 1_000_003 + iteration * 20_011 + offset * 193 + 17
        record = load(tmp_path / f"replay-{sample}.json")
        assert entry.items() <= record.items()
        assert len(record["frames"]) == row["move_count"] + 1
        if sample == 1:
            first = record
    assert load(tmp_path / "replay-1.json") == first
