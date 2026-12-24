import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from selfplay.evaluation.model_policy import final_policy_check, verify_model
from selfplay.studio.jobs import PROFILES, create, load
from selfplay.studio.rules import DesignedGame
from selfplay.studio.worker import Run

SOURCE = """
const spec = {rows:1, cols:2, actions:3, maxMoves:2, opening:0, features:0};
function initial() {
  return {board:[0,0],player:0,turn:0,legal:[2,0],outcome:null,extra:[]};
}
function step(s,a) {
  s.legal=[];
  s.outcome=a===2 ? 0 : 1;
  return s;
}
"""


class Fixed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scores", torch.tensor([2.0, 999.0, -2.0]))

    def frozen_snapshot(self, device):
        assert device.type == "cpu"
        return self

    def forward(self, inputs):
        return self.scores.expand(len(inputs), -1), torch.zeros(len(inputs))


def test_greedy_masks_illegal_moves_and_maps_back_to_native_ids(monkeypatch):
    game = DesignedGame(SOURCE)
    model = Fixed()
    assert verify_model(game, model)["status"] == "imperfect"
    monkeypatch.setattr(game, "canonicalize_actions", lambda s, actions: 2 - np.asarray(actions))
    assert verify_model(game, model)["status"] == "perfect"
    model.scores[2] = model.scores[0]
    assert verify_model(game, model)["counterexample"]["action"] == 0
    model.scores[0] = float("nan")
    assert verify_model(game, model)["status"] == "inconclusive"


def test_final_checks_skip_long_games_and_do_not_certify_truncated_games():
    assert final_policy_check(None, None, 17) is None
    assert final_policy_check(DesignedGame(SOURCE), Fixed(), 0)["reason"] == "depth_limit"


def test_studio_reports_same_policy_as_saved_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from verify_policy import check_checkpoint

    monkeypatch.setitem(
        PROFILES, "preview", replace(PROFILES["preview"], rounds=1, steps=1, batch=2)
    )
    source = "# Noughts and crosses\n\n<!-- selfplay: tictactoe -->\n"
    path = create(tmp_path, source, "preview", device="cpu", evaluation_games=2)
    threads = torch.get_num_threads()
    try:
        Run(path).run()
        state = load(path / "status.json")
        assert state["status"] == "completed"
        summary = load(path / "summary.json")
        report = summary["optimality"]
        assert report == state["metrics"]["optimality"]
        assert report["checked"] == report["decisions"] == 13_306
        checkpoint = path / "checkpoints" / "final.pt"
        saved = check_checkpoint(checkpoint)
        assert report == {k: json.loads(json.dumps(saved[k])) for k in report}
        limited = check_checkpoint(checkpoint, search=True, max_states=5)
        assert limited["policy"] == "search" and limited["reason"] == "state_limit"
    finally:
        torch.set_num_threads(threads)
