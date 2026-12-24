"""Bounded, exhaustive checks of a frozen network on the CPU."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from selfplay.evaluation.optimality import OptimalityResult, verify_policy
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import InferenceBatch, Move
from selfplay.search.mcts import MCTS


@torch.inference_mode()
def verify_model(game, model, *, search=None, **limits):
    """Check legal greedy choices or a fixed, noise-free MCTS policy.

    Use a detached CPU snapshot. Construct it only if the graph fits. Preserve
    full rule states for the proof, even for identical network inputs.
    """
    device = torch.device("cpu")
    snapshot = None
    batch = None
    evaluator = None

    def choose(states):
        nonlocal snapshot, batch, evaluator
        if snapshot is None:
            snapshot = model.frozen_snapshot(device)
            if any(not torch.isfinite(t).all() for t in snapshot.state_dict().values()):
                raise ValueError("Invalid model weights")
            if search is not None:
                evaluator = TorchPolicyValueEvaluator(game, snapshot, device)
                batch = InferenceBatch(snapshot, device, width=64)
        if search is not None:
            moves = [
                Move(MCTS(game, evaluator, search, np.random.default_rng(0)), state, 0.0, False)
                for state in states
            ]
            return [r.action for r in batch.search(moves)]

        inputs = np.stack([game.encode_state(s) for s in states])
        logits, _ = snapshot(torch.from_numpy(inputs))
        rows = logits.numpy()
        if rows.shape != (len(states), game.action_size) or not np.isfinite(rows).all():
            raise ValueError("Invalid policy logits")
        choices = []
        for state, row in zip(states, rows, strict=True):
            # Ties go to the lowest native legal ID, regardless of board rotation.
            legal = sorted(game.legal_actions(state))
            scores = row[game.canonicalize_actions(state, legal)]
            choices.append(legal[int(np.argmax(scores))])
        return choices

    if search is not None and search.simulations < 1:
        raise ValueError("Search needs a positive simulation count")
    result = verify_policy(game, choose, **limits)
    return {
        "policy": "greedy" if search is None else "search",
        "simulations": 0 if search is None else search.simulations,
        **asdict(result),
    }


def final_policy_check(game, model, max_moves):
    """Keep automatic verification to short designs and out of the training loop."""
    if max_moves > 16:
        return None
    try:
        # Never truncate a longer game at the recorded move limit and call it a draw.
        return verify_model(game, model, max_depth=max_moves, seconds=5.0)
    except Exception:
        # Optional analysis must not lose an otherwise completed run, e.g.
        # when custom rules raise on a position missed by validation games.
        return dict(
            policy="greedy", simulations=0, **asdict(OptimalityResult(reason="unavailable"))
        )
