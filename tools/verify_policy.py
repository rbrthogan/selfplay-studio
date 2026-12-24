"""Check a trusted self-play checkpoint for perfect play on a small game.

Run with a final.pt or an iteration checkpoint. Pass --search to check the
checkpoint's deterministic MCTS policy instead of its highest legal logit.
No run files are modified. A non-exhaustive result is inconclusive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from selfplay.config import load_experiment_config_from_mapping
from selfplay.core.types import TrainingExample
from selfplay.evaluation.model_policy import verify_model
from selfplay.games import configured_game
from selfplay.models import BoardGameNetwork, load_model_state_dict


def check_checkpoint(path, *, search=False, **limits):
    # Curriculum checkpoints may also contain replay examples. Keep loading
    # restricted to the same tensor and NumPy types as Studio's tier checks.
    numpy_core = getattr(np, "_core", None) or np.core
    types = [TrainingExample, np.dtype, np.ndarray, numpy_core.multiarray._reconstruct]
    types.extend(type(np.dtype(name)) for name in ("float32", "int64", "bool"))
    with torch.serialization.safe_globals(types):
        payload = torch.load(path, weights_only=True, map_location="cpu")
    config = load_experiment_config_from_mapping(payload["config"])
    game = configured_game(config)
    with torch.random.fork_rng(devices=[]):
        model = BoardGameNetwork(game.observation_shape, game.action_size, config.model)
    load_model_state_dict(model, payload["model_state_dict"])
    iteration = int(payload.get("iteration", 0))
    del payload
    report = verify_model(game, model, search=config.mcts if search else None, **limits)
    return dict(game=game.name, iteration=iteration, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--search", action="store_true", help="Use the saved search budget")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--max-states", type=int, default=25_000)
    parser.add_argument("--max-edges", type=int, default=100_000)
    parser.add_argument("--max-depth", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = check_checkpoint(
        args.checkpoint,
        search=args.search,
        max_states=args.max_states,
        max_edges=args.max_edges,
        max_depth=args.max_depth,
        seconds=args.seconds,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
