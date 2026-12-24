"""Sample a local, completed Studio checkpoint on recorded boards, entirely on CPU."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from selfplay.core.game import Game
from selfplay.studio import retest
from selfplay.studio.design import builtin_game
from selfplay.studio.evaluations import evaluation_row, index_for
from selfplay.studio.jobs import RUN_ID, load
from selfplay.studio.predictions import SAMPLE, check_cache, fingerprint
from selfplay.studio.rules import DesignedGame


def recorded_inputs(game, log: Path, summary: dict):
    """Check up to 512 distinct inputs in order, replaying at most 8,192 moves."""
    import numpy as np

    if len(index_for(log)) != summary["games"]:
        raise ValueError("The evaluation count has changed.")
    seen = set()
    budget = 8192
    for i in range(summary["games"]):
        row = evaluation_row(log, i + 1)
        seed = summary["seed"] + 193 * i
        # Archives predating game_seed are usable only when the game ignores it.
        if (
            "game_seed" not in row
            and type(game).seeded_initial_state is not Game.seeded_initial_state
        ):
            raise ValueError("This evaluation predates recorded starting seeds.")
        saved_seed = row.get("game_seed", seed)
        if type(saved_seed) is not int or saved_seed != seed or row["game"] != game.name:
            raise ValueError("The recorded game does not match this run.")
        turns = row["turns"]
        if not isinstance(turns, list) or row.get("move_count", len(turns)) != len(turns):
            raise ValueError("The recorded move count does not match.")
        state = game.seeded_initial_state(seed)
        for turn in turns:
            if (
                game.is_terminal(state)
                or type(turn["player"]) is not int
                or game.current_player(state) != turn["player"]
                or list(game.legal_actions(state)) != turn["legal_actions"]
                or any(type(a) is not int for a in turn["legal_actions"])
                or type(turn["action"]) is not int
                or turn["action"] not in turn["legal_actions"]
            ):
                raise ValueError("The recorded position no longer matches these rules.")
            x = np.ascontiguousarray(game.encode_state(state), dtype=np.float32)
            if x.shape != tuple(game.observation_shape) or not np.isfinite(x).all():
                raise ValueError("The recorded position gave an invalid network input.")
            state = game.next_state(state, turn["action"])
            key = x.tobytes()
            if key not in seen:
                yield x
                seen.add(key)
            budget -= 1
            if len(seen) == SAMPLE or not budget:
                return


def audit(folder: Path, *, save=False) -> dict:
    import numpy as np
    import torch

    from selfplay.models import BoardGameNetwork, load_model_state_dict

    if not RUN_ID.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
        raise ValueError("Choose a local Studio run directory.")
    summary = load(retest._file(folder / "summary.json", 8 << 20))
    data, _, _, source, checkpoint, _ = retest._source(folder)
    if save and summary.get("prediction_check") is not None:
        raise ValueError("This run already includes a model check. Omit --save for a second check.")
    game = DesignedGame(source) if source is not None else builtin_game(data["game"])
    if source is not None and game.opening != data["opening_limit"]:
        raise ValueError("The saved opening does not match these rules.")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError) as exc:
        raise ValueError("Cannot read the local final checkpoint safely.") from exc
    metadata = payload["metadata"]
    if (
        retest._fingerprint(payload["config"]) != data["source_config_sha256"]
        or metadata["design_sha256"] != data["digest"]
        or metadata.get("rules_sha256") != data.get("rules_sha256")
        or metadata.get("tier") != data["tier"]
    ):
        raise ValueError("The saved model or rules changed.")
    cfg = retest._config(payload["config"], folder.name, data, source)
    log = retest._file(folder / "games.jsonl", 512 << 20)
    cache = {}
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        model = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
        load_model_state_dict(model, payload["model_state_dict"])
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError("The saved model has non-finite parameters or buffers.")
        model.eval()
        xs = list(recorded_inputs(game, log, summary))
        if not xs:
            raise ValueError("No recorded positions.")
        for i in range(0, len(xs), 32):
            logits, values = model(torch.from_numpy(np.stack(xs[i : i + 32])))
            if not torch.isfinite(logits).all() or not torch.isfinite(values).all():
                raise ValueError("The model gave a non-finite result.")
            for j, pair in enumerate(zip(logits.numpy(), values.tolist(), strict=True)):
                cache[i + j] = pair
    result = dict(check_cache(cache), source="replay", report_sha256=fingerprint(summary))
    if save:
        current = load(retest._file(folder / "summary.json", 8 << 20))
        if fingerprint(current) != result["report_sha256"]:
            raise ValueError("The report changed while checking the model.")
        with (folder / "prediction-check.json").open("x", encoding="utf-8") as handle:
            json.dump(result, handle, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="A run you trained locally, under runs/.studio")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Show the check in Studio without changing any saved measurements",
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    try:
        result = audit(args.folder, save=args.save)
    except FileExistsError:
        parser.error("A replay check already exists. Omit --save for a read-only check.")
    except (AttributeError, IndexError, OverflowError, RecursionError):
        parser.error("The local run contains incomplete or invalid data.")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
