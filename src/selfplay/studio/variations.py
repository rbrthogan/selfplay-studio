"""One-off play from a completed evaluation. No persistent sessions or new game records."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from selfplay.studio.replay import matches_frame
from selfplay.studio.rules import DesignedGame
from selfplay.studio.tryout import _child, advance, public_position


def play_from(
    log: Path,
    summary: dict,
    status: dict,
    checkpoint: Path | None,
    rules: Path | None,
    number: int,
    move: int,
    moves: list[int],
    agent: bool,
    *,
    scan: bool = False,
):
    from selfplay.studio.evaluations import evaluation_row
    from selfplay.studio.runtime import MAX_SOURCE

    if scan and agent:
        raise ValueError("Check replies and ask the model to move in separate requests.")
    row = evaluation_row(log, number)
    if scan and move == len(row["turns"]):
        raise ValueError("This game has ended. Go back a move to check replies.")
    if not 0 <= move < len(row["turns"]):
        raise IndexError(move)
    brief = {
        key: summary[key]
        for key in ("id", "design_sha256", "game", "mcts_simulations", "max_moves")
    }
    digest = brief["rules_sha256"] = summary.get("rules_sha256")
    seed = int(summary["seed"]) + (number - 1) * 193
    if not (
        brief["id"] == status["id"] == log.parent.name
        and brief["design_sha256"] == status["digest"]
        and brief["game"] == row["game"] == status["game"]
        and digest == status.get("rules_sha256")
        and seed == row.get("game_seed", seed)
        and brief["mcts_simulations"] == status["evaluation_simulations"]
        and brief["max_moves"] == status["max_moves"]
        and 0 < brief["mcts_simulations"] <= 4096
        and 0 < brief["max_moves"] <= 512
    ):
        raise ValueError("This evaluation no longer matches the saved run.")
    source = None
    if row["game"] == "designed":
        if not rules or rules.stat().st_size > MAX_SOURCE:
            raise ValueError("The original game rules are missing.")
        source = rules.read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise ValueError("The rules have changed since this evaluation.")
    elif digest is not None:
        raise ValueError("Expected built-in rules.")
    if "game_seed" not in row and row["game"] not in (
        "connect4",
        "tictactoe",
        "othello",
        "chess",
        "checkers",
    ):
        raise ValueError("This replay predates saved game seeds.")
    turn = row["turns"][move]
    request = {
        "brief": brief,
        "source": source,
        "checkpoint": str(checkpoint) if agent else None,
        "seed": seed,
        "prefix": [t["action"] for t in row["turns"][:move]],
        "expected": row["positions"][move] if row.get("positions") else None,
        "player": turn["player"],
        "legal": turn["legal_actions"],
        "moves": moves,
        "scan": scan,
    }
    result = _child({"variation": request}, timeout=30 if agent else 8)
    return dict(result, title=summary["title"], start=move, game_number=number)


def _reply(checkpoint, brief, source, game, state, seed):
    """Use one CPU thread for an individual search, independent of GPU training."""
    import numpy as np
    import torch

    from selfplay.config import load_experiment_config_from_mapping
    from selfplay.models import BoardGameNetwork, TorchPolicyValueEvaluator, load_model_state_dict
    from selfplay.search import MCTS

    torch.set_num_threads(1)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = data["metadata"]
    cfg = load_experiment_config_from_mapping(data["config"])
    # The final model records its run directory. Only compare the ID so a run
    # copied to another machine can still be played.
    owner = str(cfg.logging.root_dir).replace("\\", "/").rstrip("/").split("/")[-1]
    if not (
        owner == brief["id"]
        and cfg.game == game.name
        and (cfg.rules_js or None) == source
        and metadata["design_sha256"] == brief["design_sha256"]
        and metadata.get("rules_sha256") == brief["rules_sha256"]
    ):
        raise ValueError("Wrong checkpoint")
    search = replace(cfg.mcts, simulations=brief["mcts_simulations"])
    model = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
    load_model_state_dict(model, data["model_state_dict"])
    device = torch.device("cpu")
    evaluator = TorchPolicyValueEvaluator(game, model.frozen_snapshot(device), device)
    with torch.inference_mode():
        decision = MCTS(game, evaluator, search, np.random.default_rng(seed)).search(
            state, temperature=0, add_exploration_noise=False
        )
    action = int(decision.action)
    counts = decision.visit_counts
    # Return the top five plus the chosen move if it tied outside the leaders.
    # This is a new, noise-free search from the unmodified position.
    leaders = sorted(decision.legal_actions, key=counts.__getitem__, reverse=True)[:5]
    if action not in leaders:
        leaders.append(action)
    return dict(
        action=action,
        player=int(game.current_player(state)),
        label=game.action_to_string(state, action),
        visits=int(counts[action]),
        total=int(counts.sum()),
        candidates=[
            {"id": int(i), "visits": int(counts[i]), "value": float(decision.action_values[i])}
            for i in leaders
            if counts[i]
        ],
        simulations=search.simulations,
    )


def variation(
    *, brief, source, checkpoint, seed, prefix, expected, player, legal, moves, scan=False
):
    """Worker entry point. The browser only supplies the suffix and the starting ply."""
    from selfplay.studio.design import builtin_game

    game = DesignedGame(source) if source is not None else builtin_game(brief["game"])
    limit = brief["max_moves"]
    state = advance(game, game.seeded_initial_state(seed), prefix, limit)
    if (
        game.is_terminal(state)
        or game.current_player(state) != player
        or sorted(legal) != sorted(game.legal_actions(state))
        # The encoder returns tuples for some boards. The archive uses JSON arrays.
        or (expected is not None and not matches_frame(game, state, expected))
    ):
        raise ValueError("The recorded position does not match the current rules.")
    state = advance(game, state, moves, limit, offset=len(prefix))
    actions = prefix + moves
    reply = None
    if checkpoint and not scan:
        if len(actions) >= limit or game.is_terminal(state):
            raise ValueError("This game has ended.")
        try:
            reply = _reply(checkpoint, brief, source, game, state, seed)
        except Exception as exc:
            raise ValueError(
                "Could not use the final model. Check the original checkpoint."
            ) from exc
        state = advance(game, state, [reply["action"]], limit, offset=len(actions))
        actions.append(reply["action"])
    return dict(public_position(game, state, actions, limit, scan=scan), reply=reply)
