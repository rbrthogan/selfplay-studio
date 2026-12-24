from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from selfplay.bushnell.metrics import (
    DECISIVE_THRESHOLD,
    aggregate_metrics,
    bushnell_game_length,
)
from selfplay.bushnell.opening import (
    VALIDATION_GAMES,
    VALIDATION_SEED,
    AdaptiveOpening,
    contender_move,
    standard_opening,
)
from selfplay.config import ExperimentConfig, MCTSConfig, load_experiment_config_from_mapping
from selfplay.core.game import Game
from selfplay.games import configured_game
from selfplay.models import (
    BatchedPolicyValueEvaluator,
    BoardGameNetwork,
    TorchPolicyValueEvaluator,
    default_batched_evaluator_batch_size,
    default_batched_evaluator_wait_ms,
    load_model_state_dict,
)
from selfplay.search import MCTS
from selfplay.search.batch import GameSteps, Move, serial
from selfplay.training.checkpoints import load_checkpoint_payload
from selfplay.utils.device import resolve_torch_device


@dataclass(slots=True)
class BushnellGameSettings:
    opening_moves: int
    max_moves: int
    seed: int = 7
    adaptive: AdaptiveOpening | None = None


@dataclass(slots=True)
class BushnellRunSettings:
    games: int = 1000
    opening_moves: int | None = None
    max_moves: int | None = None
    seed: int = 7
    workers: int = 1
    progress_interval: int = 10
    decisive_threshold: float = DECISIVE_THRESHOLD


@dataclass(slots=True)
class LoadedBushnellCheckpoint:
    checkpoint_path: Path
    game: Game[Any]
    config: ExperimentConfig
    model: nn.Module
    device: torch.device
    mcts_config: MCTSConfig
    opening_moves: int
    max_moves: int


MCTSFactory = Callable[
    [Game[Any], Any, MCTSConfig, np.random.Generator],
    Any,
]
ProgressCallback = Callable[[dict[str, float]], None]
GameCallback = Callable[[dict[str, Any]], None]


def _non_negative_int(value: int | None, fallback: int) -> int:
    return max(0, int(fallback if value is None else value))


def _positive_int(value: int | None, fallback: int) -> int:
    return max(1, int(fallback if value is None else value))


def _default_opening_moves(game: Game[Any], limit: int) -> int:
    """Standalone checkpoints lack Studio's seeded rules-check lengths."""
    limit = getattr(game, "opening", limit)
    if limit <= 0:
        return 0
    rng = np.random.default_rng(VALIDATION_SEED)
    lengths = []
    for _ in range(VALIDATION_GAMES):
        state = game.initial_state()
        for i in range(min(512, getattr(game, "cap", 512))):
            state = game.next_state(state, int(rng.choice(game.legal_actions(state))))
            if game.is_terminal(state):
                lengths.append(i + 1)
                break
    return standard_opening(limit, lengths)


def _default_max_moves(config: ExperimentConfig, override: int | None) -> int:
    return _positive_int(override, config.self_play.max_moves_per_game)


def load_bushnell_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
    game: str | None = None,
    simulations: int | None = None,
    c_puct: float | None = None,
    opening_moves: int | None = None,
    max_moves: int | None = None,
) -> LoadedBushnellCheckpoint:
    """Load a published AlphaZero checkpoint for Bushnell evaluation."""
    path = Path(checkpoint_path)
    payload = load_checkpoint_payload(path, map_location="cpu")
    raw_config = payload.get("config")
    if not isinstance(raw_config, dict):
        if game is None:
            raise ValueError("Checkpoint does not include a config; pass game=... explicitly.")
        raw_config = {"game": game}
    config = load_experiment_config_from_mapping(raw_config)
    if game is not None:
        config.game = game
    if not config.game:
        raise ValueError("Checkpoint does not define a game; pass game=... explicitly.")

    game_impl = configured_game(config)
    resolved_device = resolve_torch_device(device)
    model = BoardGameNetwork(
        observation_shape=game_impl.observation_shape,
        action_size=game_impl.action_size,
        config=config.model,
    ).to(resolved_device)
    load_model_state_dict(model, payload["model_state_dict"])
    model.eval()

    mcts_config = replace(config.mcts)
    if simulations is not None:
        mcts_config = replace(mcts_config, simulations=max(1, int(simulations)))
    if c_puct is not None:
        mcts_config = replace(mcts_config, c_puct=float(c_puct))

    return LoadedBushnellCheckpoint(
        checkpoint_path=path,
        game=game_impl,
        config=config,
        model=model,
        device=resolved_device,
        mcts_config=mcts_config,
        opening_moves=(
            _default_opening_moves(game_impl, config.mcts.temperature_drop_move)
            if opening_moves is None
            else _non_negative_int(opening_moves, 0)
        ),
        max_moves=_default_max_moves(config, max_moves),
    )


def play_bushnell_game(
    *,
    game: Game[Any],
    evaluator: Any,
    mcts_config: MCTSConfig,
    settings: BushnellGameSettings,
    game_index: int,
    mcts_factory: MCTSFactory = MCTS,
) -> dict[str, Any]:
    """Play one evaluation-only self-play game and log raw pre-temperature visits."""
    return serial(
        bushnell_steps(
            game=game,
            evaluator=evaluator,
            mcts_config=mcts_config,
            settings=settings,
            game_index=game_index,
            mcts_factory=mcts_factory,
        )
    )


def bushnell_steps(
    *,
    game: Game[Any],
    evaluator: Any,
    mcts_config: MCTSConfig,
    settings: BushnellGameSettings,
    game_index: int,
    mcts_factory: MCTSFactory = MCTS,
    frame_encoder: Callable[[Game[Any], Any], dict[str, Any]] | None = None,
) -> GameSteps[dict[str, Any]]:
    game_seed = int(settings.seed) + (int(game_index) * 193)
    rng = np.random.default_rng(game_seed)
    adaptive = settings.adaptive
    if adaptive:
        # Keep one paired uniform draw per decision, independent of how many
        # turns qualified so far. The clean search still returns its leader.
        selection = np.random.default_rng(game_seed)
        seen_turns: set[int] = set()
        sampled_turns: set[int] = set()
    mcts = mcts_factory(game, evaluator, mcts_config, rng)
    state = game.seeded_initial_state(game_seed)
    positions = [frame_encoder(game, state)] if frame_encoder else []
    turns: list[dict[str, Any]] = []
    move_index = 0

    while not game.is_terminal(state) and move_index < int(settings.max_moves):
        temperature = 1.0 if not adaptive and move_index < int(settings.opening_moves) else 0.0
        search_result = yield Move(mcts, state, temperature, noise=False)
        current_player = int(game.current_player(state))
        real_turn_index = int(game.bushnell_turn_index(state, move_index))
        legal_actions = [int(action) for action in search_result.legal_actions]
        visit_counts = np.asarray(search_result.visit_counts)
        raw_legal_visits = [int(visit_counts[action]) for action in legal_actions]
        q_values = [float(search_result.action_values.get(action, 0.0)) for action in legal_actions]
        action = int(search_result.action)
        if adaptive:
            draw = selection.random()
            seen_turns.add(real_turn_index)
            if (
                len(seen_turns) <= adaptive.through_turn
                and len(sampled_turns) < adaptive.choices
                and real_turn_index not in sampled_turns
            ):
                alternative = contender_move(
                    legal_actions, raw_legal_visits, q_values, action, draw
                )
                if alternative is not None:
                    action = alternative
                    sampled_turns.add(real_turn_index)

        turns.append(
            {
                "move_index": move_index,
                "real_turn_index": real_turn_index,
                "player": current_player,
                "action": action,
                "action_label": game.action_to_string(state, action),
                "legal_actions": legal_actions,
                "mcts_visits": raw_legal_visits,
                "q_values": q_values,
                "value": float(search_result.root_value),
            }
        )
        state = game.next_state_unchecked(state, action)
        if frame_encoder:
            positions.append(frame_encoder(game, state))
        move_index += 1

    truncated = not game.is_terminal(state)
    value_for_player_zero = 0.0 if truncated else float(game.terminal_value(state, 0))
    winner: int | None = None
    if value_for_player_zero > 0.0:
        winner = 0
    elif value_for_player_zero < 0.0:
        winner = 1

    return {
        "game_index": int(game_index),
        "game_seed": game_seed,
        **({"sampled_turns": len(sampled_turns)} if adaptive else {}),
        **({"positions": positions} if positions else {}),
        "game": game.name,
        "move_count": move_index,
        "turn_count": len({int(turn["real_turn_index"]) for turn in turns}),
        "truncated": bool(truncated),
        "winner": winner,
        "value_for_player_zero": value_for_player_zero,
        "turns": turns,
    }


def generate_bushnell_games(
    *,
    game_factory: Callable[[], Game[Any]],
    evaluator: Any,
    mcts_config: MCTSConfig,
    settings: BushnellRunSettings,
    mcts_factory: MCTSFactory = MCTS,
    progress_callback: ProgressCallback | None = None,
    game_callback: GameCallback | None = None,
) -> list[dict[str, Any]]:
    """Generate a batch of Bushnell self-play records."""
    game_count = max(0, int(settings.games))
    opening_moves = (
        _default_opening_moves(game_factory(), mcts_config.temperature_drop_move)
        if settings.opening_moves is None and game_count
        else _non_negative_int(settings.opening_moves, 0)
    )
    max_moves = _positive_int(settings.max_moves, 256)
    worker_count = max(1, min(int(settings.workers), max(1, game_count)))
    progress_interval = max(1, int(settings.progress_interval))
    started = time.perf_counter()
    games: list[dict[str, Any]] = []

    def run_one(game_index: int) -> dict[str, Any]:
        return play_bushnell_game(
            game=game_factory(),
            evaluator=evaluator,
            mcts_config=mcts_config,
            settings=BushnellGameSettings(
                opening_moves=opening_moves,
                max_moves=max_moves,
                seed=settings.seed,
            ),
            game_index=game_index,
            mcts_factory=mcts_factory,
        )

    records: Iterable[dict[str, Any]]
    if worker_count <= 1:
        records = (run_one(game_index) for game_index in range(game_count))
    else:
        executor = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="bushnell")
        records = executor.map(run_one, range(game_count))

    try:
        for record in records:
            games.append(record)
            if game_callback is not None:
                game_callback(record)
            completed = len(games)
            if progress_callback is not None and (
                completed % progress_interval == 0 or completed == game_count
            ):
                progress_callback(
                    progress_payload(
                        games,
                        elapsed_seconds=time.perf_counter() - started,
                        decisive_threshold=settings.decisive_threshold,
                    )
                )
    finally:
        if worker_count > 1:
            executor.shutdown(wait=True)

    return games


def progress_payload(
    games: list[Mapping[str, Any]],
    *,
    elapsed_seconds: float,
    decisive_threshold: float = DECISIVE_THRESHOLD,
) -> dict[str, float]:
    summary = aggregate_metrics(games, decisive_threshold=decisive_threshold)
    avg_length = float(np.mean([bushnell_game_length(game) for game in games])) if games else 0.0
    return {
        "games_completed": float(len(games)),
        "elapsed_seconds": float(elapsed_seconds),
        "Average_Game_Length": avg_length,
        **summary,
    }


def write_games_jsonl(games: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for game in games:
            handle.write(json.dumps(game, sort_keys=True) + "\n")


def append_game_jsonl(game: Mapping[str, Any], handle: Any) -> None:
    handle.write(json.dumps(game, sort_keys=True) + "\n")
    handle.flush()


def run_bushnell_checkpoint_evaluation(
    *,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    settings: BushnellRunSettings,
    device: str = "auto",
    game: str | None = None,
    simulations: int | None = None,
    c_puct: float | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Load a checkpoint, generate games, stream JSONL, and write metric summary JSON."""
    bundle = load_bushnell_checkpoint(
        checkpoint_path,
        device=device,
        game=game,
        simulations=simulations,
        c_puct=c_puct,
        opening_moves=settings.opening_moves,
        max_moves=settings.max_moves,
    )
    run_settings = replace(
        settings,
        opening_moves=bundle.opening_moves,
        max_moves=bundle.max_moves,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    games_path = output_path / "games.jsonl"
    summary_path = output_path / "summary.json"

    worker_count = max(1, min(int(run_settings.workers), max(1, int(run_settings.games))))
    if worker_count <= 1 or bundle.device.type == "cpu":
        evaluator = TorchPolicyValueEvaluator(bundle.game, bundle.model, bundle.device)
    else:
        evaluator = BatchedPolicyValueEvaluator(
            bundle.game,
            bundle.model,
            bundle.device,
            max_batch_size=default_batched_evaluator_batch_size(worker_count),
            max_wait_ms=default_batched_evaluator_wait_ms(bundle.device),
        )

    try:
        with games_path.open("w", encoding="utf-8") as handle:
            games = generate_bushnell_games(
                game_factory=lambda: configured_game(bundle.config),
                evaluator=evaluator,
                mcts_config=bundle.mcts_config,
                settings=run_settings,
                progress_callback=progress_callback,
                game_callback=lambda game_record: append_game_jsonl(game_record, handle),
            )
    finally:
        evaluator.close()

    summary = aggregate_metrics(games, decisive_threshold=run_settings.decisive_threshold)
    payload: dict[str, Any] = {
        **summary,
        "games": len(games),
        "average_game_length": (
            float(np.mean([bushnell_game_length(game) for game in games])) if games else 0.0
        ),
        "checkpoint_path": str(Path(checkpoint_path)),
        "games_path": str(games_path),
        "summary_path": str(summary_path),
        "opening_moves": int(run_settings.opening_moves or 0),
        "max_moves": int(run_settings.max_moves or 0),
        "mcts_simulations": int(bundle.mcts_config.simulations),
    }
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
