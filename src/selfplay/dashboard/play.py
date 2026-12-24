from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from selfplay.config import ExperimentConfig, load_experiment_config_from_mapping
from selfplay.dashboard.repository import RunRepository
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork, TorchPolicyValueEvaluator, load_model_state_dict
from selfplay.search import MCTS, SearchResult
from selfplay.utils.device import resolve_torch_device

_ITERATION_PATTERN = re.compile(r"(?:^|_)iter_(\d+)", re.IGNORECASE)


@dataclass(slots=True)
class LoadedCheckpoint:
    relative_path: str
    file_name: str
    iteration: int | None
    config: ExperimentConfig
    game: Any
    evaluator: TorchPolicyValueEvaluator[Any]


@dataclass(slots=True)
class SessionMove:
    move_index: int
    player: int
    source: str
    action: int
    action_label: str
    root_value: float | None = None
    top_actions: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PlaySession:
    session_id: str
    run_id: str
    checkpoint_relative_path: str
    checkpoint_file: str
    checkpoint_iteration: int | None
    checkpoint_label: str
    human_player: int
    ai_player: int
    config: ExperimentConfig
    game: Any
    evaluator: TorchPolicyValueEvaluator[Any]
    rng: np.random.Generator
    initial_state: Any
    state: Any
    max_moves: int
    move_history: list[SessionMove] = field(default_factory=list)
    winner: int | None = None
    truncated: bool = False


class DashboardPlayService:
    def __init__(self, repository: RunRepository) -> None:
        self.repository = repository
        self._checkpoint_cache: dict[Path, LoadedCheckpoint] = {}
        self._sessions: dict[str, PlaySession] = {}

    def create_session(
        self,
        run_id: str,
        checkpoint_ref: str,
        human_player: str | None,
    ) -> dict[str, Any]:
        loaded = self._load_checkpoint(run_id, checkpoint_ref)
        return self._create_session_from_loaded(
            loaded,
            human_player,
            run_id=run_id,
            checkpoint_relative_path=loaded.relative_path,
            checkpoint_label=self._checkpoint_label(loaded.file_name, loaded.iteration),
        )

    def create_session_from_checkpoint_path(
        self,
        checkpoint_path: Path,
        human_player: str | None,
        *,
        run_id: str,
        checkpoint_relative_path: str,
        checkpoint_label: str | None = None,
    ) -> dict[str, Any]:
        loaded = self._load_checkpoint_path(checkpoint_path.resolve())
        return self._create_session_from_loaded(
            loaded,
            human_player,
            run_id=run_id,
            checkpoint_relative_path=checkpoint_relative_path,
            checkpoint_label=checkpoint_label
            or self._checkpoint_label(loaded.file_name, loaded.iteration),
        )

    def _create_session_from_loaded(
        self,
        loaded: LoadedCheckpoint,
        human_player: str | None,
        *,
        run_id: str,
        checkpoint_relative_path: str,
        checkpoint_label: str,
    ) -> dict[str, Any]:
        human_index = self._resolve_human_player(loaded.game, human_player)
        initial_state = loaded.game.initial_state()
        session = PlaySession(
            session_id=uuid4().hex[:12],
            run_id=run_id,
            checkpoint_relative_path=checkpoint_relative_path,
            checkpoint_file=loaded.file_name,
            checkpoint_iteration=loaded.iteration,
            checkpoint_label=checkpoint_label,
            human_player=human_index,
            ai_player=1 - human_index,
            config=loaded.config,
            game=loaded.game,
            evaluator=loaded.evaluator,
            rng=np.random.default_rng(loaded.config.seed),
            initial_state=initial_state,
            state=initial_state,
            max_moves=loaded.config.self_play.max_moves_per_game,
        )
        self._sessions[session.session_id] = session
        self._advance_model_turns(session)
        return self._serialize_session(session, turn_start=0)

    def get_session(self, session_id: str) -> dict[str, Any]:
        session = self._require_session(session_id)
        return self._serialize_session(session, turn_start=len(session.move_history))

    def apply_human_move(self, session_id: str, action: int) -> dict[str, Any]:
        session = self._require_session(session_id)
        if self._session_complete(session):
            raise ValueError("This game is already finished.")
        if session.game.current_player(session.state) != session.human_player:
            raise ValueError("It is not the human player's turn.")
        turn_start = len(session.move_history)
        self._apply_action(session, int(action), source="human")
        self._advance_model_turns(session)
        return self._serialize_session(session, turn_start=turn_start)

    def reset_session(self, session_id: str) -> dict[str, Any]:
        session = self._require_session(session_id)
        session.state = session.initial_state
        session.move_history.clear()
        session.winner = None
        session.truncated = False
        self._advance_model_turns(session)
        return self._serialize_session(session, turn_start=0)

    def _require_session(self, session_id: str) -> PlaySession:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise FileNotFoundError(f"Unknown play session '{session_id}'") from exc

    def _load_checkpoint(self, run_id: str, checkpoint_ref: str) -> LoadedCheckpoint:
        checkpoint_path = self.repository.resolve_checkpoint_path(run_id, checkpoint_ref)
        run_dir = self.repository._resolve_run_id(run_id)
        return self._load_checkpoint_path(checkpoint_path, run_dir=run_dir)

    def _load_checkpoint_path(
        self,
        checkpoint_path: Path,
        run_dir: Path | None = None,
    ) -> LoadedCheckpoint:
        cached = self._checkpoint_cache.get(checkpoint_path)
        if cached is not None:
            return cached

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config_payload = payload.get("config") or {}
        if not isinstance(config_payload, dict):
            raise ValueError(
                f"Checkpoint '{checkpoint_path.name}' does not contain a config mapping."
            )
        config = load_experiment_config_from_mapping(config_payload)
        game = create_game(config.game)
        device = self._resolve_inference_device(config.training.device)
        model = BoardGameNetwork(
            game.observation_shape,
            game.action_size,
            config.model,
        ).to(device)
        load_model_state_dict(model, payload["model_state_dict"])
        model.eval()

        loaded = LoadedCheckpoint(
            relative_path=(
                str(checkpoint_path.relative_to(run_dir))
                if run_dir is not None and checkpoint_path.is_relative_to(run_dir)
                else checkpoint_path.name
            ),
            file_name=checkpoint_path.name,
            iteration=self._resolve_checkpoint_iteration(checkpoint_path, payload),
            config=config,
            game=game,
            evaluator=TorchPolicyValueEvaluator(game, model, device),
        )
        self._checkpoint_cache[checkpoint_path] = loaded
        return loaded

    def _advance_model_turns(self, session: PlaySession) -> None:
        while not self._session_complete(session):
            if session.game.current_player(session.state) == session.human_player:
                return
            search = MCTS(
                session.game,
                session.evaluator,
                session.config.mcts,
                session.rng,
            ).search(
                session.state,
                temperature=0.0,
                add_exploration_noise=False,
            )
            self._apply_action(session, search.action, source="model", search_result=search)

    def _apply_action(
        self,
        session: PlaySession,
        action: int,
        source: str,
        search_result: SearchResult | None = None,
    ) -> None:
        state = session.state
        player = session.game.current_player(state)
        session.game.validate_action(state, action)
        action_label = session.game.action_to_string(state, action)
        top_actions = []
        if search_result is not None:
            top_actions = [
                {
                    "action": candidate,
                    "label": session.game.action_to_string(state, candidate),
                    "probability": probability,
                }
                for candidate, probability in search_result.top_actions(5)
            ]
        session.state = session.game.next_state(state, action)
        session.move_history.append(
            SessionMove(
                move_index=len(session.move_history),
                player=player,
                source=source,
                action=action,
                action_label=action_label,
                root_value=search_result.root_value if search_result is not None else None,
                top_actions=top_actions,
            )
        )
        self._update_outcome(session)

    def _update_outcome(self, session: PlaySession) -> None:
        if session.game.is_terminal(session.state):
            value_for_player_zero = session.game.terminal_value(session.state, 0)
            if value_for_player_zero > 0:
                session.winner = 0
            elif value_for_player_zero < 0:
                session.winner = 1
            else:
                session.winner = None
            session.truncated = False
            return
        if len(session.move_history) >= session.max_moves:
            session.winner = None
            session.truncated = True
            return
        session.winner = None
        session.truncated = False

    def _serialize_session(
        self,
        session: PlaySession,
        *,
        turn_start: int = 0,
    ) -> dict[str, Any]:
        current_player = session.game.current_player(session.state)
        legal_actions = []
        if not self._session_complete(session):
            legal_actions = [
                {
                    "action": action,
                    "label": session.game.action_to_string(session.state, action),
                }
                for action in session.game.legal_actions(session.state)
            ]
        last_move = session.move_history[-1] if session.move_history else None
        turn_moves = [
            {
                "move_index": move.move_index,
                "player": move.player,
                "side": self._side_name(session.game, move.player),
                "source": move.source,
                "action": move.action,
                "action_label": move.action_label,
                "root_value": move.root_value,
            }
            for move in session.move_history[turn_start:]
        ]
        return {
            "session_id": session.session_id,
            "run_id": session.run_id,
            "game": session.game.name,
            "game_metadata": session.game.metadata(),
            "checkpoint": {
                "file": session.checkpoint_file,
                "relative_path": session.checkpoint_relative_path,
                "iteration": session.checkpoint_iteration,
                "label": session.checkpoint_label,
            },
            "human_player": session.human_player,
            "human_side": self._side_name(session.game, session.human_player),
            "ai_player": session.ai_player,
            "ai_side": self._side_name(session.game, session.ai_player),
            "current_player": current_player,
            "current_side": self._side_name(session.game, current_player),
            "status": self._session_status(session),
            "winner": session.winner,
            "truncated": session.truncated,
            "move_count": len(session.move_history),
            "max_moves": session.max_moves,
            "position": {
                "player": current_player,
                "state": session.game.serialize_state(session.state),
                "rendered": session.game.render(session.state),
                "legal_actions": [entry["label"] for entry in legal_actions],
            },
            "legal_actions": legal_actions,
            "last_move": None
            if last_move is None
            else {
                "move_index": last_move.move_index,
                "player": last_move.player,
                "side": self._side_name(session.game, last_move.player),
                "source": last_move.source,
                "action": last_move.action,
                "action_label": last_move.action_label,
                "root_value": last_move.root_value,
                "top_actions": last_move.top_actions,
            },
            "turn_moves": turn_moves,
        }

    def _session_complete(self, session: PlaySession) -> bool:
        return session.truncated or session.game.is_terminal(session.state)

    def _session_status(self, session: PlaySession) -> str:
        if session.truncated:
            return "truncated"
        if session.game.is_terminal(session.state):
            if session.winner == 0:
                return "player_0_win"
            if session.winner == 1:
                return "player_1_win"
            return "draw"
        if session.game.current_player(session.state) == session.human_player:
            return "human_turn"
        return "model_turn"

    def _resolve_human_player(self, game: Any, human_player: str | None) -> int:
        if human_player is None or not human_player.strip():
            return int(game.default_human_player)
        generic_player = self._resolve_generic_display_player(human_player)
        if generic_player is not None:
            return generic_player
        return int(game.parse_player(human_player))

    @staticmethod
    def _resolve_generic_display_player(human_player: str) -> int | None:
        normalized = " ".join(human_player.strip().lower().split())
        if normalized == "player 1":
            return 0
        if normalized == "player 2":
            return 1
        return None

    def _checkpoint_label(self, file_name: str, iteration: int | None) -> str:
        if file_name == "bootstrap.pt":
            return "Bootstrap"
        if iteration is not None:
            return f"Iteration {iteration:03d}"
        return file_name

    def _resolve_checkpoint_iteration(self, path: Path, payload: dict[str, Any]) -> int | None:
        iteration = payload.get("iteration")
        if isinstance(iteration, int):
            return iteration
        if isinstance(iteration, float) and iteration.is_integer():
            return int(iteration)
        if path.name == "bootstrap.pt":
            return 0
        match = _ITERATION_PATTERN.search(path.stem)
        return int(match.group(1)) if match else None

    def _resolve_inference_device(self, requested: str) -> torch.device:
        if requested == "auto":
            return resolve_torch_device("auto")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        if requested == "mps" and not torch.backends.mps.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def _side_name(self, game: Any, player: int) -> str:
        return game.player_name(player)
