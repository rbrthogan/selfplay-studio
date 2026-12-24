from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any, Generic, TypeVar

import numpy as np

StateT = TypeVar("StateT")


class Game(ABC, Generic[StateT]):
    """Abstract interface for two-player, zero-sum, turn-based games.

    The interface is intentionally narrow so new games can drop into the same self-play, search,
    training, replay, and human-vs-model workflows without changing the core pipeline.
    """

    name: str

    @property
    def player_names(self) -> tuple[str, str]:
        """Return stable display names for player 0 and player 1."""
        return ("player 1", "player 2")

    @property
    def default_human_player(self) -> int:
        """Return the default side a human should control in interactive play."""
        return 1

    @property
    def replay_renderer(self) -> str:
        """Return the dashboard replay renderer identifier for this game."""
        return self.name

    @property
    @abstractmethod
    def action_size(self) -> int:
        """Return the size of the fixed policy vector for this game."""

    @property
    def max_legal_actions(self) -> int:
        """Upper bound on simultaneous legal moves for sizing sparse search data.

        Games with sparse policy vectors may provide a tighter proven bound.
        This estimate never selects, masks or truncates any move.
        """
        return self.action_size

    @property
    @abstractmethod
    def observation_shape(self) -> tuple[int, ...]:
        """Return the tensor shape emitted by :meth:`encode_state`."""

    @abstractmethod
    def initial_state(self) -> StateT:
        """Return the initial game state."""

    def seeded_initial_state(self, seed: int) -> StateT:
        """Create a starting position independent of actor and batch scheduling."""
        del seed
        return self.initial_state()

    @abstractmethod
    def current_player(self, state: StateT) -> int:
        """Return the active player index, always 0 or 1."""

    def bushnell_turn_index(self, state: StateT, move_index: int) -> int:
        """Return the real player-turn index for a factored decision state."""
        del state
        return int(move_index)

    @abstractmethod
    def legal_actions(self, state: StateT) -> Sequence[int]:
        """Return the legal action ids for the current player."""

    @abstractmethod
    def next_state(self, state: StateT, action: int) -> StateT:
        """Apply an action and return the resulting immutable state."""

    def next_state_unchecked(self, state: StateT, action: int) -> StateT:
        """Apply a known-legal action without repeating public validation."""
        return self.next_state(state, action)

    @abstractmethod
    def is_terminal(self, state: StateT) -> bool:
        """Return whether the state ends the game."""

    @abstractmethod
    def terminal_value(self, state: StateT, player: int) -> float:
        """Return the terminal payoff from the requested player's perspective."""

    @abstractmethod
    def encode_state(self, state: StateT) -> np.ndarray:
        """Return a canonical float tensor from the current player's perspective."""

    @abstractmethod
    def render(self, state: StateT) -> str:
        """Return a human-readable representation of the state."""

    @abstractmethod
    def action_to_string(self, state: StateT, action: int) -> str:
        """Return a stable, human-readable representation for a legal action."""

    @abstractmethod
    def parse_action(self, state: StateT, action_text: str) -> int:
        """Parse human input into a legal action id."""

    @abstractmethod
    def serialize_state(self, state: StateT) -> dict[str, Any]:
        """Serialize a state for replay logs and checkpoints."""

    @abstractmethod
    def deserialize_state(self, payload: dict[str, Any]) -> StateT:
        """Reconstruct a state emitted by :meth:`serialize_state`."""

    def canonicalize_action(self, state: StateT, action: int) -> int:
        """Map an action into the same canonical frame used by :meth:`encode_state`."""
        del state
        return action

    def decanonicalize_action(self, state: StateT, action: int) -> int:
        """Map a canonical-frame action back into the game's native action ids."""
        del state
        return action

    def canonicalize_actions(self, state: StateT, actions: Sequence[int]) -> np.ndarray:
        """Map a batch of actions into the same canonical frame used by :meth:`encode_state`."""
        if type(self).canonicalize_action is Game.canonicalize_action:
            return np.asarray(actions, dtype=np.intp)
        return np.asarray(
            [self.canonicalize_action(state, action) for action in actions], dtype=np.intp
        )

    def canonicalize_policy(self, state: StateT, vector: np.ndarray) -> np.ndarray:
        """Reorder an action vector into canonical action space."""
        if type(self).canonicalize_action is Game.canonicalize_action:
            return vector.copy()
        canonical = np.zeros_like(vector)
        indices = self.canonicalize_actions(state, range(self.action_size))
        canonical[indices] = vector
        return canonical

    def decanonicalize_policy(self, state: StateT, vector: np.ndarray) -> np.ndarray:
        """Reorder a canonical action vector back into native action space."""
        if type(self).canonicalize_action is Game.canonicalize_action:
            return vector.copy()
        return vector[self.canonicalize_actions(state, range(self.action_size))]

    def legal_action_mask(self, state: StateT) -> np.ndarray:
        mask = np.zeros(self.action_size, dtype=np.float32)
        for action in self.legal_actions(state):
            mask[action] = 1.0
        return mask

    def validate_action(self, state: StateT, action: int) -> None:
        legal = self.legal_actions(state)
        if action not in legal:
            raise ValueError(f"Illegal action {action} for {self.name}: legal={list(legal)}")

    def action_strings(self, state: StateT) -> Iterable[str]:
        for action in self.legal_actions(state):
            yield self.action_to_string(state, action)

    def player_name(self, player: int) -> str:
        if player not in (0, 1):
            raise ValueError(f"Unknown player index {player}")
        return self.player_names[player]

    def parse_player(self, player_text: str) -> int:
        normalized = self._normalize_player_token(player_text)
        try:
            return self.player_aliases()[normalized]
        except KeyError as exc:
            allowed = ", ".join(self.player_names)
            raise ValueError(f"Unknown player '{player_text}'. Available sides: {allowed}") from exc

    def player_aliases(self) -> dict[str, int]:
        aliases = {
            "0": 0,
            "1": 1,
            "p0": 0,
            "p1": 1,
            "player0": 0,
            "player1": 1,
            "playerone": 0,
            "playertwo": 1,
            "first": 0,
            "second": 1,
        }
        for player, name in enumerate(self.player_names):
            aliases[self._normalize_player_token(name)] = player
        return aliases

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "player_names": list(self.player_names),
            "default_human_player": self.default_human_player,
            "default_human_side": self.player_name(self.default_human_player),
            "replay_renderer": self.replay_renderer,
        }

    @staticmethod
    def _normalize_player_token(value: str) -> str:
        return "".join(character for character in value.strip().lower() if character.isalnum())
