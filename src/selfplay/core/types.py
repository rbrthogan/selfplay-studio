from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Outcome:
    winner: int | None
    is_draw: bool

    def value_for(self, player: int) -> float:
        if self.is_draw or self.winner is None:
            return 0.0
        return 1.0 if self.winner == player else -1.0


@dataclass(slots=True)
class MoveStatistics:
    move_index: int
    player: int
    action: int
    action_label: str
    root_value: float
    policy_entropy: float
    visit_count: int
    root_visit_distribution: list[tuple[int, float]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TrainingExample:
    state_tensor: np.ndarray
    policy_target: np.ndarray
    value_target: float
    player: int
    action_mask: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
