from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import exp, isfinite, sqrt
from typing import Generic, TypeVar

import numpy as np

from selfplay.config.schema import MCTSConfig
from selfplay.core.game import Game

StateT = TypeVar("StateT")
Evaluator = Callable[[StateT, Sequence[int] | None], tuple[np.ndarray, float]]


def _compatible_priors():
    # Keep NumPy for all large branches and when the system's scalar math
    # library and NumPy's vectorized exponential use different rounding.
    try:
        from selfplay.search._puct import branch_softmax
    except ImportError:
        return None
    samples = ((np.arange(128, dtype=np.float32) * 47) % 127 - 63) / 9
    for n in (17, 25, 32, 36, 63, 82, 128):
        logits = samples[:n].astype(np.float64)
        weights = np.exp(logits - logits.max())
        if branch_softmax(logits.tolist()) != (weights / weights.sum()).tolist():
            return None
    return branch_softmax


_branch_softmax = _compatible_priors()


@dataclass(slots=True)
class SearchEdge:
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    child: SearchNode[StateT] | None = None

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


@dataclass(slots=True)
class SearchNode(Generic[StateT]):
    state: StateT
    player: int
    network_value: float = 0.0
    total_visits: int = 0
    edges: dict[int, SearchEdge] = field(default_factory=dict)
    # Batched inference can postpone materializing the legal edges of internal
    # nodes until they are visited again. Most leaves are never revisited.
    pending_policy: np.ndarray | None = None

    @property
    def expanded(self) -> bool:
        return bool(self.edges) or self.pending_policy is not None


@dataclass(slots=True)
class SearchResult:
    action: int
    improved_policy: np.ndarray
    visit_distribution: np.ndarray
    visit_counts: np.ndarray
    legal_actions: tuple[int, ...]
    root_value: float
    action_values: dict[int, float]

    @property
    def policy_entropy(self) -> float:
        nonzero = self.improved_policy[self.improved_policy > 0]
        if nonzero.size == 0:
            return 0.0
        return float(-(nonzero * np.log(nonzero)).sum())

    def top_actions(self, limit: int = 8) -> list[tuple[int, float]]:
        ranked = np.argsort(self.visit_distribution)[::-1]
        results: list[tuple[int, float]] = []
        for action in ranked:
            probability = float(self.visit_distribution[action])
            if probability <= 0:
                continue
            results.append((int(action), probability))
            if len(results) >= limit:
                break
        return results


class MCTS(Generic[StateT]):
    def __init__(
        self,
        game: Game[StateT],
        evaluator: Evaluator[StateT],
        config: MCTSConfig,
        rng: np.random.Generator,
    ) -> None:
        self.game = game
        self.evaluator = evaluator
        self.config = config
        self.rng = rng
        self._action_indices = np.arange(self.game.action_size)
        try:
            self._evaluator_supports_legal_actions = (
                len(inspect.signature(evaluator).parameters) > 1
            )
        except (TypeError, ValueError):
            self._evaluator_supports_legal_actions = True

    def search(
        self,
        state: StateT,
        temperature: float = 1.0,
        add_exploration_noise: bool = False,
    ) -> SearchResult:
        root = SearchNode(state=state, player=self.game.current_player(state))
        for simulation in range(self.config.simulations):
            leaf, path = self._descend(root)
            if self.game.is_terminal(leaf.state):
                value = self.game.terminal_value(leaf.state, leaf.player)
            else:
                value = self._expand_node(
                    leaf, add_noise=(simulation == 0 and add_exploration_noise)
                )
            self._backup(path, value)

        if not root.expanded:
            self._expand_node(root, add_noise=add_exploration_noise)

        return self._result(root, temperature)

    def _result(self, root: SearchNode[StateT], temperature: float) -> SearchResult:
        visit_counts = np.zeros(self.game.action_size, dtype=np.float32)
        action_values: dict[int, float] = {}
        legal_actions = tuple(root.edges)
        for action, edge in root.edges.items():
            visit_counts[action] = float(edge.visit_count)
            action_values[action] = edge.q_value
        total_visits = visit_counts.sum()
        if total_visits <= 0:
            visit_distribution = np.zeros(self.game.action_size, dtype=np.float32)
            for action, edge in root.edges.items():
                visit_distribution[action] = edge.prior
            improved_policy = self._temperature_from_distribution(visit_distribution, temperature)
        else:
            visit_distribution = visit_counts / total_visits
            improved_policy = self._temperature_transform(visit_counts, temperature)
        action = int(self.rng.choice(self._action_indices, p=improved_policy))
        root_value = (
            float(sum(edge.value_sum for edge in root.edges.values()) / total_visits)
            if total_visits > 0
            else root.network_value
        )
        return SearchResult(
            action=action,
            improved_policy=improved_policy,
            visit_distribution=visit_distribution,
            visit_counts=visit_counts,
            legal_actions=legal_actions,
            root_value=root_value,
            action_values=action_values,
        )

    def _descend(self, node: SearchNode[StateT]) -> tuple[SearchNode[StateT], list]:
        path = []
        while node.expanded:
            if node.pending_policy is not None:
                actions = self.game.legal_actions(node.state)
                indices = self.game.canonicalize_actions(node.state, actions)
                logits = node.pending_policy[indices]
                node.pending_policy = None
                self._set_priors(node, actions, logits, node.network_value, False)
            action, edge = self._select_edge(node)
            if edge.child is None:
                state = self.game.next_state_unchecked(node.state, action)
                edge.child = SearchNode(state=state, player=self.game.current_player(state))
            path.append((node, edge))
            node = edge.child
        return node, path

    @staticmethod
    def _backup(path: list, value: float) -> None:
        for node, edge in reversed(path):
            if edge.child.player != node.player:
                value = -value
            edge.visit_count += 1
            edge.value_sum += value
            node.total_visits += 1

    def _expand_node(self, node: SearchNode[StateT], add_noise: bool) -> float:
        legal_actions = self.game.legal_actions(node.state)
        if self._evaluator_supports_legal_actions:
            legal_logits, value = self.evaluator(node.state, legal_actions)
        else:
            logits, value = self.evaluator(node.state)
            legal_logits = np.asarray(
                [logits[action] for action in legal_actions],
                dtype=np.float32,
            )
        return self._set_priors(node, legal_actions, legal_logits, value, add_noise)

    def _set_priors(
        self,
        node: SearchNode[StateT],
        legal_actions: Sequence[int],
        legal_logits: np.ndarray,
        value: float,
        add_noise: bool,
    ) -> float:
        priors = self._softmax_legal_logits(legal_actions, legal_logits)
        node.network_value = value
        node.edges = {
            action: SearchEdge(prior=prior)
            for action, prior in zip(legal_actions, priors, strict=True)
        }
        if add_noise and legal_actions:
            self._apply_root_noise(node)
        return value

    def _apply_root_noise(self, node: SearchNode[StateT]) -> None:
        legal_actions = list(node.edges)
        if not legal_actions:
            return
        noise = self.rng.dirichlet([self.config.dirichlet_alpha] * len(legal_actions))
        for action, sample in zip(legal_actions, noise, strict=False):
            edge = node.edges[action]
            edge.prior = (
                1.0 - self.config.dirichlet_epsilon
            ) * edge.prior + self.config.dirichlet_epsilon * float(sample)

    def _select_edge(self, node: SearchNode[StateT]) -> tuple[int, SearchEdge]:
        best_action = -1
        best_score = float("-inf")
        scale = sqrt(max(1, node.total_visits))
        c_puct = self.config.c_puct
        for action, edge in node.edges.items():
            visits = edge.visit_count
            exploration = c_puct * edge.prior * scale / (1 + visits)
            score = (edge.value_sum / visits if visits else 0.0) + exploration
            if score > best_score:
                best_action = action
                best_score = score
        return best_action, node.edges[best_action]

    @staticmethod
    def _softmax_legal_logits(
        legal_actions: Sequence[int],
        legal_logits: np.ndarray,
    ) -> list[float]:
        # Return probabilities in legal-action order. The caller constructs
        # the edges once, without an intermediate action-to-prior dictionary.
        count = len(legal_actions)
        if not count:
            return []
        if count <= 16:
            values = legal_logits.tolist()
            if not all(map(isfinite, values)):
                return [1.0 / count] * count
            highest = max(values)
            weights = [exp(v - highest) for v in values]
            total = sum(weights)
            return [w / total for w in weights]
        if _branch_softmax and count <= 128 and legal_logits.dtype == np.float32:
            return _branch_softmax(legal_logits.tolist())
        if not np.isfinite(legal_logits).all():
            return [1.0 / count] * count
        shifted = legal_logits.astype(np.float64, copy=False) - float(np.max(legal_logits))
        weights = np.exp(shifted)
        return (weights / weights.sum()).tolist()

    def _masked_softmax(self, logits: np.ndarray, legal_actions: Sequence[int]) -> np.ndarray:
        policy = np.zeros(self.game.action_size, dtype=np.float32)
        if not legal_actions:
            return policy
        legal_logits = np.asarray([logits[action] for action in legal_actions], dtype=np.float64)
        if not np.isfinite(legal_logits).all():
            policy[legal_actions] = 1.0 / len(legal_actions)
            return policy
        shifted = legal_logits - legal_logits.max()
        exp_values = np.exp(shifted)
        total = exp_values.sum()
        if not np.isfinite(total) or total <= 0:
            policy[legal_actions] = 1.0 / len(legal_actions)
            return policy
        policy[legal_actions] = (exp_values / total).astype(np.float32)
        return policy

    def _temperature_transform(self, visit_counts: np.ndarray, temperature: float) -> np.ndarray:
        policy = np.zeros_like(visit_counts, dtype=np.float32)
        if visit_counts.sum() <= 0:
            policy[int(np.argmax(visit_counts))] = 1.0
            return policy
        if temperature <= 1e-6:
            action = int(np.argmax(visit_counts))
            policy[action] = 1.0
            return policy
        scaled = np.power(
            visit_counts,
            1.0 / temperature,
            where=visit_counts > 0,
            out=np.zeros_like(visit_counts),
        )
        total = scaled.sum()
        if total <= 0:
            action = int(np.argmax(visit_counts))
            policy[action] = 1.0
            return policy
        return (scaled / total).astype(np.float32)

    def _temperature_from_distribution(
        self,
        distribution: np.ndarray,
        temperature: float,
    ) -> np.ndarray:
        policy = np.zeros_like(distribution, dtype=np.float32)
        total = distribution.sum()
        if total <= 0:
            policy[int(np.argmax(distribution))] = 1.0
            return policy
        if temperature <= 1e-6:
            policy[int(np.argmax(distribution))] = 1.0
            return policy
        scaled = np.power(
            distribution,
            1.0 / temperature,
            where=distribution > 0,
            out=np.zeros_like(distribution),
        )
        scaled_total = scaled.sum()
        if scaled_total <= 0:
            policy[int(np.argmax(distribution))] = 1.0
            return policy
        return (scaled / scaled_total).astype(np.float32)
