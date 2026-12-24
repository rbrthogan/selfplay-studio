"""Interleave independent MCTS games, keeping one pending leaf per tree."""

from __future__ import annotations

import sys
import warnings
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice
from math import prod
from typing import Any, Protocol, TypeVar

import numpy as np
import torch

from selfplay.games.connect4 import Connect4Game
from selfplay.games.othello import OthelloGame
from selfplay.search._ordered import MIN_ACTIVE, OrderedTurn, QueueTiming
from selfplay.search.mcts import MCTS, SearchNode, SearchResult, _branch_softmax
from selfplay.search.metal import MetalPolicy

T = TypeVar("T")


@dataclass(slots=True)
class Move:
    tree: MCTS
    state: Any
    temperature: float
    noise: bool


GameSteps = Generator[Move, SearchResult, T]


def serial(steps: GameSteps[T]) -> T:
    try:
        move = next(steps)
        while True:
            result = move.tree.search(
                move.state, temperature=move.temperature, add_exploration_noise=move.noise
            )
            move = steps.send(result)
    except StopIteration as done:
        return done.value


try:
    from selfplay.search import _puct
except ImportError:
    _puct = None

_expand_logits = getattr(_puct, "expand_logits", None)
_expand_gather = getattr(_puct, "expand_gather", None)
_COMPENSATED_SUM = sys.version_info >= (3, 12)
_TERMINAL = object()
_CACHE_LIMIT = 32 * 1024**2
_ROOT_LIMIT = 16 * 1024**2


def _root_cost(game, root):
    # Detached roots hold an immutable position and actual legal edges. Input
    # planes, policy logits and children are not retained by the root.
    estimate = getattr(game, "_search_state_bytes", None)
    state_bytes = estimate(root.state) if estimate else 8 * prod(game.observation_shape[1:])
    return 1024 + state_bytes + 208 * len(root.edges)


def native_othello_available():
    """Older builds may have PUCT but lack the Othello entry points."""
    return all(hasattr(_puct, name) for name in ("othello_key", "othello_step", "othello_batch"))


class _Othello:
    @staticmethod
    def unpack(keys):
        return np.frombuffer(_puct.othello_batch(keys), np.float32).reshape(len(keys), 6, 8, 8)


_OTHELLO = _Othello()
# A shape means the key already contains FP32 planes. None identifies Connect 4.
_Observation = np.ndarray | tuple[int, ...] | _Othello | None


@lru_cache(maxsize=1)
def _connect4_kernel():
    # The evaluation package imports this module while initializing.
    try:
        from selfplay.evaluation import _connect4
    except ImportError:
        return None
    return _connect4 if hasattr(_connect4, "input_batch") else None


def native_board_kernel(game):
    """Only specialize exact built-ins. Subclasses can change any rule or plane."""
    if _puct is not None:
        if type(game) is Connect4Game:
            return _connect4_kernel()
        if type(game) is OthelloGame and native_othello_available():
            return _OTHELLO
    return None


_COLUMNS = tuple(
    np.asarray([i for i in range(7) if mask & (1 << i)], dtype=np.intp) for mask in range(128)
)


class _NativePath:
    """Own states and network outputs in Python. Native PUCT sees just priors and values."""

    __slots__ = (
        "actions",
        "engine",
        "flip",
        "gather",
        "kernel",
        "othello",
        "players",
        "states",
        "targets",
    )

    def __init__(self, tree, root, key, kernel):
        self.engine = _puct.create(tree.config.c_puct)
        _puct.expand(self.engine, [e.prior for e in root.edges.values()])
        self.othello = kernel is _OTHELLO
        self.gather = _expand_gather and (
            self.othello or (not kernel and getattr(tree.game, "_search_identity", False))
        )
        self.kernel = kernel
        self.states = [key if self.kernel else root.state]
        self.players, self.targets = [root.player], [None]
        self.actions = [tuple(root.edges)]

    def descend(self, tree):
        game = tree.game
        handle = self.engine
        selected = _puct.choose(handle)
        if type(selected) is int:
            # The first visit gets a value. Only a second visit needs priors.
            policy = self.targets[selected]
            self.targets[selected] = None
            if self.kernel:
                legal = self.actions[selected]
            else:
                source = self.states[selected]
                legal = self.actions[selected] = game.legal_actions(source)
            if self.gather and policy.dtype == np.float32 and (_branch_softmax or len(legal) <= 16):
                # These IDs already index the policy. Gather in the engine's exact order.
                _expand_gather(handle, policy.tobytes(), legal, _COMPENSATED_SUM)
            else:
                if self.othello:
                    logits = policy[list(legal)]
                elif self.kernel:
                    logits = policy if len(legal) == 7 else policy[legal]
                else:
                    logits = policy[game.canonicalize_actions(source, legal)]
                if _expand_logits and len(legal) <= 16:
                    _expand_logits(handle, logits.tolist(), _COMPENSATED_SUM)
                else:
                    _puct.expand(handle, tree._softmax_legal_logits(legal, logits))
            selected = _puct.choose(handle)
        if selected is None:  # The same terminal outcome has been backed up again.
            return _TERMINAL
        parent, index = selected
        source, action = self.states[parent], self.actions[parent][index]
        if self.kernel:
            self.flip = True
            step = _puct.othello_step if self.othello else self.kernel.input_step
            child = step(source, action)
            if type(child) is int:
                _puct.update(handle, child, True, True)
                return _TERMINAL
            state, actions = child
            self.actions.append(actions if self.othello else _COLUMNS[actions])
        else:
            state = game.next_state_unchecked(source, action)
            player = game.current_player(state)
            self.flip = self.players[parent] != player
            if game.is_terminal(state):
                _puct.update(handle, game.terminal_value(state, player), self.flip, True)
                return _TERMINAL
            self.players.append(player)
            self.actions.append(None)
        self.states.append(state)
        return state

    def backup(self, policy, value):
        self.targets.append(policy)
        _puct.update(self.engine, value, self.flip, False)

    def finish(self, root):
        stats = _puct.stats(self.engine)
        for edge, (visits, value) in zip(root.edges.values(), stats, strict=True):
            edge.visit_count, edge.value_sum = visits, value
            root.total_visits += visits


class _Upload:
    """A fixed-size host/device pair for one accelerator and one frozen policy."""

    def __init__(self, device: torch.device, width: int, shape: tuple[int, ...]):
        shape = (width, *shape)
        self.non_blocking = True
        if device.type == "cuda":
            # Use the selected CUDA/ROCm card for pinned allocation too. A
            # process can have enough GPU memory but a restricted host lock limit.
            with torch.cuda.device(device):
                try:
                    self.host = torch.zeros(shape, dtype=torch.float32, pin_memory=True)
                except RuntimeError:
                    warnings.warn(
                        "Could not allocate pinned host memory. Using blocking GPU transfers.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self.host = torch.zeros(shape, dtype=torch.float32)
                    self.non_blocking = False
        else:
            self.host = torch.zeros(shape, dtype=torch.float32)
        self.array = self.host.numpy()
        self.inputs = torch.empty(shape, dtype=torch.float32, device=device)
        self.fixed_width = device.type == "mps"

    def copy(self, observations):
        count = len(observations)
        self.array[:count] = observations
        if self.fixed_width:
            # One Metal graph shape, including the final partial batch.
            self.array[count:].fill(0)
            return self.inputs.copy_(self.host, non_blocking=True)
        return self.inputs[:count].copy_(self.host[:count], non_blocking=self.non_blocking)


class InferenceBatch:
    """One immutable snapshot, with bounded caches. Recreate after training.

    Only identical network inputs share logits. Noise-free evaluation can
    additionally share completed search statistics for *identical game states*.
    Temperature and the final RNG draw remain independent for every game.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, *, width: int = 0):
        self.model = model.eval()
        self.device = device
        if width < 0:
            raise ValueError("A tensor batch width cannot be negative.")
        self.width = width
        self.cache: dict[bytes, tuple[np.ndarray, float]] = {}
        self.preserve_sample = False
        self._evicted: dict[bytes, tuple[np.ndarray, float]] = {}
        self.roots: OrderedDict[tuple, SearchNode] = OrderedDict()
        self.calls = self.positions = self.unique = self.reused = self.searches = 0
        # Calls count logical actor batches, including any served in two parts.
        self.split_calls = 0
        self.ordered = False
        self._root_bytes = 0
        self._preview_lease = None
        self.adaptive = False
        self._upload: _Upload | None = None
        self._metal: MetalPolicy | None = None

    def _evict_cache(self):
        # A check may run just after a full eviction. Keep one small fallback
        # outside search. Copy rows so they cannot pin entire output batches.
        if self.preserve_sample and not self._evicted:
            self._evicted = {
                k: (scores.copy(), value) for k, (scores, value) in islice(self.cache.items(), 64)
            }
        self.cache.clear()

    def cache_for_check(self):
        """Keep live results, counting a recomputed input only once."""
        if len(self.cache) < len(self._evicted):
            return self._evicted | self.cache
        return self.cache

    @staticmethod
    def _arrays(missing):
        count = len(missing)
        # Native leaves keep only their compact keys until the
        # accelerator batch is final. Expand them in exactly the cache order.
        first = next(iter(missing.values()))
        if first is None and all(obs is None for obs in missing.values()):
            packed = _connect4_kernel().input_batch(tuple(missing))
            arrays = np.frombuffer(packed, np.float32).reshape(count, 5, 6, 7)
        elif first is _OTHELLO and all(obs is _OTHELLO for obs in missing.values()):
            arrays = _OTHELLO.unpack(tuple(missing))
        elif isinstance(first, tuple) and all(
            isinstance(obs, tuple) and obs == first for obs in missing.values()
        ):
            # One writable host array, in the same insertion order as the cache.
            packed = bytearray().join(missing)
            arrays = np.frombuffer(packed, np.float32).reshape(count, *first)
        else:
            # Custom games may share a compatible network with other adapters.
            arrays = []
            for key, obs in missing.items():
                if obs is None:
                    packed = _connect4_kernel().input_planes(key)
                    obs = np.frombuffer(packed, np.float32).reshape(5, 6, 7)
                elif obs is _OTHELLO:
                    obs = _OTHELLO.unpack((key,))[0]
                elif isinstance(obs, tuple):
                    obs = np.frombuffer(key, np.float32).reshape(obs)
                arrays.append(obs)
        return arrays

    def _infer(self, missing: dict[bytes, _Observation]):
        if not missing:
            return
        # A wide evaluation frontier can collapse to very few distinct inputs.
        # Bound actual accelerator tensors independently of the number of games.
        if self.width and len(missing) > self.width:
            items = iter(missing.items())
            while part := dict(islice(items, self.width)):
                self._infer(part)
            return
        count = len(missing)
        arrays = self._arrays(missing)
        if self.device.type == "mps" and self.calls == 0:
            if self.adaptive:
                self._metal = MetalPolicy.prepare(
                    self.model, self.width, arrays[0].shape, adaptive=True
                )
            elif self.ordered:
                self._metal = MetalPolicy.prepare(
                    self.model, self.width, arrays[0].shape, ordered=True, observations=arrays
                )
            elif self._preview_lease is None:
                self._metal = MetalPolicy.prepare(
                    self.model, self.width, arrays[0].shape, observations=arrays
                )
            else:
                self._metal = MetalPolicy.prepare(
                    self.model, self.width, arrays[0].shape, lease=self._preview_lease
                )
        rows, scores = self._predict(arrays, count)
        self.calls += 1
        self.unique += count
        for key, row, value in zip(missing, rows, scores, strict=True):
            self.cache[key] = (row, value)

    @property
    def backend(self):
        if getattr(self._metal, "hybrid", False):
            return "Metal hybrid FP32"
        if getattr(self._metal, "winograd", False):
            return "Metal Winograd FP32"
        if getattr(self._metal, "fp16", False):
            return "Metal FP16"
        return "MPSGraph" if self._metal is not None else "PyTorch"

    def _predict(self, arrays, count):
        if self._metal is not None:
            try:
                heads = self._metal.predict(arrays)
                return heads[:, :-1], heads[:, -1].tolist()
            except RuntimeError:
                self._metal = None
                warnings.warn(
                    "Metal graph failed. Continuing with PyTorch on the GPU.", stacklevel=2
                )
        if self.width and self.device.type in ("mps", "cuda"):
            if self._upload is None:
                self._upload = _Upload(self.device, self.width, arrays[0].shape)
            # The blocking readback below completes this copy before the
            # next batch can overwrite either buffer. No outputs alias them.
            inputs = self._upload.copy(arrays)
        else:
            packed = arrays if isinstance(arrays, np.ndarray) else np.stack(arrays)
            inputs = torch.from_numpy(packed).to(self.device)
        logits, values = self.model(inputs)
        if self.device.type == "cpu":
            return logits.numpy(), values.tolist()
        # One synchronizing copy per batch for both heads.
        heads = torch.cat((logits, values[:, None]), dim=1)[:count].cpu().numpy()
        return heads[:, :-1], heads[:, -1].tolist()

    def _tree(self, move: Move):
        """One sequential search. Suspend only when an unknown leaf needs the network."""
        tree = move.tree
        root = SearchNode(move.state, tree.game.current_player(move.state))
        simulations = tree.config.simulations
        native = None
        kernel = native_board_kernel(tree.game) if simulations > 1 else None
        # A native kernel uses its own compact key to advance the tree.
        encode_bytes = None if kernel else getattr(tree.game, "_search_input_bytes", None)
        shape = tree.game.observation_shape if encode_bytes else None
        for simulation in range(max(1, simulations)):
            if native is not None:
                leaf, path = None, native
                state = native.descend(tree)
                if state is _TERMINAL:
                    continue
            else:
                leaf, path = tree._descend(root)
                state = leaf.state
                if tree.game.is_terminal(state):
                    tree._backup(path, tree.game.terminal_value(state, leaf.player))
                    continue
            if kernel is _OTHELLO:
                key = (
                    state if native else _puct.othello_key(tree.game.encode_state(state).tobytes())
                )
                obs = _OTHELLO
            elif kernel:
                # Connect 4 returns compact keys from the first descent onwards.
                key = state if native else kernel.input_key(tree.game.encode_state(state).tobytes())
                obs = None
            elif encode_bytes:
                key, obs = encode_bytes(state), shape
            else:
                obs = np.ascontiguousarray(tree.game.encode_state(state), dtype=np.float32)
                key = obs.tobytes()
            self.positions += 1
            pair = self.cache.get(key)
            if pair is None:
                pair = yield key, obs
            policy, value = pair
            if leaf is None:
                path.backup(policy, value)
                continue
            if simulation == 0:
                legal = tree.game.legal_actions(leaf.state)
                indices = tree.game.canonicalize_actions(leaf.state, legal)
                tree._set_priors(leaf, legal, policy[indices], value, move.noise)
                if _puct and simulations > 1 and root.edges:
                    native = _NativePath(tree, root, key, kernel)
            else:
                leaf.network_value = value
                leaf.pending_policy = policy
            tree._backup(path, value)
        if native is not None:
            native.finish(root)
        if not move.noise:
            for edge in root.edges.values():
                edge.child = None
        return root

    def search(self, moves: list[Move]) -> list[SearchResult]:
        queue = _Frontier(self)
        for i, move in enumerate(moves):
            queue.add(i, move)
        roots = {}
        while len(roots) < len(moves):
            roots.update(queue.advance())
        return [m.tree._result(roots[i], m.temperature) for i, m in enumerate(moves)]


class _Frontier:
    """Fill one snapshot's tensor batch from independent, partially searched trees.

    Each game holds at most one pending leaf. Cache hits, wins and draws cost no
    GPU slots. A finished search frees its slot for that game's next move without
    waiting for unrelated games to finish the same number of simulations.
    """

    def __init__(
        self,
        batch: InferenceBatch,
        *,
        overlap_evaluation: bool = False,
        allow_mixed_budgets: bool = False,
    ):
        self.batch = batch
        self._overlap = overlap_evaluation
        self._allow_mixed_budgets = allow_mixed_budgets
        self.actor_overlap = False
        self.simulations = None
        self.ready = deque()
        self.pending: dict[bytes, list] = {}
        self.missing: dict[bytes, _Observation] = {}
        self.followers: dict[tuple, list[int]] = {}
        self.completed: dict[int, SearchNode] = {}
        self.staged = None
        self._timing = None

    def add(self, i: int, move: Move):
        batch, tree = self.batch, move.tree
        if batch.model.training:
            raise RuntimeError("Create a fresh inference batch after each training update.")
        if self.simulations is None:
            self.simulations = tree.config.simulations
        if not self._allow_mixed_budgets and tree.config.simulations != self.simulations:
            raise ValueError("A batch must share a search budget")
        batch.searches += 1
        key = None
        if move.noise:
            self._overlap = False
        else:
            key = (tree.game, move.state, tree.config.simulations, tree.config.c_puct)
            try:
                root = batch.roots.get(key)
            except TypeError:  # Custom games may expose unhashable state.
                key = root = None
            if root is not None:
                batch.roots.move_to_end(key)
                self.completed[i] = root
                batch.reused += 1
                return
            if key is not None:
                if key in self.followers:
                    self.followers[key].append(i)
                    batch.reused += 1
                    return
                self.followers[key] = []
        self.ready.append(((i, key, batch._tree(move)), None))

    def _finish(self, i, key, root):
        self.completed[i] = root
        if key is None:
            return
        for follower in self.followers.pop(key):
            self.completed[follower] = root
        batch, game = self.batch, key[0]
        cost = _root_cost(game, root)
        if cost > _ROOT_LIMIT:
            return
        batch.roots[key] = root
        batch._root_bytes += cost
        # Keep frequent openings across waves of evaluation games. Each
        # caller still samples the visits with its own RNG.
        while batch._root_bytes > _ROOT_LIMIT:
            old_key, old_root = batch.roots.popitem(last=False)
            batch._root_bytes -= _root_cost(old_key[0], old_root)

    def _gather(self, outstanding=None, *, width=None):
        """Stop at a full batch or the first dependency on a pending reply."""
        if width is None:
            width = self.batch.width
        while self.ready and (not width or len(self.missing) < width):
            task, prediction = self.ready.popleft()
            try:
                key, obs = task[2].send(prediction)
            except StopIteration as done:
                self._finish(task[0], task[1], done.value)
            else:
                if outstanding is not None and key in outstanding:
                    return task, key
                self.pending.setdefault(key, []).append(task)
                self.missing[key] = obs
        return None

    @staticmethod
    def _cache_cost(key, obs, actions):
        # Charge compact Connect 4 keys at the full input size. A change in
        # eviction can change the order in which the caller assigns games.
        input_bytes = 5 * 6 * 7 * 4 if obs is None else len(key)
        return input_bytes + 4 * actions + 256

    def _infer_staged(self, missing):
        # A completion paused the previous gather after its first submission.
        # All new keys were appended after this prefix, even across refills.
        batch = self.batch
        prefix, self.staged = self.staged, None
        batch.cache.update(prefix)
        batch.unique += len(prefix)
        if len(prefix) < len(missing):
            batch._infer(dict(islice(missing.items(), len(prefix), None)))
        else:
            batch.calls += 1

    def _infer_and_gather(self, missing):
        """Advance only ready trees on the actor thread, in their usual order."""
        batch = self.batch
        metal = batch._metal
        actions = getattr(metal, "actions", None)
        key = next(reversed(missing))
        # Never gather against a cache that will be cleared on readback. The
        # verified graph has one fixed output width for the entire snapshot.
        if (
            type(actions) is not int
            or actions <= 0
            or getattr(metal, "during", False) is not None
            or (len(batch.cache) + len(missing)) * self._cache_cost(key, missing[key], actions)
            > _CACHE_LIMIT
        ):
            batch._infer(missing)
            return

        self.missing, self.pending = {}, {}
        blocked = error = None

        def gather():
            nonlocal blocked, error
            try:
                blocked = self._gather(missing)
            except RuntimeError as exc:
                # A rules error must not trigger the Metal-to-PyTorch retry.
                error = exc

        metal.during = gather
        try:
            batch._infer(missing)
        finally:
            metal.during = None
        if error is not None:
            raise error
        if blocked is not None:
            # This would have been an immediate cache hit. Resume this tree
            # before any other ready search, including the new replies.
            task, key = blocked
            self.ready.appendleft((task, batch.cache[key]))

    @torch.inference_mode()
    def advance(self, max_calls: int | None = None) -> dict[int, SearchNode]:
        batch = self.batch
        if max_calls is None:
            return self._advance(None, False)
        limit = batch.calls + max_calls
        metal = getattr(batch, "_metal", None)
        mode = getattr(metal, "queue_mode", "off")
        if (
            mode == "off"
            or batch.width != 32
            or self.actor_overlap
            or metal.during is not None
            or max_calls < 2
        ):
            return self._advance(limit, False)
        if mode == "on":
            return self._advance(limit, True)
        if self._timing is None:
            self._timing = QueueTiming()
        return self._timing.advance(self, limit)

    def _advance(self, limit, split):
        batch = self.batch
        while not self.completed:
            if limit is not None and batch.calls >= limit:
                return {}  # Pending replies stay in ready until the next turn.
            if (
                split
                and not self.staged
                and len(self.ready) + len(self.missing) >= MIN_ACTIVE
                and getattr(batch._metal, "queue_mode", "off") != "off"
            ):
                OrderedTurn(self, _CACHE_LIMIT).advance(limit)
                if self.completed or batch.calls >= limit:
                    break
            self._gather()
            if self.completed:
                break  # Let completed games refill this batch before submitting it.
            missing, pending = self.missing, self.pending
            # Keep the last dispatch synchronous at the actor's stop/publication boundary.
            overlap = (self._overlap and limit is None) or (
                self.actor_overlap and limit is not None and batch.calls + 1 < limit
            )
            if self.staged:
                self._infer_staged(missing)
            elif overlap and self.ready and batch._metal is not None:
                self._infer_and_gather(missing)
            else:
                batch._infer(missing)
            for key, waiters in pending.items():
                pair = batch.cache[key]
                for task in waiters:
                    self.ready.append((task, pair))
            cost = self._cache_cost(key, missing[key], len(pair[0]))
            pending.clear()
            missing.clear()
            # Each outstanding response now owns a reference independent of the cache.
            if len(batch.cache) * cost > _CACHE_LIMIT:
                batch._evict_cache()
            if self.completed:
                # A completion inside the callback must not shorten the gather.
                self._gather()
        result, self.completed = self.completed, {}
        return result


class ActorSearch:
    """One immutable evaluator. A slot can only have one outstanding move."""

    def __init__(self, evaluator, width: int, *, adaptive=False, overlap=False, simulations=None):
        self.evaluator = evaluator
        self.batch = InferenceBatch(evaluator.model, evaluator.device, width=width)
        self.batch.adaptive = adaptive
        self.batch.ordered = width == 32 and not overlap and not adaptive
        self.frontier = _Frontier(self.batch)
        self.frontier.actor_overlap = overlap
        self.simulations = simulations
        self.prefetched = 0
        self.moves: dict[int, Move] = {}
        self._waiting: deque[int] = deque()
        self._tree_limit = getattr(getattr(evaluator, "game", None), "_training_tree_limit", None)

    def add(self, slot: int, move: Move):
        if move.tree.evaluator is not self.evaluator or slot in self.moves:
            raise ValueError("A free slot and its assigned frozen evaluator are required.")
        if self.simulations is not None and move.tree.config.simulations != self.simulations:
            # One immutable depth per policy. Keep the shared evaluation config intact.
            move.tree.config = replace(move.tree.config, simulations=self.simulations)
        # A custom game may reveal more legal moves than validation saw.
        # Finish active trees and queue new searches without changing their
        # policy, simulation budget, game slot or random stream.
        if self._tree_limit and len(self.moves) >= self._tree_limit(move.tree.config.simulations):
            self._waiting.append(slot)
        else:
            self.frontier.add(slot, move)
        self.moves[slot] = move

    def _prefetch(self):
        # The older policy has no new slots coming. Advance its existing trees
        # only to the first result and leave that result for its actual turn.
        if self.frontier.completed:
            return
        try:
            self.frontier.completed = self.frontier.advance(1)
        except RuntimeError as exc:
            # A host exception must propagate, not trigger a device fallback.
            raise ValueError("Second policy search failed") from exc
        if not self.frontier.completed:
            self.prefetched += 1

    def advance_pair(self, max_calls, peer):
        metal = self.batch._metal
        if not metal or not peer.batch._metal or peer.frontier.completed:
            return self.advance(max_calls)

        def prefetch():
            peer._prefetch()
            if peer.frontier.completed or peer.batch._metal is None:
                metal.during = None

        metal.during = prefetch
        try:
            return self.advance(max_calls)
        finally:
            metal.during = None

    def advance(self, max_calls: int) -> dict[int, tuple[Move, SearchResult]]:
        ready = {}
        if self.moves:
            for slot, root in self.frontier.advance(max_calls).items():
                move = self.moves.pop(slot)
                ready[slot] = move, move.tree._result(root, move.temperature)
            if ready and self._waiting:
                limit = self._tree_limit(self.frontier.simulations)
                while self._waiting and len(self.moves) - len(self._waiting) < limit:
                    slot = self._waiting.popleft()
                    self.frontier.add(slot, self.moves[slot])
        return ready


class SearchBatch(Protocol):
    def search(self, moves: list[Move]) -> list[SearchResult]: ...


class SnapshotBatches:
    """Partition a round by evaluator identity. Never mix opponents or versions."""

    def __init__(self) -> None:
        self.batches: dict[int, InferenceBatch] = {}

    def search(self, moves: list[Move]) -> list[SearchResult]:
        groups: dict[int, list[int]] = {}
        for i, move in enumerate(moves):
            groups.setdefault(id(move.tree.evaluator), []).append(i)
        if len(groups) == 1:
            return self.batches[next(iter(groups))].search(moves)
        results = {}
        for key, indices in groups.items():
            batch = self.batches[key]
            results.update(zip(indices, batch.search([moves[i] for i in indices]), strict=True))
        return [results[i] for i in range(len(moves))]


def play_stream(
    games: Iterable[GameSteps[T]],
    inference: SearchBatch,
    *,
    width: int,
    capacity: int,
    overlap_evaluation: bool = False,
    allow_mixed_budgets: bool = False,
    on_move: Callable[[int, Move, SearchResult], None] | None = None,
    on_finish: Callable[[int, T], None] | None = None,
) -> Iterator[T]:
    """Fill open slots immediately, emitting completed games in original seed order.

    Cap active plus waiting games. A long first game must not buffer an entire
    evaluation's visit and value arrays behind it. During a wide, noise-free
    evaluation the host may gather independent requests during a Metal call.
    With mixed budgets each search owns its cap. Leaf predictions can be
    shared across caps, but a completed root can only serve its own cap.
    """
    if not 1 <= width <= capacity:
        raise ValueError("Require 1 <= width <= capacity.")
    source = enumerate(games)
    active: dict[int, tuple[GameSteps[T], Move]] = {}
    finished: dict[int, T] = {}
    cursor = 0
    exhausted = False
    queue = None
    if isinstance(inference, InferenceBatch):
        queue = _Frontier(
            inference,
            overlap_evaluation=overlap_evaluation,
            allow_mixed_budgets=allow_mixed_budgets,
        )

    def activate(i, steps, move):
        active[i] = steps, move
        if queue is not None:
            queue.add(i, move)

    def complete(index: int, value: T):
        finished[index] = value
        if on_finish:
            on_finish(index, value)

    while True:
        while cursor in finished:
            yield finished.pop(cursor)
            cursor += 1
        while not exhausted and len(active) < width and len(active) + len(finished) < capacity:
            entry = next(source, None)
            if entry is None:
                exhausted = True
                break
            i, steps = entry
            try:
                activate(i, steps, next(steps))
            except StopIteration as done:
                complete(i, done.value)
        if not active:
            if exhausted and not finished:
                return
            continue
        if queue is None:
            results = inference.search([move for _, move in active.values()])
            ready = dict(zip(active, results, strict=True))
        else:
            ready = {}
            for i, root in queue.advance().items():
                move = active[i][1]
                ready[i] = move.tree._result(root, move.temperature)
        for i, result in ready.items():
            steps, move = active[i]
            if on_move:
                on_move(i, move, result)
            try:
                activate(i, steps, steps.send(result))
            except StopIteration as done:
                del active[i]
                complete(i, done.value)


def play_batch(
    games: Sequence[GameSteps[T]],
    inference: SearchBatch,
    on_move: Callable[[int, Move, SearchResult], None] | None = None,
    on_finish: Callable[[int, T], None] | None = None,
) -> list[T]:
    """Play one finite batch while preserving the original order."""
    width = max(1, len(games))
    return list(
        play_stream(
            games,
            inference,
            width=width,
            capacity=width,
            on_move=on_move,
            on_finish=on_finish,
        )
    )
