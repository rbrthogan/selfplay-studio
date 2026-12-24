"""Optional CPU acceleration for retrospective Connect 4 bot matches only."""

from __future__ import annotations

import platform
import sys
from functools import lru_cache
from itertools import product

import torch
from torch.nn import functional

from selfplay.evaluation import reference_bots as bots
from selfplay.training.pipeline import AlphaZeroPipeline

try:
    from selfplay.evaluation import _connect4
except ImportError:
    _connect4 = None

_SCORES = tuple(bots._CONNECT4_SCORES[0][pattern] for pattern in product((-1, 0, 1), repeat=4))


class _DepthFive(bots.Connect4BaselineBot):
    def select_action(self, state, rng):
        scores = _connect4.depth5(state.board, state.current_player, _SCORES, bots._TERMINAL_SCORE)
        # Keep the original legal order, tie breaking, RNG draw and score normalization.
        return bots._select_scored_action(
            [(a, scores[a]) for a in bots._connect4_ordered_actions(state)], rng
        )


class _Memo:
    """Reuse exact immutable positions within one frozen snapshot. Never cache a move."""

    def __init__(self, base):
        self.base = base
        self.predict = lru_cache(maxsize=16_384)(base)

    def __call__(self, state, legal_actions=None):
        actions = tuple(legal_actions) if legal_actions is not None else None
        return self.predict(state, actions)

    def close(self):
        self.predict.cache_clear()
        self.base.close()


def _conv42(x, weight, bias, indices):
    # Gather all 3 x 3 neighborhoods, with index zero reserved for off-board.
    source = functional.pad(x.reshape(-1, 42), (1, 0))
    columns = source.index_select(1, indices).view(-1, 42)
    out = bias[:, None].expand(-1, 42).clone()
    # Slow2d seeds the GEMM with bias. A non-inplace addmm is rewritten into
    # separate mm and add operators by TorchScript and changes the low bits.
    return out.addmm_(weight.flatten(1), columns).view(1, -1, 6, 7)


def _specialize(model):
    graph = model.inlined_graph.copy()
    if list(next(graph.inputs()).uses()):
        return model
    graph.eraseInput(0)
    grid = torch.arange(1, 43, dtype=torch.float32).reshape(1, 1, 6, 7)
    indices = functional.unfold(grid, 3, padding=1).flatten().long()
    trace = torch.jit.trace(
        _conv42,
        (torch.zeros(1, 5, 6, 7), torch.zeros(64, 5, 3, 3), torch.zeros(64), indices),
        check_trace=False,
    )
    changed = False
    for node in list(graph.nodes()):
        if node.kind() != "aten::_convolution":
            continue
        x, w, b, *args = node.inputs()
        weights, bias = w.toIValue(), b.toIValue()
        if weights.shape[-2:] != (3, 3):
            continue
        if [v.toIValue() for v in args[:6]] != [[1, 1], [1, 1], [1, 1], False, [0, 0], 1]:
            return model
        if bias is None or weights.dtype != torch.float32 or not weights.is_contiguous():
            return model
        backend = torch._C._select_conv_backend(
            torch.empty(1, weights.size(1), 6, 7),
            weights,
            bias,
            [1, 1],
            [1, 1],
            [1, 1],
            False,
            [0, 0],
            1,
        )
        if backend != torch._C._ConvBackend.Slow2d:
            return model
        with graph.insert_point_guard(node):
            idx = graph.insertConstant(indices)
            output = graph.insertGraph(trace.inlined_graph, [x, w, b, idx])[0]
        node.output().replaceAllUsesWith(output)
        node.destroy()
        changed = True
    if not changed:
        return model
    graph.lint()
    return torch._C._create_function_from_graph("connect4_predict", graph)


@torch.inference_mode()
def specialize(model):
    """Accelerate only the tested single-board Apple CPU backend. Preserve the frozen original."""
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or torch.get_num_threads() != 1
        or torch.__version__.split("+")[0] != "2.10.0"
    ):
        return model
    try:
        candidate = _specialize(model)
        if candidate is model:
            return model
        # The JIT interfaces are private. Fail closed on any change in numerics
        # or unsupported operator. The local generator leaves evaluation RNG untouched.
        inputs = torch.rand(4, 1, 5, 6, 7, generator=torch.Generator().manual_seed(7))
        for sample in inputs:
            for a, b in zip(model(sample), candidate(sample), strict=True):
                if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
                    return model
        return candidate
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return model


class Connect4ScoringPipeline(AlphaZeroPipeline):
    """Use the original evaluation driver, iteration, seats, opening and search budget."""

    def __init__(self, config):
        super().__init__(config)
        if _connect4 is not None and self.reference_bot == bots.Connect4BaselineBot():
            self.reference_bot = _DepthFive()

    def _make_policy_value_evaluator(self, game, model, device, worker_count):
        base = super()._make_policy_value_evaluator(game, model, device, worker_count)
        if game.name != "connect4" or device.type != "cpu" or worker_count != 1:
            return base
        base.model = specialize(base.model)
        return _Memo(base)
