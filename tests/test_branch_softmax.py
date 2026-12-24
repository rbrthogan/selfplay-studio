"""Bit-exact priors across the optional native reduction boundary."""

import numpy as np
import pytest

from selfplay.search import mcts


def test_branch_priors_match_numpy_for_every_size(monkeypatch):
    rng = np.random.default_rng(411)
    logits = [
        rng.normal(size=n).astype(np.float32) * np.float32(scale)
        for n in range(17, 130)
        for scale in (0, 0.04, 1, 25, 1000)
    ]
    for bad in (np.nan, np.inf, -np.inf):
        logits.append(np.array([bad, *range(24)], dtype=np.float32))

    def calculate():
        return [mcts.MCTS._softmax_legal_logits(range(len(x)), x) for x in logits]

    actual = calculate()
    monkeypatch.setattr(mcts, "_branch_softmax", None)
    assert actual == calculate()


def test_branch_priors_fall_back_on_incompatible_math(monkeypatch):
    native = pytest.importorskip("selfplay.search._puct")
    monkeypatch.setattr(native, "branch_softmax", lambda x: [0.0] * len(x), raising=False)
    assert mcts._compatible_priors() is None


def test_native_branch_priors_validate_inputs():
    native = pytest.importorskip("selfplay.search._puct")
    if not hasattr(native, "branch_softmax"):
        pytest.skip("Optional native branch reduction is absent.")
    for size in (0, 16, 129):
        with pytest.raises(ValueError):
            native.branch_softmax([0.0] * size)
    for malformed in (tuple(range(17)), [True] * 19, [0.0] * 32 + ["1"]):
        with pytest.raises(TypeError):
            native.branch_softmax(malformed)
    assert native.branch_softmax([0.0] * 128) == [1 / 128] * 128


def test_native_subset_matches_original_order_and_reductions():
    import sys

    native = pytest.importorskip("selfplay.search._puct")
    if not hasattr(native, "expand_gather"):
        pytest.skip("Optional native selection is absent.")
    rng = np.random.default_rng(893)
    for width in (1, 2, 7, 15, 16, 17, 18, 19, 23, 24, 25, 29, 31, 32, 63, 96, 127, 128):
        if width > 16 and not mcts._branch_softmax:
            continue
        selected = tuple(rng.permutation(128)[:width].tolist())
        for special in (0.25, np.nan, np.inf, -np.inf):
            policy = rng.standard_normal(128).astype(np.float32)
            policy[selected[-1]] = special
            left, right = native.create(1.25), native.create(1.25)
            subset = policy[np.asarray(selected, dtype=np.int64)]
            native.expand(left, mcts.MCTS._softmax_legal_logits(selected, subset))
            native.expand_gather(right, policy.tobytes(), selected, sys.version_info >= (3, 12))
            for _ in range(256):
                chosen = native.choose(left)
                assert chosen == native.choose(right)
                if chosen is not None:
                    value = float(rng.random() - 0.5)
                    for tree in (left, right):
                        native.update(tree, value, True, True)
            assert native.stats(left) == native.stats(right)


def test_native_subset_rejects_bad_inputs_without_committing_the_node():
    native = pytest.importorskip("selfplay.search._puct")
    if not hasattr(native, "expand_gather"):
        pytest.skip("Optional native selection is absent.")
    tree = native.create(1.25)
    row = bytes(4 * 3)
    for data, indices in (
        (row, (1, -1)),
        (row, (2, 3)),
        (row, (10**100,)),
        (row, (True,)),
        (row, (0.0,)),
        (row, ()),
        (row, [0]),
        (row, (0, 0, 1, 2)),
        (row[:-1], (0,)),
        (bytes(4 * 129), (0,)),
    ):
        with pytest.raises((TypeError, ValueError, OverflowError)):
            native.expand_gather(tree, data, indices, False)
    native.expand_gather(tree, row, (0, 2), False)
    assert native.stats(tree) == [(0, 0.0), (0, 0.0)]
