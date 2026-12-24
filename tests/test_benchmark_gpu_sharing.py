"""The fixed-work comparison is reproducible with no GPU or Studio job."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).parents[1]


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import benchmark_gpu_sharing

    return benchmark_gpu_sharing


def _result(variant, duration, split):
    return dict(
        variant=variant,
        elapsed=duration,
        actor=dict(seconds=duration, split=split),
        learner=dict(seconds=duration / 4),
    )


def test_sharing_summary_pairs_each_run_before_taking_the_median(bench):
    pairs = [
        [_result("off", a, 0), _result("auto", b, 7)] for a, b in [(20, 10), (100, 25), (30, 60)]
    ]
    report = bench.summarize(pairs)
    assert report["paired_ratio"] == 2
    assert report["wins"] == 2
    assert report["after"]["split"] == 21
    for _, right in pairs:
        right["actor"]["split"] = 0
    assert bench.summarize(pairs)["paired_ratio"] is None


def test_changed_work_withholds_speed_claim(bench):
    class Pipe:
        def __init__(self):
            self.messages = iter(["ready", (15.0, 17.0), {"sha256": "changed"}])

        def send(self, value):
            pass

        def poll(self, timeout):
            return True

        def recv(self):
            return next(self.messages)

    with pytest.raises(ValueError, match="results changed"):
        bench._group({"actor": Pipe()}, "auto", {"actor": "reference"})


def test_fixture_uses_same_search_and_learner_outputs_twice(bench):
    args = SimpleNamespace(game="connect4", device="cpu", tier="Nano", decisions=4, seed=7)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        bundle, states = bench.fixture(args.game, args.tier, args.decisions, args.seed, args.device)
        for actor in [True, False]:
            prepare, work, verify = (
                bench._search(bundle, states, args.seed) if actor else bench._learner(bundle, args)
            )
            with torch.inference_mode(actor):
                results = []
                for _ in range(2):
                    inputs = prepare()
                    results.append(verify(*inputs, work(*inputs)))
                assert results[0] == results[1]
                if actor:
                    assert results[0]["decisions"] == args.decisions
                    assert results[0]["simulations"] == 64
                else:
                    assert results[0]["updates"] == 1
    finally:
        torch.set_num_threads(before)
