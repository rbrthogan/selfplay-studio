from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_metrics(path: Path, step: int, value_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "stream": "training",
            "step": step,
            "metrics": {"value_loss": value_loss, "policy_loss": value_loss + 0.1},
        },
        {
            "stream": "self_play",
            "step": step,
            "metrics": {"avg_policy_entropy": value_loss + 0.2},
        },
        {
            "stream": "evaluation",
            "step": step,
            "metrics": {"vs_lag_010_games": 4.0, "vs_lag_010_wins": 2.0, "vs_lag_010_draws": 0.0},
        },
    ]
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_select_tier_series_prefers_later_roots(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_sweep_end_to_end.py")
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    write_metrics(root_a / "tictactoe" / "small" / "metrics.jsonl", step=10, value_loss=0.4)
    write_metrics(root_b / "tictactoe" / "small" / "metrics.jsonl", step=20, value_loss=0.2)

    tiers = module.select_tier_series("tictactoe", ["small"], [root_a, root_b])

    assert len(tiers) == 1
    assert tiers[0].source_root == root_b
    assert tiers[0].max_step == 20


def test_stitch_series_accumulates_iteration_offsets(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_sweep_end_to_end.py")
    root = tmp_path / "root"
    write_metrics(root / "tictactoe" / "small" / "metrics.jsonl", step=10, value_loss=0.4)
    write_metrics(root / "tictactoe" / "medium" / "metrics.jsonl", step=5, value_loss=0.2)

    tiers = module.select_tier_series("tictactoe", ["small", "medium"], [root])
    stitched = module.stitch_series(tiers, "training", "value_loss")

    assert stitched[0][1] == [10]
    assert stitched[1][1] == [15]
