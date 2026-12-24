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


def write_metrics(
    path: Path, timing: list[tuple[int, float]], values: list[tuple[int, float]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for step, seconds in timing:
        rows.append(
            {
                "stream": "timing",
                "step": step,
                "metrics": {"iteration_seconds": seconds},
            }
        )
    for step, value in values:
        rows.append(
            {
                "stream": "training",
                "step": step,
                "metrics": {"value_loss": value, "policy_loss": value + 0.1},
            }
        )
        rows.append(
            {
                "stream": "self_play",
                "step": step,
                "metrics": {"avg_policy_entropy": value + 0.2},
            }
        )
        rows.append(
            {
                "stream": "evaluation",
                "step": step,
                "metrics": {
                    "vs_lag_010_games": 4.0,
                    "vs_lag_010_wins": 2.0,
                    "vs_lag_010_draws": 0.0,
                },
            }
        )
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_parse_lineage_specs() -> None:
    module = load_module(
        Path(__file__).resolve().parents[1] / "tools" / "plot_sweep_wall_time_compare.py"
    )

    specs = module.parse_lineage_specs(["baseline=runs/a,runs/b", "boosted=runs/c"])

    assert specs[0].label == "baseline"
    assert specs[0].roots[0].name == "a"
    assert specs[0].roots[1].name == "b"
    assert specs[1].label == "boosted"


def test_stitch_series_uses_cumulative_timing_offsets(tmp_path: Path) -> None:
    module = load_module(
        Path(__file__).resolve().parents[1] / "tools" / "plot_sweep_wall_time_compare.py"
    )
    root = tmp_path / "root"
    write_metrics(
        root / "tictactoe" / "small" / "metrics.jsonl",
        timing=[(1, 2.0), (2, 3.0)],
        values=[(1, 0.4), (2, 0.3)],
    )
    write_metrics(
        root / "tictactoe" / "medium" / "metrics.jsonl",
        timing=[(1, 5.0)],
        values=[(1, 0.2)],
    )

    tiers = module.select_tier_series("tictactoe", ["small", "medium"], [root])
    seconds, values = module.stitch_series(tiers, "training", "value_loss")

    assert seconds == [2.0, 5.0, 10.0]
    assert values == [0.4, 0.3, 0.2]
