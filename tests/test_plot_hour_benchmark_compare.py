from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def write_metrics(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_build_arm_series_stitches_segment_offsets(tmp_path: Path) -> None:
    module = load_module(
        Path(__file__).resolve().parents[1] / "tools" / "plot_hour_benchmark_compare.py"
    )
    bench_root = tmp_path / "bench"
    run_a = bench_root / "runs" / "staged" / "small"
    run_b = bench_root / "runs" / "staged" / "medium"
    write_metrics(
        run_a / "metrics.jsonl",
        [
            {
                "timestamp": "2026-03-28T10:00:10+00:00",
                "stream": "training",
                "step": 2,
                "metrics": {"value_loss": 0.8, "policy_loss": 1.1},
            },
            {
                "timestamp": "2026-03-28T10:04:00+00:00",
                "stream": "evaluation",
                "step": 2,
                "metrics": {
                    "vs_bot_games": 4.0,
                    "vs_bot_win_rate": 0.25,
                    "vs_bot_draw_rate": 0.5,
                    "vs_bot_loss_rate": 0.25,
                },
            },
        ],
    )
    write_metrics(
        run_b / "metrics.jsonl",
        [
            {
                "timestamp": "2026-03-28T10:10:30+00:00",
                "stream": "training",
                "step": 3,
                "metrics": {"value_loss": 0.4, "policy_loss": 0.9},
            },
            {
                "timestamp": "2026-03-28T10:12:00+00:00",
                "stream": "evaluation",
                "step": 3,
                "metrics": {
                    "vs_bot_games": 4.0,
                    "vs_bot_win_rate": 0.5,
                    "vs_bot_draw_rate": 0.0,
                    "vs_bot_loss_rate": 0.5,
                },
            },
        ],
    )
    arm = {
        "segments": [
            {
                "tier": "Small",
                "started_at": "2026-03-28T10:00:00+00:00",
                "wall_seconds": 600.0,
                "run_dir": "runs/staged/small",
            },
            {
                "tier": "Medium",
                "started_at": "2026-03-28T10:10:00+00:00",
                "wall_seconds": 1200.0,
                "run_dir": "runs/staged/medium",
            },
        ]
    }

    series = module.build_arm_series("staged_small10_medium20_large30", arm, bench_root)

    assert series.boundary_minutes == [10.0]
    assert series.train_minutes == [10.0 / 60.0, 10.5]
    assert series.cumulative_iterations == [2.0, 5.0]
    assert series.eval_minutes == [4.0, 12.0]
    assert series.expected_score == [0.5, 0.5]
