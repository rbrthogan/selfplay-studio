from __future__ import annotations

import importlib.util
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sweep_tools_use_full_xlarge_names() -> None:
    root = Path(__file__).resolve().parents[1]
    analyze = load_module(root / "tools" / "analyze_sweeps.py")
    plot = load_module(root / "tools" / "plot_sweep_convergence.py")

    assert analyze.TIER_ORDER[-2:] == ["xlarge", "xxlarge"]
    assert plot.TIERS[-2:] == ["xlarge", "xxlarge"]


def test_sweep_tools_prefer_lag_monitor_over_previous_score() -> None:
    root = Path(__file__).resolve().parents[1]
    analyze = load_module(root / "tools" / "analyze_sweeps.py")
    plot = load_module(root / "tools" / "plot_sweep_convergence.py")
    tier_data = {
        "evaluation": [
            {
                "step": 10,
                "metrics": {
                    "vs_previous_games": 8.0,
                    "vs_previous_wins": 8.0,
                    "vs_previous_draws": 0.0,
                    "vs_lag_010_games": 4.0,
                    "vs_lag_010_wins": 2.0,
                    "vs_lag_010_draws": 0.0,
                },
            }
        ]
    }

    assert analyze.reference_monitor_prefix(tier_data) == "vs_lag_010"
    assert plot.reference_monitor_prefix(tier_data) == "vs_lag_010"


def test_sweep_tools_prefer_bot_monitor_over_lag_monitor() -> None:
    root = Path(__file__).resolve().parents[1]
    analyze = load_module(root / "tools" / "analyze_sweeps.py")
    plot = load_module(root / "tools" / "plot_sweep_convergence.py")
    tier_data = {
        "evaluation": [
            {
                "step": 10,
                "metrics": {
                    "vs_bot_games": 8.0,
                    "vs_bot_wins": 5.0,
                    "vs_bot_draws": 1.0,
                    "vs_lag_010_games": 8.0,
                    "vs_lag_010_wins": 8.0,
                    "vs_lag_010_draws": 0.0,
                },
            }
        ]
    }

    assert analyze.reference_monitor_prefix(tier_data) == "vs_bot"
    assert plot.reference_monitor_prefix(tier_data) == "vs_bot"
