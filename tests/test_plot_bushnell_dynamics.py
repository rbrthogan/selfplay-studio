from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def dynamics_module():
    return load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_dynamics.py")


def test_resample_turn_values_uses_playthrough_percentile_centers() -> None:
    module = dynamics_module()

    row = module.resample_turn_values([0.0, 10.0], bins=4)

    assert row is not None
    assert row.tolist() == pytest.approx([0.0, 2.5, 7.5, 10.0])


def test_collect_profiles_builds_binned_entropy_and_stakes_rows(tmp_path: Path) -> None:
    module = dynamics_module()
    root = tmp_path / "bushnell"
    write_jsonl(
        root / "connect4-published-standard" / "games.jsonl",
        [
            {
                "game": "connect4",
                "move_count": 2,
                "turns": [
                    {"mcts_visits": [3, 1], "q_values": [0.8, 0.2]},
                    {"mcts_visits": [1, 1], "q_values": [0.9, 0.3]},
                ],
            },
            {
                "game": "connect4",
                "move_count": 3,
                "turns": [
                    {"mcts_visits": [2, 0], "q_values": [0.5, 0.0]},
                    {"mcts_visits": [1, 1], "q_values": [0.4, 0.2]},
                    {"mcts_visits": [0, 4], "q_values": [0.0, 0.7]},
                ],
            },
        ],
    )

    profiles = module.collect_profiles(root, bins=5)

    assert len(profiles) == 1
    profile = profiles[0]
    assert profile.game == "connect4"
    assert profile.games == 2
    assert profile.length_min == 2
    assert profile.length_median == 2.5
    assert profile.length_max == 3
    assert profile.entropy.shape == (2, 5)
    assert profile.stakes.shape == (2, 5)
    assert profile.entropy.max() > 0.0
    assert profile.stakes.max() > 0.0


def test_format_length_stats_keeps_min_median_max_on_one_compact_line() -> None:
    module = dynamics_module()
    profile = module.BushnellDynamicsProfile(
        game="checkers",
        run_name="checkers-published-standard",
        games=500,
        length_min=36,
        length_median=100.0,
        length_max=175,
        entropy=module.np.zeros((1, 1)),
        stakes=module.np.zeros((1, 1)),
    )

    label = module.format_length_stats(profile)

    assert label == "Plies min/med/max: 36/100/175"
    assert "\n" not in label


def test_render_dynamics_plot_writes_png_and_summary_payload(tmp_path: Path) -> None:
    module = dynamics_module()
    root = tmp_path / "bushnell"
    write_jsonl(
        root / "connect4-published-standard" / "games.jsonl",
        [
            {
                "move_count": 2,
                "turns": [
                    {"mcts_visits": [4, 1], "q_values": [0.7, 0.1]},
                    {"mcts_visits": [1, 1], "q_values": [0.9, 0.3]},
                ],
            }
        ],
    )
    profiles = module.collect_profiles(root, bins=4)
    output = tmp_path / "dynamics.png"
    summary = tmp_path / "dynamics.json"

    payload = module.render_dynamics_plot(profiles, output, bins=4)
    module.write_summary(payload, summary)

    assert output.exists()
    assert output.stat().st_size > 0
    assert summary.exists()
    summary_payload = json.loads(summary.read_text(encoding="utf-8"))
    assert summary_payload["plot"] == str(output)
    assert summary_payload["bins"] == 4
    assert summary_payload["profiles"][0]["game"] == "connect4"
    assert summary_payload["profiles"][0]["length_median"] == 2.0
    assert summary_payload["profiles"][0]["entropy"]["normalizer_p95"] > 0.0
    assert summary_payload["profiles"][0]["stakes"]["normalizer_p95"] > 0.0
