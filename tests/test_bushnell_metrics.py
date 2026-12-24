from __future__ import annotations

import pytest

from selfplay.bushnell.metrics import (
    aggregate_metrics,
    bushnell_game_length,
    bushnell_turns,
    decisiveness_percentage,
    effective_branching_factor,
    effective_decision_volume,
    effective_game_length,
    root_search_value,
    shannon_entropy_bits,
    tension,
    turn_entropy_bits,
    turn_stakes,
    turn_stakes_for_record,
    value_volatility,
)


def test_shannon_entropy_ignores_zero_visit_moves() -> None:
    assert shannon_entropy_bits([10, 10, 0]) == pytest.approx(1.0)
    assert shannon_entropy_bits([7, 0, 0]) == pytest.approx(0.0)
    assert shannon_entropy_bits([0, 0, 0]) == pytest.approx(0.0)


def test_effective_branching_factor_converts_entropy_to_width() -> None:
    assert effective_branching_factor([10, 10, 0]) == pytest.approx(2.0)
    assert effective_branching_factor([7, 0, 0]) == pytest.approx(1.0)
    assert effective_branching_factor([0, 0, 0]) == pytest.approx(0.0)


def test_value_volatility_averages_absolute_consecutive_value_changes() -> None:
    assert value_volatility([0.1, -0.2, 0.4]) == pytest.approx(0.45)
    assert value_volatility([0.1]) == pytest.approx(0.0)
    assert value_volatility([]) == pytest.approx(0.0)


def test_decisiveness_percentage_uses_first_permanent_threshold_crossing() -> None:
    assert decisiveness_percentage([0.1, 0.9, 0.8, 0.95], threshold=0.85) == pytest.approx(0.75)
    assert decisiveness_percentage([0.2, -0.86, -0.9], threshold=0.85) == pytest.approx(1.0 / 3.0)
    assert decisiveness_percentage([0.2, 0.86, 0.3], threshold=0.85) == pytest.approx(1.0)
    assert decisiveness_percentage([], threshold=0.85) == pytest.approx(1.0)


def test_turn_stakes_compare_best_visit_move_to_visit_weighted_q_value() -> None:
    assert root_search_value([3, 1], [0.8, 0.2]) == pytest.approx(0.65)
    assert turn_stakes([3, 1], [0.8, 0.2]) == pytest.approx(0.15)
    assert root_search_value([0, 0], [0.8, 0.2]) == pytest.approx(0.0)
    assert turn_stakes([0, 0], [0.8, 0.2]) == pytest.approx(0.0)


def test_effective_game_length_uses_first_permanent_best_q_crossing() -> None:
    assert effective_game_length(
        [
            {"mcts_visits": [1], "q_values": [0.70]},
            {"mcts_visits": [1], "q_values": [0.90]},
            {"mcts_visits": [1], "q_values": [0.80]},
            {"mcts_visits": [1], "q_values": [0.95]},
        ],
        threshold=0.85,
    ) == pytest.approx(3.0)
    assert effective_game_length(
        [
            {"mcts_visits": [1], "q_values": [0.20]},
            {"mcts_visits": [1], "q_values": [-0.86]},
            {"mcts_visits": [1], "q_values": [-0.90]},
        ],
        threshold=0.85,
    ) == pytest.approx(1.0)
    assert effective_game_length(
        [{"mcts_visits": [1], "q_values": [0.20]}],
        threshold=0.85,
    ) == pytest.approx(1.0)


def test_effective_decision_volume_and_tension_scale_by_effective_length() -> None:
    turns = [
        {"mcts_visits": [3, 1], "q_values": [0.8, 0.2]},
        {"mcts_visits": [1, 1], "q_values": [0.9, 0.3]},
        {"mcts_visits": [2, 0], "q_values": [0.95, -0.1]},
    ]

    assert effective_game_length(turns, threshold=0.85) == pytest.approx(1.0)
    assert effective_decision_volume(turns, threshold=0.85) == pytest.approx(
        (shannon_entropy_bits([3, 1]) + 1.0 + 0.0) / 3.0
    )
    assert tension(turns, threshold=0.85) == pytest.approx(0.15)


def test_aggregate_metrics_returns_legacy_and_stakes_coordinates() -> None:
    games = [
        {
            "turns": [
                {"mcts_visits": [3, 1], "q_values": [0.8, 0.2], "value": 0.10},
                {"mcts_visits": [1, 1], "q_values": [0.9, 0.3], "value": 0.86},
                {"mcts_visits": [2, 0], "q_values": [0.95, -0.1], "value": 0.90},
            ]
        },
    ]

    summary = aggregate_metrics(games, decisive_threshold=0.85)

    assert summary["Average_Effective_Branching_Factor"] == pytest.approx(
        (effective_branching_factor([3, 1]) + 2.0 + 1.0) / 3.0
    )
    assert summary["Average_Value_Volatility"] == pytest.approx(0.40)
    assert summary["Average_Decisiveness_Percentage"] == pytest.approx(1.0 / 3.0)
    assert summary["Mean_Effective_Game_Length"] == pytest.approx(1.0)
    assert summary["Mean_Effective_Decision_Volume"] == pytest.approx(
        (shannon_entropy_bits([3, 1]) + 1.0 + 0.0) / 3.0
    )
    assert summary["Mean_Stakes"] == pytest.approx(0.15)
    assert summary["Mean_Tension"] == pytest.approx(0.15)
    assert summary["Mean_Accumulated_Stakes"] == pytest.approx(0.15)


def test_aggregate_metrics_reports_p0_outcome_percentages() -> None:
    summary = aggregate_metrics(
        [
            {"winner": 0, "turns": []},
            {"winner": 1, "turns": []},
            {"winner": None, "turns": []},
            {"turns": [], "truncated": True, "value_for_player_zero": 0.0},
        ],
        decisive_threshold=0.85,
    )

    assert summary["P0_Win_Percentage"] == pytest.approx(25.0)
    assert summary["P0_Draw_Percentage"] == pytest.approx(25.0)
    assert summary["P0_Truncated_Percentage"] == pytest.approx(25.0)
    assert summary["P0_Loss_Percentage"] == pytest.approx(25.0)


def test_aggregate_metrics_keeps_legacy_outputs_for_records_without_q_values() -> None:
    summary = aggregate_metrics(
        [
            {
                "turns": [
                    {"mcts_visits": [1, 1], "value": 0.0},
                    {"mcts_visits": [2, 0], "value": 0.5},
                ]
            }
        ],
        decisive_threshold=0.85,
    )

    assert summary["Average_Effective_Branching_Factor"] == pytest.approx(1.5)
    assert summary["Average_Value_Volatility"] == pytest.approx(0.5)
    assert summary["Average_Decisiveness_Percentage"] == pytest.approx(1.0)
    assert summary["Mean_Effective_Game_Length"] == pytest.approx(2.0)
    assert summary["Mean_Effective_Decision_Volume"] == pytest.approx(1.0)
    assert summary["Mean_Stakes"] == pytest.approx(0.0)
    assert summary["Mean_Tension"] == pytest.approx(0.0)
    assert summary["Mean_Accumulated_Stakes"] == pytest.approx(0.0)


def test_twin_flames_groups_factored_placements_into_real_turns() -> None:
    game = {
        "game": "twin_flames",
        "move_count": 5,
        "turns": [
            {
                "real_turn_index": 0,
                "player": 0,
                "mcts_visits": [1, 1],
                "q_values": [0.8, 0.2],
                "value": 0.1,
            },
            {
                "real_turn_index": 1,
                "player": 1,
                "mcts_visits": [1, 1],
                "q_values": [0.8, 0.2],
                "value": -0.2,
            },
            {
                "real_turn_index": 1,
                "player": 1,
                "mcts_visits": [1, 1, 1, 1],
                "q_values": [0.8, 0.2, 0.2, 0.2],
                "value": -0.1,
            },
            {
                "real_turn_index": 2,
                "player": 0,
                "mcts_visits": [1, 1],
                "q_values": [0.8, 0.2],
                "value": 0.3,
            },
            {
                "real_turn_index": 2,
                "player": 0,
                "mcts_visits": [1],
                "q_values": [0.8],
                "value": 0.4,
            },
        ],
    }

    turns = bushnell_turns(game)

    assert bushnell_game_length(game) == 3
    assert [turn["decision_count"] for turn in turns] == [1, 2, 2]
    assert [turn_entropy_bits(turn) for turn in turns] == pytest.approx([1.0, 3.0, 1.0])
    assert [turn_stakes_for_record(turn) for turn in turns] == pytest.approx([0.3, 0.75, 0.3])

    summary = aggregate_metrics([game], decisive_threshold=0.85)

    assert summary["Average_Effective_Branching_Factor"] == pytest.approx(4.0)
    assert summary["Average_Value_Volatility"] == pytest.approx(0.4)
    assert summary["Mean_Effective_Game_Length"] == pytest.approx(3.0)
    assert summary["Mean_Shannon_Entropy"] == pytest.approx(5.0 / 3.0)
    assert summary["Mean_Effective_Decision_Volume"] == pytest.approx(5.0)
    assert summary["Mean_Stakes"] == pytest.approx(0.45)
    assert summary["Mean_Tension"] == pytest.approx(1.35)


def test_twin_flames_legacy_records_group_consecutive_same_player_decisions() -> None:
    game = {
        "game": "twin_flames",
        "move_count": 5,
        "turns": [
            {"player": 0, "mcts_visits": [1], "value": 0.0},
            {"player": 1, "mcts_visits": [1], "value": 0.0},
            {"player": 1, "mcts_visits": [1], "value": 0.0},
            {"player": 0, "mcts_visits": [1], "value": 0.0},
            {"player": 0, "mcts_visits": [1], "value": 0.0},
        ],
    }

    assert bushnell_game_length(game) == 3
    assert [turn["decision_count"] for turn in bushnell_turns(game)] == [1, 2, 2]
