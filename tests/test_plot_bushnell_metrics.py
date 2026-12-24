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
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_collect_points_recomputes_metrics_from_partial_games_jsonl(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    root = tmp_path / "bushnell"
    write_jsonl(
        root / "connect4-published-standard" / "games.jsonl",
        [
            {
                "game": "connect4",
                "move_count": 2,
                "winner": 0,
                "turns": [
                    {"mcts_visits": [3, 1], "q_values": [0.8, 0.2], "value": 0.1},
                    {"mcts_visits": [1, 1], "q_values": [0.9, 0.3], "value": 0.9},
                ],
            }
        ],
    )

    points = module.collect_points(root)

    assert len(points) == 1
    assert points[0].game == "connect4"
    assert points[0].run_name == "connect4-published-standard"
    assert points[0].games == 1
    assert points[0].entropy > 0.0
    assert points[0].decision_volume > 0.0
    assert points[0].stakes > 0.0
    assert points[0].tension > 0.0
    assert points[0].p0_win_percentage == 100.0
    assert points[0].p0_draw_percentage == 0.0
    assert points[0].p0_loss_percentage == 0.0


def test_collect_points_uses_real_turn_length_for_factored_twin_flames(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    root = tmp_path / "bushnell"
    write_jsonl(
        root / "twin-flames-published-standard" / "games.jsonl",
        [
            {
                "game": "twin_flames",
                "move_count": 5,
                "turns": [
                    {"real_turn_index": 0, "player": 0, "mcts_visits": [1, 1], "value": 0.0},
                    {"real_turn_index": 1, "player": 1, "mcts_visits": [1, 1], "value": 0.0},
                    {"real_turn_index": 1, "player": 1, "mcts_visits": [1, 1], "value": 0.0},
                    {"real_turn_index": 2, "player": 0, "mcts_visits": [1, 1], "value": 0.0},
                    {"real_turn_index": 2, "player": 0, "mcts_visits": [1, 1], "value": 0.0},
                ],
            }
        ],
    )

    points = module.collect_points(root)

    assert len(points) == 1
    assert points[0].average_length == 3.0


def test_collect_points_only_uses_first_500_games_jsonl_records(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    root = tmp_path / "bushnell"
    rows = [
        {
            "game": "go9x9",
            "move_count": 1,
            "winner": None,
            "turns": [{"mcts_visits": [1, 1], "q_values": [0.2, 0.0], "value": 0.0}],
        }
        for _ in range(500)
    ]
    rows.append(
        {
            "game": "go9x9",
            "move_count": 999,
            "winner": 1,
            "turns": [
                {"mcts_visits": [100, 0], "q_values": [0.9, -0.9], "value": 0.9} for _ in range(20)
            ],
        }
    )
    write_jsonl(root / "go9x9-published-standard" / "games.jsonl", rows)

    points = module.collect_points(root)

    assert len(points) == 1
    assert points[0].games == 500
    assert points[0].available_games == 501
    assert points[0].average_length == 1.0


def test_collect_points_falls_back_to_summary_json(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    run_dir = tmp_path / "bushnell" / "othello-published-standard"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "games": 1000,
                "Mean_Shannon_Entropy": 1.7,
                "Mean_Effective_Decision_Volume": 12.5,
                "Mean_Stakes": 0.03,
                "Mean_Tension": 0.42,
                "P0_Win_Percentage": 20.0,
                "P0_Draw_Percentage": 30.0,
                "P0_Loss_Percentage": 50.0,
            }
        ),
        encoding="utf-8",
    )

    points = module.collect_points(tmp_path / "bushnell")

    assert len(points) == 1
    assert points[0].game == "othello"
    assert points[0].games == 1000
    assert points[0].entropy == 1.7
    assert points[0].decision_volume == 12.5
    assert points[0].stakes == 0.03
    assert points[0].tension == 0.42
    assert points[0].p0_win_percentage == 20.0
    assert points[0].p0_draw_percentage == 30.0
    assert points[0].p0_loss_percentage == 50.0


def test_collect_points_skips_excluded_gyre_variants(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    root = tmp_path / "bushnell"
    for game in ("gyre", "gyre_rob", "gyre_variant4"):
        run_dir = root / f"{game}-published-standard"
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "games": 1000,
                    "Mean_Effective_Decision_Volume": 12.5,
                    "Mean_Tension": 0.42,
                }
            ),
            encoding="utf-8",
        )

    points = module.collect_points(root)

    assert [point.game for point in points] == ["gyre"]


def test_harmonic_mean_handles_positive_and_invalid_values() -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")

    assert module.harmonic_mean(2.0, 8.0) == pytest.approx(3.2)
    assert module.harmonic_mean(0.0, 8.0) == 0.0
    assert module.harmonic_mean(float("nan"), 8.0) == 0.0


def test_gyre_display_names_start_after_base_game() -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")

    assert module.display_game_name("gyre") == "gyre"
    assert module.display_game_name("gyre_variant1") == "gyre_v2"
    assert module.display_game_name("gyre_variant2") == "gyre_v3"
    assert module.display_game_name("gyre_variant3") == "gyre_v4"


def test_prepare_plot_points_uses_fixed_go_xl_and_assigns_groups() -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    ref = module.reference_values()
    points = [
        module.BushnellPoint(
            game="tictactoe",
            run_name="tictactoe_published_standard",
            games=500,
            entropy=1.0,
            decision_volume=2.0,
            tension=8.0,
            stakes=0.2,
            effective_game_length=2.0,
            average_length=3.0,
            source="",
            p0_win_percentage=60.0,
            p0_draw_percentage=20.0,
            p0_loss_percentage=20.0,
        ),
        module.BushnellPoint(
            game="go9x9",
            run_name="go9x9-published-standard",
            games=500,
            entropy=2.0,
            decision_volume=ref["decision_volume"],
            tension=ref["tension"],
            stakes=0.5,
            effective_game_length=10.0,
            average_length=12.0,
            source="",
            p0_win_percentage=50.0,
            p0_draw_percentage=10.0,
            p0_loss_percentage=40.0,
        ),
        module.BushnellPoint(
            game="gyre",
            run_name="gyre_published_standard",
            games=500,
            entropy=3.0,
            decision_volume=2 * ref["decision_volume"],
            tension=1.5 * ref["tension"],
            stakes=0.1,
            effective_game_length=4.0,
            average_length=5.0,
            source="",
            p0_win_percentage=98.8,
            p0_draw_percentage=0.0,
            p0_loss_percentage=1.2,
        ),
        module.BushnellPoint(
            game="gyre_variant1",
            run_name="gyre_var1",
            games=500,
            entropy=2.5,
            decision_volume=18.0,
            tension=1.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=45.0,
            source="",
            p0_win_percentage=95.0,
            p0_draw_percentage=0.0,
            p0_loss_percentage=5.0,
        ),
    ]

    metadata = module.prepare_plot_points(
        points,
        normalization_points=[
            point for point in points if module.group_for_game(point.game) != module.GROUP_OTHER
        ],
    )
    sequences = module.group_line_sequences(
        points,
        x_getter=lambda point: point.decision_volume_normalized,
        y_getter=lambda point: point.tension_normalized,
    )
    comparison_points = module.comparison_plot_points(points)
    gyre_points = module.gyre_iteration_points(points)

    by_game = {point.game: point for point in points}
    assert metadata["decision_tension"]["reference_game"] == "go9x9"
    assert metadata["decision_tension"]["harmonic_mean"] == pytest.approx(1.0)
    assert by_game["go9x9"].decision_volume_normalized == 1.0
    assert by_game["go9x9"].tension_normalized == 1.0
    assert by_game["go9x9"].decision_tension_harmonic_mean == pytest.approx(1.0)
    assert by_game["gyre"].decision_tension_harmonic_mean == pytest.approx(12 / 7)
    before = by_game["gyre"].decision_tension_harmonic_mean
    module.prepare_plot_points([by_game["gyre"]])
    assert by_game["gyre"].decision_tension_harmonic_mean == before
    assert by_game["tictactoe"].group == "human"
    assert by_game["tictactoe"].group_label == "Human"
    assert by_game["gyre"].group == "gemini_3_1_pro_high"
    assert by_game["gyre"].group_label == "IdeaEvolve (Gemini 3.1 Pro)"
    assert by_game["gyre_variant1"].group == "other"
    assert [point.game for point in comparison_points] == ["tictactoe", "go9x9", "gyre"]
    assert [point.game for point in gyre_points] == ["gyre", "gyre_variant1"]
    assert [point.game for point in sequences["human"]] == ["tictactoe", "go9x9"]


def test_plot_and_studio_agree_on_all_classic_scores(tmp_path: Path) -> None:
    from selfplay.studio.reporting import public_scale, reference_values

    root = Path(__file__).resolve().parents[1]
    module = load_module(root / "tools" / "plot_bushnell_metrics.py")
    games = json.loads((root / "src/selfplay/studio/classic-games.json").read_bytes())
    for game in games:
        # Even a plot of one game, with no Go run present, keeps the full scale.
        points = [module.point_from_summary(Path(game["game"]), row) for row in game["mastery"]]
        normalization = module.prepare_plot_points(points)
        for point, row in zip(points, game["mastery"], strict=True):
            assert point.decision_tension_harmonic_mean == pytest.approx(row["bushnell_index"])
        plot = tmp_path / "plot.json"
        plot.write_text(json.dumps({"normalization": normalization}))
        assert public_scale(reference_values(plot)) == {"reference_run": "go9x9-xl-202612"}


def test_gyre_iteration_plot_omits_rob_and_variant4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    points = [
        module.BushnellPoint(
            game="go9x9",
            run_name="go9x9-published-standard",
            games=500,
            entropy=2.0,
            decision_volume=10.0,
            tension=40.0,
            stakes=0.5,
            effective_game_length=10.0,
            average_length=12.0,
            source="",
        ),
        module.BushnellPoint(
            game="gyre",
            run_name="gyre_published_standard",
            games=500,
            entropy=3.0,
            decision_volume=4.0,
            tension=9.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=5.0,
            source="",
        ),
        module.BushnellPoint(
            game="gyre_variant1",
            run_name="gyre_var1",
            games=500,
            entropy=2.5,
            decision_volume=18.0,
            tension=1.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=45.0,
            source="",
        ),
        module.BushnellPoint(
            game="gyre_variant4",
            run_name="gyre_var4",
            games=500,
            entropy=2.0,
            decision_volume=14.0,
            tension=2.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=35.0,
            source="",
        ),
        module.BushnellPoint(
            game="gyre_rob",
            run_name="gyre_rob_published_standard",
            games=500,
            entropy=2.0,
            decision_volume=16.0,
            tension=3.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=35.0,
            source="",
        ),
    ]
    normalization = module.prepare_plot_points(
        points,
        normalization_points=[
            point for point in points if module.group_for_game(point.game) != module.GROUP_OTHER
        ],
    )
    annotated_games: list[str] = []

    def record_annotations(ax, points_arg, **kwargs):
        annotated_games.extend(point.game for point in points_arg)

    monkeypatch.setattr(module, "_annotate_points", record_annotations)

    result = module.render_gyre_iteration_plot(points, tmp_path / "gyre.png", normalization)

    assert result is not None
    assert result["order"] == ["gyre", "gyre_variant1"]
    assert "gyre_variant4" not in annotated_games
    assert "gyre_rob" not in annotated_games


def test_render_plots_writes_human_only_and_combined_tension_plots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    points = [
        module.BushnellPoint(
            game="tictactoe",
            run_name="tictactoe-published-standard",
            games=500,
            entropy=1.0,
            decision_volume=2.0,
            tension=1.0,
            stakes=0.1,
            effective_game_length=2.0,
            average_length=3.0,
            source="",
        ),
        module.BushnellPoint(
            game="go9x9",
            run_name="go9x9-published-standard",
            games=500,
            entropy=2.0,
            decision_volume=8.0,
            tension=4.0,
            stakes=0.2,
            effective_game_length=8.0,
            average_length=10.0,
            source="",
        ),
        module.BushnellPoint(
            game="gyre",
            run_name="gyre_published_standard",
            games=500,
            entropy=2.5,
            decision_volume=4.0,
            tension=2.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=5.0,
            source="",
        ),
        module.BushnellPoint(
            game="gyre_variant1",
            run_name="gyre_var1",
            games=500,
            entropy=2.5,
            decision_volume=18.0,
            tension=1.0,
            stakes=0.1,
            effective_game_length=4.0,
            average_length=45.0,
            source="",
        ),
    ]
    captured: dict[str, list[str]] = {}

    def record_scatter(points_arg, output, **kwargs):
        captured[Path(output).name] = [point.game for point in points_arg]
        Path(output).write_text("plot", encoding="utf-8")

    monkeypatch.setattr(module, "render_scatter", record_scatter)
    monkeypatch.setattr(module, "render_gyre_iteration_plot", lambda *args, **kwargs: None)

    combined_output = tmp_path / "combined.png"
    human_output = tmp_path / "human.png"
    stakes_output = tmp_path / "stakes.png"
    gyre_output = tmp_path / "gyre.png"
    summary = tmp_path / "plot.json"

    module.render_plots(
        points,
        combined_output,
        stakes_output,
        summary,
        gyre_output,
        human_output,
    )

    assert captured["human.png"] == ["tictactoe", "go9x9"]
    assert captured["combined.png"] == ["tictactoe", "go9x9", "gyre"]
    assert captured["stakes.png"] == ["tictactoe", "go9x9", "gyre"]
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["plots"]["tension_vs_decision_volume_human"] == str(human_output)
    assert payload["plots"]["tension_vs_decision_volume"] == str(combined_output)
    assert payload["plots"]["tension_vs_decision_volume_with_evolved"] == str(combined_output)


def test_render_plots_write_clean_pngs_gyre_plot_and_summary_json(tmp_path: Path) -> None:
    module = load_module(Path(__file__).resolve().parents[1] / "tools" / "plot_bushnell_metrics.py")
    root = tmp_path / "bushnell"
    write_jsonl(
        root / "tictactoe-published-standard" / "games.jsonl",
        [
            {
                "game": "tictactoe",
                "move_count": 2,
                "winner": 1,
                "turns": [
                    {"mcts_visits": [1, 1], "q_values": [0.5, 0.1], "value": 0.0},
                    {"mcts_visits": [2, 0], "q_values": [0.9, 0.0], "value": 0.9},
                ],
            }
        ],
    )
    write_jsonl(
        root / "gyre_published_standard" / "games.jsonl",
        [
            {
                "game": "gyre",
                "move_count": 3,
                "winner": 0,
                "turns": [
                    {"mcts_visits": [1, 1, 1], "q_values": [0.3, 0.1, 0.0], "value": 0.0},
                    {"mcts_visits": [3, 1, 1], "q_values": [0.8, 0.1, 0.0], "value": 0.8},
                ],
            }
        ],
    )
    write_jsonl(
        root / "gyre_var1" / "games.jsonl",
        [
            {
                "game": "gyre_variant1",
                "move_count": 4,
                "winner": 0,
                "turns": [
                    {"mcts_visits": [1, 1, 1], "q_values": [0.2, 0.1, 0.0], "value": 0.0},
                    {"mcts_visits": [4, 1, 1], "q_values": [0.9, 0.1, 0.0], "value": 0.9},
                ],
            }
        ],
    )
    points = module.collect_points(root)
    tension_output = tmp_path / "tension.png"
    stakes_output = tmp_path / "stakes.png"
    gyre_output = tmp_path / "gyre.png"
    summary = tmp_path / "plot.json"

    human_output = tmp_path / "human.png"
    module.render_plots(points, tension_output, stakes_output, summary, gyre_output, human_output)

    assert human_output.stat().st_size > 0
    assert tension_output.exists()
    assert tension_output.stat().st_size > 0
    assert stakes_output.exists()
    assert stakes_output.stat().st_size > 0
    assert gyre_output.exists()
    assert gyre_output.stat().st_size > 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["plots"]["tension_vs_decision_volume"] == str(tension_output)
    assert payload["plots"]["stakes_vs_entropy"] == str(stakes_output)
    assert payload["plots"]["gyre_iteration"] == str(gyre_output)
    by_game = {point["game"]: point for point in payload["points"]}
    assert by_game["tictactoe"]["group"] == "human"
    assert by_game["gyre_variant1"]["group"] == "other"
    assert by_game["gyre"]["display_game"] == "gyre"
    assert by_game["gyre_variant1"]["display_game"] == "gyre_v2"
    assert by_game["tictactoe"]["p0_loss_percentage"] == 100.0
    ref = payload["normalization"]["decision_tension"]
    assert ref["reference_game"] == ref["x_reference_game"] == ref["y_reference_game"] == "go9x9"
    assert ref["reference_run"] == "go9x9-xl-202612"
    assert payload["normalization"]["gyre_iteration"]["order"] == ["gyre", "gyre_variant1"]
    assert payload["normalization"]["gyre_iteration"]["human_context_order"] == ["tictactoe"]
