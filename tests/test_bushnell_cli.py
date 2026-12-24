from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from selfplay.cli import main as cli_main


def test_bushnell_cli_forwards_options_to_checkpoint_runner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint = tmp_path / "published-xl.pt"
    checkpoint.write_bytes(b"not used")
    output_dir = tmp_path / "bushnell-out"
    calls = {}

    def fake_run_bushnell_checkpoint_evaluation(**kwargs):
        calls.update(kwargs)
        kwargs["progress_callback"](
            {
                "games_completed": 1.0,
                "elapsed_seconds": 0.5,
                "Average_Game_Length": 8.0,
                "Average_Effective_Branching_Factor": 2.5,
                "Average_Value_Volatility": 0.12,
                "Average_Decisiveness_Percentage": 0.74,
                "Mean_Effective_Game_Length": 7.0,
                "Mean_Effective_Decision_Volume": 9.5,
                "Mean_Stakes": 0.25,
                "Mean_Tension": 1.8,
                "Mean_Accumulated_Stakes": 1.8,
            }
        )
        return {
            "Average_Effective_Branching_Factor": 2.5,
            "Average_Value_Volatility": 0.12,
            "Average_Decisiveness_Percentage": 0.74,
            "Mean_Effective_Game_Length": 7.0,
            "Mean_Effective_Decision_Volume": 9.5,
            "Mean_Stakes": 0.25,
            "Mean_Tension": 1.8,
            "Mean_Accumulated_Stakes": 1.8,
            "games_path": str(output_dir / "games.jsonl"),
            "summary_path": str(output_dir / "summary.json"),
        }

    monkeypatch.setattr(
        cli_main,
        "run_bushnell_checkpoint_evaluation",
        fake_run_bushnell_checkpoint_evaluation,
        raising=False,
    )
    runner = CliRunner()

    result = runner.invoke(
        cli_main.app,
        [
            "bushnell",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--games",
            "3",
            "--workers",
            "2",
            "--device",
            "cpu",
            "--opening-moves",
            "4",
            "--max-moves",
            "9",
            "--simulations",
            "21",
            "--c-puct",
            "1.7",
            "--progress-interval",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls["checkpoint_path"] == checkpoint
    assert calls["output_dir"] == output_dir
    assert calls["device"] == "cpu"
    assert calls["simulations"] == 21
    assert calls["c_puct"] == 1.7
    assert calls["settings"].games == 3
    assert calls["settings"].workers == 2
    assert calls["settings"].opening_moves == 4
    assert calls["settings"].max_moves == 9
    assert calls["settings"].progress_interval == 1
    assert "Average_Effective_Branching_Factor" in result.output
    assert "volume=9.500" in result.output
    assert "stakes=0.250" in result.output
    assert "tension=1.800" in result.output
