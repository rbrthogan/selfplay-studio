"""Check the same volume rule from initial probe to recovered opponent snapshots."""

import json
from copy import deepcopy

import pytest

from selfplay.studio import cadence, curriculum
from selfplay.training.curriculum import empty_stage_manifest


def batch(games=48, choices=960, *, saved=True):
    return {
        "games_completed_since_last_step": games,
        "credited_decisions_since_last_step": choices,
        "examples_added_since_last_step": 20 * games,
        "reference_snapshot_saved": saved,
        "iteration_seconds": 10,
    }


def window(start=0, stage=None):
    return curriculum.new_window(start, "Medium", 9600, cadence.ROLLING_CHECKS, stage=stage)


def cost(seconds, per_buffer=100):
    return dict(
        short_match={"games": 16},
        long_match={"games": 16},
        controller_seconds=seconds,
        buffer_seconds=per_buffer,
    )


def test_estimate_counts_games_and_caps_each_game_before_averaging():
    assert cadence.preview_plan([]) is None
    forced = cadence.preview_plan([[1] * 60] * 8)
    free = cadence.preview_plan([[8] * 60] * 8)
    assert forced["tiers"]["Medium"]["estimated_games"] == 960
    assert free["tiers"]["Medium"]["estimated_games"] < 490
    row = cadence.plan(["Small"], 20, [0, 0, 0, 500])["tiers"]["Small"]
    assert row == {
        "game_target": 384,
        "decision_target": 7680,
        "decision_cap": 40,
        "estimated_games": 512,
    }
    w = curriculum.new_window(0, "Small", 7680, cadence.ROLLING_CHECKS)
    for i in range(1, 129):
        assert curriculum.advance_window(w, i, batch(4, 40)) == (i == 128)
    assert w["games"] == row["estimated_games"]


def test_overhead_guard_ignores_partial_checks_resists_outliers_and_resets_per_tier():
    assert cadence.next_interval([]) == 1
    assert cadence.next_interval([cost(25)]) == 1
    assert cadence.next_interval([cost(26)]) == 2
    assert cadence.next_interval([cost(51)]) == 3
    assert cadence.next_interval([cost(500)]) == 4
    partial = dict(cost(500), long_match=None)
    assert cadence.next_interval([cost(80), cost(1), cost(200), cost(1), partial]) == 1
    assert window(stage={"decisions": [cost(60)]})["game_target"] == 3 * 480
    assert window()["game_target"] == 480


def test_rolling_opponents_span_two_and_four_buffers_across_interval_changes():
    stage = empty_stage_manifest("Medium")
    start = 0
    for buffers, expected in [
        (1, (5, 10)),
        (1, (10, 20)),
        (1, (20, 30)),
        (1, (20, 40)),
        (3, (20, 40)),
        (4, (20, 40)),
        (1, (20, 40)),
    ]:
        stage["decisions"] = [cost((buffers - 1) * 25 + 1)]
        w = window(start, stage)
        assert w["buffers"] == buffers
        for offset in range(1, buffers * 10 + 1):
            assert curriculum.advance_window(w, start + offset, batch()) == (offset == 10 * buffers)
        start += 10 * buffers
        result = {}
        assert cadence.comparison(w, start, result) == expected
        assert result["buffer_seconds"] == 100
        assert result["long_games"] == 48 * expected[1]
        assert result["short_positions"] == result["short_decisions"] == 960 * expected[0]
        stage["prior_buffers"] = cadence.carry(w)
        assert len(stage["prior_buffers"]) <= 3


def test_recovery_keeps_prior_and_skipped_buffer_opponents(tmp_path):
    stage = empty_stage_manifest("Medium")
    stage["chunks"].append({"latest_iteration": 32, "recovery": {}})
    stage["decisions"].append(cost(55))
    stage["prior_buffers"] = [
        {"iteration": 0, "games": -480, "positions": -9600, "decisions": -9600}
    ]
    first = tmp_path / "earlier.pt"
    first.touch()
    stage["checkpoint_history"] = [dict(iteration=0, path=str(first))]
    w = window(10, stage)
    folder = tmp_path / "chunk"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    (folder / "bootstrap.pt").touch()
    chunk = dict(run_dir=str(folder), window=deepcopy(w))
    runner = curriculum.StudioRunner(
        tmp_path,
        {
            "current_stage_index": 0,
            "stages": [stage],
            "current_chunk": chunk,
            "position_checks": True,
        },
    )
    with (folder / "metrics.jsonl").open("w") as log:
        for i in range(11, 42):
            (models / f"study_iter_{i:03}.pt").touch()
            row = batch()
            log.write(json.dumps(dict(step=i, stream="timing", metrics=row)) + "\n")
            curriculum.advance_window(w, i, row)
    runner.window = w
    runner._update_stage_history(stage, folder)
    recovered = stage["window"]
    assert recovered["seconds"] == 220
    assert recovered["progress"] == pytest.approx(22 / 30)
    assert {r["iteration"] for r in stage["checkpoint_history"]} == {0, 10, 20, 30}
    assert [a["iteration"] for a in chunk["window"]["anchors"]] == [0, 10]
    assert not (models / "study_iter_040.pt").exists()
    for i in range(33, 41):
        assert curriculum.advance_window(recovered, i, batch()) == (i == 40)
    assert cadence.comparison(recovered, 40, {}) == (20, 40)
