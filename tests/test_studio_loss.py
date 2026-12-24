"""Check chart statistics using the actual sequence of optimizer updates."""

import json
import statistics
from datetime import datetime, timezone

import pytest

from selfplay.studio.loss import attach_loss_curve, record_loss, start_scale


def log(folder, tier="Small", chunk=1):
    path = folder / "stages" / tier.lower() / f"chunk_{chunk:03d}" / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def record(step, n, loss, **fields):
    return (
        json.dumps(
            dict(
                stream="training",
                step=step,
                metrics=dict(training_steps=n, total_loss=loss),
                **fields,
            )
        )
        + "\n"
    )


def _metadata():
    return dict(
        training_steps=0,
        losses=[],
        chunk=1,
        stages=[dict(tier="Small", chunks=0), dict(tier="Medium", chunks=0)],
        tier="Small",
        curriculum_id="example",
    )


def test_live_curve_matches_entire_log_after_resampling_and_transfer(tmp_path):
    folder = tmp_path / "curriculum" / "example"
    data = _metadata()
    values = []
    for tier, count in (("Small", 2100), ("Medium", 172)):
        data["tier"] = tier
        start_scale(data, tier, 64, 4)
        with log(folder, tier).open("w") as output:
            for i in range(count):
                n, value = 1 + i % 7, 42 if i == 30 else i % 13 / 16
                stamp = datetime.fromtimestamp((len(values) + n) / 4, timezone.utc).isoformat()
                output.write(record(i + 1, n, value, timestamp=stamp))
                values.extend([value] * n)
                data["training_steps"] += n
                record_loss(data, value)
                if i not in (132, 341, 962, count - 1):
                    continue
                output.flush()
                current = data.copy()
                attach_loss_curve(tmp_path, current)
                rows = current["loss_curve"]
                assert 1 <= len(rows) < 240
                assert current["loss_elapsed"] == [(row[1] - 1) / 4 for row in rows]
                end = 0
                for start, finish, mean, low, high in rows:
                    assert start == end + 1
                    end = finish
                    assert all(
                        not start <= scale["after_step"] < finish for scale in data["scales"]
                    )
                    window = values[start - 1 : end]
                    assert low == min(window) and high == max(window)
                    assert mean == pytest.approx(statistics.mean(window))
                assert end == len(values)
        data["stages"][0]["chunks"] = 1


@pytest.mark.parametrize(
    "bad", [None, 42, "?", "2026-01-01T00:00:00", "1970-01-01T00:00:01Z", "1970-01-01T00:00:00Z"]
)
def test_bad_loss_timestamp_inside_a_bin_preserves_steps_and_means(tmp_path, bad):
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    path = log(tmp_path / "curriculum" / "example")
    with path.open("w") as stream:
        for i in range(500):
            stamp = bad if i == 2 else datetime.fromtimestamp(i, timezone.utc).isoformat()
            stream.write(record(i + 1, 1, 1, timestamp=stamp))
    data.update(losses=[1] * 500, training_steps=500)
    attach_loss_curve(tmp_path, data)
    assert "loss_elapsed" not in data
    assert data["loss_curve"][-1] == [497, 500, 1, 1, 1]


def test_preview_and_resume_never_reuse_the_clock_of_a_continuous_run(tmp_path):
    folder = tmp_path / "curriculum" / "example"
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    log(folder).write_text(
        "".join(
            record(i + 1, 1, 1, timestamp=datetime.fromtimestamp(i, timezone.utc).isoformat())
            for i in range(128)
        )
    )
    data.update(losses=[1] * 100, training_steps=100)
    attach_loss_curve(tmp_path, data)
    assert "loss_elapsed" not in data and "loss_curve" not in data
    data.update(losses=[1] * 128, training_steps=128)
    attach_loss_curve(tmp_path, data)
    assert data["loss_elapsed"] == list(range(128))
    (folder / "run.json").write_text(json.dumps(dict(stages=[])))
    data["resumed"] = 234
    attach_loss_curve(tmp_path, data)
    assert "loss_elapsed" not in data and data["loss_curve"][-1][1] == 128


def test_loss_curve_skips_unsaved_branch_and_handles_incomplete_line(tmp_path):
    folder = tmp_path / "curriculum" / "example"
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    for _ in range(151):
        data["training_steps"] += 1
        record_loss(data, 1)
    first = log(folder)
    first.write_text("".join(record(i + 1, 1, 1) for i in range(150)) + record(151, 1, 500))
    snapshot = data.copy()
    attach_loss_curve(tmp_path, snapshot)
    assert "loss_curve" not in snapshot  # Normal training log does not match the saved last loss.
    data.update(
        resumed=1.5, chunk=2, checks=[dict(tier="Small", iteration=151, short_iteration=150)]
    )
    data["stages"][0]["chunks"] = 1
    (folder / "run.json").write_text(
        json.dumps(
            dict(
                stages=[
                    dict(
                        tier="Small",
                        chunks=[dict(chunk_index=1, latest_iteration=150, recovery={})],
                    )
                ]
            )
        )
    )
    last = log(folder, chunk=2)
    last.write_text(record(151, 1, 1)[:-4])
    attach_loss_curve(tmp_path, data)
    assert "loss_curve" not in data
    last.write_text(record(151, 1, 1))
    attach_loss_curve(tmp_path, data)
    check = data["checks"][0]
    assert (check["short_step"], check["step"]) == (150, 151) and "elapsed" not in check
    assert data["loss_curve"][-1][1] == 151
    assert max(r[4] for r in data["loss_curve"]) == 1
    # Another resume invalidates the cursor. An incomplete archive can
    # still use the original loss samples.
    data.pop("loss_curve")
    data.update(resumed=2.5)
    first.unlink()
    attach_loss_curve(tmp_path, data)
    assert "loss_curve" not in data and len(data["losses"]) == 151


def timed(step, updates, **overrides):
    metrics = dict(
        training_steps_executed=updates,
        games_completed_since_last_step=1.0,
        iteration_seconds=0.25,
        training_seconds=0.1,
        checkpoint_seconds=0.05,
        learner_idle_seconds=0.08,
    )
    metrics.update(overrides)
    return json.dumps(dict(stream="timing", step=step, metrics=metrics)) + "\n"


def test_learner_time_follows_log_cursor_and_stage_boundaries(tmp_path):
    folder = tmp_path / "curriculum" / "example"
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    one = log(folder)
    data.update(losses=[2.5], training_steps=4)
    line = timed(1, 4)
    one.write_text(record(1, 4, 2.5) + line[:18])
    attach_loss_curve(tmp_path, data)
    assert "learner_times" not in data
    with one.open("a") as source:
        source.write(line[18:] + record(2, 2, 1.8) + timed(2, 2))
    attach_loss_curve(tmp_path, data)
    assert data["learner_times"][0]["updates"] == 4  # File advanced beyond status.
    snapshot = data["learner_times"]
    data.update(losses=[2.5, 1.8], training_steps=6)
    attach_loss_curve(tmp_path, data)
    assert data["learner_times"] == [
        dict(
            tier="Small",
            updates=6,
            iterations=2,
            games=2,
            seconds=0.5,
            training=0.2,
            waiting=0.16,
            checkpoint=0.1,
        )
    ]
    assert snapshot[0]["updates"] == 4
    start_scale(data, "Medium", 128, 8)
    data["stages"][0]["chunks"] = 1
    data.update(tier="Medium", losses=[2.5, 1.8, 1.9], training_steps=8)
    log(folder, "Medium").write_text(record(1, 2, 1.9) + timed(1, 2))
    for _ in range(2):
        attach_loss_curve(tmp_path, data)
        assert [x["updates"] for x in data["learner_times"]] == [6, 2]
        assert [x["tier"] for x in data["learner_times"]] == ["Small", "Medium"]
        assert "loss_curve" not in data  # Keep short histories at full resolution.


@pytest.mark.parametrize(
    "bad",
    [
        timed(2, 1),
        timed(1, 3),
        timed(1, 1, training_seconds=0.3),
        timed(1, 1, checkpoint_seconds=float("nan")),
        timed(1, 1, learner_idle_seconds=-0.1),
        timed(1, 1, games_completed_since_last_step=2.2),
        '{"stream":"timing"}\n',
        "",
    ],
)
def test_missing_or_damaged_timing_preserves_the_loss_series(tmp_path, bad):
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    path = log(tmp_path / "curriculum" / "example")
    path.write_text(
        record(1, 1, 1) + bad + "".join(record(i, 1, 1) + timed(i, 1) for i in range(2, 129))
    )
    data.update(losses=[1] * 128, training_steps=128)
    attach_loss_curve(tmp_path, data)
    assert data["loss_curve"][-1][1] == 128
    assert "learner_times" not in data


def test_recovery_excludes_uncommitted_timing(tmp_path):
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    folder = tmp_path / "curriculum" / "example"
    log(folder).write_text(
        record(1, 2, 1.5) + timed(1, 2) + record(2, 3, 200) + timed(2, 3, iteration_seconds=1000)
    )
    log(folder, chunk=2).write_text(record(2, 4, 1) + timed(2, 4))
    recovery = dict(recovery=True, latest_iteration=1, chunk_index=1)
    (folder / "run.json").write_text(
        json.dumps(dict(stages=[dict(tier="Small", chunks=[recovery])]))
    )
    data.update(losses=[1.5, 1], training_steps=6, resumed=5, chunk=2)
    attach_loss_curve(tmp_path, data)
    assert data["learner_times"][0]["seconds"] == 0.5
    assert data["learner_times"][0]["updates"] == 6


def test_versions_use_real_update_counts_after_rebinning_and_transfer(tmp_path):
    folder = tmp_path / "curriculum" / "example"
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    log(folder).write_text(
        "".join(
            record(i, 1 + i % 2, 1, timestamp=datetime.fromtimestamp(i, timezone.utc).isoformat())
            for i in range(1, 401)
        )
    )
    data.update(losses=[1] * 400, training_steps=600)
    # Opponents may be announced after their readings have left the live display.
    attach_loss_curve(tmp_path, data)
    assert 5 not in [row[1] for row in data["loss_curve"]]
    data["stages"][0]["chunks"] = 1
    data["tier"] = "Medium"
    start_scale(data, "Medium", 128, 8)
    log(folder, "Medium").write_text(
        "".join(
            record(i, n, 2, timestamp=datetime.fromtimestamp(i + 400, timezone.utc).isoformat())
            for i, n in enumerate((2, 8, 1), 1)
        )
    )
    data.update(training_steps=611, losses=[1] * 400 + [2] * 3)
    data["checks"] = [
        dict(tier=t, iteration=3, short_iteration=2, long_iteration=0) for t in ("Small", "Medium")
    ]
    attach_loss_curve(tmp_path, data)
    small, medium = data["checks"]
    assert (small["long_step"], small["short_step"], small["step"]) == (0, 3, 5)
    assert (small["long_elapsed"], small["short_elapsed"], small["elapsed"]) == (0, 1, 2)
    assert (medium["long_step"], medium["short_step"], medium["step"]) == (600, 610, 611)
    assert (medium["long_elapsed"], medium["short_elapsed"], medium["elapsed"]) == (399, 401, 402)


def test_versions_never_guess_missing_iterations(tmp_path):
    folder = tmp_path / "curriculum" / "example"
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    log(folder).write_text(record(1, 2, 1) + record(3, 4, 2))
    check = dict(tier="Small", iteration=3, short_iteration=2, long_iteration=1)
    data.update(training_steps=6, losses=[1, 2], checks=[check])
    attach_loss_curve(tmp_path, data)
    assert data["checks"] == [check]


def finished(step, games=1, **counts):
    m = {"games": games, **{"games_finished_" + k: v for k, v in counts.items()}}
    return json.dumps(dict(stream="self_play", step=step, metrics=m)) + "\n"


def test_hybrid_search_has_its_own_finished_game_count(tmp_path):
    data = _metadata()
    start_scale(data, "Medium", 128, 8)
    data.update(losses=[2.5], training_steps=4)
    path = log(tmp_path / "curriculum" / "example")
    path.write_text(finished(1, metal_hybrid_fp32=1) + record(1, 4, 2.5) + timed(1, 4))
    attach_loss_curve(tmp_path, data)
    assert data["learner_times"][0]["search_backends"] == {"Metal hybrid FP32": 1}


def test_finished_search_engines_match_the_committed_iteration(tmp_path):
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    data.update(losses=[2.5], training_steps=4)
    path = log(tmp_path / "curriculum" / "example")
    line = timed(1, 4, games_completed_since_last_step=3, examples_added_since_last_step=148)
    path.write_text(
        finished(1, 3, metal_winograd_fp32=2, pytorch=1) + record(1, 4, 2.5) + line[:18]
    )
    attach_loss_curve(tmp_path, data)
    assert "learner_times" not in data
    with path.open("a") as out:
        out.write(line[18:] + finished(2, mpsgraph=1) + record(2, 2, 1.8))
        out.write(timed(2, 2, examples_added_since_last_step=60))
    attach_loss_curve(tmp_path, data)
    first = data["learner_times"][0]
    assert first["search_backends"] == {"Metal Winograd FP32": 2, "PyTorch": 1}
    assert first["examples"] == 148
    data.update(losses=[2.5, 1.8], training_steps=6)
    for _ in range(2):
        attach_loss_curve(tmp_path, data)
        row = data["learner_times"][0]
        assert row["search_backends"] == {**first["search_backends"], "MPSGraph": 1}
        assert row["examples"] == 208
        assert row["games"] == 4
    assert "MPSGraph" not in first["search_backends"]


@pytest.mark.parametrize(
    "extra",
    [
        finished(2, pytorch=1),
        finished(1, 2, mpsgraph=2),
        finished(1, mpsgraph=-1),
        finished(1, pytorch=1.1),
        finished(1, pytorch=True),
        finished(1, mpsgraph=1, pytorch=1),
        finished(1, unknown=1),
        '{"stream":"self_play", "games_finished_mpsgraph": \n',
    ],
)
def test_optional_search_data_cannot_invalidate_time_or_loss(tmp_path, extra):
    data = _metadata()
    start_scale(data, "Small", 64, 4)
    data.update(losses=[2.5], training_steps=4)
    path = log(tmp_path / "curriculum" / "example")
    path.write_text(extra + record(1, 4, 2.5) + timed(1, 4, examples_added_since_last_step="bad"))
    attach_loss_curve(tmp_path, data)
    row = data["learner_times"][0]
    assert row["updates"] == 4 and row["games"] == 1
    assert "search_backends" not in row and "examples" not in row
