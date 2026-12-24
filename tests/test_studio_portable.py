"""Offline exports include only the data that the viewer can display."""

import json

import pytest

from selfplay.bushnell.metrics import aggregate_metrics
from selfplay.studio import portable
from selfplay.studio.api import STATIC
from selfplay.studio.evaluations import index_for
from selfplay.studio.portable import snapshot


@pytest.fixture
def demo():
    return json.loads((STATIC / "studio-example.json").read_bytes())


def test_complete_offline_example_retains_chart_and_replays_but_no_private_fields(demo):
    private = "private-example-path"
    demo["source_run"] = "private-run-id"
    demo["metrics"]["id"] = demo["source_run"]
    demo["metrics"]["reference"]["x_reference_game"] = private
    demo["learner_times"] = [dict(tier="Medium", seconds=5, file=private)]
    for target in (
        demo,
        demo["timing"],
        demo["metrics"],
        demo["metrics"]["reference"],
        demo["metrics"]["inference"],
        demo["evaluations"][0],
        demo["points"][0],
        demo["evaluations"][0]["frames"][1],
        demo["evaluations"][0]["frames"][1]["candidates"][0],
    ):
        target.update(notes=private, recipe={"run_root": private}, source=private)
    demo["evaluations"][0]["frames"][1]["text"] = private
    view = snapshot(demo, None, 2)
    assert "method" not in view
    assert view["id"] == "offline" and view["sample"] == 0 and view["selected"] == 2
    assert view["metrics"]["bushnell_index"] == demo["metrics"]["bushnell_index"]
    assert view["metrics"]["reference"]["y_reference_game"] == "go9x9"
    assert view["evaluations"][1:] == demo["evaluations"][1:]
    assert view["losses"] == demo["losses"]
    assert view["learner_times"] == [dict(tier="Medium", seconds=5)]
    assert "offset" not in view["points"][0]
    assert [r["game"] for r in view["evaluations"]] == [p["game"] for p in view["points"]]
    body = json.dumps(view, allow_nan=False)
    for token in (private, demo["source_run"], demo["metrics"]["design_sha256"], "training_logs"):
        assert token not in body


@pytest.mark.parametrize("schedule", ["games_and_decisions", "rolling_buffers"])
def test_comparison_history_keeps_scores_and_omits_private_match_data(demo, schedule):
    private = "private-checkpoint-path"
    demo.update(
        curriculum=True,
        profile="curriculum",
        position_checks=True,
        check_schedule=schedule,
        tier="Small",
        stages=[dict(tier="Small", status="completed")],
        recipe=dict(lag_games=16, run_root=private, post_transfer_warmup_checks=3),
        checks=[
            dict(tier="Small", reason="missing_checkpoint"),
            dict(tier="Small", reason="transfer_warmup", short=0, long=0.25, iteration=42),
            dict(
                tier="Small",
                short=0,
                long=0.5,
                iteration=129,
                step=520,
                short_step=321,
                long_step=56,
                long_elapsed=30.25,
                short_record=[0, 0, 16],
                long_positions=32810,
                long_games=1630,
                short_decisions=14520,
                path=private,
                reason=private,
            ),
        ],
    )
    view = snapshot(demo, None)
    assert view["comparison_settings"] == dict(lag_games=16, post_transfer_warmup_checks=3)
    assert view["position_checks"] and len(view["checks"]) == 2
    assert view["checks"][0]["reason"] == "transfer_warmup"
    assert view["checks"][1]["short_record"] == [0, 0, 16]
    assert view["checks"][1]["long_positions"] == 32810
    assert view["check_schedule"] == schedule
    assert view["checks"][1]["long_games"] == 1630
    assert view["checks"][1]["step"] == 520 and view["checks"][1]["short_step"] == 321
    assert view["checks"][1]["long_step"] == 56 and view["checks"][1]["long_elapsed"] == 30.25
    assert view["checks"][1]["short_decisions"] == 14520
    assert private not in json.dumps(view)


def test_report_preserves_runtime_but_no_raw_hardware_labels(demo):
    demo.update(device="cpu", search_device="cuda:1", accelerator_runtime="ROCm")
    view = snapshot(demo, None)
    assert view["accelerator_runtime"] == view["metrics"]["accelerator_runtime"] == "ROCm"
    assert view["metrics"]["search_device"] == "cuda:1"
    assert view["metrics"]["training_device"] == "cpu"
    demo.update(accelerator_runtime="private GPU", search_device="private GPU")
    assert "private GPU" not in json.dumps(snapshot(demo, None))


def test_reference_and_board_formats(demo):
    small = snapshot(demo, None)
    reference = small["metrics"]["reference"]
    assert (reference["x_reference_game"], reference["y_reference_game"]) == ("chess", "go9x9")
    assert reference["reference_run"] == "human-games-20260813"
    del demo["metrics"]["reference"]["reference_run"]
    assert snapshot(demo, None)["metrics"]["reference"]["reference_run"] == "human-games-20260813"
    assert "reference_run" not in demo["metrics"]["reference"]
    demo["metrics"]["reference"]["reference_run"] = "private-user-run"
    assert "reference_run" not in snapshot(demo, None)["metrics"]["reference"]
    fen = "8/8/8/4k3/8/8/4K3/8"
    assert portable._frame({"fen": fen, "text": "hidden"}, "chess") == {"fen": fen}
    for game, extra in [("twin_flames", {"hex": True}), ("checkers", {"kings": [0]})]:
        fields = dict(board=[[1, 0]], **extra)
        assert portable._frame(fields, game) == fields
    with pytest.raises(ValueError):
        portable._frame({"text": "hidden"}, "designed")


def test_designed_game_preserves_rotation_and_loss_curve(tmp_path):
    turn = dict(
        real_turn_index=0,
        player=0,
        value=0.3,
        action=0,
        action_label="12 o'clock",
        legal_actions=[0, 1],
        mcts_visits=[3, 1],
        q_values=[0.7, -0.5],
    )
    start = dict(board=[[0, 0, 0, 0]], board_layout="rings", action_layout="cells")
    end = dict(
        start, board=[[0, 1, 0, 0]], rotation=dict(ring=0, steps=1, private="hidden"), winning=[1]
    )
    row = dict(
        game="designed",
        game_index=0,
        move_count=1,
        turn_count=1,
        winner=0,
        turns=[turn],
        positions=[start, end],
        truncated=False,
        value_for_player_zero=1,
    )
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps(row) + "\n")
    curve = [[1, 4, 0.41, 0.3, 0.5]]
    scale = dict(tier="Small", channels=64, blocks=4, after_step=0)
    run = dict(
        game="designed",
        title="Small dial",
        profile="extended",
        status="completed",
        curriculum=True,
        tier="Small",
        scales=[dict(scale, raw="hidden")],
        losses=[0.41],
        loss_steps=[4],
        loss_curve=curve,
        loss_elapsed=[0.0],
        metrics=dict(aggregate_metrics([row]), games=1),
    )
    # Only public, recorded first decisions may travel with a report. A
    # caller-supplied openings field must never override the files.
    run["openings"] = [{"notes": "hidden"}]
    run["samples"] = []
    for i in (1, 2):
        sample = dict(stage="Training", tier="Small", game=i)
        run["samples"].append(sample)
        choice = dict(
            end,
            player=0,
            action_id=0,
            action="hidden",
            visits=3,
            total_visits=4,
            candidates=[dict(id=0, visits=3), dict(id=1, visits=1)],
        )
        (tmp_path / f"replay-{i}.json").write_text(
            json.dumps(dict(sample, frames=[start, choice], game_seed=9999))
        )
    view = snapshot(run, log)
    assert [r["game"] for r in view["openings"]] == [1, 2]
    assert view["openings"][0]["layout"] == "rings"
    assert "game_seed" not in json.dumps(view)
    assert "hidden" not in json.dumps(view)
    assert view["scales"] == [scale] and view["loss_curve"] == curve
    assert view["loss_elapsed"] == [0.0]
    with pytest.raises(ValueError):
        snapshot(dict(run, loss_elapsed=["hidden"]), log)
    assert view["points"][0]["effective_turns"] == 1
    frame = view["evaluations"][0]["frames"][1]
    assert frame["rotation"] == {"ring": 0, "steps": 1}
    assert frame["action"] == turn["action_label"] and frame["winning"] == [1]
    # A stale index of the expected length must not become a report.
    point = dict(index_for(log)[0], tension=99)
    (tmp_path / "evaluations.json").write_text(
        json.dumps(dict(games=[point], bytes=log.stat().st_size))
    )
    with pytest.raises(ValueError):
        snapshot(run, log)

    # A two-row permutation preserves all aggregate values but points to the
    # wrong board. Check each pair of axes against its actual search record.
    other = dict(row, game_index=1, turns=[dict(turn, mcts_visits=[4, 0])])
    log.write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n")
    items = [dict(p) for p in index_for(log)]
    assert items[0]["tension"] != items[1]["tension"]
    run["metrics"] = dict(aggregate_metrics([row, other]), games=2)
    assert snapshot(run, log)["points"][1]["volume"] == items[1]["volume"]
    for field in ("volume", "tension"):
        items[0][field], items[1][field] = items[1][field], items[0][field]
    (tmp_path / "evaluations.json").write_text(
        json.dumps(dict(games=items, bytes=log.stat().st_size))
    )
    with pytest.raises(ValueError):
        snapshot(run, log)


def test_partial_archive_keeps_neighbouring_game_numbers_and_selects_an_available_one(demo):
    demo["points"][0]["available"] = False
    view = snapshot(demo, None)
    assert view["selected"] == 2 and view["evaluations"][0] is None
    assert view["evaluations"][1] == demo["evaluations"][1]
    for point in demo["points"]:
        point["available"] = False
    with pytest.raises(ValueError, match="predates"):
        snapshot(demo, None)


def test_invalid_and_oversize_inputs_are_rejected_before_rendering(demo, tmp_path, monkeypatch):
    log = tmp_path / "games.jsonl"
    with pytest.raises(ValueError):
        snapshot(demo, log)
    log.write_text("invalid")
    monkeypatch.setattr(portable, "_MAX_LOG", 1)
    with pytest.raises(ValueError, match="too large"):
        snapshot(demo, log)
    with pytest.raises(ValueError):
        snapshot(dict(demo, status="running"), None)
    for choice in [0, -1, len(demo["points"]) + 1, True, 2.0]:
        with pytest.raises(ValueError):
            snapshot(demo, None, choice)
    with pytest.raises(ValueError):
        snapshot(dict(demo, evaluations=demo["evaluations"][:-1]), None)
    demo["points"][0]["moves"] += 1
    with pytest.raises(ValueError):
        snapshot(demo, None)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), {"secret": "hidden"}, "hidden", True])
def test_bad_leaf_values_never_make_it_into_the_document(demo, bad):
    demo["evaluations"][0]["frames"][1]["candidates"][0]["value"] = bad
    with pytest.raises(ValueError):
        snapshot(demo, None)


def test_offline_bot_scores_preserve_measurements_and_known_caveats_only(demo):
    private = "private score notes"
    demo["strength"] = {
        "bot": "connect4_depth5",
        "minutes": 120,
        "normalized_auc": 0.4,
        "final_expected_score": 0.5,
        "final_match": {"wins": 1, "draws": 0, "losses": 1, "folder": private},
        "baseline": dict(portable.baseline(), description=private),
        "comparison_notes": [
            "Some promotion checks used older snapshots than the March schedule.",
            private,
        ],
        "points": [
            {
                "wall_elapsed_minutes": 10,
                "reference_score": 0.4,
                "games": 32,
                "stage_tier": "Small",
                "checkpoint_path": private,
            }
        ],
    }
    view = snapshot(demo, None)
    assert view["metrics"]["game"] == "connect4"
    assert view["metrics"]["profile"] == "preview"
    score = view["strength"]
    assert private not in json.dumps(score)
    assert len(score["comparison_notes"]) == 2
    assert "older snapshots" in score["comparison_notes"][0]
    assert score["points"][0]["reference_score"] == 0.4
    assert score["baseline"]["minutes"] == 120
    demo["strength"]["normalized_auc"] = None
    assert "strength" not in snapshot(demo, None)


def test_public_search_counts_omit_private_keys_and_invalid_totals(demo):
    private = "private-test-engine"
    demo["learner_times"] = [
        dict(
            tier="Medium",
            games=3,
            examples=120,
            search_backends={"Metal Winograd FP32": 3, private: 1},
        ),
        dict(tier="Large", games=1, search_backends={"MPSGraph": 2}),
    ]
    first, second = snapshot(demo, None, 2)["learner_times"]
    assert first == dict(
        tier="Medium", games=3, examples=120, search_backends={"Metal Winograd FP32": 3}
    )
    assert second == dict(tier="Large", games=1)
