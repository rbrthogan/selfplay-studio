from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from selfplay.studio import curriculum
from selfplay.studio.api import EXAMPLES
from selfplay.studio.jobs import create, describe, load, prepare_resume
from selfplay.studio.loss import record_loss, restore_scales, start_scale
from selfplay.studio.worker import Run, execute
from selfplay.training import curriculum as core
from selfplay.training.checkpoints import load_checkpoint_payload


@pytest.mark.parametrize("profile", ["extended", "curriculum"])
def test_profile_preserves_controller_budget(tmp_path, profile):
    path = create(tmp_path, "# C4\n<!-- selfplay: connect4 -->", profile, device="cpu")
    run = Run(path)
    run.data["game"] = "connect4"
    settings = curriculum.recipe(run)
    assert settings.self_play_workers == 16
    assert settings.plateau_expected_score_threshold == pytest.approx(0.60)
    if profile == "extended":
        assert settings.minimum_dwell_minutes == 20
        assert settings.post_transfer_warmup_checks == 0
        assert settings.chunk_minutes == 10 and settings.max_wall_clock_minutes == 120
        assert settings.probe_rollouts == 32
        assert settings.plateau_confirmations_required == 2 and settings.lag_games == 32
    else:
        assert settings.chunk_minutes == 60 and settings.max_wall_clock_minutes is None
        assert settings.minimum_dwell_minutes == settings.final_stage_dwell_minutes == 0
        assert settings.post_transfer_warmup_checks == 3
        assert settings.plateau_confirmations_required == 3 and settings.lag_games == 16
        assert settings.max_start_tier == "Medium" and settings.max_tier == "XLarge"


@pytest.mark.parametrize("final", [False, True])
def test_post_transfer_warmup_counts_completed_pairs_then_requires_a_fresh_streak(tmp_path, final):
    recipe = dict(
        post_transfer_warmup_checks=3,
        plateau_expected_score_threshold=0.6,
        plateau_confirmations_required=3,
        run_forever_at_max_tier=False,
    )
    stage = core.empty_stage_manifest("Medium")
    runner = curriculum.StudioRunner(tmp_path, dict(recipe=recipe, stages=[{}, stage]))
    stage["decisions"].extend([{"reason": "missing_checkpoint"}, {"short_match": {"score": 1}}])

    def check(index=1, score=0.5):
        decision = dict(
            stage_index=index,
            short_match=dict(expected_score=score),
            long_match=dict(expected_score=0.5),
            promote=False,
            stop=False,
        )
        runner._apply_comparison(stage, decision, is_final_stage=final)
        stage["decisions"].append(decision)
        return decision

    for i, score in enumerate([0.75, 0.5, 0.5]):
        reading = check(score=score)
        assert reading["reason"] == "transfer_warmup"
        assert not reading["promote"] and not reading["stop"]
        assert reading["consecutive_plateau_checks"] == stage["consecutive_plateau_checks"] == 0
        if i == 1:
            # The saved decisions alone determine the remaining warm-up.
            manifest = json.loads(json.dumps(runner.manifest))
            runner = curriculum.StudioRunner(tmp_path, manifest)
            stage = manifest["stages"][1]

    assert check()["consecutive_plateau_checks"] == 1
    assert check(score=0.625)["consecutive_plateau_checks"] == 0
    assert check()["consecutive_plateau_checks"] == 1
    assert check()["consecutive_plateau_checks"] == 2
    confirmed = check()
    assert confirmed["consecutive_plateau_checks"] == 3
    assert confirmed["stop"] is final and confirmed["promote"] is not final


def test_volume_counts_choices_per_game_without_multiplying_wide_action_spaces():
    forced = SimpleNamespace(action_mask=[0, 0, 1])
    choice = SimpleNamespace(action_mask=[1, 0, 1])
    wide = SimpleNamespace(action_mask=[1] * 200)
    games = [
        {"examples": [forced, forced, forced]},
        {"examples": [wide, forced, choice]},
        {"examples": [choice] * 100},
    ]
    assert curriculum.decision_metrics(games, cap=5) == {"credited_decisions_since_last_step": 7}


@pytest.mark.parametrize(
    "choices,expected_games",
    [(0, 3072), (5, 2458), (20, 1536), (40, 1024)],
)
def test_game_and_decision_pace_bounds_extreme_game_lengths(choices, expected_games):
    window = curriculum.new_window(100, "Small", 7680, curriculum.GAME_CHECKS)
    assert window["game_target"] == 1536
    assert window["decision_target"] == 30720
    assert window["decision_cap"] == 40
    timing = dict(
        games_completed_since_last_step=1,
        examples_added_since_last_step=max(choices, 1),
        credited_decisions_since_last_step=choices,
        reference_snapshot_saved=True,
    )
    for n in range(1, expected_games + 1):
        assert curriculum.advance_window(window, 100 + n, timing) == (n == expected_games)
    assert window["middle_games"] == (expected_games + 1) // 2
    assert window["middle_decisions"] == choices * window["middle_games"]


def test_volume_uses_tier_and_game_capacity_and_ignores_replay_reuse():
    assert curriculum.volume_targets("Medium", 15000) == (1920, 60000)
    window = curriculum.new_window(0, "Small", 8192, curriculum.GAME_CHECKS)
    assert window["game_target"] == 1536 and window["decision_target"] == 32768
    assert window["decision_cap"] == 42
    timing = dict(
        games_completed_since_last_step=0,
        examples_added_since_last_step=0,
        credited_decisions_since_last_step=0,
        training_steps_executed=1000,
        reference_snapshot_saved=True,
    )
    assert not curriculum.advance_window(window, 1, timing)
    assert window["progress"] == 0


def test_volume_counts_fresh_examples_and_waits_for_a_midpoint_snapshot():
    window = curriculum.new_window(111, "Small", 8192, None)

    def observe(step, added, saved):
        timing = {
            "examples_added_since_last_step": added,
            "reference_snapshot_saved": saved,
            "replay_example_count": 8192,
            "training_steps_executed": 500,
        }
        return curriculum.advance_window(window, step, timing)

    assert not observe(112, 0, True)
    assert window["positions"] == 0
    assert not observe(113, 16384, False)
    assert "middle" not in window
    assert not observe(114, 55, True)
    assert window["middle"] == 114 and window["middle_positions"] == 16439
    assert not observe(115, 16328, False)
    assert observe(116, 10, False)
    assert window["positions"] == 32777


@pytest.mark.parametrize("balanced", [False, True])
def test_recover_position_window_drops_abandoned_examples_and_keeps_both_references(
    tmp_path, balanced
):
    stage = core.empty_stage_manifest("Small")
    stage["chunks"].append({"latest_iteration": 420, "recovery": {}})
    folder = tmp_path / "chunk"
    models = folder / "checkpoints"
    models.mkdir(parents=True)
    (folder / "bootstrap.pt").touch()
    window = dict(start=100, positions=0, target=1000)
    if balanced:
        window = dict(
            start=100,
            games=0,
            positions=0,
            decisions=0,
            progress=0,
            game_target=1000,
            decision_target=1000,
            decision_cap=2,
        )
    chunk = dict(run_dir=str(folder), window=window)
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
        for i in range(101, 501):
            (models / f"study_iter_{i:03}.pt").touch()
            metrics = {
                "examples_added_since_last_step": 3,
                "reference_snapshot_saved": 1,
                "games_completed_since_last_step": 3,
                "credited_decisions_since_last_step": 3,
            }
            log.write(json.dumps(dict(step=i, stream="timing", metrics=metrics)) + "\n")
    # Simulate the scratch pruning before a crash, then recover the durable weights.
    runner.studio = SimpleNamespace(data={"profile": "curriculum"})
    runner.window = dict(start=100, middle=267, middle_positions=501, positions=1200, target=1000)
    runner.trim_scratch(500)
    runner.window = None
    runner._update_stage_history(stage, folder)
    assert stage["window"]["positions"] == 960
    assert not curriculum.check_due(stage["window"])
    assert [r["iteration"] for r in stage["checkpoint_history"]] == [100, 267]
    assert [p.name for p in models.glob("*.pt")] == ["study_iter_267.pt"]
    assert (folder / "bootstrap.pt").exists()
    decision = {}
    stage["chunks"].append(dict(latest_iteration=435))
    if balanced:
        assert stage["window"]["progress"] == 0.96
        assert stage["window"]["games"] == stage["window"]["decisions"] == 960
        assert stage["window"]["middle_games"] == stage["window"]["middle_decisions"] == 501
    for step in range(421, 436):
        curriculum.advance_window(stage["window"], step, metrics)
    assert curriculum.check_due(stage["window"])
    assert runner.comparison_lags(stage, decision) == (168, 335)
    assert decision["short_positions"] == 504 and decision["long_positions"] == 1005
    if balanced:
        assert decision["short_games"] == 504 and decision["long_decisions"] == 1005


def _check_device(model, expected):
    actual, selected = next(model.parameters()).device, torch.device(expected)
    assert actual.type == selected.type
    if selected.index is not None:
        assert actual.index == selected.index


class _CheckedReplay:
    """Check actual search tensors inside the spawned process, then save the replay."""

    def __init__(self, observer, device):
        self.observer = observer
        self.device = torch.device(device)

    def begin_game(self, iteration, version, seed):
        self.observer.begin_game(iteration, version, seed)

    def __call__(self, number, move, result):
        _check_device(move.tree.evaluator.model, self.device)
        self.observer(number, move, result)


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "mps"])
def test_real_actors_interrupt_resume_promote_and_finish(tmp_path, monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm GPU")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires Apple MPS")
    # Compress only the test's time and lag horizons. This exercises the real
    # learner, actor, optimizer reload, two lag opponents and model scaler.
    original_recipe = curriculum.recipe
    build_config = curriculum.StudioRunner.build_chunk_config
    observe = curriculum.StudioRunner.on_iteration
    make_pipeline = curriculum.StudioRunner.make_pipeline

    def checked_pipeline(self, config):
        pipeline = make_pipeline(self, config)
        assert pipeline.torch_trainer.value_guard.version == 3 and pipeline.smooth_transfer_depth
        assert pipeline.replay_reserve and pipeline.replay_reserve.games > 0
        _check_device(pipeline.model, device)
        pipeline.actor_observer = _CheckedReplay(pipeline.actor_observer, device)
        return pipeline

    def short_recipe(run):
        settings = original_recipe(run)
        settings.max_tier = "Micro"
        settings.max_start_tier = "Nano"
        settings.probe_rollouts = 4
        settings.iterations_per_chunk = 16
        settings.self_play_workers = 2
        settings.minimum_dwell_minutes = 0
        settings.final_stage_dwell_minutes = 0
        settings.plateau_expected_score_threshold = 1.0
        settings.plateau_confirmations_required = 1
        settings.post_transfer_warmup_checks = 1
        settings.lag_games = 2
        settings.lag_workers = 2
        settings.max_wall_clock_minutes = 1
        return settings

    def small_config(self, **kwargs):
        config = build_config(self, **kwargs)
        config.mcts.simulations = 5
        # Force each tiny chunk to collect fresh positions before promotion.
        config.training.batch_size = config.training.replay_warmup_examples = 64
        config.training.max_replay_passes_per_game = 1.0
        config.training.steps_per_epoch = 2
        config.training.actor_sync_interval = 1
        config.evaluation.compare_with_checkpoint_lags = [1, 2]
        return config

    def interrupt(self, *args):
        (self.studio.path / "stop").touch()
        return observe(self, *args)

    monkeypatch.setattr(curriculum, "recipe", short_recipe)
    monkeypatch.setattr(curriculum.cadence, "buffer_targets", lambda tier, capacity: (2, 2))
    # Keep all hardware paths on the same small, genuinely batched workload.
    monkeypatch.setattr(curriculum, "actor_widths", lambda *args: {"Nano": 2, "Micro": 2})
    monkeypatch.setattr(curriculum.StudioRunner, "make_pipeline", checked_pipeline)
    monkeypatch.setattr(curriculum.StudioRunner, "build_chunk_config", small_config)
    monkeypatch.setattr(core, "tier_normalized_checkpoint_lags", lambda _tier: [1, 2])
    monkeypatch.setattr(curriculum.StudioRunner, "on_iteration", interrupt)
    text = (EXAMPLES / "lanterns-offline.md").read_text(encoding="utf-8")
    path = create(tmp_path, text, "curriculum", device=device, evaluation_games=4)
    assert execute(path) == 130
    assert describe(path)["can_resume"]
    manifest = path / "curriculum" / describe(path)["curriculum_id"] / "run.json"
    first = load(manifest)
    assert first["latest_iteration"] == 1
    durable = Path(first["latest_global_checkpoint"])
    hidden = durable.with_suffix(".missing")
    durable.rename(hidden)
    assert not describe(path)["can_resume"]
    hidden.rename(durable)
    assert describe(path)["can_resume"]
    checkpoint = load_checkpoint_payload(first["latest_global_checkpoint"])
    assert checkpoint["optimizer_state_dict"] and checkpoint["replay_buffer_state"]
    assert checkpoint["config"]["rules_js"]
    assert checkpoint["config"]["self_play"]["inference_batch_size"] == 2
    engine = describe(path)["engine"]
    assert checkpoint["config"]["self_play"]["search_input_mode"] == engine["mode"]
    monkeypatch.setattr(curriculum.StudioRunner, "on_iteration", observe)
    prepare_resume(tmp_path, path)
    assert execute(path) == 0
    data = describe(path)
    assert data["status"] == "completed" and not data["can_resume"]
    assert data["engine"] == data["metrics"]["engine"] == engine
    assert data["tiers"] == ["Nano", "Micro"]
    assert data["value_guard"] == 3 and data["replay_games"] >= 2
    assert data["mean_games_per_batch"] >= data["min_games_per_batch"] > 1
    assert data["tier"] == "Micro" and data["stop_reason"] == "final_plateau_confirmed"
    assert [item["reason"] for item in data["checks"]] == [
        "plateau_confirmed",
        "transfer_warmup",
        "final_plateau_confirmed",
    ]
    assert all(0 <= item["short"] <= 1 and 0 <= item["long"] <= 1 for item in data["checks"])
    assert data["checks"][1]["consecutive_plateau_checks"] == 0
    assert data["check_schedule"] == "rolling_buffers"
    assert data["check_plan"]["sample_games"] == 4
    warmup, last = data["checks"][1:]
    assert warmup["buffers"] == 1
    assert last["buffers"] == curriculum.cadence.next_interval(
        [dict(warmup, short_match=True, long_match=True)]
    )
    if last["buffers"] <= 2:
        assert last["short_iteration"] == warmup["iteration"]
    else:
        assert last["short_iteration"] > warmup["iteration"]
    assert last["long_iteration"] == (warmup["iteration"] if last["buffers"] == 4 else 0)
    assert data["checks"][2]["buffer_seconds"] > 0
    for i, item in enumerate(data["checks"]):
        if i < 2:
            assert (item["short_iteration"], item["long_iteration"]) == (1, 0)
        assert item["long_iteration"] < item["short_iteration"] < item["iteration"]
        assert item["long_positions"] > item["short_positions"] > 0
        assert item["long_games"] > item["short_games"] > 0
        assert item["long_decisions"] >= item["short_decisions"] > 0
        assert sum(item["short_record"]) == sum(item["long_record"]) == 2
    history = load(manifest)
    first, second = history["stages"]
    assert (
        first["chunks"][1]["initial_checkpoint"]
        == first["chunks"][0]["manifest"]["latest_global_checkpoint"]
    )
    assert second["chunks"][0]["transfer_checkpoint"] == first["final_checkpoint"]
    for stage in history["stages"]:
        assert Path(stage["final_checkpoint"]).is_file()
        assert stage["status"] == "completed"
        assert 2 <= stage["final_iteration"] <= 16
    assert data["metrics"]["games"] == 4
    assert "run_root" not in data["metrics"]["recipe"]
    assert data["metrics"]["training_device"] == data["metrics"]["search_device"] == device
    assert data["metrics"]["actor_processes"] == {"Nano": 1, "Micro": 1}
    assert data["metrics"]["seconds"]["self_play"] is None
    assert data["metrics"]["seconds"]["curriculum"] > 0
    executed = sum(
        json.loads(line)["metrics"]["training_steps_executed"]
        for log in manifest.parent.glob("stages/*/chunk_*/metrics.jsonl")
        for line in log.read_text().splitlines()
        if json.loads(line)["stream"] == "timing"
    )
    assert 4 <= executed <= 64
    assert data["metrics"]["training_steps"] == executed
    small_steps = sum(
        row["metrics"]["training_steps_executed"]
        for log in manifest.parent.glob("stages/nano/chunk_*/metrics.jsonl")
        for line in log.read_text().splitlines()
        if (row := json.loads(line))["stream"] == "timing"
    )
    assert (
        data["scales"]
        == data["metrics"]["scales"]
        == [
            {"tier": "Nano", "channels": 32, "blocks": 2, "after_step": 0},
            {"tier": "Micro", "channels": 48, "blocks": 3, "after_step": small_steps},
        ]
    )
    # Each trained network plays a separate, equally sized Bushnell sample.
    # The published games, replays and last curve point all describe Micro.
    curve = data["mastery"]
    assert 2 < len(curve) <= 4
    assert [row["tier"] for row in curve if row["training_steps"] in (small_steps, executed)] == [
        "Nano",
        "Micro",
    ]
    for key in ("training_steps", "training_games"):
        assert [row[key] for row in curve] == sorted({row[key] for row in curve})
    assert curve[-1]["training_games"] == data["games"]
    assert "opening_check" not in data
    assert all(row["games"] == 4 for row in curve)
    assert "mastery_progress" not in data
    assert data["metrics"]["seconds"]["mastery"] > 0
    assert all(value == data["metrics"][key] for key, value in curve[-1].items())
    assert len((path / "games.jsonl").read_text().splitlines()) == 4
    if device == "cpu":
        from selfplay.studio.mastery import backfill
        from selfplay.studio.portable import snapshot

        original = (path / "summary.json").read_bytes()
        assert backfill(path) == curve
        adaptive = backfill(path, openings=True)
        data["opening_check"] = adaptive
        assert adaptive["version"] == 1
        assert [row["tier"] for row in adaptive["points"]] == ["Nano", "Micro"]
        assert all(row["games"] == 4 for row in adaptive["points"])
        assert (path / "summary.json").read_bytes() == original
        curve[0]["checkpoint"] = "private.pt"
        adaptive["points"][0]["checkpoint"] = "private.pt"
        view = snapshot(data, path / "games.jsonl")
        assert "checkpoint" not in view["opening_check"]["points"][0]
        assert view["opening_check"]["choices"] == adaptive["choices"]
        assert "checkpoint" not in view["mastery"][0]
        assert view["mastery"][0]["training_games"] == curve[0]["training_games"]
        assert view["mastery"][1]["most_common_count"] == curve[1]["most_common_count"]
        assert view["mastery"][0]["Mean_Tension"] == curve[0]["Mean_Tension"]
    # Even old workers without stored boundaries get markers during a live run.
    saved = data.pop("scales")
    data["stages"][-1]["status"] = "running"
    restore_scales(path, data)
    assert data["scales"] == saved
    training = [s for s in data["samples"] if s["stage"] == "Training"]
    assert {s.get("tier") for s in training} == {"Nano", "Micro"}
    assert all(s["game"] is None and s["game_seed"] is not None for s in training)
    assert all(0 <= s["source_iteration"] <= 16 and s["chunk"] >= 1 for s in training)
    assert data["samples"][-1]["stage"] == "Evaluation"


def test_loss_history_preserves_scale_boundaries_and_extremes():
    data = {"training_steps": 0, "losses": []}
    for i in range(12000):
        if i in (0, 100):
            start_scale(data, "Small", 64, 4)
        if i == 1500:
            start_scale(data, "Medium", 128, 8)
        data["training_steps"] += 2
        record_loss(data, 12.0 if i == 60 else 1.0)
    assert [s["after_step"] for s in data["scales"]] == [0, 3000]
    assert len(data["losses"]) == len(data["loss_steps"]) <= 600
    assert data["loss_steps"] == sorted(set(data["loss_steps"]))
    assert {2, 122, 3000, 3002, 24000} <= set(data["loss_steps"])
    assert max(data["losses"]) == 12.0
    assert sum(step < 3000 for step in data["loss_steps"]) >= 20


def test_incomplete_archives_do_not_guess_a_scale_boundary(tmp_path):
    data = dict(
        curriculum_id="example",
        training_steps=545,
        tier="Medium",
        stages=[{"tier": "Small", "status": "completed", "chunks": 2}, {"tier": "Medium"}],
    )
    restore_scales(tmp_path, data)
    assert "scales" not in data


@pytest.mark.parametrize("measured", [False, True])
def test_benchmark_saves_exact_pre_promotion_lags(tmp_path, monkeypatch, measured):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import MeasuredRunner

    from selfplay.training.continuous import ContinuousAlphaZeroPipeline

    path = create(tmp_path, "# C4\n<!-- selfplay: connect4 -->", "extended", device="cpu")
    run = Run(path)
    run.data["game"] = "connect4"
    cls = MeasuredRunner if measured else curriculum.StudioRunner
    runner = cls.create(curriculum.recipe(run), link_latest=False)
    runner.studio = run
    runner.manifest["stage_tiers"] = ["Small", "Medium", "Large"]
    for tier in runner.manifest["stage_tiers"]:
        config = runner.build_chunk_config(
            tier=tier,
            probe=runner.manifest["probe"],
            experiment_name="benchmark",
            run_dir=tmp_path / "runs",
            checkpoint_dir=tmp_path / "checkpoints",
            chunk_minutes=10,
        )
        assert config.training.max_replay_passes_per_game == 8
        pipeline = ContinuousAlphaZeroPipeline.__new__(ContinuousAlphaZeroPipeline)
        pipeline.config = config
        assert config.training.actor_sync_interval == 16
        assert [i for i in range(1, 101) if pipeline._should_save_resume_checkpoint(i)] == [100]
        assert pipeline._should_save_reference_snapshot(config.training.iterations)
        if tier == "Large":
            expected = list(range(10, 101, 10)) if measured else []
        else:
            expected = list(range(1, 101))
        assert [i for i in range(1, 101) if pipeline._should_save_reference_snapshot(i)] == expected

    check = curriculum.check_summary(
        {
            "short_match": {
                "checkpoint_a": {"iteration": 167},
                "checkpoint_b": {"iteration": 127},
                "expected_score": 0.53125,
            },
            "long_match": {
                "checkpoint_a": {"iteration": 167},
                "checkpoint_b": {"iteration": 87},
                "expected_score": 0.5,
            },
        }
    )
    assert (check["iteration"], check["short_lag"], check["long_lag"]) == (167, 40, 80)


def test_scoring_uses_only_snapshots_within_the_horizon(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import reuse_scores, select_points

    args = SimpleNamespace(interval=5, games=32, final_games=128)
    records = [
        dict(wall_elapsed_minutes=t, iteration=i, checkpoint_path=f"{i}.pt", stage_tier="Small")
        for i, t in enumerate([0, 4.9, 5.1, 9.99, 10.1])
    ]
    points = select_points(records, 10, args)
    assert [point["iteration"] for point in points] == [0, 1, 3]
    assert [point["games"] for point in points] == [32, 32, 128]
    with pytest.raises(ValueError, match="No checkpoint"):
        select_points(records[1:], 10, args)
    report = dict(bot="connect4_depth5", minutes=10, id="case", checked=0, points=points)
    archive = dict(
        report,
        points=[dict(p, reference_score=0.25, metrics={}, evaluation_seconds=1.0) for p in points],
    )
    archive["points"][1]["games"] = 64
    archive["points"][2].update(records[-1])
    reuse_scores(archive, report)
    assert report["checked"] == 1
    assert points[0]["reference_score"] == 0.25
    assert all("reference_score" not in p for p in points[1:])
    with pytest.raises(ValueError, match="different experiment"):
        reuse_scores(dict(archive, id="other"), report)


def test_step_auc_and_the_archived_march_score(monkeypatch):
    from selfplay.studio.strength import baseline, normalized_step_auc, public_report, unique_scores

    reference = baseline()
    assert reference["final_expected_score"] == 53 / 128
    assert len(reference["points"]) == 20
    assert normalized_step_auc(reference["points"], 120) == pytest.approx(0.31732671921332467)
    assert normalized_step_auc(reference["points"], 120) == reference["normalized_auc"]
    points = [
        dict(
            wall_elapsed_minutes=t,
            target_wall_minutes=t,
            checkpoint_path=name,
            games=games,
            reference_score=score,
        )
        for t, name, games, score in [
            (0, "a", 32, 0),
            (3, "b", 32, 1),
            (3, "b", 128, 0.5),
            (11, "c", 128, 1),
        ]
    ]
    assert len(unique_scores(points)) == 3
    assert normalized_step_auc(points, 10) == 0.35
    result = public_report(
        dict(
            minutes=10,
            checked=4,
            baseline=reference,
            normalized_auc=0.5,
            points=points,
            final_expected_score=1,
            bot="connect4_depth5",
        )
    )
    assert result["outside_horizon"] and len(result["points"]) == 2
    assert result["normalized_auc"] is None and result["final_expected_score"] is None

    directory = Path(__file__).parents[1] / "output" / "benchmarks"
    if (directory / "curriculum_benchmark_eval.log").exists():
        monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
        from benchmark_march import reproduce

        archive = reproduce(directory)
        scores = {k: round(v["normalized_auc"], 4) for k, v in archive["arms"].items()}
        assert scores == {
            "fixed_percent": 0.3130,
            "tier_normalized_lag": 0.3173,
            "wallclock_lag": 0.3116,
            "hybrid_bounded_plateau": 0.2728,
        }
        assert archive["arms"]["tier_normalized_lag"]["points"] == reference["points"]


def test_checkpoint_selection_charges_comparison_time_without_sampling_the_gap(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import select_points

    # Seven minutes on the trainer plus three for controller checks. A later
    # snapshot crosses the budget and must never be scored within ten minutes.
    records = [
        dict(wall_elapsed_minutes=wall, training_elapsed_minutes=train, iteration=i)
        for i, (train, wall) in enumerate([(0, 0), (4.8, 4.8), (6.9, 9.9), (7.2, 10.2)])
    ]
    args = SimpleNamespace(interval=5, games=32, final_games=128)
    points = select_points(records, 10, args)
    assert [p["target_training_minutes"] for p in points] == [0, 5, 6.9]
    assert [p["wall_elapsed_minutes"] for p in points] == [0, 4.8, 9.9]
    assert [p["games"] for p in points] == [32, 32, 128]


def test_cpu_bot_ranges_keep_game_seeds_seats_and_match_results(monkeypatch, tmp_path):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import score, score_range, scoring_tasks

    from selfplay.config import ExperimentConfig, ModelConfig
    from selfplay.models import BoardGameNetwork
    from selfplay.training.checkpoints import save_checkpoint
    from selfplay.training.pipeline import AlphaZeroPipeline

    torch.manual_seed(7)
    point = dict(games=5, iteration=42, checkpoint_path=str(tmp_path / "weights.pt"))
    cfg = ExperimentConfig(game="connect4", experiment_name="bot", seed=7)
    cfg.model = ModelConfig(channels=8, residual_blocks=1, value_hidden_size=16)
    cfg.mcts.simulations = 3
    cfg.evaluation.random_opening_moves = 4
    cfg.evaluation.max_moves_per_game = 14
    model = BoardGameNetwork((5, 6, 7), 7, cfg.model)
    save_checkpoint(Path(point["checkpoint_path"]), model, cfg, 42)
    full = score(point, 5, tmp_path)
    assignments = list(scoring_tasks([point], 2))
    assert [(start, count) for _, start, count in assignments] == [(0, 3), (3, 2)]
    rows = []
    for record, start, count in assignments:
        games, _ = score_range(record, start, count, tmp_path)
        rows.extend(games)
    assert AlphaZeroPipeline._summarize_match_results("vs_bot", rows) == full["metrics"]
    assert rows == score_range(point, 0, 5, tmp_path)[0]


def test_strength_requires_measured_start_and_finished_training(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import comparison_notes, validate_archive

    from selfplay.studio.strength import baseline, match_summary, normalized_step_auc

    initial = {"wall_elapsed_minutes": 0.0, "iteration": 0}
    trained = {"wall_elapsed_minutes": 109.0, "iteration": 7, "reference_score": 0.45}
    with pytest.raises(ValueError, match="start of training"):
        normalized_step_auc([trained], 120)
    data = dict(
        profile="extended",
        game="connect4",
        status="completed",
        max_minutes=120,
        stop_reason="max_wall_clock_limit",
        training_steps=1000,
        elapsed_training=7201,
        tiers=["Small", "Medium", "Large"],
        recipe=dict(
            seed=7,
            chunk_minutes=10,
            probe_rollouts=32,
            lag_games=32,
            minimum_dwell_minutes=20,
            plateau_expected_score_threshold=0.6,
            plateau_confirmations_required=2,
        ),
        checks=[dict(short=0.5, short_lag=48, long_lag=96, tier="Small")],
    )
    # A final controller check can use the rest of the budget after the last update.
    archive = dict(records=[initial, trained], interval_minutes=5)
    validate_archive(data, archive, 5)
    validate_archive(data, archive, 10)
    for interval in (1, 7):
        with pytest.raises(ValueError, match="multiple"):
            validate_archive(data, archive, interval)
    for change in (
        {"status": "stopped"},
        {"training_steps": 0},
        {"stop_reason": "final_plateau_confirmed"},
        {"elapsed_training": 6000},
        {"game": "ttt"},
        {"profile": "preview"},
    ):
        with pytest.raises(ValueError):
            validate_archive(dict(data, **change), archive, 5)
    with pytest.raises(ValueError, match="trained checkpoint"):
        validate_archive(data, {"records": [initial]}, 5)

    args = SimpleNamespace(interval=5, games=32, final_games=128)
    assert comparison_notes(data, args, "training") == []
    assert comparison_notes(data, args, "wall")
    data["checks"][0]["short_lag"] = 49
    assert "older snapshots" in comparison_notes(data, args, "training")[0]
    match = match_summary(dict(vs_bot_wins=49, vs_bot_draws=8, vs_bot_losses=71))
    assert match == baseline()["final_match"]
    assert match["standard_error"] == pytest.approx(0.042276717)
    assert match_summary({}) is None


def test_strength_retains_last_update_before_tick_without_new_timestamps(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_studio_strength as bench

    runner = bench.MeasuredRunner.__new__(bench.MeasuredRunner)
    runner.studio = SimpleNamespace(path=tmp_path, interval_seconds=300, data={"max_minutes": 10})
    runner.records = {}
    runner.manifest = {"current_stage_index": 0, "stages": [{"tier": "Small"}]}
    path = tmp_path / "weights.pt"
    runner.pipeline = SimpleNamespace(_reference_snapshot_path=lambda iteration: path)
    for iteration, seconds in enumerate([20, 277, 301, 602], start=1):
        path.write_text(str(iteration))
        runner.capture(iteration, seconds, seconds)
        # Match the learner's immutable checkpoint + deletion of scratch files.
        path.unlink()
    record = load(tmp_path / "strength" / "snapshots.json")
    assert record["interval_minutes"] == 5
    assert [r["iteration"] for r in record["records"]] == [2, 3]
    assert [Path(r["checkpoint_path"]).read_text() for r in record["records"]] == ["2", "3"]


def test_strength_counts_save_time_before_choosing_an_interval(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import benchmark_studio_strength as bench

    runner = bench.MeasuredRunner.__new__(bench.MeasuredRunner)
    runner.studio = SimpleNamespace(path=tmp_path, interval_seconds=300, data={"max_minutes": 10})
    runner.records = {}
    runner.manifest = {"current_stage_index": 0, "stages": [{"tier": "Large"}]}
    runner.pipeline = SimpleNamespace(
        model=None, config=None, _reference_snapshot_path=lambda iteration: tmp_path / "missing.pt"
    )
    folder = tmp_path / "strength"
    folder.mkdir()
    stamps = iter([1.0, 1.2, 2.0, 2.2, 3.0, 3.2])
    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: next(stamps)))
    monkeypatch.setattr(
        bench,
        "save_checkpoint",
        lambda path, model, cfg, iteration: path.write_text(str(iteration)),
    )
    runner.capture(1, 299, 299)
    runner.capture(2, 299.9, 299.9)
    runner.capture(3, 599.9, 599.9)
    record = load(folder / "snapshots.json")
    assert [r["iteration"] for r in record["records"]] == [1, 2]
    assert record["records"][-1]["wall_elapsed_minutes"] == pytest.approx(300.1 / 60)
    assert (folder / "point-0001.pt").read_text() == "1"
    assert (folder / "point-0002.pt").read_text() == "2"
    assert not (folder / ".candidate.pt").exists()


@pytest.mark.parametrize("device", ["mps", "cuda:1", "cpu"])
def test_actor_concurrency_accounts_for_tier_and_game_size(device):
    from types import SimpleNamespace

    from selfplay.games import create_game

    settings = SimpleNamespace(self_play_workers=16, search_device=device)
    tiers = ["Small", "Medium", "Large", "XLarge"]
    result = curriculum.actor_widths(create_game("connect4"), 42, settings, tiers)
    if device == "cpu":
        assert list(result.values()) == [16] * 4
    else:
        assert list(result.values()) == [64, 64, 32, 16]
    counts = curriculum.actor_processes(device, result)
    assert list(counts.values()) == ([2, 2, 1, 1] if device == "mps" else [1] * 4)
    wide = SimpleNamespace(observation_shape=(26, 19, 19), action_size=4096)
    capped = curriculum.actor_widths(wide, 512, settings, tiers)
    assert 1 <= capped["Large"] <= capped["Small"] < result["Small"]
    assert capped["XLarge"] == 1
    assert set(curriculum.actor_processes(device, capped).values()) == {1}


@pytest.mark.parametrize("moves,interval", [(7, 10.0), (25, 18.0), (42, 30.0)])
def test_training_replay_interval_tracks_previous_game_length(
    tmp_path, monkeypatch, moves, interval
):
    from types import SimpleNamespace

    from selfplay.studio import replay

    time = SimpleNamespace(now=30.0)
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: time.now))

    def capture(frames, game, move, result, cap):
        if not frames:
            frames.append({})
        frames.append({"board": [[1]]})
        return len(frames) == moves + 1

    monkeypatch.setattr(replay, "record_frame", capture)
    observe = replay.ActorReplay(tmp_path, [], 10, 42, "Small")
    step = SimpleNamespace(tree=SimpleNamespace(game=None))
    for _ in range(moves):
        observe(0, step, None)
    complete = load(tmp_path / "replay-1.json")
    assert complete["done"] and len(complete["frames"]) == moves + 1
    time.now += interval - 0.1
    observe(1, step, None)
    time.now += 0.2
    observe(1, step, None)  # Do not start recording partway through a game.
    assert load(tmp_path / "live.json")["sample"] == 1
    observe(2, step, None)
    assert load(tmp_path / "live.json")["sample"] == 2
    assert len(load(tmp_path / "replay-2.json")["frames"]) == 2


@pytest.mark.parametrize("fast_cpu", [False, True])
def test_reference_seed_overrides_the_training_seed(monkeypatch, tmp_path, fast_cpu):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from evaluate_curriculum_benchmark_retrospective import ReferenceBotEvaluator

    raw = {"game": "connect4", "seed": 41}
    scorer = ReferenceBotEvaluator(
        tmp_path, eval_games=2, eval_workers=1, seed=7, fast_cpu=fast_cpu
    )
    try:
        scorer._ensure_pipeline(raw)
        assert scorer._pipeline.config.seed == 7
        assert (
            scorer._pipeline._evaluation_seed(10, 4, 1) == 7 * 1_000_003 + 10 * 10_007 + 4 * 97 + 1
        )
        assert raw["seed"] == 41
    finally:
        scorer.close()


def test_reference_scores_cannot_move_across_seed_streams(monkeypatch, tmp_path):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from benchmark_studio_strength import reuse_scores
    from evaluate_curriculum_benchmark_retrospective import load_existing_eval_cache

    path = tmp_path / "report.json"
    archived = dict(
        evaluation_kind="curriculum_retrospective_bot_eval",
        seed=41,
        arms={
            "march": {
                "points": [dict(checkpoint_path="m.pt", games=1, reference_score=1, metrics={})]
            }
        },
    )
    path.write_text(json.dumps(archived))
    assert load_existing_eval_cache(path, 41) == {}
    path.write_text(json.dumps(dict(archived, evaluation_seed=41)))
    assert ("m.pt", 1) in load_existing_eval_cache(path, 41)
    assert load_existing_eval_cache(path, 7) == {}
    old = dict(id="id", bot="bot", minutes=120, points=[])
    new = dict(old, training_seed=41, reference_seed=7)
    with pytest.raises(ValueError, match="different reference seed"):
        reuse_scores(old, new)
    reuse_scores(dict(old, reference_seed=7), new)
    reuse_scores(old, dict(new, training_seed=7))


def test_actor_experiments_require_opt_in_and_respect_capacity(monkeypatch):
    from types import SimpleNamespace

    from selfplay.studio.curriculum import _search_options

    for key in (
        "SELFPLAY_MPS_ACTOR_WINDOW",
        "SELFPLAY_MPS_LARGE_BATCH",
        "SELFPLAY_OVERLAP",
        "SELFPLAY_PROGRESSIVE_SEARCH",
        "SELFPLAY_NO_METAL",
    ):
        monkeypatch.delenv(key, raising=False)
    data = {"profile": "extended", "game": "designed", "max_moves": 36}
    game = SimpleNamespace(observation_shape=(6, 3, 12), action_size=36)
    settings = SimpleNamespace(search_device="mps", training_device="mps")
    widths = {"Small": 64, "Large": 32}
    assert not _search_options(data, game, settings, widths)
    monkeypatch.setenv("SELFPLAY_MPS_LARGE_BATCH", "24")
    assert _search_options(data, game, settings, widths) == {"adaptive": True}
    monkeypatch.setenv("SELFPLAY_MPS_ACTOR_WINDOW", "64")
    assert _search_options(data, game, settings, widths) == {"window": 64}
    monkeypatch.setenv("SELFPLAY_OVERLAP", "0")
    assert _search_options(data, game, settings, widths) == {"adaptive": True}
    monkeypatch.delenv("SELFPLAY_OVERLAP")
    assert not _search_options(data, game, settings, {"Large": 16})
    data["max_moves"] = 10000
    assert "window" not in _search_options(data, game, settings, widths)
    monkeypatch.setenv("SELFPLAY_PROGRESSIVE_SEARCH", "1")
    data["game"] = "connect4"
    assert _search_options(data, game, settings, {"Small": 64}) == {"progressive": True}
    settings.training_device = "cpu"
    assert not _search_options(data, game, settings, widths)
