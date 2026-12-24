"""Regression checks for the optional cross-tier pass."""

from types import SimpleNamespace

import pytest

from selfplay.studio import mastery, worker


def test_missing_stage_keeps_the_final_evaluation_available(tmp_path):
    run = worker.Run.__new__(worker.Run)
    run.path = tmp_path
    run.timing = {}
    run.data = dict(
        profile="curriculum",
        curriculum_id="example",
        evaluation_games=8,
        detail="",
        tier="Small",
        scales=[dict(tier="Nano"), dict(tier="Small")],
    )
    folder = tmp_path / "curriculum" / "example"
    folder.mkdir(parents=True)
    stage = dict(tier="Nano", status="completed", chunks=[dict(chunk_index=1)])
    worker.save(folder / "run.json", dict(stages=[stage]))
    assert run.compare_tiers(None, SimpleNamespace(config=None)) == []
    assert run.data["mastery_unavailable"]
    assert "mastery_progress" not in run.data

    # A user stop must still interrupt this optional pass.
    (tmp_path / "stop").touch()
    with pytest.raises(KeyboardInterrupt):
        run.compare_tiers(None, SimpleNamespace(config=None))


@pytest.mark.parametrize(
    "profile,retest", [("preview", False), ("extended", False), ("curriculum", True)]
)
def test_single_model_evaluations_keep_their_budget(profile, retest):
    run = worker.Run.__new__(worker.Run)
    run.data = dict(profile=profile, retest_of=retest, scales=[{}, {}])
    assert run.compare_tiers(None, None) == []


def test_reject_checkpoint_outside_the_stage(tmp_path):
    other = tmp_path / "other.pt"
    other.touch()
    stage = dict(status="completed", final_checkpoint=str(other), chunks=[dict(chunk_index=1)])
    with pytest.raises(ValueError, match="matching Nano"):
        mastery._checkpoint(tmp_path, stage, "Nano")


def test_geometry_keeps_endpoints_and_spreads_the_remaining_budget():
    stages = {
        "Medium": dict(
            training_games=16000,
            mastery_marks=[
                dict(training_games=n, training_steps=n * 2)
                for n in (500, 1000, 2000, 4000, 8000, 16000)
            ],
        ),
        "Large": dict(training_games=24000),
        "XLarge": dict(training_games=30000),
    }
    scales = [
        dict(tier="Medium", after_step=0),
        dict(tier="Large", after_step=32000),
        dict(tier="XLarge", after_step=48000),
    ]
    chosen = mastery._sample_marks(stages, scales, dict(games=30000, training_steps=60000))
    games = [row["training_games"] for _, row in chosen]
    assert len(games) == len(scales)
    assert games == sorted(set(games))
    assert games[0] == 500 and 16000 not in games
    assert 2000 in games or 4000 in games


def test_single_tier_can_show_early_learning_without_repeating_the_final_point():
    scales = [dict(tier="Nano", after_step=0)]
    stage = dict(
        training_games=400,
        mastery_marks=[dict(training_games=n, training_steps=n * 2) for n in (100, 200, 400)],
    )
    chosen = mastery._sample_marks({"Nano": stage}, scales, dict(games=400, training_steps=800))
    assert chosen == [("Nano", stage["mastery_marks"][0])]


def test_sample_weights_cannot_follow_a_symlink_or_a_different_iteration(tmp_path):
    import torch

    folder = tmp_path / "mastery" / "nano"
    folder.mkdir(parents=True)
    file = folder / "20.pt"
    torch.save(dict(iteration=21, metadata={"checkpoint_kind": "reference"}), file)
    with pytest.raises(ValueError, match="Mismatched"):
        mastery._sample_checkpoint(tmp_path, "Nano", dict(iteration=20))
    (folder / "21.pt").symlink_to(file)
    with pytest.raises(ValueError, match="path"):
        mastery._sample_checkpoint(tmp_path, "Nano", dict(iteration=21))
