"""Replay compaction leaves self-play outputs and trainer inputs in FP32."""

import numpy as np
import pytest
import torch

from selfplay.core.types import TrainingExample
from selfplay.games import create_game
from selfplay.studio.mastery import _checkpoint
from selfplay.training.buffer import ReplayBuffer


def _example(size, index=0):
    mask = np.zeros(size, dtype=np.float32)
    mask[[index, -1]] = 1
    return TrainingExample(
        np.full((1, 2, 2), index, np.float32), mask / 2, float(index % 2), index % 2, mask
    )


@pytest.mark.parametrize("name", ["checkers", "chess"])
def test_wide_mask_compacts_after_canonicalization_without_mutating_sources(name):
    game = create_game(name)
    state = game.initial_state()
    state = game.next_state(state, game.legal_actions(state)[0])
    mask = game.canonicalize_policy(state, game.legal_action_mask(state))
    source = TrainingExample(
        game.encode_state(state), mask / mask.sum(), 0.0, game.current_player(state), mask
    )
    before = mask.tobytes()
    replay = ReplayBuffer(2)
    replay.extend([source])
    saved = replay.games()[0].examples[0]
    assert source.action_mask.dtype == np.float32
    assert source.action_mask.tobytes() == before
    assert saved.action_mask.dtype == np.bool_
    assert saved.action_mask.nbytes * 4 == len(before)
    assert saved.action_mask.astype(np.float32).tobytes() == before
    assert saved.policy_target is source.policy_target
    assert saved.state_tensor is source.state_tensor


@pytest.mark.parametrize("bad", [0.5, -1, 2, np.nan, np.inf, -0.0])
def test_nonbinary_or_non_roundtripping_masks_keep_original_bits(bad):
    source = _example(512)
    source.action_mask[-1] = bad
    before = source.action_mask.tobytes()
    replay = ReplayBuffer(2)
    replay.extend([source])
    assert replay.games()[0].examples[0] is source
    assert source.action_mask.tobytes() == before


def test_narrow_masks_unchanged_and_legacy_wide_masks_supported():
    small, wide = _example(511), _example(512)
    replay = ReplayBuffer(2)
    replay.load_state_dict({"examples": [small, wide]})
    first, second = replay.games()[0].examples
    assert first is small
    assert second.action_mask.dtype == np.bool_
    assert second.action_mask[-1]
    assert second.action_mask.astype(np.float32).tobytes() == wide.action_mask.tobytes()


@pytest.mark.parametrize("budget", [0, 3])
def test_checkpoint_sampling_is_identical_including_partial_replay_budget(
    tmp_path, budget, monkeypatch
):
    source = [_example(1024, i) for i in range(12)]
    replay = ReplayBuffer(len(source), max_replay_passes_per_game=budget)
    for example in source:
        replay.extend([example])
    weights = {"decisive": 1.0, "draw": 0.5, "truncated": 0.25}
    replay.sample_examples(5, np.random.default_rng(4), weights)
    path = tmp_path / "checkpoints" / "medium" / "chunk_001" / "latest.pt"
    path.parent.mkdir(parents=True)
    stage = dict(status="completed", final_checkpoint=str(path), chunks=[{"chunk_index": 1}])
    torch.save(replay.state_dict(), path)
    compact = _checkpoint(tmp_path, stage, "Medium")
    assert compact["games"][0]["examples"][0].action_mask.dtype == np.bool_
    old = replay.state_dict()
    for payload in old["games"]:
        payload["examples"] = [source[payload["game_id"] - 1]]
    torch.save(old, path)
    old = _checkpoint(tmp_path, stage, "Medium")
    for checkpoint in (old, compact):
        loaded = ReplayBuffer(len(source))
        loaded.load_state_dict(checkpoint)
        assert loaded.capacity == len(loaded) == len(source)
        assert loaded.replay_metadata() == replay.replay_metadata()
        assert loaded.games()[0].examples[0].action_mask.dtype == np.bool_
        # Replay the same draws against the original dense checkpoint.
        rng = np.random.default_rng(27)
        reference = ReplayBuffer(len(source))
        with monkeypatch.context() as dense:
            dense.setattr("selfplay.training.buffer._COMPACT_MASK_MIN_ACTIONS", 1025)
            reference.load_state_dict(old)
        assert reference.games()[0].examples[0].action_mask.dtype == np.float32
        other = np.random.default_rng(27)
        for size in (7, 9):
            expected = reference.sample_batch(size, other, torch.device("cpu"), weights)
            actual = loaded.sample_batch(size, rng, torch.device("cpu"), weights)
            for field in ("states", "policy_targets", "action_masks", "value_targets"):
                tensor = getattr(actual, field)
                assert tensor.dtype == torch.float32 and tensor.is_contiguous()
                assert tensor.numpy().tobytes() == getattr(expected, field).numpy().tobytes()
            assert actual.outcome_counts == expected.outcome_counts
            assert loaded.replay_metadata() == reference.replay_metadata()
            assert rng.bit_generator.state == other.bit_generator.state
