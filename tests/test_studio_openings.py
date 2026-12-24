"""Public first-move recordings are bounded and never run game code."""

import json
import os
from itertools import pairwise

import pytest

from selfplay.studio import openings
from selfplay.studio.openings import training_openings


def recording(rows=6, cols=7, action=2, **layout):
    board = [[0] * cols for _ in range(rows)]
    after = [r.copy() for r in board]
    r, c = (rows - 1, action) if (rows, cols) == (6, 7) else divmod(action, cols)
    after[r][c] = 1
    return [
        dict(board=board, **layout),
        dict(
            board=after,
            player=0,
            turn=1,
            action_id=action,
            action="private label",
            visits=3,
            total_visits=5,
            candidates=[dict(id=action, visits=3, value=0.1), dict(id=0, visits=2)],
            **layout,
        ),
    ]


def write(folder, number, entry, frames=None, **change):
    data = dict(done=False, frames=frames or recording(), **entry)
    path = folder / f"replay-{number}.json"
    path.write_text(json.dumps({**data, **change}))
    return path


def test_preview_only_training_and_no_private_fields(tmp_path):
    entry = dict(stage="Training", game=13)
    run = dict(game="connect4", samples=[dict(stage="Evaluation", game=1), entry])
    write(tmp_path, 2, entry, game_seed=123, code="private", path="/tmp/private")
    assert training_openings(tmp_path, run) == [
        dict(
            sample=2,
            game=13,
            tier=None,
            rows=6,
            cols=7,
            layout="columns",
            player=0,
            action_id=2,
            visits=3,
            total_visits=5,
            candidates=[dict(id=2, visits=3), dict(id=0, visits=2)],
        )
    ]
    assert not training_openings(tmp_path, dict(run, retest_of="prior"))
    assert not training_openings(tmp_path, dict(run, retest=True))
    assert not training_openings(tmp_path, dict(run, game="chess"))


def test_new_actor_preserves_unknown_global_game_number_and_live_first_move(tmp_path):
    entry = dict(stage="Training", sample=1, game=None, tier="Small", chunk=2, game_index=9)
    run = dict(game="designed", curriculum=True, samples=[entry])
    frames = recording(3, 12, 23, action_layout="cells", board_layout="rings")
    frames[1].update(player=1, rotation=dict(steps=1, ring=1))
    write(tmp_path, 1, entry, frames)
    (point,) = training_openings(tmp_path, run)
    assert (point["sample"], point["game"], point["tier"]) == (1, None, "Small")
    assert (point["layout"], point["action_id"], point["player"]) == ("rings", 23, 1)
    write(tmp_path, 1, entry, frames, game_index=10)
    assert not training_openings(tmp_path, run)


def test_played_move_can_be_outside_the_top_five(tmp_path):
    entry = dict(stage="Training", game=1)
    frames = recording(3, 3, 7)
    frames[1].update(
        visits=1, total_visits=17, candidates=[dict(id=i, visits=5 - i) for i in range(5)]
    )
    write(tmp_path, 1, entry, frames)
    (point,) = training_openings(tmp_path, dict(game="tictactoe", samples=[entry]))
    assert point["layout"] == "cells" and point["visits"] == 1 and point["action_id"] == 7
    assert len(point["candidates"]) == 5 and point["total_visits"] == 17


@pytest.mark.parametrize(
    "changes",
    [
        dict(player=True),
        dict(player=1),
        dict(turn=0),
        dict(action_id=-1),
        dict(action_id=7),
        dict(action_id=0),
        dict(visits=0),
        dict(visits=4),
        dict(total_visits=4),
        dict(total_visits=6),
        dict(total_visits=5.0),
        dict(candidates=[]),
        dict(candidates=[dict(id=2, visits=3), dict(id=2, visits=2)]),
        dict(candidates=[dict(id=2, visits=3), dict(id=True, visits=2)]),
        dict(candidates=[dict(id=2, visits=3), dict(id=7, visits=2)]),
        dict(candidates=[dict(id=0, visits=2), dict(id=2, visits=3)]),
    ],
)
def test_bad_counts_and_moves_are_skipped(tmp_path, changes):
    entry = dict(stage="Training", game=1)
    frames = recording()
    frames[1].update(changes)
    write(tmp_path, 1, entry, frames)
    assert not training_openings(tmp_path, dict(game="connect4", samples=[entry]))


def test_designed_layout_requires_tag_and_valid_geometry(tmp_path):
    entry = dict(stage="Training", game=1)
    run = dict(game="designed", samples=[entry])
    write(tmp_path, 1, entry, recording(action_layout="columns"))
    assert training_openings(tmp_path, run)[0]["layout"] == "columns"
    for frames in [
        recording(4, 4),
        recording(6, 8, 4, action_layout="cells", board_layout="rings"),
    ]:
        write(tmp_path, 1, entry, frames)
        assert not training_openings(tmp_path, run)
    frames = recording(4, 4, 3, action_layout="cells")
    write(tmp_path, 1, entry, frames)
    assert training_openings(tmp_path, run)[0]["layout"] == "cells"
    frames[0]["board"][0][3] = 3
    write(tmp_path, 1, entry, frames)
    assert not training_openings(tmp_path, run)


def test_edges_promotions_and_one_based_scrubbing_numbers(tmp_path):
    samples = [
        dict(stage="Training", game=i * 40, tier="Small" if i <= 83 else "Medium")
        for i in range(1, 202)
    ]
    for number, entry in enumerate(samples, 1):
        write(tmp_path, number, entry)
    points = training_openings(tmp_path, dict(curriculum=True, game="connect4", samples=samples))
    ids = [p["sample"] for p in points]
    assert len(points) == 128 and ids == sorted(set(ids))
    assert {1, 83, 84, 201} <= set(ids)
    assert all(p["game"] == p["sample"] * 40 for p in points)
    assert max(b - a for a, b in pairwise(ids)) <= 3


def test_partial_archive_and_limits(tmp_path, monkeypatch):
    entries = [dict(stage="Training", game=n, tier="Small") for n in range(1, 11)]
    run = dict(game="connect4", curriculum=True, samples=entries)
    good = write(tmp_path, 1, entries[0])
    write(tmp_path, 2, entries[1], game=7)
    write(tmp_path, 3, entries[2], sample=True)
    (tmp_path / "replay-4.json").write_text("not json")
    write(tmp_path, 5, entries[4], tier="private")
    write(tmp_path, 6, entries[5], frames=[{}])
    write(tmp_path, 7, entries[6], junk="x" * 2000)
    (tmp_path / "replay-8.json").mkdir()
    write(tmp_path, 10, entries[-1])
    monkeypatch.setattr(openings, "_FILE_BYTES", 1000)
    assert [r["sample"] for r in training_openings(tmp_path, run)] == [1, 10]
    monkeypatch.setattr(openings, "_TOTAL_BYTES", good.stat().st_size)
    assert [r["sample"] for r in training_openings(tmp_path, run)] == [1]


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks and FIFO")
def test_never_open_linked_files_or_special_files(tmp_path):
    folder = tmp_path / "recordings"
    folder.mkdir()
    entry = dict(stage="Training", game=1)
    run = dict(game="connect4", samples=[entry] * 3)
    target = write(tmp_path, 1, entry)
    (folder / "replay-1.json").symlink_to(target)
    os.mkfifo(folder / "replay-2.json")
    write(folder, 3, entry)
    assert [r["sample"] for r in training_openings(folder, run)] == [3]
    linked = tmp_path / "linked"
    linked.symlink_to(folder, target_is_directory=True)
    assert not training_openings(linked, run)
