"""An opening uses action identifiers from recorded games. It never needs a checkpoint."""

import hashlib
import json
import os

import pytest

from selfplay.studio import evaluations
from selfplay.studio.evaluations import LineError, index_for, line_payload, move_lines


def row(i):
    return {
        "game_index": i,
        "move_count": 2,
        "turns": [
            {"action": a, "action_label": "Move", "player": 0, "notes": "private"} for a in (2, 1)
        ],
    }


def test_lines_keep_duplicates_and_actual_player(tmp_path):
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(row(i)) + "\n" for i in range(3)))
    assert move_lines(log) == [[(2, "Move", 0), (1, "Move", 0)]] * 3


@pytest.mark.parametrize(
    "change",
    [{"action": True}, {"action": -1}, {"action_label": 1}, {"player": False}, {"player": 2}],
)
def test_bad_action_is_not_represented_as_a_played_move(tmp_path, change):
    log = tmp_path / "games.jsonl"
    data = row(0)
    data["turns"][0].update(change)
    log.write_text(json.dumps(data))
    with pytest.raises(LineError):
        move_lines(log)


def test_lines_require_ordered_complete_records(tmp_path):
    log = tmp_path / "games.jsonl"
    for data in [row(3), dict(row(0), move_count=3)]:
        log.write_text(json.dumps(data))
        with pytest.raises(LineError):
            move_lines(log)


def test_lines_cache_only_public_moves_and_detect_content_change(tmp_path, monkeypatch):
    log = tmp_path / "games.jsonl"
    record = row(0)
    record["turns"][0]["action_label"] = "☀"
    log.write_text(json.dumps(record))
    stat = log.stat()
    reads = []

    def counted(*args, **kwargs):
        reads.append(1)
        return move_lines(*args, **kwargs)

    monkeypatch.setattr(evaluations, "move_lines", counted)
    first = line_payload(log)
    assert json.loads(first) == [[[2, "☀", 0], [1, "Move", 0]]]
    assert line_payload(log) == first
    assert len(reads) == 1

    record["turns"][0]["action"] = 6
    log.write_text(json.dumps(record))
    os.utime(log, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert json.loads(line_payload(log))[0][0] == [6, "☀", 0]
    log.write_bytes(log.read_bytes()[:-1])
    with pytest.raises(ValueError):
        line_payload(log)


def test_log_changed_during_parse_cannot_poison_cache(tmp_path, monkeypatch):
    log = tmp_path / "games.jsonl"
    original = json.dumps(row(0))
    log.write_text(original)

    def swapped(*args, **kwargs):
        log.write_text(original.replace("Move", "Play"))
        return move_lines(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(evaluations, "move_lines", swapped)
        with pytest.raises(LineError, match="changed"):
            line_payload(log)
    log.write_text(original)
    assert json.loads(line_payload(log))[0][0][1] == "Move"


def test_replaced_index_with_same_timestamp_and_size_is_reloaded(tmp_path):
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps(row(0)))
    index = tmp_path / "evaluations.json"
    index.write_text(json.dumps({"bytes": log.stat().st_size, "games": [{"effective_turns": 2}]}))
    stat = index.stat()
    assert index_for(log)[0]["effective_turns"] == 2

    updated = tmp_path / "new.json"
    updated.write_text(index.read_text().replace('"effective_turns": 2', '"effective_turns": 1'))
    os.utime(updated, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    updated.replace(index)
    assert index_for(log)[0]["effective_turns"] == 1


def test_existing_spaced_log_keeps_its_original_offsets_and_hash(tmp_path):
    log = tmp_path / "games.jsonl"
    records = [row(0), row(1)]
    records[0]["turns"][0]["action_label"] = "☀ Move: 1, 2"
    lines = [(json.dumps(r, sort_keys=True) + "\n").encode() for r in records]
    original = b"".join(lines)
    log.write_bytes(original)
    points = [
        dict(game=i, effective_turns=2, offset=o) for i, o in enumerate((0, len(lines[0])), 1)
    ]
    index = dict(bytes=len(original), games=points, sha256=hashlib.sha256(original).hexdigest())
    (tmp_path / "evaluations.json").write_text(json.dumps(index))
    assert index_for(log) == points
    assert evaluations.evaluation_row(log, 1) == records[0]
    assert evaluations.evaluation_row(log, 2) == records[1]
    assert log.read_bytes() == original


def test_index_checks_exact_saved_bytes_once_per_version(tmp_path):
    log = tmp_path / "games.jsonl"
    index = tmp_path / "evaluations.json"
    records = [row(0), row(1)]
    records[0]["turns"][0]["action_label"] = "☀"
    digest = hashlib.sha256()
    with log.open("wb") as handle:
        offsets = [evaluations.append_record(item, handle, digest) for item in records]
    points = [dict(game=i, effective_turns=2, offset=o) for i, o in enumerate(offsets, 1)]
    raw = log.read_bytes()
    compact = [json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in records]
    assert raw == "".join(compact).encode()
    assert len(raw) < sum(len(json.dumps(r, sort_keys=True)) + 1 for r in records)
    assert digest.hexdigest() == hashlib.sha256(raw).hexdigest()
    data = dict(bytes=len(raw), games=points, sha256=digest.hexdigest())
    index.write_text(json.dumps(data))
    initial = evaluations._log_sha256.cache_info().misses
    assert index_for(log) == points
    assert evaluations.evaluation_row(log, 2) == records[1]
    assert evaluations.evaluation_row(log, 1) == records[0]
    assert evaluations._log_sha256.cache_info().misses == initial + 1

    # A replaced sidecar needs a new check, but the log itself is unchanged.
    stamp = index.stat()
    swapped = tmp_path / "replacement.json"
    swapped.write_text(json.dumps(dict(data, sha256="0" * 64)))
    os.utime(swapped, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    swapped.replace(index)
    with pytest.raises(ValueError, match="no longer matches"):
        index_for(log)
    index.write_text(json.dumps(data))
    assert index_for(log) == points
    assert evaluations._log_sha256.cache_info().misses == initial + 1

    stat = log.stat()
    log.write_bytes(raw.replace(b"Move", b"Play"))
    os.utime(log, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="no longer matches"):
        index_for(log)
    with pytest.raises(ValueError, match="no longer matches"):
        evaluations.evaluation_row(log, 1)
    assert evaluations._log_sha256.cache_info().misses == initial + 2

    # Legacy archives retain byte-count lookup without requiring a fingerprint.
    data.pop("sha256")
    index.write_text(json.dumps(data))
    assert evaluations.evaluation_row(log, 2)["turns"][0]["action_label"] == "Play"


@pytest.mark.parametrize(
    "bad",
    [{"sha256": None}, {"bytes": True}, {"games": [None]}, {"games": [{"game": 1, "offset": -1}]}],
)
def test_malformed_index_is_rejected(tmp_path, bad):
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps(row(0)))
    data = dict(bytes=log.stat().st_size, games=[{"game": 1, "offset": 0}])
    data.update(sha256=hashlib.sha256(log.read_bytes()).hexdigest())
    log.with_name("evaluations.json").write_text(json.dumps({**data, **bad}))
    with pytest.raises(ValueError, match="incomplete"):
        index_for(log)
