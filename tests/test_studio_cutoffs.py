import hashlib
import json
import os

import pytest

from selfplay.bushnell.metrics import aggregate_metrics, bushnell_turns, effective_game_length
from selfplay.studio.cutoffs import Cutoffs, cutoff_profile


def game(index, values, *, factored=False):
    turns = [
        dict(
            value=0.1,
            real_turn_index=i // (2 if factored else 1),
            mcts_visits=[3, 3] if i > 0 else [5, 1],
            q_values=[v, 0.2],
        )
        for i, v in enumerate(values)
    ]
    return dict(game_index=index, move_count=len(turns), turns=turns, winner=0, truncated=False)


def test_cutoffs_match_full_rescoring_including_ties_sign_changes_and_repeated_games():
    games = [
        game(0, [-0.88, 0.9, -0.4, -0.85, 1.0]),
        game(1, [0.85, 0.1, -0.9, -0.2], factored=True),
        game(2, [0.85, 0.1, -0.9, -0.2], factored=True),
        game(3, [-0.99, -1, -1]),
    ]
    chart = Cutoffs()
    raw = aggregate_metrics(games, on_turns=chart.add)
    profile = chart.summary(
        dict(raw, games=len(games), reference={"decision_volume": 10, "tension": 0.2})
    )
    assert len(profile) == 51
    assert profile[35]["decisive"] == 3
    assert profile[36]["decisive"] == 1
    for i, point in enumerate(profile, 50):
        assert point["cutoff"] == i / 100
        expected = aggregate_metrics(games, decisive_threshold=i / 100)
        lengths = [effective_game_length(bushnell_turns(g), threshold=i / 100) for g in games]
        assert point["decisive"] == lengths.count(0)
        assert point["turns"] == expected["Mean_Effective_Game_Length"]
        assert point["volume"] == pytest.approx(expected["Mean_Effective_Decision_Volume"])
        assert point["tension"] == pytest.approx(expected["Mean_Tension"])
        x, y = point["volume"] / 10, point["tension"] / 0.2
        assert point["index"] == pytest.approx(2 * x * y / (x + y) if min(x, y) > 0 else 0)


def test_cutoff_cache_tracks_source_and_rejects_stale_measurements(tmp_path):
    log, report = tmp_path / "games.jsonl", tmp_path / "summary.json"
    first = game(0, [0.85, 0.86])
    log.write_text(json.dumps(first) + "\n")
    summary = dict(aggregate_metrics([first]), games=1)
    report.write_text(json.dumps(summary))
    rows = cutoff_profile(log, report)
    assert rows[35]["decisive"] == 1 and rows[35]["index"] is None
    assert rows[36]["turns"] == 1
    report.write_text(json.dumps(dict(summary, decisive_from_start=0)))
    with pytest.raises(ValueError, match="disagree"):
        cutoff_profile(log, report)
    report.write_text(json.dumps(summary))
    log.write_text(json.dumps(game(0, [0.1, 0.4, 0.9])) + "\n")
    with pytest.raises(ValueError, match="disagree"):
        cutoff_profile(log, report)
    log.write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        cutoff_profile(log, report)


def test_streamed_cutoffs_bound_log_and_single_record_separately(tmp_path, monkeypatch):
    from selfplay.studio import cutoffs

    log, report = tmp_path / "games.jsonl", tmp_path / "summary.json"
    games = [game(i, [0.1, 0.3]) for i in range(2)]
    lines = [json.dumps(g).encode() + b"\n" for g in games]
    log.write_bytes(b"".join(lines))
    report.write_text(json.dumps(dict(aggregate_metrics(games), games=2)))
    size = log.stat().st_size
    monkeypatch.setattr(cutoffs, "_RECORD_LIMIT", len(lines[0]))
    monkeypatch.setattr(cutoffs, "_LIMIT", size - 1)
    with pytest.raises(ValueError, match="too large"):
        cutoff_profile(log, report)
    monkeypatch.setattr(cutoffs, "_LIMIT", size + 1)
    assert len(cutoff_profile(log, report)) == 51
    log.write_bytes(b" " + b"".join(lines))
    with pytest.raises(ValueError, match="too large"):
        cutoff_profile(log, report)
    log.write_bytes(b"".join(lines) + b"x")
    with pytest.raises(ValueError, match="extra game"):
        cutoff_profile(log, report)


def test_old_cutoffs_validate_the_original_score_then_display_go_xl(tmp_path):
    from selfplay.studio.reporting import _REFERENCES, reference_values, rescore

    log, report = tmp_path / "games.jsonl", tmp_path / "summary.json"
    raw = game(0, [0.4, 0.6, 0.8])
    log.write_text(json.dumps(raw) + "\n")
    saved = dict(aggregate_metrics([raw]), games=1)
    original = json.loads(_REFERENCES.read_bytes())["normalization"]["legacy_decision_tension"]
    saved.update(rescore(saved, original))
    report.write_text(json.dumps(saved))
    rows = cutoff_profile(log, report)
    assert rows[35]["index"] != saved["bushnell_index"]
    for row in rows:
        metrics = aggregate_metrics([raw], decisive_threshold=row["cutoff"])
        expected = rescore(metrics, reference_values())["bushnell_index"]
        assert row["index"] == pytest.approx(expected)
    report.write_text(json.dumps(dict(saved, bushnell_index=1.5)))
    with pytest.raises(ValueError, match="disagree"):
        cutoff_profile(log, report)


def test_cutoffs_reject_a_different_log_with_the_same_saved_score(tmp_path):
    log, report = tmp_path / "games.jsonl", tmp_path / "summary.json"
    index = tmp_path / "evaluations.json"
    row = game(0, [0.86, 0.97])
    data = (json.dumps(row) + "\n").encode()
    log.write_bytes(data)
    saved = dict(aggregate_metrics([row]), games=1, decisive_from_start=1)
    report.write_text(json.dumps(saved))
    digest = hashlib.sha256(data).hexdigest()
    sidecar = dict(bytes=len(data), games=[dict(game=1, offset=0, effective_turns=0)])
    index.write_text(json.dumps(dict(sidecar, sha256=digest)))
    assert cutoff_profile(log, report)[37]["turns"] == 1

    # Both games are decisive from move one at 0.85, but only the second is at 0.87.
    stat = log.stat()
    log.write_bytes(data.replace(b"0.86", b"0.88"))
    os.utime(log, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="no longer matches"):
        cutoff_profile(log, report)
    index.write_text(json.dumps(sidecar))  # Existing archives with no digest remain readable.
    assert cutoff_profile(log, report)[37]["turns"] == 0
    index.write_text(json.dumps(dict(sidecar, sha256=digest)))
    with pytest.raises(ValueError, match="no longer matches"):
        cutoff_profile(log, report)
