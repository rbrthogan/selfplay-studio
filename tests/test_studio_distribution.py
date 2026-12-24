"""An evaluation can show every legal action without altering the top five."""

import json

import pytest

from selfplay.bushnell.metrics import aggregate_metrics
from selfplay.studio import portable
from selfplay.studio.evaluations import replay_record


def _turn(**updates):
    return (
        dict(
            real_turn_index=0,
            player=0,
            value=0.1,
            action=2,
            action_label="C",
            legal_actions=[0, 5, 6, 4, 3, 1, 2],
            mcts_visits=[3, 0, 4, 3, 2, 1, 1],
            q_values=[0, 0, 1.0000001, -1.0000001, -1, 1, 0.12345678901234568],
        )
        | updates
    )


def _row(*turns):
    return dict(
        game="designed",
        game_index=0,
        turns=turns,
        positions=[dict(board=[[0]], distribution="hidden") for _ in range(len(turns) + 1)],
        move_count=len(turns),
        turn_count=len(turns),
        winner=None,
        truncated=True,
        value_for_player_zero=0,
    )


def test_distributions_match_in_replay_and_report(tmp_path, monkeypatch):
    # The sampled move lost a tie for fifth. Its Q is still available.
    first = _turn()
    second = _turn(
        player=1,
        real_turn_index=1,
        legal_actions=list(range(35)),
        mcts_visits=[0, 0, 2] + [0] * 32,
        q_values=[0.0] * 35,
    )
    row = _row(first, second)
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps(row) + "\n")
    tape = replay_record(log, 1, row)
    start, move, reply = tape["frames"]
    assert "distribution" not in start
    assert "hidden" not in json.dumps(tape)
    assert [c["id"] for c in move["candidates"]] == [6, 0, 4, 3, 1]
    assert move["distribution"] == [
        [0, 3, 0],
        [5, 0, None],
        [6, 4, 1.0000001],
        [4, 3, -1.0000001],
        [3, 2, -1],
        [1, 1, 1],
        [2, 1, 0.12345678901234568],
    ]
    assert len(reply["distribution"]) == 35
    assert reply["distribution"][2] == [2, 2, 0.0]
    run = dict(
        game="designed",
        title="Dial",
        profile="preview",
        status="completed",
        metrics=dict(aggregate_metrics([row]), games=1),
    )
    assert portable.snapshot(run, log)["evaluations"] == [tape]
    assert row["positions"][0]["distribution"] == "hidden"
    monkeypatch.setattr(portable, "MAX_DISTRIBUTION_ROWS", 41)
    frames = portable.snapshot(run, log)["evaluations"][0]["frames"]
    assert frames[1] == move
    assert "distribution" not in frames[2] and frames[2]["candidates"] == reply["candidates"]


def test_legacy_draw_rate_reconciles_with_caps_only_on_the_report_copy(tmp_path):
    rows = [_row(_turn()), _row(_turn()) | {"game_index": 1, "truncated": False}]
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics = dict(aggregate_metrics(rows), games=2, truncated=1)
    del metrics["P0_Truncated_Percentage"]
    metrics["P0_Draw_Percentage"] = 100.0
    run = dict(
        game="designed", title="Dial", profile="preview", status="completed", metrics=metrics
    )
    result = portable.snapshot(run, log)
    assert result["metrics"]["P0_Draw_Percentage"] == 50.0
    assert result["metrics"]["P0_Truncated_Percentage"] == 50.0
    assert metrics["P0_Draw_Percentage"] == 100.0 and "P0_Truncated_Percentage" not in metrics
    assert [t["frames"][-1]["outcome"] for t in result["evaluations"]] == [None, 0]
    for changes in (
        {"truncated": 0},
        {"truncated": 2},
        {"P0_Draw_Percentage": 75.0},
        {"P0_Truncated_Percentage": 50.0},
        {"P0_Win_Percentage": 50.0},
    ):
        with pytest.raises(ValueError, match="inconsistent"):
            portable.snapshot(dict(run, metrics=metrics | changes), log)


def test_all_unvisited_and_cap(tmp_path):
    for n in (64, 65):
        turn = _turn(legal_actions=list(range(n)), mcts_visits=[0] * n, q_values=[0.0] * n)
        move = replay_record(tmp_path / "games.jsonl", 1, _row(turn))["frames"][1]
        assert move["candidates"] == []
        if n == 64:
            assert move["distribution"] == [[i, 0, None] for i in range(n)]
        else:
            assert "distribution" not in move


def test_large_replays_share_exact_public_frames_and_keep_every_draw(tmp_path, monkeypatch):
    first = _turn(action=2, legal_actions=[2], mcts_visits=[3], q_values=[0.1])
    rows = [
        _row(first, dict(first, real_turn_index=1, player=1))
        | {"game_index": i, "game_seed": 7 + 193 * i}
        for i in range(3)
    ]
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    run = dict(
        game="designed",
        title="Dial",
        profile="preview",
        status="completed",
        metrics=dict(aggregate_metrics(rows), games=len(rows), seed=7, opening_moves=1),
    )
    ordinary = portable.snapshot(run, log, 3)
    assert "frame_table" not in ordinary
    monkeypatch.setattr(portable, "MAX_STORED_FRAMES", 5)
    compact = portable.snapshot(run, log, 3)
    table = compact.pop("frame_table")
    assert len(table) == 5
    assert len({frame["opening_draw"] for frame in table if "opening_draw" in frame}) == 3
    for tape in compact["evaluations"]:
        tape["frames"] = [table[i] for i in tape["frames"]]
    assert compact == ordinary
    assert "hidden" not in json.dumps(table)
    monkeypatch.setattr(portable, "MAX_STORED_FRAMES", 4)
    with pytest.raises(ValueError, match="too large"):
        portable.snapshot(run, log)
    monkeypatch.setattr(portable, "MAX_STORED_FRAMES", 5)
    monkeypatch.setattr(portable, "MAX_REPLAY_FRAMES", 8)
    with pytest.raises(ValueError, match="too large"):
        portable.snapshot(run, log)


def test_long_move_lists_keep_repeats_and_distinguish_public_labels(tmp_path, monkeypatch):
    from selfplay.studio import evaluations

    log = tmp_path / "games.jsonl"
    rows = [_row(_turn()) | {"game_index": i} for i in range(3)]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(evaluations, "MAX_STORED_FRAMES", 2)
    assert json.loads(evaluations.line_payload(log)) == [[[2, "C", 0]]] * 3
    monkeypatch.setattr(evaluations, "MAX_REPLAY_FRAMES", 5)
    with pytest.raises(evaluations.LineError, match="too large"):
        evaluations.move_lines(log)
    monkeypatch.setattr(evaluations, "MAX_REPLAY_FRAMES", 6)
    rows[-1]["turns"][0]["action_label"] = "D"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(evaluations.LineError, match="too large"):
        evaluations.move_lines(log)


@pytest.mark.parametrize(
    "change",
    [
        {"legal_actions": [0, 5, 6, 4, 3, 3, 2]},
        {"legal_actions": [0, 5, 6, 4, 3, 2]},
        {"mcts_visits": [3, 0, 4, 3, 2, 1, -1]},
        {"mcts_visits": [3, False, 4, 3, 2, 1, 1]},
    ],
)
def test_bad_arrays_never_expose_partial_or_saved_distribution(tmp_path, change):
    move = replay_record(tmp_path / "games.jsonl", 1, _row(_turn(**change)))["frames"][1]
    assert "distribution" not in move


@pytest.mark.parametrize(
    "entry",
    [
        [0, 0, None],
        [True, 0, None],
        [-1, 0, None],
        [5, 0, 0],
        [5, 1, 0],
        [5, 0, None, "hidden"],
        [5, 0.0, None],
        [5, 0, {"hidden": 1}],
    ],
)
def test_untrusted_report_entries_dropped_wholesale(tmp_path, entry):
    move = replay_record(tmp_path / "games.jsonl", 1, _row(_turn()))["frames"][1]
    move["distribution"][1] = entry
    assert "distribution" not in portable._frame(move, "designed")


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -1.001, "hidden", None])
def test_bad_q_for_sampled_move_outside_top_five(tmp_path, bad):
    move = replay_record(tmp_path / "games.jsonl", 1, _row(_turn()))["frames"][1]
    move["distribution"][-1][2] = bad
    assert "distribution" not in portable._frame(move, "designed")


def test_stale_ranking_or_played_count_not_trusted(tmp_path):
    move = replay_record(tmp_path / "games.jsonl", 1, _row(_turn()))["frames"][1]
    assert "distribution" not in portable._frame(dict(move, visits=2), "designed")
    rows = move["distribution"]
    rows[5], rows[6] = rows[6], rows[5]
    assert "distribution" not in portable._frame(move, "designed")


def test_opening_draw_is_reconstructed_from_game_seed_in_action_order(tmp_path):
    import numpy as np

    from selfplay.studio.selection import explain_selections

    # The first draw is .625..., so action 4 wins 5/10 in ID order.
    # The next draw is .897..., so action 9 wins 1/5 despite having fewer visits.
    first = _turn(action=4, legal_actions=[9, 4, 1], mcts_visits=[3, 5, 2], q_values=[0] * 3)
    second = _turn(
        action=9,
        real_turn_index=1,
        legal_actions=[9, 1],
        mcts_visits=[1, 4],
        q_values=[0] * 2,
    )
    tied = _turn(
        action=1,
        real_turn_index=2,
        legal_actions=[9, 4, 1],
        mcts_visits=[7, 7, 7],
        q_values=[0] * 3,
    )
    row = _row(first, second, tied) | {"game_seed": 7}
    for position in row["positions"]:
        position.update(opening_draw="bad", leader_tie=42)
    log = tmp_path / "games.jsonl"
    log.write_text(json.dumps(row) + "\n")
    tape = replay_record(log, 1, row)
    summary = dict(aggregate_metrics([row]), games=1, seed=7, opening_moves=2)
    explain_selections(tape, row, summary)
    draws = np.random.default_rng(7).random(2)
    assert [f.get("opening_draw") for f in tape["frames"]] == [None, *draws, None]
    assert [f.get("leader_tie") for f in tape["frames"]] == [None, None, None, 3]
    assert "bad" not in json.dumps(tape)
    result = portable.snapshot(
        dict(game="designed", title="Dial", profile="preview", status="completed", metrics=summary),
        log,
    )
    assert result["evaluations"] == [tape]
    assert log.read_text() == json.dumps(row) + "\n"

    for record, meta in (
        (row, None),
        (row, summary | {"seed": True}),
        (row, summary | {"opening_moves": 0.0}),
        (row | {"game_seed": 8}, summary),
        (row | {"game_index": 1}, summary),
        (row | {"game_seed": None}, summary),
    ):
        tape = replay_record(log, 1, row)
        explain_selections(tape, record, meta)
        assert all("opening_draw" not in f and "leader_tie" not in f for f in tape["frames"])

    for bad in (dict(second, action=1), dict(tied, action=9)):
        stored = [first, second, tied]
        stored[bad["real_turn_index"]] = bad
        other = _row(*stored) | {"game_seed": 7}
        tape = replay_record(log, 1, other)
        explain_selections(tape, other, summary)
        assert all("opening_draw" not in f and "leader_tie" not in f for f in tape["frames"])


def test_opening_uses_game_offset_and_handles_missing_counts(tmp_path):
    from selfplay.studio.selection import explain_selections

    # 7 + 193 = 200. Its first draw lies above 0.5. Keep the two actions sparse.
    turn = _turn(action=998, legal_actions=[998, 3], mcts_visits=[1, 1], q_values=[0, 0])
    row = _row(turn) | {"game_index": 1, "game_seed": 200}
    for budget in (1, 2):
        tape = replay_record(tmp_path / "games.jsonl", 2, row, choice_budget=budget)
        explain_selections(tape, row, {"seed": 7, "opening_moves": 500})
        move = tape["frames"][1]
        if budget < 2:
            assert "opening_draw" not in move
        else:
            assert 0.5 < move["opening_draw"] < 1
