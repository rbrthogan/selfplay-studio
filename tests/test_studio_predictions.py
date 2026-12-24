"""Sample existing predictions without changing the model, search or saved measurements."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from selfplay.studio import jobs, portable
from selfplay.studio.api import BASE, STATIC, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.predictions import (
    SAMPLE,
    VALUE_SPAN_LIMIT,
    attach_check,
    check_cache,
    fingerprint,
    public_check,
    score_warning,
)
from selfplay.studio.reporting import comparison


@pytest.mark.parametrize(
    ("positions", "policies", "values", "text"),
    [
        (512, 1, 512, "initial move scores"),
        (512, 512, 1, "position values"),
        (64, 1, 1, "initial move scores and position values"),
        (63, 1, 1, ""),
        (64, 2, 2, ""),
        (128, 1, 129, ""),
    ],
)
def test_console_warning_without_changing_json(
    positions, policies, values, text, tmp_path, capsys, monkeypatch
):
    from selfplay.cli import main
    from selfplay.studio import worker

    row = dict(source="search", positions=positions, policies=policies, values=values)
    report = tmp_path / "summary.json"
    jobs.save(report, {"prediction_check": row, "title": "Círculo"})
    original = report.read_bytes()
    monkeypatch.setattr(worker, "execute", lambda _: 0)
    main._execute_design(tmp_path)
    output = capsys.readouterr()
    assert output.out.encode("utf-8").rstrip() == original.rstrip() == report.read_bytes().rstrip()
    if text:
        assert f"identical {text} across {positions} positions" in output.err
    else:
        assert "Provisional" not in output.err


def test_cache_samples_one_row_per_distinct_key_and_leaves_every_input_untouched():
    scores = np.array([3, -1, 0], np.float32)
    scores.setflags(write=False)
    first = np.array([3, -1, -0.0], np.float32)
    cache = {i: (first if not i else scores, i % 3 / 3) for i in range(SAMPLE)}
    cache[SAMPLE] = (scores * 2, -1.0)
    before = [(k, v[0].tobytes(), v[1]) for k, v in cache.items()]
    assert check_cache(cache) == dict(source="search", positions=SAMPLE, policies=1, values=3)
    assert before == [(k, v[0].tobytes(), v[1]) for k, v in cache.items()]
    assert check_cache({}) is None
    cache[23] = (np.nextafter(scores, np.float32(0)), 1.0)
    assert check_cache(cache) == dict(source="search", positions=SAMPLE, policies=2, values=4)


def test_three_unrounded_values_still_warn_without_touching_the_policy_counts():
    # All 512 policies differ. A larger value just beyond the sample must not affect its range.
    cache = {
        i: (np.array([i, 0], np.float32), np.float32(0.03125 + (i % 3) * 2**-28))
        for i in range(SAMPLE)
    }
    cache[SAMPLE] = (cache[0][0], -0.5)
    check = check_cache(cache)
    assert check == dict(
        positions=SAMPLE, policies=SAMPLE, values=3, source="search", value_span=2**-27
    )
    assert public_check(check) == check
    assert "nearly constant across 512 positions" in score_warning(check)
    assert score_warning({k: v for k, v in check.items() if k != "value_span"}) is None


@pytest.mark.parametrize(
    ("n", "span", "flag"),
    [(63, 1e-6, False), (64, 1e-6, True), (64, float(np.nextafter(1e-6, 1.0)), False)],
)
def test_absolute_value_span_uses_the_range_before_rounding(n, span, flag):
    assert VALUE_SPAN_LIMIT == 1e-6
    scores = np.array([3, -1], np.float32)
    check = check_cache({i: (scores, span if i == 0 else 0.0) for i in range(n)})
    assert check["values"] == 2 and check["policies"] == 1
    assert check.get("value_span") == (span if flag else None)
    if flag:
        note = score_warning(check)
        assert "nearly constant" in note and "move scores were constant" in note
    elif n >= 64:
        assert "identical initial move scores" in score_warning(check)
    else:
        assert score_warning(check) is None


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_cache_entries_cannot_look_like_variation(value):
    scores = np.array([3, -1, 0], np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        check_cache({0: (scores, value)})
    with pytest.raises(ValueError, match="non-finite"):
        check_cache({0: (np.array([value]), 0.0)})


def sample(**changes):
    return {**dict(positions=200, policies=1, values=197, source="replay"), **changes}


@pytest.mark.parametrize(
    "changes",
    [
        dict(source="generated"),
        dict(source="search", positions=SAMPLE + 1),
        dict(source="replay", positions=SAMPLE + 1),
        dict(values=201),
        dict(policies=True),
        dict(positions=0),
        dict(positions=5_120_001),
        dict(positions=200.0),
        dict(values=-1),
        dict(values=None),
        dict(values=float("nan")),
        dict(policies=[1]),
        dict(source={"x": 1}),
    ],
)
def test_bad_facts_do_not_travel_to_a_shared_report(changes):
    assert public_check(sample(**changes)) is None


def test_optional_evidence_never_replaces_valid_counts():
    old = sample(policies=2, values=3)
    for bad in (None, False, "1e-7", -1e-8, 0.0, 1.01e-6, float("nan"), float("inf"), {}):
        assert public_check(dict(old, value_span=bad)) == old
    for check in [dict(old, positions=63), dict(old, values=1)]:
        assert public_check(dict(check, value_span=1e-7)) == check
    assert "identical position values" in score_warning(dict(old, values=1, value_span=1e-8))


@pytest.mark.parametrize("extra", [{}, {"value_span": 1e-7}])
def test_report_and_comparison_only_include_observed_counts(extra):
    demo = jobs.load(STATIC / "studio-example.json")
    demo["metrics"]["prediction_check"] = sample(
        source="search", device_id="secret", rows=["raw scores"], **extra
    )
    expected = sample(source="search", **extra)
    assert portable.snapshot(demo, None)["metrics"]["prediction_check"] == expected
    assert portable.comparison_summary(demo)["metrics"]["prediction_check"] == expected
    assert comparison(demo, [])["selected"]["prediction_check"] == expected


@pytest.mark.parametrize("extra", [{}, {"value_span": 1e-7}])
def test_prior_audit_is_read_only_scoped_and_follows_the_matching_summary(tmp_path, extra):
    demo = jobs.load(STATIC / "studio-example.json")
    parent = tmp_path / ".studio" / ("b9" * 16)
    parent.mkdir(parents=True)
    metadata = {
        key: demo[key] for key in ("metrics", "title", "method", "status", "profile", "game")
    }
    metadata["metrics"]["id"] = parent.name
    jobs.save(parent / "status.json", dict(metadata, id=parent.name, created=1230, losses=[]))
    jobs.save(parent / "summary.json", metadata["metrics"])
    before = {f.name: f.read_bytes() for f in parent.iterdir()}
    record = parent / "prediction-check.json"
    assert "prediction_check" not in jobs.describe(parent)["metrics"]
    for raw in [b"{}", b"[", b"[]" + b" " * 1024, b"null", b'{"report_sha256":"stale"}']:
        record.write_bytes(raw)
        assert "prediction_check" not in jobs.describe(parent)["metrics"]
    observed = sample(**extra)
    jobs.save(
        record, dict(observed, report_sha256=fingerprint(metadata["metrics"]), note="private")
    )
    info = BASE + "/" + parent.name
    assert jobs.describe(parent)["metrics"]["prediction_check"] == observed
    assert "prediction_check" not in jobs.read_status(parent)["metrics"]
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 27392)) as browser:
        assert browser.get(info).json()["metrics"]["prediction_check"] == observed
        assert browser.get(BASE + "?brief=true").json()[0]["prediction_check"] == observed
        assert browser.get(info + "/metrics").json()["prediction_check"] == observed
        assert browser.get(info + "/comparison").json()["selected"]["prediction_check"] == observed
    for name, payload in before.items():
        assert (parent / name).read_bytes() == payload
    edited = dict(metadata["metrics"], games=123456)
    attach_check(parent, edited)
    assert "prediction_check" not in edited
    edited["prediction_check"] = sample(positions=999)
    attach_check(parent, edited)
    assert edited["prediction_check"]["positions"] == 999


def test_legacy_replay_accepts_only_unseeded_games_without_recorded_seed(tmp_path, monkeypatch):
    from selfplay.games.connect4 import Connect4Game
    from selfplay.studio import inspect_predictions as audit

    class SeededGame(Connect4Game):
        def seeded_initial_state(self, seed):
            return self.initial_state()

    game = Connect4Game()
    state = game.initial_state()
    turn = dict(
        player=game.current_player(state), legal_actions=list(game.legal_actions(state)), action=3
    )
    row = dict(game=game.name, turns=[turn])
    monkeypatch.setattr(audit, "index_for", lambda _: [0])
    monkeypatch.setattr(audit, "evaluation_row", lambda file, game: row)
    summary = dict(games=1, seed=7)

    def inputs(adapter):
        return list(audit.recorded_inputs(adapter, tmp_path / "games.jsonl", summary))

    [encoded] = inputs(game)
    np.testing.assert_array_equal(encoded, game.encode_state(state))
    with pytest.raises(ValueError, match="predates"):
        inputs(SeededGame())
    row["game_seed"] = 19
    with pytest.raises(ValueError, match="does not match"):
        inputs(game)
    row["game_seed"] = 7
    [seeded] = inputs(SeededGame())
    np.testing.assert_array_equal(seeded, encoded)
    row["turns"][0]["action"] = True
    with pytest.raises(ValueError, match="position"):
        inputs(game)
    row["turns"][0]["action"] = 3
    row["turns"][0]["player"] = 1 - turn["player"]
    with pytest.raises(ValueError, match="position"):
        inputs(game)


@pytest.mark.parametrize("extra", [{}, {"value_span": 1e-7}])
def test_growth_check_distinguishes_the_current_player_from_its_opponents(extra):
    from selfplay.studio.curriculum import check_summary

    def match(current, prior, other):
        return dict(
            checkpoint_a=dict(iteration=140, prediction_check=current),
            checkpoint_b=dict(iteration=prior, prediction_check=other),
            expected_score=0.65,
        )

    a = sample(source="search", private="avoid", **extra)
    b = sample(source="search", policies=5)
    short, long = match(a, 100, b), match(b, 60, a)
    check = check_summary(dict(short_match=short, long_match=long))
    assert check["prediction_check"] == sample(source="search", **extra)
    assert (check["iteration"], check["short_lag"], check["long_lag"]) == (140, 40, 80)
    for invalid in [None, sample(), {"policies": 1}, sample(source="search", positions=2048)]:
        old = check_summary(dict(short_match=match(invalid, 100, a), long_match=long))
        assert "prediction_check" not in old
