from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from selfplay.studio.api import BASE, STATIC, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.jobs import load, save
from selfplay.studio.reporting import comparison


def test_comparison_uses_one_scale_and_actual_sample_sizes(tmp_path):
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 27392))
    response = client.get(BASE + "/demo/comparison")
    assert response.status_code == 200
    data = response.json()
    assert data["local"] == []
    assert data["selected"]["id"] == "demo"
    assert data["classics"] == load(STATIC.parents[1] / "studio" / "classic-games.json")
    for run in data["classics"]:
        metrics = run["metrics"]
        assert run["value_guard"] == 3
        assert metrics["opening_moves"] == metrics["standard_opening_moves"]
        if run["game"] == "tictactoe":
            assert metrics["opening_moves"] == 1
        assert 6 <= len(run["mastery"]) <= 12
        assert run["mastery"][-1]["Mean_Stakes"] == metrics["Mean_Stakes"]
        assert "id" not in run and "evaluations" not in run
    assert (
        data["selected"]["bushnell_index"]
        == load(STATIC / "studio-example.json")["metrics"]["bushnell_index"]
    )
    assert {
        row["game"]: (row["games"], round(row["bushnell_index"], 3))
        for row in data["historical"]["points"]
    } == {
        "tictactoe": (500, 0.019),
        "connect4": (500, 0.118),
        "othello": (500, 0.421),
        "checkers": (500, 0.356),
        "go9x9": (500, 0.897),
    }
    assert client.get(BASE + "/bad/comparison").status_code == 404
    for i, status in enumerate(
        ("completed", "completed", "stopped", "failed", "completed"), start=1
    ):
        run = str(i) * 32
        folder = tmp_path / ".studio" / run
        folder.mkdir(parents=True)
        save(
            folder / "status.json",
            {
                "id": run,
                "title": f"Trial {i}",
                "created": 123.0 + i,
                "losses": [],
                "status": status,
                "connection": "private-connection",
                "metrics": {
                    "bushnell_index": 998.0,
                    "games": 30,
                    "mcts_simulations": 24,
                    "reference": {"decision_volume": 10 * i, "tension": 2 * i},
                    "Mean_Effective_Decision_Volume": 10 * i if i < 5 else "invalid",
                    "Mean_Tension": 2,
                },
            },
        )

    def url(i):
        return BASE + "/" + str(i) * 32 + "/comparison"

    assert client.get(url(3)).status_code == 409
    assert client.get(url(5)).status_code == 409
    view = client.get(url(1)).json()
    assert view["selected"]["bushnell_index"] == 1
    assert "private-connection" not in json.dumps(view)
    assert len(view["local"]) == 1
    assert view["local"][0]["id"] == "2" * 32
    assert view["local"][0]["bushnell_index"] == pytest.approx(4 / 3)
    assert view["historical"]["points"][0]["bushnell_index"] == pytest.approx(
        2 / (10 / 8.719 + 2 / 0.0548)
    )
    assert client.get(url(2)).json()["selected"]["bushnell_index"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("ref", [None, {}, {"decision_volume": 1, "tension": 0}])
def test_unscaled_run_can_still_compare_raw_axes(ref):
    current = load(STATIC / "studio-example.json")
    current["metrics"]["reference"] = ref
    result = comparison(current, [current])
    assert result["local"] == []
    assert result["reference"] is None
    for point in (result["selected"], *result["historical"]["points"]):
        assert point["bushnell_index"] is None
        assert point["decision_volume"] > 0
        assert point["tension"] > 0


@pytest.mark.parametrize("bad", [True, "9", 5e-324, 10**400])
def test_unusable_denom_is_rejected_before_training(tmp_path, bad):
    from selfplay.studio.reporting import reference_values

    path = tmp_path / "input.json"
    save(path, {"Mean_Effective_Decision_Volume": bad, "Mean_Tension": 2})
    with pytest.raises(ValueError, match="positive"):
        reference_values(path)


def test_load_just_the_axes_and_labels_from_a_supplied_plot(tmp_path):
    from selfplay.studio.reporting import coordinates, reference_values

    path = tmp_path / "plot.json"
    values = {"decision_volume": 1e-230, "tension": 1e-230, "x_reference_game": "chess"}
    save(path, {"normalization": {"decision_tension": {**values, "source": "private/file"}}})
    ref = reference_values(path)
    assert ref == values
    save(tmp_path / "reference.json", ref)
    metrics = {"Mean_Effective_Decision_Volume": 1, "Mean_Tension": 3}
    assert coordinates(tmp_path, metrics)["bushnell_index"] == pytest.approx(1.5e230)
    # A missing or corrupt reference after a long run cannot spoil the two raw axes.
    save(tmp_path / "reference.json", {"tension": False})
    assert coordinates(tmp_path, metrics)["bushnell_index"] is None


def test_pair_counts_separate_legacy_and_new_capped_games():
    a = load(STATIC / "studio-example.json")
    b = dict(
        a,
        id="other",
        metrics=dict(
            a["metrics"],
            games=500,
            P0_Win_Percentage=96.6,
            P0_Draw_Percentage=1,
            P0_Loss_Percentage=2.4,
            truncated=3,
        ),
    )
    data = comparison(a, [b])
    assert data["selected"]["outcomes"] == dict(first=15, second=12, draws=5, truncated=0)
    expected = dict(first=483, second=12, draws=2, truncated=3)
    assert data["local"][0]["outcomes"] == expected
    assert b["metrics"]["P0_Draw_Percentage"] == 1
    b["metrics"].update(P0_Draw_Percentage=0.4, P0_Truncated_Percentage=0.6)
    assert comparison(a, [b])["local"][0]["outcomes"] == expected


@pytest.mark.parametrize(
    "bad",
    [
        {"P0_Win_Percentage": True},
        {"P0_Win_Percentage": -5},
        {"P0_Draw_Percentage": None},
        {"P0_Loss_Percentage": 0.0},
        {"P0_Win_Percentage": 46.9, "P0_Draw_Percentage": 15.6},
        {"games": True},
        {"games": 0},
        {"games": 10240},
    ],
)
def test_unknown_counts_do_not_change_the_comparison(bad):
    run = load(STATIC / "studio-example.json")
    run["metrics"].update(bad)
    result = comparison(run, [])["selected"]
    assert result["outcomes"] is None
    assert result["bushnell_index"] == run["metrics"]["bushnell_index"]


def test_old_retest_recovers_only_the_exact_public_scale_without_rewriting(tmp_path):
    from selfplay.studio.reporting import public_scale, reference_values, rescore

    ref = load(STATIC.parents[1] / "studio" / "human-games.json")["normalization"][
        "legacy_decision_tension"
    ]
    legacy = {key: value for key, value in ref.items() if key not in ("source", "reference_run")}
    label = {"reference_run": "human-games-20260813"}
    assert public_scale(legacy) == label
    assert public_scale(dict(legacy, tension=legacy["tension"] + 1e-10)) == {}
    assert public_scale(dict(legacy, x_reference_game="othello")) == {}
    assert public_scale(dict(legacy, reference_game="private")) == {}
    assert public_scale(dict(legacy, reference_run="public-looking-id")) == {}
    assert public_scale({"tension": 1, "decision_volume": 2}) == {}
    run = "e" * 32
    folder = tmp_path / ".studio" / run
    folder.mkdir(parents=True)
    file = folder / "status.json"
    save(
        file,
        dict(
            id=run,
            status="completed",
            created=12,
            title="Saved retest",
            retest_of="f" * 32,
            losses=[],
            metrics=dict(
                games=500,
                bushnell_index=0.2,
                Mean_Effective_Decision_Volume=42,
                Mean_Tension=0.4,
                reference=legacy,
            ),
        ),
    )
    record = load(file)
    metrics = record["metrics"]
    metrics.update(rescore(metrics, legacy))
    record["mastery"] = [dict(metrics, tier="XLarge")]
    record["opening_check"] = {"points": [dict(metrics)]}
    save(file, record)
    save(folder / "summary.json", metrics)
    saved = file.read_bytes()
    target = reference_values()
    expected = rescore(metrics, target)["bushnell_index"]
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 27392)) as browser:
        detail = browser.get(BASE + "/" + run).json()
        assert detail["mastery"][0]["bushnell_index"] == expected
        assert detail["opening_check"]["points"][0]["bushnell_index"] == expected
        view = browser.get(BASE + "/" + run + "/comparison").json()
        assert view["reference"] == target
        assert view["selected"]["bushnell_index"] == expected
        for response in (
            browser.get(BASE + "?brief=true").json()[0],
            browser.get(BASE).json()[0]["metrics"],
            detail["metrics"],
            browser.get(BASE + "/" + run + "/metrics").json(),
        ):
            assert response["reference"]["reference_run"] == target["reference_run"]
            assert response["bushnell_index"] == expected
    assert file.read_bytes() == saved
    assert load(folder / "summary.json") == metrics
    assert expected != metrics["bushnell_index"]


def test_upgrading_a_bundled_reference_leaves_custom_or_modified_references_alone():
    from selfplay.studio.reporting import display_run, reference_values, rescore
    from selfplay.studio.retest import _reference

    old = load(STATIC.parents[1] / "studio" / "human-games.json")["normalization"][
        "legacy_decision_tension"
    ]
    demo = load(STATIC / "studio-example.json")
    metrics = demo["metrics"]
    assert _reference(old)["reference_run"] == reference_values()["reference_run"]
    for ref in (
        dict(old, reference_run="c" * 32),
        dict(old, tension=1),
        dict(old, reference_game="chess"),
    ):
        metrics.update(rescore(metrics, ref))
        assert display_run(demo) is demo
        assert _reference(ref)["tension"] == ref["tension"]
