"""Staged model sizes, including archived games whose weights are unavailable."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from selfplay.config import ModelConfig
from selfplay.config.tiers import TIER_SPECS
from selfplay.games import registered_games
from selfplay.models import BoardGameNetwork
from selfplay.studio import curriculum
from selfplay.studio.api import BASE, EXAMPLES, STATIC, create_studio_app
from selfplay.studio.chatgpt import ChatGPT
from selfplay.studio.design import builtin_game, inspect_design
from selfplay.studio.growth import growth_for
from selfplay.studio.portable import snapshot
from selfplay.studio.rules import DesignedGame


def staged(**changes):
    return {
        "game": "connect4",
        "profile": "extended",
        "curriculum": True,
        "tier": "Nano",
        "scales": [dict(tier="Nano", channels=32, blocks=2, after_step=0)],
        "stages": [dict(tier="Nano", status="completed"), dict(tier="Micro", status="pending")],
        **changes,
    }


@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("connect4", [5, 6, 7, 7]),
        ("chess", [22, 8, 8, 4672]),
        ("designed", [9, 3, 5, 20]),
        ("designed", [26, 19, 19, 4096]),
    ],
)
def test_counts_match_trainable_parameters_through_xxlarge(name, shape):
    rows = growth_for(staged(game=name, network_shape=shape, profile="curriculum"))
    assert len(rows) == len(TIER_SPECS) == 7
    with torch.device("meta"):
        for row, (tier, spec) in zip(rows, TIER_SPECS.items(), strict=True):
            config = ModelConfig(
                channels=spec.channels,
                residual_blocks=spec.residual_blocks,
                value_hidden_size=spec.value_hidden_size,
            )
            network = BoardGameNetwork(tuple(shape[:3]), shape[3], config)
            assert row == dict(
                tier=tier,
                blocks=spec.residual_blocks,
                channels=spec.channels,
                simulations=spec.simulations,
                parameters=sum(p.numel() for p in network.parameters() if p.requires_grad),
            )


def test_archived_builtin_shapes_match_every_game_adapter():
    for name in registered_games():
        game = builtin_game(name)
        shape = [*game.observation_shape, game.action_size]
        rows = growth_for(staged(game=name))
        assert rows[0]["parameters"] is not None
        assert rows == growth_for(staged(game=name, network_shape=shape))


@pytest.mark.parametrize("name", ["lanterns", "orrery", "orrery-ii"])
def test_archived_examples_match_both_encodings_of_the_rules(tmp_path, name):
    text = (EXAMPLES / f"{name}-offline.md").read_text(encoding="utf-8")
    source = inspect_design(text, tmp_path).source
    game = DesignedGame(source)
    shape = [*game.observation_shape, game.action_size]
    expected = growth_for(staged(game="designed", network_shape=shape))
    for code in (source, source.rstrip()):
        digest = hashlib.sha256(code.encode()).hexdigest()
        assert growth_for(staged(game="designed", rules_sha256=digest)) == expected


def test_unrecognized_or_invalid_shape_never_guesses_from_board_or_title():
    run = staged(game="designed", title="Orrery", board_layout="rings", rules_sha256="0" * 64)
    for bad in (
        {},
        {"game": "orrery"},
        {"rules_sha256": {}},
        {"network_shape": [6, 3, 12]},
        {"network_shape": [6, True, 12, 36]},
        {"network_shape": [6, 3, 12, 10**200]},
        {"network_shape": [6, 3, 12, 4097]},
        {"network_shape": [27, 3, 12, 36]},
        {"network_shape": [6, 3, 20, 36]},
        {"network_shape": [6, 0, 12, 36]},
    ):
        rows = growth_for({**run, **bad})
        assert [row["tier"] for row in rows] == list(TIER_SPECS)
        assert all(row["parameters"] is None for row in rows)


def test_skip_unstaged_runs_retests_and_conflicting_records():
    for fields in (
        dict(profile="preview"),
        dict(curriculum=False),
        dict(tier=None),
        dict(retest_of="original"),
        dict(retest=True),
        dict(channels=96),
        dict(simulations=8),
        dict(scales=[dict(tier="Nano", blocks=4)]),
        dict(scales=[dict(tier="Micro")]),
        dict(stages=[dict(tier="Nano"), dict(tier="Large")]),
        dict(stages=[dict(tier=[])]),
        dict(stages=[None]),
        dict(stages=None),
    ):
        assert growth_for(staged(**fields)) is None


def test_promotions_show_the_whole_ladder_even_when_the_probe_skipped_small_tiers():
    plan = ["Large", "XLarge", "XXLarge"]
    run = staged(
        tier="XLarge",
        channels=256,
        blocks=16,
        simulations=384,
        tiers=plan,
        stages=[dict(tier=tier) for tier in plan],
        scales=[
            dict(tier="Large", channels=192, blocks=12, after_step=0),
            dict(tier="XLarge", channels=256, blocks=16, after_step=1200),
        ],
    )
    assert growth_for(run) == growth_for(staged())
    run["scales"][0]["channels"] = 128
    assert growth_for(run) is None


def test_train_records_input_and_output_dimensions_with_probe(tmp_path):
    data = dict(
        game="designed",
        device="cpu",
        search_device="cpu",
        max_moves=15,
        profile="curriculum",
        max_minutes=1,
        max_tier="Nano",
    )
    run = SimpleNamespace(path=tmp_path, data=data, update=data.update)
    runner = SimpleNamespace(
        manifest=dict(stage_tiers=["Nano"], probe={}),
        enable_value_guard=lambda: None,
        settings=lambda: curriculum.recipe(run),
        run_dir=tmp_path,
        write_manifest=lambda: None,
        run=lambda: {},
    )
    run.runner_class = SimpleNamespace(create=lambda *args, **kwargs: runner)
    game = SimpleNamespace(observation_shape=(10, 4, 5), action_size=21)
    with pytest.raises(ValueError, match="before creating its first checkpoint"):
        curriculum.train(run, game)
    assert data["network_shape"] == [10, 4, 5, 21]


def test_detail_and_public_report_rebuild_the_same_rows_without_copying_private_data(tmp_path):
    run = json.loads((STATIC / "studio-example.json").read_bytes())
    run.update(staged(), id="a" * 32, created=1, simulations=64, network_shape=[5, 6, 7, 7])
    run["growth"] = [{"notes": "private path"}]
    folder = tmp_path / ".studio" / run["id"]
    folder.mkdir(parents=True)
    (folder / "status.json").write_text(json.dumps(run))
    app = create_studio_app(tmp_path, account=ChatGPT(tmp_path / "auth"))
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 27392)) as client:
        detail = client.get(f"{BASE}/{run['id']}").json()
        brief = client.get(BASE + "?brief=true").json()[0]
    assert "growth" not in brief and "network_shape" not in brief
    report = snapshot(run, None)
    assert "private path" not in json.dumps(report)
    assert "network_shape" not in report
    assert detail["growth"] == report["growth"] == growth_for(run)
    assert report["growth"][0]["parameters"] == 42_138
    assert "growth" not in snapshot(dict(run, profile="preview"), None)
    assert "growth" not in snapshot(dict(run, retest_of="original"), None)
    assert "growth" not in snapshot(dict(run, blocks=99), None)
