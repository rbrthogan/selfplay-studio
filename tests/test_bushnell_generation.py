from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from selfplay.bushnell.generation import (
    BushnellGameSettings,
    BushnellRunSettings,
    generate_bushnell_games,
    load_bushnell_checkpoint,
    play_bushnell_game,
    write_games_jsonl,
)
from selfplay.bushnell.opening import AdaptiveOpening, contender_move
from selfplay.config.schema import ExperimentConfig, MCTSConfig
from selfplay.core.game import Game
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork
from selfplay.training.checkpoints import save_checkpoint


@dataclass(slots=True)
class FakeSearchResult:
    action: int
    legal_actions: tuple[int, ...]
    visit_counts: np.ndarray
    root_value: float
    action_values: dict[int, float]


class TinyLineGame(Game[int]):
    name = "tiny-line"

    @property
    def action_size(self) -> int:
        return 3

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (1, 1, 1)

    def initial_state(self) -> int:
        return 0

    def current_player(self, state: int) -> int:
        return state % 2

    def legal_actions(self, state: int) -> list[int]:
        return [] if self.is_terminal(state) else [0, 2]

    def next_state(self, state: int, action: int) -> int:
        assert action in self.legal_actions(state)
        return state + 1

    def next_state_unchecked(self, state: int, action: int) -> int:
        return self.next_state(state, action)

    def is_terminal(self, state: int) -> bool:
        return state >= 3

    def terminal_value(self, state: int, player: int) -> float:
        del state
        return 1.0 if player == 0 else -1.0

    def encode_state(self, state: int) -> np.ndarray:
        return np.asarray([[[state]]], dtype=np.float32)

    def render(self, state: int) -> str:
        return str(state)

    def action_to_string(self, state: int, action: int) -> str:
        del state
        return f"move-{action}"

    def parse_action(self, state: int, action_text: str) -> int:
        del state
        return int(action_text)

    def serialize_state(self, state: int) -> dict[str, int]:
        return {"state": state}

    def deserialize_state(self, payload: dict[str, int]) -> int:
        return int(payload["state"])


class RecordingMCTS:
    calls: list[tuple[float, bool]]
    scripted_results: list[FakeSearchResult]

    def __init__(
        self,
        game: TinyLineGame,
        evaluator: Any,
        config: MCTSConfig,
        rng: np.random.Generator,
    ) -> None:
        del game, evaluator, config, rng
        self.calls = []
        self.scripted_results = [
            FakeSearchResult(
                0,
                (0, 2),
                np.asarray([3, 0, 7], dtype=np.float32),
                0.10,
                {0: 0.10, 2: 0.70},
            ),
            FakeSearchResult(
                2,
                (0, 2),
                np.asarray([4, 0, 6], dtype=np.float32),
                0.40,
                {0: 0.40, 2: 0.90},
            ),
            FakeSearchResult(
                0,
                (0, 2),
                np.asarray([9, 0, 1], dtype=np.float32),
                0.90,
                {0: 0.92, 2: 0.10},
            ),
        ]

    def search(
        self,
        state: int,
        *,
        temperature: float,
        add_exploration_noise: bool,
    ) -> FakeSearchResult:
        del state
        self.calls.append((temperature, add_exploration_noise))
        return self.scripted_results.pop(0)


def test_adaptive_support_respects_the_leader_and_search_values():
    assert AdaptiveOpening.from_length(26) == AdaptiveOpening(3, 13)
    assert AdaptiveOpening.from_length(3) == AdaptiveOpening(1, 2)
    assert AdaptiveOpening.from_length(100) == AdaptiveOpening(12, 50)
    actions = [5, 1, 3]
    assert contender_move(actions, [0, 383, 0], [0, 0, 0], 1, 0.99) is None
    assert contender_move(actions, [1, 7, 1], [0, 0, 0], 1, 0.99) is None
    assert contender_move(actions, [9, 100, 2], [0, 0, 0], 1, 0.99) is None
    assert contender_move(actions, [10, 100, 2], [0, 0, 0], 1, 0.01) == 5
    assert contender_move(actions, [10, 100, 2], [0, 0, 0], 1, 0.11) == 1
    assert contender_move(actions, [60, 100, 0], [-0.9, 0.1, 0], 1, 0.01) is None
    assert contender_move(actions, [60, 100, 0], [0.2, 0.95, 0], 1, 0.01) is None


def test_adaptive_skips_forced_moves_without_changing_the_search():
    class Script(RecordingMCTS):
        def __init__(self, *args):
            super().__init__(*args)
            self.scripted_results = [
                FakeSearchResult(0, (0, 2), np.array([10, 0, n]), 0.2, {0: 0.1, 2: 0.1})
                for n in (0, 10, 10)
            ]

    def run(policy):
        model = Script(None, None, None, None)
        row = play_bushnell_game(
            game=TinyLineGame(),
            evaluator=object(),
            mcts_config=MCTSConfig(simulations=21),
            settings=BushnellGameSettings(1, 3, 7, adaptive=policy),
            game_index=0,
            mcts_factory=lambda *_: model,
        )
        assert model.calls == [(0.0, False)] * 3
        assert [t["mcts_visits"] for t in row["turns"]] == [[10, 0], [10, 10], [10, 10]]
        return row

    row = run(AdaptiveOpening(1, 3))
    assert row["sampled_turns"] == 1
    assert [t["action"] for t in row["turns"]] == [0, 2, 0]
    assert row == run(AdaptiveOpening(1, 3))
    assert run(AdaptiveOpening(1, 1))["sampled_turns"] == 0


def test_compound_turn_uses_at_most_one_opening_choice():
    class Factored(TinyLineGame):
        def bushnell_turn_index(self, state, move_index):
            return state // 2

    def play(through_turn):
        model = RecordingMCTS(None, None, None, None)
        model.scripted_results = [
            FakeSearchResult(0, (0, 2), np.array([10, 0, 10]), 0, {0: 0, 2: 0}) for _ in range(3)
        ]
        return play_bushnell_game(
            game=Factored(),
            evaluator=object(),
            mcts_config=MCTSConfig(simulations=21),
            settings=BushnellGameSettings(3, 3, 7, adaptive=AdaptiveOpening(2, through_turn)),
            game_index=0,
            mcts_factory=lambda *_: model,
        )

    assert play(1)["sampled_turns"] == 1
    row = play(2)
    assert row["sampled_turns"] == 2
    assert [t["action"] for t in row["turns"]] == [2, 0, 2]


def test_play_bushnell_game_anneals_temperature_and_logs_raw_legal_visits() -> None:
    game = TinyLineGame()
    mcts_instances: list[RecordingMCTS] = []

    def mcts_factory(
        game: TinyLineGame,
        evaluator: Any,
        config: MCTSConfig,
        rng: np.random.Generator,
    ) -> RecordingMCTS:
        mcts = RecordingMCTS(game, evaluator, config, rng)
        mcts_instances.append(mcts)
        return mcts

    record = play_bushnell_game(
        game=game,
        evaluator=object(),
        mcts_config=MCTSConfig(simulations=5),
        settings=BushnellGameSettings(opening_moves=2, max_moves=5, seed=99),
        game_index=7,
        mcts_factory=mcts_factory,
    )

    assert mcts_instances[0].calls == [(1.0, False), (1.0, False), (0.0, False)]
    assert record["game_index"] == 7
    assert record["move_count"] == 3
    assert record["turn_count"] == 3
    assert record["truncated"] is False
    assert record["winner"] == 0
    assert [turn["mcts_visits"] for turn in record["turns"]] == [[3, 7], [4, 6], [9, 1]]
    assert [turn["q_values"] for turn in record["turns"]] == [
        [0.10, 0.70],
        [0.40, 0.90],
        [0.92, 0.10],
    ]
    assert [turn["legal_actions"] for turn in record["turns"]] == [[0, 2], [0, 2], [0, 2]]
    assert [turn["value"] for turn in record["turns"]] == [0.10, 0.40, 0.90]
    assert [turn["real_turn_index"] for turn in record["turns"]] == [0, 1, 2]
    assert all("improved_policy" not in turn for turn in record["turns"])


def test_generate_bushnell_games_reports_running_progress() -> None:
    progress: list[dict[str, float]] = []

    games = generate_bushnell_games(
        game_factory=TinyLineGame,
        evaluator=object(),
        mcts_config=MCTSConfig(simulations=5),
        settings=BushnellRunSettings(
            games=2,
            opening_moves=1,
            max_moves=5,
            seed=123,
            progress_interval=1,
        ),
        mcts_factory=RecordingMCTS,
        progress_callback=progress.append,
    )

    assert len(games) == 2
    assert [event["games_completed"] for event in progress] == [1.0, 2.0]
    assert progress[-1]["Average_Effective_Branching_Factor"] > 1.0
    assert progress[-1]["Average_Decisiveness_Percentage"] < 1.0
    assert progress[-1]["Mean_Effective_Game_Length"] == 1.0
    assert progress[-1]["Mean_Effective_Decision_Volume"] > 0.0
    assert progress[-1]["Mean_Stakes"] > 0.0
    assert progress[-1]["Mean_Tension"] > 0.0
    assert progress[-1]["Mean_Accumulated_Stakes"] > 0.0


def test_write_games_jsonl_writes_one_complete_game_per_line(tmp_path: Path) -> None:
    output = tmp_path / "games.jsonl"
    games = [
        {"game_index": 0, "turns": [{"mcts_visits": [1, 1], "value": 0.0}]},
        {"game_index": 1, "turns": [{"mcts_visits": [2, 0], "value": 0.9}]},
    ]

    write_games_jsonl(games, output)

    lines = output.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["game_index"] for line in lines] == [0, 1]


@pytest.mark.parametrize(
    ("limit", "lengths", "expected"),
    [
        (6, [9, 7, 9, 9, 7, 8], 1),
        (16, [20, 20, 22, 24, 26, 512], 3),
        (30, [60] * 6, 6),
        (120, [408, 63, 346, 422, 369, 405], 6),
        (2, [60] * 6, 2),
        (0, [100] * 6, 0),
        (20, [], 1),
        (5, [1] * 6, 0),
    ],
)
def test_standard_opening_respects_design_and_typical_length(limit, lengths, expected):
    from selfplay.bushnell.opening import standard_opening

    assert standard_opening(limit, lengths) == expected


def test_load_bushnell_checkpoint_uses_checkpoint_defaults_and_search_overrides(
    tmp_path: Path,
) -> None:
    config = ExperimentConfig()
    config.game = "tictactoe"
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16
    config.model.policy_hidden_size = 16
    config.mcts.simulations = 13
    config.mcts.temperature_drop_move = 4
    config.self_play.max_moves_per_game = 9
    game = create_game(config.game)
    model = BoardGameNetwork(game.observation_shape, game.action_size, config.model)
    checkpoint = tmp_path / "published-xl.pt"
    save_checkpoint(checkpoint, model, config, iteration=12)

    default_bundle = load_bushnell_checkpoint(
        checkpoint,
        device="cpu",
        opening_moves=None,
        max_moves=None,
    )
    override_bundle = load_bushnell_checkpoint(
        checkpoint,
        device="cpu",
        simulations=21,
        opening_moves=None,
        max_moves=None,
    )

    assert default_bundle.config.game == "tictactoe"
    assert default_bundle.game.name == "tictactoe"
    assert default_bundle.mcts_config.simulations == 13
    assert default_bundle.opening_moves == 1
    assert default_bundle.mcts_config.temperature_drop_move == 4
    for explicit in (0, 4):
        assert (
            load_bushnell_checkpoint(checkpoint, device="cpu", opening_moves=explicit).opening_moves
            == explicit
        )
    assert default_bundle.max_moves == 9
    assert override_bundle.mcts_config.simulations == 21


def test_load_bushnell_checkpoint_requires_game_when_checkpoint_has_no_config(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "model-only.pt"
    torch.save({"model_state_dict": {}}, checkpoint)

    with pytest.raises(ValueError, match="does not include a config"):
        load_bushnell_checkpoint(checkpoint, device="cpu")
