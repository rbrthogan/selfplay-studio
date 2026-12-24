from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from torch import nn

from selfplay.config.schema import ExperimentConfig
from selfplay.games import create_game
from selfplay.models import BatchedPolicyValueEvaluator, BoardGameNetwork, TorchPolicyValueEvaluator


def make_model() -> tuple[object, BoardGameNetwork]:
    config = ExperimentConfig()
    config.game = "tictactoe"
    config.training.device = "cpu"
    config.model.channels = 8
    config.model.residual_blocks = 1
    config.model.value_hidden_size = 16
    config.model.policy_hidden_size = 16
    game = create_game("tictactoe")
    torch.manual_seed(7)
    model = BoardGameNetwork(game.observation_shape, game.action_size, config.model)
    model.eval()
    return game, model


def make_states(game: object) -> list[object]:
    initial = game.initial_state()
    after_first = game.next_state(initial, game.legal_actions(initial)[0])
    after_second = game.next_state(after_first, game.legal_actions(after_first)[0])
    return [initial, after_first, after_second, initial]


def test_batched_policy_value_evaluator_matches_plain_outputs() -> None:
    game, model = make_model()
    states = make_states(game)
    plain = TorchPolicyValueEvaluator(game, model, torch.device("cpu"))
    batched = BatchedPolicyValueEvaluator(
        game,
        model,
        torch.device("cpu"),
        max_batch_size=4,
        max_wait_ms=10.0,
    )
    barrier = threading.Barrier(len(states))

    def evaluate(state: object) -> tuple[np.ndarray, float]:
        barrier.wait()
        return batched(state, game.legal_actions(state))

    with ThreadPoolExecutor(max_workers=len(states)) as executor:
        actual = list(executor.map(evaluate, states))
    expected = [plain(state, game.legal_actions(state)) for state in states]
    batched.close()

    for (actual_logits, actual_value), (expected_logits, expected_value) in zip(
        actual,
        expected,
        strict=True,
    ):
        assert np.allclose(actual_logits, expected_logits)
        assert actual_value == pytest.approx(expected_value)


def test_batched_policy_value_evaluator_batches_concurrent_requests() -> None:
    game, base_model = make_model()

    class RecordingModel(nn.Module):
        def __init__(self, wrapped: nn.Module) -> None:
            super().__init__()
            self.wrapped = wrapped
            self.batch_sizes: list[int] = []

        def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            self.batch_sizes.append(int(inputs.shape[0]))
            time.sleep(0.01)
            return self.wrapped(inputs)

    model = RecordingModel(base_model)
    evaluator = BatchedPolicyValueEvaluator(
        game,
        model,
        torch.device("cpu"),
        max_batch_size=4,
        max_wait_ms=10.0,
    )
    states = [game.initial_state() for _ in range(4)]
    barrier = threading.Barrier(len(states))

    def evaluate(state: object) -> tuple[np.ndarray, float]:
        barrier.wait()
        return evaluator(state, game.legal_actions(state))

    with ThreadPoolExecutor(max_workers=len(states)) as executor:
        list(executor.map(evaluate, states))
    evaluator.close()

    assert model.batch_sizes
    assert max(model.batch_sizes) >= 2
