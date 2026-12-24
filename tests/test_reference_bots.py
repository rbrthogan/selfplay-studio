from __future__ import annotations

import numpy as np

from selfplay.config.tiers import build_tier_config
from selfplay.evaluation.reference_bots import create_reference_bot, has_reference_bot
from selfplay.games.checkers.game import CheckersGame
from selfplay.games.connect4.game import Connect4Game
from selfplay.games.othello.game import BLACK, EMPTY, WHITE, OthelloState
from selfplay.games.tictactoe.game import TicTacToeGame
from selfplay.probe import ProbeResult


def make_probe(game_name: str) -> ProbeResult:
    return ProbeResult(
        game_name=game_name,
        num_rollouts=64,
        avg_branching_factor=4.0,
        avg_game_length=12.0,
        draw_rate=0.1,
        truncation_rate=0.0,
        log10_state_space=6.0,
        recommended_tier="Small",
        recommended_dirichlet_alpha=0.5,
    )


def test_reference_bot_registry_knows_supported_games() -> None:
    assert has_reference_bot("tictactoe") is True
    assert has_reference_bot("connect4") is True
    assert has_reference_bot("checkers") is True
    assert has_reference_bot("othello") is True
    assert has_reference_bot("continuum") is False


def test_tictactoe_reference_bot_finds_immediate_win() -> None:
    game = TicTacToeGame()
    bot = create_reference_bot("tictactoe", "auto")
    assert bot is not None
    state = game.initial_state()
    for action in [0, 3, 1, 4]:
        state = game.next_state(state, action)

    move = bot.select_action(state, np.random.default_rng(0))

    assert move.action == 2


def test_connect4_reference_bot_finishes_immediate_win() -> None:
    game = Connect4Game()
    bot = create_reference_bot("connect4", "auto")
    assert bot is not None
    state = game.initial_state()
    for action in [3, 0, 3, 0, 3, 1]:
        state = game.next_state(state, action)

    move = bot.select_action(state, np.random.default_rng(0))

    assert move.action == 3


def test_checkers_reference_bot_returns_legal_move() -> None:
    game = CheckersGame()
    bot = create_reference_bot("checkers", "auto")
    assert bot is not None
    state = game.initial_state()

    move = bot.select_action(state, np.random.default_rng(0))

    assert move.action in game.legal_actions(state)


def test_othello_reference_bot_prefers_available_corner() -> None:
    bot = create_reference_bot("othello", "auto")
    assert bot is not None
    board = [EMPTY] * 64
    board[1] = WHITE
    board[2] = BLACK
    board[8] = WHITE
    board[16] = BLACK
    board[9] = WHITE
    board[18] = BLACK
    state = OthelloState(
        board=tuple(board),
        current_player=0,
        ply_count=6,
    )

    move = bot.select_action(state, np.random.default_rng(0))

    assert move.action == 0


def test_tier_config_falls_back_to_lag_monitor_for_unsupported_games() -> None:
    config = build_tier_config("continuum", "Small", make_probe("continuum"), iterations=50)

    assert config.evaluation.reference_bot == "auto"
    assert config.evaluation.compare_with_checkpoint_lags == [48, 96]
