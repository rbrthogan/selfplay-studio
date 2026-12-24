from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from operator import itemgetter
from typing import Protocol

import numpy as np

from selfplay.games.checkers.game import (
    ACTION_CAPTURED_SQUARE,
    BLACK_KING,
    BLACK_MAN,
    SQUARE_TO_COORD,
    CheckersGame,
    CheckersState,
)
from selfplay.games.checkers.game import (
    BOARD_SIZE as CHECKERS_BOARD_SIZE,
)
from selfplay.games.checkers.game import (
    EMPTY as CHECKERS_EMPTY,
)
from selfplay.games.checkers.game import (
    decode_action as decode_checkers_action,
)
from selfplay.games.connect4.game import (
    COLUMNS,
    DIRECTIONS,
    PLAYER_ONE_DISC,
    PLAYER_ZERO_DISC,
    ROWS,
    Connect4Game,
    Connect4State,
)
from selfplay.games.connect4.game import (
    EMPTY as CONNECT4_EMPTY,
)
from selfplay.games.othello.game import (
    BLACK as OTHELLO_BLACK,
)
from selfplay.games.othello.game import (
    BOARD_CELLS as OTHELLO_BOARD_CELLS,
)
from selfplay.games.othello.game import (
    BOARD_SIZE as OTHELLO_BOARD_SIZE,
)
from selfplay.games.othello.game import (
    EMPTY as OTHELLO_EMPTY,
)
from selfplay.games.othello.game import (
    PASS_ACTION as OTHELLO_PASS_ACTION,
)
from selfplay.games.othello.game import (
    WHITE as OTHELLO_WHITE,
)
from selfplay.games.othello.game import (
    OthelloGame,
    OthelloState,
)
from selfplay.games.tictactoe.game import TicTacToeGame, TicTacToeState

_TTT_GAME = TicTacToeGame()
_CONNECT4_GAME = Connect4Game()
_CHECKERS_GAME = CheckersGame()
_OTHELLO_GAME = OthelloGame()

_CONNECT4_ORDER = (3, 2, 4, 1, 5, 0, 6)
_CONNECT4_SEARCH_DEPTH = 5
_CHECKERS_SEARCH_DEPTH = 3
_OTHELLO_SEARCH_DEPTH = 4
_CHECKERS_CENTER_ROWS = {2, 3, 4, 5}
_CHECKERS_CENTER_COLS = {2, 3, 4, 5}
_OTHELLO_CORNERS = (
    0,
    OTHELLO_BOARD_SIZE - 1,
    OTHELLO_BOARD_CELLS - OTHELLO_BOARD_SIZE,
    OTHELLO_BOARD_CELLS - 1,
)
_OTHELLO_CORNER_ADJACENCY = {
    0: (1, OTHELLO_BOARD_SIZE, OTHELLO_BOARD_SIZE + 1),
    OTHELLO_BOARD_SIZE - 1: (
        OTHELLO_BOARD_SIZE - 2,
        2 * OTHELLO_BOARD_SIZE - 2,
        2 * OTHELLO_BOARD_SIZE - 1,
    ),
    OTHELLO_BOARD_CELLS - OTHELLO_BOARD_SIZE: (
        OTHELLO_BOARD_CELLS - 2 * OTHELLO_BOARD_SIZE,
        OTHELLO_BOARD_CELLS - 2 * OTHELLO_BOARD_SIZE + 1,
        OTHELLO_BOARD_CELLS - OTHELLO_BOARD_SIZE + 1,
    ),
    OTHELLO_BOARD_CELLS - 1: (
        OTHELLO_BOARD_CELLS - OTHELLO_BOARD_SIZE - 2,
        OTHELLO_BOARD_CELLS - OTHELLO_BOARD_SIZE - 1,
        OTHELLO_BOARD_CELLS - 2,
    ),
}
_OTHELLO_POSITION_WEIGHTS = (
    120,
    -20,
    20,
    5,
    5,
    20,
    -20,
    120,
    -20,
    -40,
    -5,
    -5,
    -5,
    -5,
    -40,
    -20,
    20,
    -5,
    15,
    3,
    3,
    15,
    -5,
    20,
    5,
    -5,
    3,
    3,
    3,
    3,
    -5,
    5,
    5,
    -5,
    3,
    3,
    3,
    3,
    -5,
    5,
    20,
    -5,
    15,
    3,
    3,
    15,
    -5,
    20,
    -20,
    -40,
    -5,
    -5,
    -5,
    -5,
    -40,
    -20,
    120,
    -20,
    20,
    5,
    5,
    20,
    -20,
    120,
)
_TERMINAL_SCORE = 100_000.0


@dataclass(frozen=True, slots=True)
class BotMove:
    action: int
    root_value: float = 0.0
    move_distribution: tuple[tuple[int, float], ...] = ()


class ReferenceBot(Protocol):
    bot_id: str
    display_name: str
    game_name: str

    def select_action(self, state: object, rng: np.random.Generator) -> BotMove: ...


@dataclass(frozen=True, slots=True)
class TicTacToePerfectBot:
    bot_id: str = "tictactoe_perfect"
    display_name: str = "Perfect minimax"
    game_name: str = "tictactoe"

    def select_action(self, state: TicTacToeState, rng: np.random.Generator) -> BotMove:
        legal_actions = _TTT_GAME.legal_actions(state)
        scored_actions = [
            (action, -_tictactoe_negamax(_TTT_GAME.next_state(state, action)))
            for action in legal_actions
        ]
        return _select_scored_action(scored_actions, rng)


@dataclass(frozen=True, slots=True)
class Connect4BaselineBot:
    bot_id: str = "connect4_depth5"
    display_name: str = "Alpha-beta depth 5"
    game_name: str = "connect4"
    search_depth: int = _CONNECT4_SEARCH_DEPTH

    def select_action(self, state: Connect4State, rng: np.random.Generator) -> BotMove:
        legal_actions = _connect4_ordered_actions(state)
        scored_actions = [
            (
                action,
                -_connect4_negamax(
                    _CONNECT4_GAME.next_state_unchecked(state, action),
                    self.search_depth - 1,
                    -math.inf,
                    math.inf,
                ),
            )
            for action in legal_actions
        ]
        return _select_scored_action(scored_actions, rng)


@dataclass(frozen=True, slots=True)
class CheckersBaselineBot:
    bot_id: str = "checkers_depth3"
    display_name: str = "Alpha-beta depth 3"
    game_name: str = "checkers"
    search_depth: int = _CHECKERS_SEARCH_DEPTH

    def select_action(self, state: CheckersState, rng: np.random.Generator) -> BotMove:
        legal_actions = _order_checkers_actions(state, _CHECKERS_GAME.legal_actions(state))
        scored_actions = [
            (
                action,
                -_checkers_negamax(
                    _CHECKERS_GAME.next_state(state, action),
                    self.search_depth - 1,
                    -math.inf,
                    math.inf,
                ),
            )
            for action in legal_actions
        ]
        return _select_scored_action(scored_actions, rng)


@dataclass(frozen=True, slots=True)
class OthelloBaselineBot:
    bot_id: str = "othello_depth4"
    display_name: str = "Alpha-beta depth 4"
    game_name: str = "othello"
    search_depth: int = _OTHELLO_SEARCH_DEPTH

    def select_action(self, state: OthelloState, rng: np.random.Generator) -> BotMove:
        legal_actions = _order_othello_actions(state, _OTHELLO_GAME.legal_actions(state))
        scored_actions = [
            (
                action,
                -_othello_negamax(
                    _OTHELLO_GAME.next_state(state, action),
                    self.search_depth - 1,
                    -math.inf,
                    math.inf,
                ),
            )
            for action in legal_actions
        ]
        return _select_scored_action(scored_actions, rng)


_REFERENCE_BOT_FACTORIES = {
    "tictactoe_perfect": TicTacToePerfectBot,
    "connect4_depth5": Connect4BaselineBot,
    "checkers_depth3": CheckersBaselineBot,
    "othello_depth4": OthelloBaselineBot,
}

_DEFAULT_REFERENCE_BOTS = {
    "tictactoe": "tictactoe_perfect",
    "connect4": "connect4_depth5",
    "checkers": "checkers_depth3",
    "othello": "othello_depth4",
}


def available_reference_bot_ids(game_name: str | None = None) -> tuple[str, ...]:
    if game_name is None:
        return tuple(sorted(_REFERENCE_BOT_FACTORIES))
    return tuple(
        sorted(
            bot_id
            for bot_id, factory in _REFERENCE_BOT_FACTORIES.items()
            if factory().game_name == game_name
        )
    )


def default_reference_bot_id(game_name: str) -> str | None:
    return _DEFAULT_REFERENCE_BOTS.get(game_name)


def has_reference_bot(game_name: str) -> bool:
    return default_reference_bot_id(game_name) is not None


def create_reference_bot(game_name: str, selection: str) -> ReferenceBot | None:
    normalized = selection.strip().lower()
    if normalized in {"", "none", "off", "disabled"}:
        return None
    bot_id = default_reference_bot_id(game_name) if normalized == "auto" else normalized
    if bot_id is None:
        return None
    try:
        bot = _REFERENCE_BOT_FACTORIES[bot_id]()
    except KeyError as exc:
        choices = ", ".join((*available_reference_bot_ids(), "auto", "none"))
        raise ValueError(
            f"Unknown evaluation.reference_bot '{selection}'. Choices: {choices}"
        ) from exc
    if bot.game_name != game_name:
        raise ValueError(
            f"evaluation.reference_bot '{selection}' targets {bot.game_name}, not {game_name}"
        )
    return bot


def _select_scored_action(
    scored_actions: list[tuple[int, float]],
    rng: np.random.Generator,
) -> BotMove:
    if not scored_actions:
        raise ValueError("Reference bot received no legal actions.")
    best_score = max(score for _, score in scored_actions)
    best_actions = [
        action
        for action, score in scored_actions
        if math.isclose(score, best_score, rel_tol=1e-9, abs_tol=1e-9)
    ]
    chosen_action = (
        int(best_actions[0])
        if len(best_actions) == 1
        else int(rng.choice(np.asarray(best_actions, dtype=np.int64)))
    )
    distribution = tuple((int(action), 1.0 / float(len(best_actions))) for action in best_actions)
    return BotMove(
        action=chosen_action,
        root_value=_normalize_score(best_score),
        move_distribution=distribution,
    )


def _normalize_score(score: float) -> float:
    if score >= _TERMINAL_SCORE / 2.0:
        return 1.0
    if score <= -_TERMINAL_SCORE / 2.0:
        return -1.0
    return float(math.tanh(score / 250.0))


@lru_cache(maxsize=32_768)
def _tictactoe_negamax(state: TicTacToeState) -> float:
    if _TTT_GAME.is_terminal(state):
        return _TTT_GAME.terminal_value(state, _TTT_GAME.current_player(state))
    best_score = -math.inf
    for action in _TTT_GAME.legal_actions(state):
        child = _TTT_GAME.next_state(state, action)
        best_score = max(best_score, -_tictactoe_negamax(child))
    return best_score


def _connect4_index(row: int, column: int) -> int:
    return row * COLUMNS + column


def _connect4_ordered_actions(state: Connect4State) -> list[int]:
    legal = set(_CONNECT4_GAME.legal_actions(state))
    return [column for column in _CONNECT4_ORDER if column in legal]


def _connect4_terminal_score(state: Connect4State, depth: int) -> float:
    value = _CONNECT4_GAME.terminal_value(state, _CONNECT4_GAME.current_player(state))
    if value > 0:
        return _TERMINAL_SCORE + float(depth)
    if value < 0:
        return -_TERMINAL_SCORE - float(depth)
    return 0.0


def _connect4_window_score(
    window: tuple[int, int, int, int],
    own_piece: int,
    opp_piece: int,
) -> float:
    own_count = sum(1 for piece in window if piece == own_piece)
    opp_count = sum(1 for piece in window if piece == opp_piece)
    empty_count = sum(1 for piece in window if piece == CONNECT4_EMPTY)
    if own_count and opp_count:
        return 0.0
    if own_count == 4:
        return _TERMINAL_SCORE
    if opp_count == 4:
        return -_TERMINAL_SCORE
    if own_count == 3 and empty_count == 1:
        return 90.0
    if opp_count == 3 and empty_count == 1:
        return -110.0
    if own_count == 2 and empty_count == 2:
        return 20.0
    if opp_count == 2 and empty_count == 2:
        return -24.0
    if own_count == 1 and empty_count == 3:
        return 3.0
    if opp_count == 1 and empty_count == 3:
        return -4.0
    return 0.0


# All 69 windows and all 81 possible four-cell patterns. Keep the scoring
# rule above as the single source of truth for the historical depth-five bot.
_CONNECT4_WINDOWS = tuple(
    itemgetter(*(_connect4_index(r + dr * k, c + dc * k) for k in range(4)))
    for dr, dc in DIRECTIONS
    for r in range(ROWS)
    for c in range(COLUMNS)
    if 0 <= r + dr * 3 < ROWS and 0 <= c + dc * 3 < COLUMNS
)
_CONNECT4_SCORES = tuple(
    {
        window: _connect4_window_score(window, own, opponent)
        for window in product((CONNECT4_EMPTY, own, opponent), repeat=4)
    }
    for own, opponent in ((PLAYER_ZERO_DISC, PLAYER_ONE_DISC), (PLAYER_ONE_DISC, PLAYER_ZERO_DISC))
)


@lru_cache(maxsize=32_768)
def _connect4_heuristic(state: Connect4State) -> float:
    scores = _CONNECT4_SCORES[state.current_player]
    center = sum(state.board[COLUMNS // 2 :: COLUMNS])
    bonus = 6.0 * center if state.current_player == 0 else -6.0 * center
    return bonus + sum(scores[window(state.board)] for window in _CONNECT4_WINDOWS)


@lru_cache(maxsize=32_768)
def _connect4_negamax(
    state: Connect4State,
    depth: int,
    alpha: float,
    beta: float,
) -> float:
    if _CONNECT4_GAME.is_terminal(state):
        return _connect4_terminal_score(state, depth)
    if depth <= 0:
        return _connect4_heuristic(state)

    best_score = -math.inf
    for action in _connect4_ordered_actions(state):
        child = _CONNECT4_GAME.next_state_unchecked(state, action)
        score = -_connect4_negamax(child, depth - 1, -beta, -alpha)
        best_score = max(best_score, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best_score


def _othello_piece_for_player(player: int) -> int:
    return OTHELLO_BLACK if player == 0 else OTHELLO_WHITE


def _othello_board_actions(
    board: tuple[int, ...],
    current_player: int,
    ply_count: int,
) -> list[int]:
    probe_state = OthelloState(
        board=board,
        current_player=current_player,
        consecutive_passes=0,
        last_action=None,
        last_flips=(),
        ply_count=ply_count,
    )
    return [
        action
        for action in _OTHELLO_GAME.legal_actions(probe_state)
        if action != OTHELLO_PASS_ACTION
    ]


def _othello_terminal_score(state: OthelloState, depth: int) -> float:
    value = _OTHELLO_GAME.terminal_value(state, _OTHELLO_GAME.current_player(state))
    black_count = sum(1 for piece in state.board if piece == OTHELLO_BLACK)
    white_count = sum(1 for piece in state.board if piece == OTHELLO_WHITE)
    margin = abs(black_count - white_count)
    if value > 0:
        return _TERMINAL_SCORE + float(margin + depth)
    if value < 0:
        return -_TERMINAL_SCORE - float(margin + depth)
    return 0.0


def _othello_heuristic(state: OthelloState) -> float:
    own_piece = _othello_piece_for_player(state.current_player)
    opponent_piece = -own_piece
    positional = 0.0
    own_discs = 0
    opponent_discs = 0

    for square, piece in enumerate(state.board):
        if piece == own_piece:
            positional += _OTHELLO_POSITION_WEIGHTS[square]
            own_discs += 1
        elif piece == opponent_piece:
            positional -= _OTHELLO_POSITION_WEIGHTS[square]
            opponent_discs += 1

    own_moves = _othello_board_actions(state.board, state.current_player, state.ply_count)
    opponent_moves = _othello_board_actions(state.board, 1 - state.current_player, state.ply_count)
    mobility = 0.0
    total_mobility = len(own_moves) + len(opponent_moves)
    if total_mobility:
        mobility = 100.0 * float(len(own_moves) - len(opponent_moves)) / float(total_mobility)

    corner_balance = 0.0
    for corner in _OTHELLO_CORNERS:
        piece = state.board[corner]
        if piece == own_piece:
            corner_balance += 1.0
        elif piece == opponent_piece:
            corner_balance -= 1.0

    corner_adjacency = 0.0
    for corner, adjacent_squares in _OTHELLO_CORNER_ADJACENCY.items():
        if state.board[corner] != OTHELLO_EMPTY:
            continue
        for square in adjacent_squares:
            piece = state.board[square]
            if piece == own_piece:
                corner_adjacency -= 12.0
            elif piece == opponent_piece:
                corner_adjacency += 12.0

    disc_balance = 0.0
    total_discs = own_discs + opponent_discs
    if total_discs:
        disc_balance = 100.0 * float(own_discs - opponent_discs) / float(total_discs)

    empties = state.board.count(OTHELLO_EMPTY)
    score = positional + 40.0 * corner_balance + 1.8 * mobility + corner_adjacency
    if empties <= 16:
        score += 1.5 * disc_balance
    elif empties <= 32:
        score += 0.5 * disc_balance
    return score


def _order_othello_actions(state: OthelloState, actions: list[int]) -> list[int]:
    def key(action: int) -> float:
        if action == OTHELLO_PASS_ACTION:
            return -1_000_000.0
        score = float(_OTHELLO_POSITION_WEIGHTS[action])
        if action in _OTHELLO_CORNERS:
            score += 1_000.0
        for corner, adjacent_squares in _OTHELLO_CORNER_ADJACENCY.items():
            if action in adjacent_squares and state.board[corner] == OTHELLO_EMPTY:
                score -= 120.0
        return score

    return sorted(actions, key=key, reverse=True)


def _othello_negamax(
    state: OthelloState,
    depth: int,
    alpha: float,
    beta: float,
) -> float:
    if _OTHELLO_GAME.is_terminal(state):
        return _othello_terminal_score(state, depth)
    if depth <= 0:
        return _othello_heuristic(state)

    best_score = -math.inf
    for action in _order_othello_actions(state, _OTHELLO_GAME.legal_actions(state)):
        child = _OTHELLO_GAME.next_state(state, action)
        score = -_othello_negamax(child, depth - 1, -beta, -alpha)
        best_score = max(best_score, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best_score


def _checkers_piece_belongs_to_current(piece: int, current_player: int) -> bool:
    return (current_player == 0 and piece > 0) or (current_player == 1 and piece < 0)


def _checkers_piece_score(piece: int, row: int, col: int) -> float:
    if abs(piece) == BLACK_KING:
        score = 175.0
    else:
        score = 100.0
        score += 8.0 * (row if piece > 0 else (CHECKERS_BOARD_SIZE - 1 - row))
        if row in {0, CHECKERS_BOARD_SIZE - 1}:
            score += 4.0
    if row in _CHECKERS_CENTER_ROWS and col in _CHECKERS_CENTER_COLS:
        score += 6.0
    elif row in _CHECKERS_CENTER_ROWS or col in _CHECKERS_CENTER_COLS:
        score += 2.0
    return score


def _checkers_terminal_score(state: CheckersState, depth: int) -> float:
    value = _CHECKERS_GAME.terminal_value(state, _CHECKERS_GAME.current_player(state))
    if value > 0:
        return _TERMINAL_SCORE + float(depth)
    if value < 0:
        return -_TERMINAL_SCORE - float(depth)
    return 0.0


def _checkers_heuristic(state: CheckersState) -> float:
    current_player = state.current_player
    pending = set(state.pending_captures)
    score = 0.0
    for square, piece in enumerate(state.board):
        if piece == CHECKERS_EMPTY or square in pending:
            continue
        row, col = SQUARE_TO_COORD[square]
        piece_score = _checkers_piece_score(piece, row, col)
        if _checkers_piece_belongs_to_current(piece, current_player):
            score += piece_score
        else:
            score -= piece_score

    legal_actions = _CHECKERS_GAME.legal_actions(state)
    if legal_actions:
        score += 2.0 * float(len(legal_actions))
        score += 6.0 * float(
            sum(1 for action in legal_actions if int(ACTION_CAPTURED_SQUARE[action]) >= 0)
        )
    if state.forced_piece is not None:
        score += 12.0
    return score


def _order_checkers_actions(state: CheckersState, actions: list[int]) -> list[int]:
    def key(action: int) -> tuple[int, int, int, float]:
        from_square, to_square = decode_checkers_action(action)
        piece = state.board[from_square]
        row, col = SQUARE_TO_COORD[to_square]
        is_capture = 1 if int(ACTION_CAPTURED_SQUARE[action]) >= 0 else 0
        promotion = (
            1
            if (
                abs(piece) == BLACK_MAN
                and ((piece > 0 and row == CHECKERS_BOARD_SIZE - 1) or (piece < 0 and row == 0))
            )
            else 0
        )
        is_king = 1 if abs(piece) == BLACK_KING else 0
        center_bonus = -abs(row - 3.5) - abs(col - 3.5)
        return (is_capture, promotion, is_king, center_bonus)

    return sorted(actions, key=key, reverse=True)


def _checkers_negamax(
    state: CheckersState,
    depth: int,
    alpha: float,
    beta: float,
) -> float:
    if _CHECKERS_GAME.is_terminal(state):
        return _checkers_terminal_score(state, depth)
    legal_actions = _CHECKERS_GAME.legal_actions(state)
    if depth <= 0:
        return _checkers_heuristic(state)

    best_score = -math.inf
    for action in _order_checkers_actions(state, legal_actions):
        child = _CHECKERS_GAME.next_state(state, action)
        score = -_checkers_negamax(child, depth - 1, -beta, -alpha)
        best_score = max(best_score, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best_score
