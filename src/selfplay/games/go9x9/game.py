from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from selfplay.core.game import Game
from selfplay.games.grid import groups, neighbors

BOARD_SIZE = 9
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE  # 81
PASS_ACTION = BOARD_CELLS
ACTION_SIZE = BOARD_CELLS + 1  # 82

EMPTY = 0
BLACK = 1  # player 0's stones
WHITE = -1  # player 1's stones

KOMI = 6.5  # Points given to white to compensate for black's first-mover advantage

# Star points for 9x9 board (row, col), 0-indexed
STAR_POINTS: frozenset[int] = frozenset(
    r * BOARD_SIZE + c for r, c in [(2, 2), (2, 6), (6, 2), (6, 6), (4, 4)]
)

COLUMN_LABELS = "ABCDEFGHJ"  # Go convention skips I


NEIGHBORS = neighbors(BOARD_SIZE, BOARD_SIZE)


@dataclass(frozen=True, slots=True)
class _BoardInfo:
    # Indexed by player, then by the empty square on which that player can capture.
    captures: tuple[dict[int, list[int]], dict[int, list[int]]]
    legal: tuple[set[int], set[int]]
    features: np.ndarray


@lru_cache(maxsize=4096)
def _analyze(board: tuple[int, ...]) -> _BoardInfo:
    """Share one group traversal across encoding, legality and capture checks."""
    captures = ({}, {})
    shared, regions = groups(board, BOARD_SIZE, BOARD_SIZE)
    legal = (set(shared), set(shared))
    features = np.zeros((4, BOARD_CELLS), dtype=np.float32)
    for group, liberties, contacts in regions:
        player = 0 if board[group[0]] == BLACK else 1
        if len(liberties) == 1:
            # Filling the last liberty captures this group, even in a surrounded eye.
            liberty = liberties[0]
            captures[1 - player].setdefault(liberty, []).extend(group)
            legal[1 - player].add(liberty)
        else:
            legal[player].update(liberties)
        # Preserve the contact-weighted observation used by existing checkpoints.
        normalized = min(contacts / 8.0, 1.0)
        for sq in group:
            features[player, sq] = 1.0
            features[2 + player, sq] = normalized
    return _BoardInfo(captures, legal, features)


def _place_stone(
    board: tuple[int, ...],
    square: int,
    color: int,
) -> tuple[tuple[int, ...], int, int | None]:
    player = 0 if color == BLACK else 1
    captured = _analyze(board).captures[player].get(square, ())
    result = list(board)
    result[square] = color
    for sq in captured:
        result[sq] = EMPTY
    # A single-stone capture creates simple ko only if the new stone itself
    # forms a singleton with exactly the vacated point as its sole liberty.
    ko = None
    if len(captured) == 1 and all(
        nb == captured[0] or result[nb] == -color for nb in NEIGHBORS[square]
    ):
        ko = captured[0]
    return tuple(result), len(captured), ko


def _score_board(board: tuple[int, ...]) -> tuple[float, float]:
    """Tromp-Taylor area scoring. Returns (black_score, white_score)."""
    black_score = 0.0
    white_score = 0.0
    visited = bytearray(BOARD_CELLS)

    for sq in range(BOARD_CELLS):
        cell = board[sq]
        if cell == BLACK:
            black_score += 1.0
        elif cell == WHITE:
            white_score += 1.0
        elif not visited[sq]:
            # BFS to find empty region and its border colors
            region: list[int] = []
            border: set[int] = set()
            stack = [sq]
            while stack:
                s = stack.pop()
                if visited[s]:
                    continue
                visited[s] = 1
                region.append(s)
                for nb in NEIGHBORS[s]:
                    nb_cell = board[nb]
                    if nb_cell == EMPTY and not visited[nb]:
                        stack.append(nb)
                    elif nb_cell != EMPTY:
                        border.add(nb_cell)
            if border == {BLACK}:
                black_score += len(region)
            elif border == {WHITE}:
                white_score += len(region)

    return black_score, white_score


@dataclass(frozen=True, slots=True)
class GoState:
    board: tuple[int, ...]
    current_player: int
    consecutive_passes: int
    captured_by_black: int  # white stones captured by black
    captured_by_white: int  # black stones captured by white
    ply_count: int
    ko_square: int | None = None
    last_action: int | None = None


class Go9x9Game(Game[GoState]):
    name = "go9x9"

    @property
    def player_names(self) -> tuple[str, str]:
        return ("black", "white")

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return (8, BOARD_SIZE, BOARD_SIZE)

    def initial_state(self) -> GoState:
        return GoState(
            board=(EMPTY,) * BOARD_CELLS,
            current_player=0,
            consecutive_passes=0,
            captured_by_black=0,
            captured_by_white=0,
            ply_count=0,
        )

    def current_player(self, state: GoState) -> int:
        return state.current_player

    def legal_actions(self, state: GoState) -> list[int]:
        if self.is_terminal(state):
            return []
        legal = _analyze(state.board).legal[state.current_player]
        actions = sorted(legal) if state.ko_square is None else sorted(legal - {state.ko_square})
        actions.append(PASS_ACTION)
        return actions

    def next_state(self, state: GoState, action: int) -> GoState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: GoState, action: int) -> GoState:
        if action == PASS_ACTION:
            return GoState(
                board=state.board,
                current_player=1 - state.current_player,
                consecutive_passes=state.consecutive_passes + 1,
                captured_by_black=state.captured_by_black,
                captured_by_white=state.captured_by_white,
                ply_count=state.ply_count + 1,
                ko_square=None,
                last_action=PASS_ACTION,
            )

        color = BLACK if state.current_player == 0 else WHITE
        new_board, n_captured, ko = _place_stone(state.board, action, color)

        return GoState(
            board=new_board,
            current_player=1 - state.current_player,
            consecutive_passes=0,
            captured_by_black=state.captured_by_black
            + (n_captured if state.current_player == 0 else 0),
            captured_by_white=state.captured_by_white
            + (n_captured if state.current_player == 1 else 0),
            ply_count=state.ply_count + 1,
            ko_square=ko,
            last_action=action,
        )

    def is_terminal(self, state: GoState) -> bool:
        return state.consecutive_passes >= 2 or state.ply_count >= 4 * BOARD_CELLS

    def terminal_value(self, state: GoState, player: int) -> float:
        black_score, white_score = _score_board(state.board)
        white_score += KOMI
        winner = 0 if black_score > white_score else 1
        return 1.0 if winner == player else -1.0

    def encode_state(self, state: GoState) -> np.ndarray:
        planes = np.zeros((8, BOARD_CELLS), dtype=np.float32)
        features = _analyze(state.board).features
        p = state.current_player
        planes[0] = features[p]
        planes[1] = features[1 - p]
        if state.ko_square is not None:
            planes[2, state.ko_square] = 1.0
        planes[3] = state.consecutive_passes / 2.0
        planes[4] = features[2 + p]
        planes[5] = features[3 - p]
        captured = (state.captured_by_black, state.captured_by_white)
        planes[6] = min(captured[p] / BOARD_CELLS, 1.0)
        planes[7] = min(captured[1 - p] / BOARD_CELLS, 1.0)
        return planes.reshape(self.observation_shape)

    def render(self, state: GoState) -> str:
        header = "    " + "  ".join(COLUMN_LABELS)
        rows = [f"Player to move: {self.player_name(state.current_player)}", header]
        for r in range(BOARD_SIZE):
            row_label = f"{BOARD_SIZE - r:2d}"
            cells = []
            for c in range(BOARD_SIZE):
                sq = r * BOARD_SIZE + c
                cell = state.board[sq]
                if cell == BLACK:
                    symbol = "[X]" if state.last_action == sq else " X "
                elif cell == WHITE:
                    symbol = "[O]" if state.last_action == sq else " O "
                elif sq in STAR_POINTS:
                    symbol = " + "
                else:
                    symbol = " . "
                cells.append(symbol)
            rows.append(f"{row_label} " + " ".join(cells))
        rows.append(header)
        rows.append(
            f"Ply: {state.ply_count}  "
            f"Captured — black: {state.captured_by_white}  white: {state.captured_by_black}"
        )
        if state.consecutive_passes:
            rows.append(f"Passes: {state.consecutive_passes}")
        return "\n".join(rows)

    def action_to_string(self, state: GoState, action: int) -> str:
        del state
        if action == PASS_ACTION:
            return "pass"
        r, c = divmod(action, BOARD_SIZE)
        return f"{COLUMN_LABELS[c]}{BOARD_SIZE - r}"

    def parse_action(self, state: GoState, action_text: str) -> int:
        cleaned = action_text.strip().lower()
        if cleaned == "pass":
            return PASS_ACTION
        col_labels_lower = COLUMN_LABELS.lower()
        if len(cleaned) >= 2 and cleaned[0] in col_labels_lower:
            col_char = cleaned[0]
            row_str = cleaned[1:]
            if row_str.isdigit():
                c = col_labels_lower.index(col_char)
                row_num = int(row_str)
                if 1 <= row_num <= BOARD_SIZE:
                    r = BOARD_SIZE - row_num
                    action = r * BOARD_SIZE + c
                    self.validate_action(state, action)
                    return action
        raise ValueError(f"Could not parse move '{action_text}'. Use format like 'D5' or 'pass'.")

    def serialize_state(self, state: GoState) -> dict[str, Any]:
        return {
            "board": [
                list(state.board[r * BOARD_SIZE : (r + 1) * BOARD_SIZE]) for r in range(BOARD_SIZE)
            ],
            "current_player": state.current_player,
            "ko_square": state.ko_square,
            "consecutive_passes": state.consecutive_passes,
            "captured_by_black": state.captured_by_black,
            "captured_by_white": state.captured_by_white,
            "ply_count": state.ply_count,
            "last_action": state.last_action,
        }

    def deserialize_state(self, payload: dict[str, Any]) -> GoState:
        board_payload = payload["board"]
        if board_payload and isinstance(board_payload[0], list):
            board = tuple(int(v) for row in board_payload for v in row)
        else:
            board = tuple(int(v) for v in board_payload)
        return GoState(
            board=board,
            current_player=int(payload["current_player"]),
            consecutive_passes=int(payload.get("consecutive_passes", 0)),
            captured_by_black=int(payload.get("captured_by_black", 0)),
            captured_by_white=int(payload.get("captured_by_white", 0)),
            ply_count=int(payload.get("ply_count", 0)),
            ko_square=payload.get("ko_square"),
            last_action=payload.get("last_action"),
        )
