"""Four-in-a-row with three nested reserves per player."""

from __future__ import annotations

import struct
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from selfplay.core.game import Game

LIMIT = 128
FULL = 0xFFFF
SIZES = ("Small", "Medium", "Large", "XL")
CELLS = tuple(f"{file}{rank}" for rank in "4321" for file in "ABCD")
BITS = tuple(1 << i for i in range(16))
LINES = (0x000F, 0x00F0, 0x0F00, 0xF000, 0x1111, 0x2222, 0x4444, 0x8888, 0x8421, 0x1248)
LABELS = tuple(f"{src} → {dst}" for src in SIZES + CELLS for dst in CELLS)
# Split a 16-square mask in two. Reuse action IDs and float32 rows without
# allocating a full 20 x 65536 table or a NumPy array at every search leaf.
HALVES = tuple(tuple(i for i in range(8) if mask & BITS[i]) for mask in range(256))
MOVES = tuple(tuple(tuple(base + i for i in row) for row in HALVES) for base in range(0, 320, 8))
PLANES = tuple(struct.pack("8f", *(float(i in row) for i in range(8))) for row in HALVES)
CLOCK = tuple(struct.pack("f", i / LIMIT) * 16 for i in range(LIMIT + 1))

Pieces = tuple[int, int, int, int]


class GobbletState(NamedTuple):
    # All four sizes, smallest first, in the next mover's perspective.
    own: Pieces = (0, 0, 0, 0)
    other: Pieces = (0, 0, 0, 0)
    ply_count: int = 0
    winner: int | None = None
    history: tuple[int, ...] = ()
    repeated: bool = False


@lru_cache(maxsize=8192)
def _line(mask: int) -> int:
    for line in LINES:
        if mask & line == line:
            return line
    return 0


@lru_cache(maxsize=8192)
def _threats(mask: int) -> int:
    targets = 0
    for line in LINES:
        if (mask & line).bit_count() == 3:
            targets |= mask & line
    return targets


def _visible(own: Pieces, other: Pieces) -> int:
    a, b, c, d = own
    _, f, g, h = other
    return d | (c & ~h) | (b & ~(g | h)) | (a & ~(f | g | h))


def _repetition(history: tuple[int, ...]) -> bool:
    # Three consecutive copies of the same sequence of turns by both players.
    # A cycle needs at least two moves per player to restore the starting squares.
    for n in range(4, len(history) // 3 + 1, 2):
        if (
            history[-1] == history[-1 - n]
            and history[-n:] == history[-2 * n : -n] == history[-3 * n : -2 * n]
        ):
            return True
    return False


def _position(own: Pieces, other: Pieces, ply: int, history: tuple[int, ...]) -> GobbletState:
    # Resolve at the landing, so the mover can re-cover the exposed line.
    # An uncovered opponent wins even if the mover also formed four.
    if _line(_visible(own, other)):
        winner = ply & 1
    elif _line(_visible(other, own)):
        winner = 1 - (ply & 1)
    else:
        winner = None
    return GobbletState(
        own, other, ply, winner, history, len(history) >= 12 and _repetition(history)
    )


class GobbletGame(Game[GobbletState]):
    name = "gobblet"
    player_names = ("Black", "White")
    observation_shape = (9, 4, 4)
    action_size = 20 * 16
    # For visible counts v and deployed counts p (small to XL), 0 <= v <= p <= 3,
    # p is nondecreasing. Board sources cannot target our equal/larger tops,
    # reserve sources cannot target any of our tops. See the exhaustive bound test.
    max_legal_actions = 106

    def initial_state(self) -> GobbletState:
        return GobbletState()

    def current_player(self, state: GobbletState) -> int:
        return state.ply_count & 1

    def legal_actions(self, state: GobbletState) -> tuple[int, ...]:
        if self.is_terminal(state):
            return ()
        a, b, c, d = state.own
        e, f, g, h = state.other
        under_xl = FULL ^ (d | h)
        under_l = under_xl & ~(c | g)
        under_m = under_l & ~(b | f)
        empty = under_m & ~(a | e)
        targets = (empty, under_m, under_l, under_xl)
        reserve = empty | _threats(_visible(state.other, state.own))
        moves = []
        # Equivalent external stacks share a single action. Deploying a piece
        # exposes the next smaller size in exactly one stack.
        available = 3
        for size in (3, 2, 1, 0):
            count = state.own[size].bit_count()
            if count < available:
                mask = reserve & targets[size]
                moves.extend(MOVES[2 * size][mask & 255])
                moves.extend(MOVES[2 * size + 1][mask >> 8])
            available = count
        for size, visible in enumerate((a & under_m, b & under_l, c & under_xl, d)):
            mask = targets[size]
            while visible:
                bit = visible & -visible
                visible ^= bit
                base = 2 * (3 + bit.bit_length())  # board source = 4 + square
                moves.extend(MOVES[base][mask & 255])
                moves.extend(MOVES[base + 1][mask >> 8])
        return tuple(moves)

    def next_state(self, state: GobbletState, action: int) -> GobbletState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: GobbletState, action: int) -> GobbletState:
        source, dest = divmod(action, 16)
        pieces = list(state.own)
        if source < 4:
            size = source
            history = ()  # reserve entries are irreversible
        else:
            bit = BITS[source - 4]
            size = 3 if pieces[3] & bit else 2 if pieces[2] & bit else 1 if pieces[1] & bit else 0
            pieces[size] ^= bit
            history = (*state.history, action)
        pieces[size] |= BITS[dest]
        return _position(state.other, tuple(pieces), state.ply_count + 1, history)

    def is_terminal(self, state: GobbletState) -> bool:
        return state.winner is not None or state.repeated or state.ply_count >= LIMIT

    def terminal_value(self, state: GobbletState, player: int) -> float:
        if state.winner is None:
            return 0.0
        return 1.0 if state.winner == player else -1.0

    def _search_input_bytes(self, state: GobbletState) -> bytes:
        rows = []
        for mask in state.own + state.other:
            rows.append(PLANES[mask & 255])
            rows.append(PLANES[mask >> 8])
        rows.append(CLOCK[state.ply_count])
        return b"".join(rows)

    def encode_state(self, state: GobbletState) -> np.ndarray:
        data = np.frombuffer(self._search_input_bytes(state), dtype=np.float32)
        return data.reshape(self.observation_shape).copy()

    def action_to_string(self, state: GobbletState, action: int) -> str:
        return LABELS[action]

    def parse_action(self, state: GobbletState, action_text: str) -> int:
        tokens = action_text.upper().replace("->", " ").replace("→", " ").split()
        if len(tokens) == 2 and tokens[1] in CELLS:
            source, dest = tokens
            src = {"S": "Small", "M": "Medium", "L": "Large", "XL": "XL"}.get(
                source, source.capitalize()
            )
            if src in SIZES + CELLS:
                action = 16 * (SIZES + CELLS).index(src) + CELLS.index(dest)
                self.validate_action(state, action)
                return action
        raise ValueError("Choose a size or square and a destination, e.g. 'XL B2' or 'A3 B1'.")

    def serialize_state(self, state: GobbletState) -> dict:
        player = self.current_player(state)
        sides = (state.other, state.own) if player else (state.own, state.other)
        stacks = [[] for _ in BITS]
        for size, layer in enumerate(zip(*sides, strict=True), 1):
            for side, mask in enumerate(layer):
                for i, bit in enumerate(BITS):
                    if mask & bit:
                        stacks[i].append(size * (1 - 2 * side))
        tops = [(1 if stack[-1] > 0 else -1) if stack else 0 for stack in stacks]
        line = 0
        if state.winner is not None:
            line = _line(_visible(sides[state.winner], sides[1 - state.winner]))
        return {
            "board": [tops[i : i + 4] for i in range(0, 16, 4)],
            "stacks": stacks,
            "current_player": player,
            "ply_count": state.ply_count,
            "winner": state.winner,
            "winning_cells": [i for i, bit in enumerate(BITS) if bit & line],
            "history": list(state.history),
        }

    def deserialize_state(self, payload: dict) -> GobbletState:
        ply = payload["ply_count"]
        if type(ply) is not int or not 0 <= ply <= LIMIT:
            raise ValueError("Invalid move count")
        history = tuple(payload.get("history", ()))
        if len(history) > ply or any(type(a) is not int or not 64 <= a < 320 for a in history):
            raise ValueError("Invalid board move history")
        masks = [[0] * 4, [0] * 4]
        for stack, bit in zip(payload["stacks"], BITS, strict=True):
            previous = 0
            for piece in stack:
                if type(piece) is not int or not previous < abs(piece) <= 4:
                    raise ValueError("Invalid stack")
                previous = abs(piece)
                masks[int(piece < 0)][previous - 1] |= bit
        for side in masks:
            a, b, c, d = (mask.bit_count() for mask in side)
            if not a <= b <= c <= d <= 3:
                raise ValueError("Invalid reserve stacks")
        return _position(tuple(masks[ply % 2]), tuple(masks[1 - ply % 2]), ply, history)

    def render(self, state: GobbletState) -> str:
        stacks = self.serialize_state(state)["stacks"]
        rows = [
            f"{self.player_name(self.current_player(state))} to move · {state.ply_count}/{LIMIT}",
            "Black S M L X · White s m l x · top at right",
            "     A    B    C    D",
        ]
        for y in range(4):
            cells = []
            for stack in stacks[y * 4 : y * 4 + 4]:
                cell = "".join(("SMLX" if p > 0 else "smlx")[abs(p) - 1] for p in stack)
                cells.append(f"{cell or '.':>4}")
            rows.append(f"{4 - y} " + " ".join(cells))
        return "\n".join(rows)
