"""Canopy. Each size occupies one bitboard per flock, including covered owls."""

from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np

from selfplay.core.game import Game

LIMIT = 60
FULL = 0x1FF
CENTER = 1 << 4
SIZES = ("Small", "Medium", "Large")
CELLS = tuple(f"{file}{rank}" for rank in "321" for file in "ABC")
LINES = (7, 56, 448, 73, 146, 292, 273, 84)
BITS = tuple(1 << i for i in range(9))
INDICES = tuple(tuple(i for i, bit in enumerate(BITS) if mask & bit) for mask in range(512))
WIN = tuple(next((line for line in LINES if line & mask == line), 0) for mask in range(512))

# The source is a reserve size (0..2) or a board square (3..11).
# Keep generated branches in deterministic order without allocating per-edge objects.
MOVES = tuple(tuple(tuple(9 * src + i for i in cells) for cells in INDICES) for src in range(12))
LABELS = tuple(f"{src} → {dst}" for src in SIZES + CELLS for dst in CELLS)
PLANES = tuple(struct.pack("9f", *(float(bool(mask & b)) for b in BITS)) for mask in range(512))
CLOCK = tuple(struct.pack("f", i / LIMIT) * 9 for i in range(LIMIT + 1))

Flock = tuple[int, int, int]


class CanopyState(NamedTuple):
    # Already in the next mover's perspective. Reserves are implicit (two of each).
    own: Flock = (0, 0, 0)
    other: Flock = (0, 0, 0)
    ply_count: int = 0
    winner: int | None = None


def _position(own: Flock, other: Flock, ply: int) -> CanopyState:
    small, medium, large = own
    their_small, their_medium, their_large = other
    # The player just uncovered by a move has priority if both lines appear.
    visible = large | (medium & ~their_large) | (small & ~(their_large | their_medium))
    if WIN[visible]:
        winner = ply & 1
    elif WIN[(their_small | their_medium | their_large) & ~visible]:
        winner = 1 - (ply & 1)
    else:
        winner = None
    return CanopyState(own, other, ply, winner)


class CanopyGame(Game[CanopyState]):
    name = "canopy"
    player_names = ("Ember", "Tide")
    observation_shape = (7, 3, 3)
    action_size = 12 * 9
    # At most two sources per size (reserve and one owl, or two on the board).
    # If two sources exist at least one such square is occupied. For s,m,l
    # visible own counts capped at one, the upper bound is
    # (1+s)(9-s-m-l) + (1+m)(9-m-l) + (1+l)(8-l), maximized at (1,1,1).
    max_legal_actions = 40
    _search_identity = True  # Native PUCT can gather policy entries by action ID.

    def initial_state(self) -> CanopyState:
        return CanopyState()

    def current_player(self, state: CanopyState) -> int:
        return state.ply_count & 1

    def legal_actions(self, state: CanopyState) -> tuple[int, ...]:
        if self.is_terminal(state):
            return ()
        small, medium, large = state.own
        their_small, their_medium, their_large = state.other
        no_large = FULL ^ (large | their_large)
        clear = no_large & ~(medium | their_medium)
        targets = (clear & ~(small | their_small), clear, no_large & ~CENTER)
        moves = []
        for size, mask in enumerate(state.own):
            if mask.bit_count() < 2:
                moves.extend(MOVES[size][targets[size]])
        for size, visible in enumerate((small & clear, medium & no_large, large)):
            for cell in INDICES[visible]:
                moves.extend(MOVES[3 + cell][targets[size]])
        # Native PUCT gathers directly from this immutable sequence.
        return tuple(moves)

    def next_state(self, state: CanopyState, action: int) -> CanopyState:
        self.validate_action(state, action)
        return self.next_state_unchecked(state, action)

    def next_state_unchecked(self, state: CanopyState, action: int) -> CanopyState:
        source, dest = divmod(action, 9)
        flock = list(state.own)
        if source >= 3:
            bit = BITS[source - 3]
            size = 2 if flock[2] & bit else 1 if flock[1] & bit else 0
            flock[size] ^= bit
        else:
            size = source
        flock[size] |= BITS[dest]
        return _position(state.other, tuple(flock), state.ply_count + 1)

    def is_terminal(self, state: CanopyState) -> bool:
        # A large owl always has a landing spot (four large owls, eight outer nests).
        return state.winner is not None or state.ply_count >= LIMIT

    def terminal_value(self, state: CanopyState, player: int) -> float:
        if state.winner is None:
            return 0.0
        return 1.0 if state.winner == player else -1.0

    def _search_input_bytes(self, state: CanopyState) -> bytes:
        a, b, c = state.own
        d, e, f = state.other
        return (
            PLANES[a]
            + PLANES[b]
            + PLANES[c]
            + PLANES[d]
            + PLANES[e]
            + PLANES[f]
            + CLOCK[state.ply_count]
        )

    def encode_state(self, state: CanopyState) -> np.ndarray:
        data = np.frombuffer(self._search_input_bytes(state), dtype=np.float32)
        return data.reshape(self.observation_shape).copy()

    def action_to_string(self, state: CanopyState, action: int) -> str:
        return LABELS[action]

    def parse_action(self, state: CanopyState, action_text: str) -> int:
        tokens = action_text.lower().replace("->", " ").replace("→", " ").split()
        if len(tokens) == 2:
            source, dest = tokens
            src = {"s": "Small", "m": "Medium", "l": "Large"}.get(source, source.capitalize())
            if src in SIZES + CELLS and dest.upper() in CELLS:
                action = 9 * (SIZES + CELLS).index(src) + CELLS.index(dest.upper())
                self.validate_action(state, action)
                return action
        raise ValueError("Choose a size or square and a destination, e.g. 'M B2' or 'A3 B1'.")

    def serialize_state(self, state: CanopyState) -> dict:
        player = self.current_player(state)
        flocks = (state.other, state.own) if player else (state.own, state.other)
        stacks = [[] for _ in range(9)]
        for size in range(3):
            for side, flock in enumerate(flocks):
                for i in INDICES[flock[size]]:
                    stacks[i].append((size + 1) * (1 - 2 * side))
        tops = [(1 if stack[-1] > 0 else -1) if stack else 0 for stack in stacks]
        line = 0
        if state.winner is not None:
            line = WIN[
                sum(bit for bit, top in zip(BITS, tops, strict=True) if top == 1 - 2 * state.winner)
            ]
        return {
            "board": [tops[:3], tops[3:6], tops[6:]],
            "stacks": stacks,
            "current_player": player,
            "ply_count": state.ply_count,
            "winner": state.winner,
            "winning_cells": list(INDICES[line]),
        }

    def deserialize_state(self, payload: dict) -> CanopyState:
        ply = payload["ply_count"]
        if type(ply) is not int or not 0 <= ply <= LIMIT:
            raise ValueError("Invalid move count")
        masks = [[0] * 3, [0] * 3]
        for stack, bit in zip(payload["stacks"], BITS, strict=True):
            previous = 0
            for piece in stack:
                if type(piece) is not int or not previous < abs(piece) <= (
                    2 if bit == CENTER else 3
                ):
                    raise ValueError("Invalid stack")
                previous = abs(piece)
                masks[int(piece < 0)][previous - 1] |= bit
        if any(mask.bit_count() > 2 for flock in masks for mask in flock):
            raise ValueError("Too many owls of one size")
        return _position(tuple(masks[ply % 2]), tuple(masks[1 - ply % 2]), ply)

    def render(self, state: CanopyState) -> str:
        stacks = self.serialize_state(state)["stacks"]
        rows = [
            f"{self.player_name(self.current_player(state))} to move · {state.ply_count}/{LIMIT}",
            "Ember S M L · Tide s m l · top at right",
            "    A   B   C",
        ]
        for y in range(3):
            cells = []
            for stack in stacks[y * 3 : y * 3 + 3]:
                cell = "".join(("SML" if p > 0 else "sml")[abs(p) - 1] for p in stack)
                cells.append(f"{cell or '.':>3}")
            rows.append(f"{3 - y} " + " ".join(cells))
        return "\n".join(rows)
