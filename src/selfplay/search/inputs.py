"""Optional exact position-to-FP32 memoization, local to a single game instance."""

from __future__ import annotations

import struct
import sys

import numpy as np


def encoder(game):
    packed = getattr(game, "_search_input_bytes", None)
    if packed is not None:
        return packed

    def encode(state):
        return np.ascontiguousarray(game.encode_state(state), dtype=np.float32).tobytes()

    return encode


def packed_encoder(game):
    """Encode the validated custom grid, including all stack and piece planes."""
    cells = game.rows * game.cols
    pack = struct.Struct(f"{cells}b").pack
    # -1 is 255 in the byte string. Translate whole boards to one-hot bytes
    # before widening all four planes to native FP32 in a single conversion.
    black, white, blocked, outside = (
        bytes(int(value == code) for value in range(256)) for code in (1, 255, 2, 3)
    )
    players = tuple(struct.pack("f", value) * cells for value in (1, -1))
    turns = tuple(struct.pack("f", i / game.cap) * cells for i in range(game.cap + 1))

    def encode(state):
        board = pack(*state.board)
        first = board.translate(black)
        second = board.translate(white)
        discs = second + first if state.player else first + second
        grid = discs + board.translate(blocked) + board.translate(outside)
        planes = np.frombuffer(grid, np.uint8).astype(np.float32).tobytes()
        extra = np.asarray(state.extra, np.float32).tobytes() if state.extra else b""
        return planes + players[state.player] + turns[state.turn] + extra

    return encode


class InputCache:
    """Reuse immutable input bytes only. No logits, moves or search results are stored."""

    def __init__(self, game, encode=None):
        self.encode = encode or encoder(game)
        self.custom = game.name == "designed"
        self.entries = {}
        self.size = 0
        self.hits = 0

    def __call__(self, state):
        # The complete JSON includes hidden fields, phase, turn and extra planes.
        # Built-ins use their immutable state, just like the search root cache.
        key = state.raw if self.custom else state
        try:
            packed = self.entries.get(key)
        except TypeError:  # Unhashable game state.
            return self.encode(state)
        if packed is not None:
            self.hits += 1
            return packed
        packed = self.encode(state)
        # Bound both payload bytes and retained states (including history objects).
        size = sys.getsizeof(key) + len(packed) + 256
        if len(self.entries) >= 2048 or self.size + size > 8 * 1024**2:
            self.entries.clear()
            self.size = 0
        if size <= 8 * 1024**2:
            self.entries[key] = packed
            self.size += size
        return packed


def configure_inputs(game, mode):
    """Install only the selected pure encoder on this worker's new game."""
    if mode not in ("packed", "cached", "packed_cached"):
        return
    if mode.startswith("packed") and game.name != "designed":
        return
    encode = packed_encoder(game) if mode.startswith("packed") else encoder(game)
    game._search_input_bytes = InputCache(game, encode) if mode.endswith("cached") else encode
