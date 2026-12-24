"""Private, resource-limited JavaScript context for one local worker.

No Python callables, Node, DOM, module loader or filesystem bindings. Compile
the functions once. State crosses the boundary only as JSON, never as code.
"""

from __future__ import annotations

import json

import quickjs

MAX_SOURCE = 128 * 1024
MAX_STATE = 64 * 1024


# The same bounded helper drives the design API and games. It receives data,
# never interpolated code. Authors may filter or extend the returned moves.
PIECE_HELPER = """
globalThis.studio = Object.freeze({
  targets(spec, state, from) {
    const {board, pieceTypes} = state;
    const owner = board[from], piece = spec.pieces[pieceTypes[from] - 1];
    if (!piece || Math.abs(owner) !== 1) return [];
    const result = new Set();
    for (const move of piece.moves || []) {
      const mode = move.mode || "both";
      for (const [dx,dy] of move.offsets) {
        const facing = move.relative ? owner : 1;
        let x = from % spec.cols, y = Math.floor(from / spec.cols);
        for (let n=0; n<(move.range || 1); n++) {
          x += dx * facing;
          y += dy * facing;
          if (x < 0 || y < 0 || x >= spec.cols || y >= spec.rows) break;
          const id = y * spec.cols + x, cell = board[id];
          if (cell === 0 && mode !== "capture") result.add(id);
          if (cell === -owner && mode !== "move") result.add(id);
          if (cell !== 0) break;
        }
      }
    }
    return [...result];
  }
});
"""


class RulesRuntime:
    def __init__(self, source: str):
        if not source.strip() or "\0" in source or len(source.encode()) > MAX_SOURCE:
            raise ValueError("Expected JavaScript game rules up to 128 KiB.")
        js = self.js = quickjs.Context()
        js.set_memory_limit(64 * 1024**2)
        js.set_max_stack_size(512 * 1024)
        js.set_time_limit(0.25)
        # Disallow common sources of nondeterminism, even during initialization.
        js.eval("""
          'use strict';
          globalThis.Date = undefined;
          globalThis.performance = undefined;
          Math.random = () => { throw Error('Randomness is not supported'); };
          Object.freeze(Math);
        """)
        js.eval(PIECE_HELPER)
        spec = js.eval(
            "'use strict'; const rules = (()=>{\n"
            + source
            + "\nreturn {spec, initial, step};})(); JSON.stringify(rules.spec)"
        )
        self.spec = self.parse(spec)
        self.initial = js.eval("() => JSON.stringify(rules.initial())")
        self.step = js.eval("(raw, a) => JSON.stringify(rules.step(JSON.parse(raw), a))")

    @staticmethod
    def parse(raw):
        if not isinstance(raw, str) or len(raw.encode()) > MAX_STATE:
            raise ValueError("Expected a JSON game object up to 64 KiB.")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("The game must return a JSON object.")
        return data
