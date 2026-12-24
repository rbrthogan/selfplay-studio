# Orrery II

Three empty rings share a clock face. Each ring has twelve sockets, one at each hour. The three sockets at the same hour form a spoke.

Player 1 moves first. The two players take turns placing one stone of their own colour in any empty socket.

That ring turns one hour clockwise, carrying every stone on it. The other rings stay still.

Check the board after the ring stops. Own two complete spokes at the same time to win. Each spoke needs all three stones of your colour. A single spoke can disappear on the next turn.

You can win on the other player's turn. If both players have at least two spokes, the player who just moved wins. If all 36 sockets are full and neither player has won, the game is a draw.

```selfplay-js
const spec = {
  rows: 3, cols: 12, actions: 36, maxMoves: 36, opening: 3, features: 0,
  boardLayout: "rings", actionLayout: "cells",
  notes: "Choose a socket before it turns. IDs 0–11 outer, 12–23 middle, 24–35 inner. Each ring starts at twelve o'clock and runs clockwise.",
  tests: [
    {actions: [11, 3, 23, 15, 24], outcome: null}, // One spoke is no longer enough.
    {actions: [33, 22, 8, 13, 15, 0, 6, 21, 30, 18, 22], outcome: 0},
    {actions: [7, 10, 16, 12, 32, 19, 0, 24, 32, 32, 15, 6, 5, 5], outcome: 1},
    {actions: [25, 20, 10, 35, 0, 5, 35, 34, 23, 15, 14, 5, 24, 34], outcome: 0}, // Gift.
    {actions: [24, 27, 8, 25, 21, 35, 15, 4, 34, 26, 25, 11, 17, 13, 9, 8, 6, 20], outcome: 1}, // Both.
    {actions: Array.from({length: 36}, (_, i) => i < 24 ? (i % 2) * 12 : 24), outcome: 2}
  ]
};

function initial() {
  return {
    board: Array(36).fill(0), player: 0, turn: 0, outcome: null, extra: [],
    legal: Array.from({length: 36}, (_, i) => i)
  };
}

function step(s, action) {
  const b = s.board;
  const ring = Math.floor(action / 12);
  const base = ring * 12;
  b[action] = s.player === 0 ? 1 : -1;
  const last = b[base + 11];
  b.copyWithin(base + 1, base, base + 11);
  b[base] = last;
  s.rotation = {ring, steps: 1};

  // Count both colours on the settled board. The mover wins a tie.
  const spokes = [[], []];
  for (let h = 0; h < 12; h++) {
    if (b[h] && b[h] === b[h + 12] && b[h] === b[h + 24]) {
      spokes[b[h] === 1 ? 0 : 1].push(h, h + 12, h + 24);
    }
  }
  for (const owner of [s.player, 1 - s.player]) {
    if (spokes[owner].length >= 6) {
      s.outcome = owner;
      s.winningCells = spokes[owner];
      break;
    }
  }

  // Rebuild the legal list in cell order, reusing the input copy.
  const legal = s.legal;
  let count = 0;
  if (s.outcome === null) {
    for (let i = 0; i < 36; i++) if (b[i] === 0) legal[count++] = i;
    if (!count) s.outcome = 2;
  }
  legal.length = count;
  s.turn++;
  s.player = 1 - s.player;
  return s;
}
```
