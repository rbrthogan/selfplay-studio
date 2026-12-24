# Orrery

Three empty rings share a clock face. Each ring has twelve sockets, one at each hour. The three sockets at the same hour form a spoke.

Player 1 moves first. The two players take turns placing one stone of their own colour in any empty socket.

That ring turns one hour clockwise, carrying every stone on it. The other rings stay still.

Check every spoke after the ring stops. Whoever owns all three sockets on a spoke wins, even on the other player's turn. If both players complete a spoke, the player who just moved wins. If all 36 sockets are full and neither player has won, the game is a draw.

```selfplay-js
const spec = {
  rows: 3, cols: 12, actions: 36, maxMoves: 36, opening: 3, features: 0,
  boardLayout: "rings", actionLayout: "cells",
  notes: "Choose a socket before it turns. IDs 0–11 outer, 12–23 middle, 24–35 inner. Each ring starts at twelve o'clock and runs clockwise.",
  tests: [
    {actions: [11, 3, 23, 15, 25], outcome: null},  // A line before the turn does not count.
    {actions: [11, 3, 23, 15, 24], outcome: 0},     // Player 1 wins at one o'clock.
    {actions: [11, 3, 23, 15, 35, 26], outcome: 0}, // Player 2 gives Player 1 the win.
    {actions: [11, 3, 23, 15, 35, 27], outcome: 1}, // Both line up. The mover wins.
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

  // A later spoke can give priority to the mover. Keep only the winner's spokes.
  for (let h = 0; h < 12; h++) {
    if (!b[h] || b[h] !== b[h + 12] || b[h] !== b[h + 24]) continue;
    const owner = b[h] === 1 ? 0 : 1;
    if (s.outcome === owner) {
      s.winningCells.push(h, h + 12, h + 24);
    } else if (s.outcome === null || owner === s.player) {
      s.outcome = owner;
      s.winningCells = [h, h + 12, h + 24];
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
