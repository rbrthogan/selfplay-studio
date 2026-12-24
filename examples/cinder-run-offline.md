# Cinder Run

Two tanks face each other across a 5×5 arena. Player 1 starts at the centre
of the south edge and moves first. Player 2 starts opposite. Three bunkers block movement and fire.
They occupy the centre, the left edge of the second row, and the right edge
of the fourth row.

Choose an empty destination up to **3 squares** away in a straight line
along a row or column. You must have a clear path. The square you leave
becomes a permanent crater. The squares you drive through stay clear.

When you stop, your tank fires to both sides, perpendicular to its movement.
The shells travel up to **2 squares** each. A bunker or crater stops a
shell. A hit wins immediately. If your opponent has no legal move, you
also win. There are no passes. Every turn consumes one empty square, so
the game must finish in at most 20 turns.

```selfplay-js
const drive = 3;
const reach = 2;
const bunkers = [5, 12, 19];
const spec = {
  rows: 5, cols: 5, actions: 25, maxMoves: 20, opening: 1, features: 0,
  actionLayout: "cells",
  notes: "Choose a destination. Each departure leaves cover. The tank fires perpendicular to its move.",
  playHint: "Drive up to " + drive + " squares. Shoot sideways up to " + reach + " squares or trap the other tank.",
  pieces: [{
    name: "Tank",
    shape: [[-0.8,-0.85],[-0.4,-0.85],[-0.4,-0.65],[0.4,-0.65],[0.4,-0.85],
            [0.8,-0.85],[0.8,0.85],[0.4,0.85],[0.4,0.65],[-0.4,0.65],[-0.4,0.85],[-0.8,0.85]],
    mark: "T"
  }]
};

function neighbor(cell, delta) {
  const next = cell + delta;
  if (next < 0 || next >= 25) return -1;
  if (Math.abs(delta) === 1 && Math.floor(next / 5) !== Math.floor(cell / 5)) return -1;
  return next;
}

function ready(s) {
  s.legal = [];
  if (s.outcome !== null) return s;
  const from = s.board.indexOf(1 - 2 * s.player);
  for (const delta of [-5, 1, 5, -1]) {
    let cell = from;
    for (let n = 0; n < drive; n++) {
      cell = neighbor(cell, delta);
      if (cell < 0 || s.board[cell] !== 0) break;
      s.legal.push(cell);
    }
  }
  if (!s.legal.length) s.outcome = 1 - s.player;
  return s;
}

function initial() {
  const board = Array(25).fill(0);
  for (const i of bunkers) board[i] = 2;
  board[22] = 1;
  board[2] = -1;
  const pieceTypes = board.map(cell => Number(Math.abs(cell) === 1));
  return ready({board, pieceTypes, player: 0, turn: 0, outcome: null, extra: []});
}

function step(s, to) {
  const owner = 1 - 2 * s.player;
  const from = s.board.indexOf(owner);
  s.board[from] = 2;
  s.board[to] = owner;
  s.pieceTypes[from] = 0;
  s.pieceTypes[to] = 1;
  const side = from % 5 === to % 5 ? 1 : 5;
  for (const delta of [side, -side]) {
    let cell = to;
    for (let n = 0; n < reach; n++) {
      cell = neighbor(cell, delta);
      if (cell < 0 || s.board[cell] === 2) break;
      if (s.board[cell] === -owner) {
        s.outcome = s.player;
        s.winningCells = [to, cell];
        break;
      }
    }
  }
  s.player = 1 - s.player;
  s.turn++;
  return ready(s);
}
```
