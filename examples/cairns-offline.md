# Cairns

Player 1 starts at the bottom of a 4×4 board and moves first. The top row
belongs to Player 2, with sizes 3, 1, 4, 2. The second row has sizes 2 and 1
at its left and right ends for Player 2. Rotate that setup halfway around for
Player 1. The middle four cells are empty. All layers are public.

Pick one of your exposed pieces. Slide it to any adjacent cell, including
diagonals, that's empty or topped by a smaller piece of either colour.
Only the top piece moves. The two choices form one turn.

Win with three visible pieces of your colour in a straight line of adjacent
cells, with sizes strictly increasing in either direction. Diagonals count.
Check after the slide. If you also uncover a winning line for your opponent,
they win first. A player with no slide loses. Draw after 24 completed turns
if neither player has won.

```selfplay-js
const spec = {
  rows: 4, cols: 4, actions: 16, maxMoves: 48, opening: 3, features: 1,
  stackLevels: 4, actionLayout: "cells",
  notes: "Pick an exposed piece, then slide one space onto an empty cell or smaller piece. Make three increasing tops in a line. Smaller dots show covered ranks.",
  tests: [{actions: [13, 9, 4, 8], outcome: null}]
};
function top(s, i) {
  const pile = s.stacks[i];
  return pile[pile.length - 1] || 0;
}
function targets(s, source) {
  return s.board.map((_, i) => i).filter(i =>
    Math.abs(i % 4 - source % 4) <= 1 &&
    Math.abs((i >> 2) - (source >> 2)) <= 1 &&
    Math.abs(top(s, i)) < Math.abs(top(s, source)));
}
function ready(s) {
  s.board = s.stacks.map((_, i) => Math.sign(top(s, i)));
  s.extra = [s.board.map((_, i) => Number(i === s.selectedCell))];
  s.legal = [];
  if (s.outcome !== null) return s;
  if (s.selectedCell != null) {
    s.legal = targets(s, s.selectedCell);
    return s;
  }
  for (const sign of [1 - 2*s.player, 2*s.player - 1]) {
    for (let i = 0; i < 16; i++) {
      for (const d of [1, 4, 5, 3]) {
        if (i + d*2 >= 16) continue;
        if (d === 3 ? i%4 < 2 : d !== 4 && i%4 > 1) continue;
        const line = [i, i+d, i+2*d];
        const [a,b,c] = line.map(j => sign*top(s,j));
        if (Math.min(a,b,c)>0 && (b-a)*(c-b)>0) {
          s.outcome = sign === 1 ? 0 : 1;
          s.winningCells = line;
          return s;
        }
      }
    }
  }
  s.legal = s.board.map((_, i) => i).filter(i =>
    s.board[i] === 1 - 2*s.player && targets(s, i).length);
  if (!s.legal.length) s.outcome = 1 - s.player;
  else if (s.turn >= 24) { s.outcome = 2; s.legal = []; }
  return s;
}
function initial() {
  const stacks = [-3,-1,-4,-2, -2,0,0,-1, 1,0,0,2, 2,4,1,3].map(p => p ? [p] : []);
  return ready({stacks, player:0, turn:0, selectedCell:null, outcome:null});
}
function step(s,a) {
  if (s.selectedCell == null) s.selectedCell = a;
  else {
    s.stacks[a].push(s.stacks[s.selectedCell].pop());
    s.selectedCell = null;
    s.player = 1-s.player;
    s.turn++;
  }
  return ready(s);
}
```
