# Lanterns

On a five-by-five square board, the centre cell is a blocked lantern.
Starting with Blue, take turns placing a stone on any empty square.
Claim two diagonally opposite corners of any 2×2 square while your opponent
owns both remaining corners of that square to win. Only the player making
the last placement can win. Filling the board without winning is a draw.

```selfplay-js
const spec = {rows:5, cols:5, actions:25, maxMoves:24, opening:3, features:0,
              notes:"Centre blocked. Row-major cell IDs from 0 to 24. Last mover wins a checkerboard square."};
function initial() {
  const board = Array(25).fill(0);
  board[12] = 2;
  return {board, turn:0, player:0, outcome:null, extra:[],
          legal: board.map((_,i)=>i).filter(i=>i!==12)};
}
function step(s,a) {
  const color = s.player===0 ? 1 : -1;
  s.board[a]=color;
  s.legal=s.legal.filter(i=>i!==a);
  for(const dr of [-1,1]) for(const dc of [-1,1]) {
    const r=Math.floor(a/5)+dr, c=a%5+dc;
    if(r<0||r>=5||c<0||c>=5) continue;
    if(s.board[5*r+c]===color && s.board[a+dc]===-color && s.board[a+dr*5]===-color) {
      s.outcome=s.player;
      s.winningCells=[a, a+dc, a+dr*5, 5*r+c];
    }
  }
  if(s.outcome!==null) s.legal=[];
  else if(!s.legal.length) s.outcome=2;
  s.player=1-s.player;
  s.turn++;
  return s;
}
spec.actionLayout = "cells";
```
