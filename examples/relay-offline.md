# Relay

A 5×5 field has no corners. Block the centre. On the north edge, Player 2
starts with a triangle, a star and a square. A kite marked K starts just below the
star. Rotate that position halfway around for Player 1, who moves first.

Pick one of your pieces, then its destination. A square steps orthogonally,
a triangle steps diagonally, and a star steps in any direction by one space.
A kite jumps two spaces on one axis and one on the other. Only the landing
space matters. Land on an empty space or capture an opponent by replacement.

Capture the opposing star or leave the opponent without a move to win.
There is no check rule. After 30 turns without a winner, draw.

```selfplay-js
const spec = {
  rows:5, cols:5, actions:25, maxMoves:60, opening:4, features:1,
  actionLayout:"cells",
  pieces:[
    {name:"Dart", shape:"triangle", moves:[{offsets:[[1,1],[1,-1],[-1,1],[-1,-1]]}]},
    {name:"Beacon", shape:"star", moves:[{offsets:[
      [0,1],[1,1],[1,0],[1,-1],[0,-1],[-1,-1],[-1,0],[-1,1]
    ]}]},
    {name:"Block", shape:"square", moves:[{offsets:[[0,1],[1,0],[0,-1],[-1,0]]}]},
    {name:"Kite", shape:[[0,-1],[0.92,-0.26],[0.34,0.27],[0.62,0.9],
      [0,0.6],[-0.62,0.9],[-0.34,0.27],[-0.92,-0.26]], mark:"K",
      moves:[{offsets:[[1,2],[2,1],[-1,2],[-2,1],[1,-2],[2,-1],[-1,-2],[-2,-1]]}]}
  ],
  notes:"Pick a piece then a destination. Square steps straight, triangle diagonally, star either. Kite jumps in an L. Capture the star.",
  tests:[{actions:[17,6], outcome:null}, {actions:[21,16],outcome:null}]
};
function destinations(s, from) {
  return studio.targets(spec, s, from);
}
function ready(s) {
  s.extra=[s.board.map((_,i)=>Number(i===s.selectedCell))];
  s.legal=[];
  if(s.outcome===null) {
    if(s.selectedCell!==null) s.legal=destinations(s,s.selectedCell);
    else {
      for(let i=0;i<25;i++)
        if(s.board[i]===1-2*s.player && destinations(s,i).length) s.legal.push(i);
      if(!s.legal.length) s.outcome=1-s.player;
      else if(s.turn===30) { s.outcome=2; s.legal=[]; }
    }
  }
  return s;
}
function initial() {
  const board=Array(25).fill(0), pieceTypes=Array(25).fill(0);
  for(const i of [0,4,20,24]) board[i]=3;
  board[12]=2;
  for(const [i,t] of [[1,1],[2,2],[3,3],[7,4]]) {
    board[i]=-1; board[24-i]=1;
    pieceTypes[i]=pieceTypes[24-i]=t;
  }
  return ready({board,pieceTypes,player:0,turn:0,selectedCell:null,outcome:null});
}
function step(s,a) {
  if(s.selectedCell===null) s.selectedCell=a;
  else {
    const from=s.selectedCell;
    if(s.pieceTypes[a]===2) s.outcome=s.player;
    s.pieceTypes[a]=s.pieceTypes[from]; s.pieceTypes[from]=0;
    s.board[a]=s.board[from]; s.board[from]=0;
    s.selectedCell=null; s.turn++; s.player=1-s.player;
  }
  return ready(s);
}
```
