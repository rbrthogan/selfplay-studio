import test from "node:test";
import assert from "node:assert/strict";
import { pairResult, pairedNote } from "../src/selfplay/dashboard/static/studio-rule-replay.js";

const open = { board: [[1, -1]], legal: 27, outcome: null };
const win = { ...open, legal: 0, outcome: 1 };
const draw = { ...win, outcome: 0 };
const last = (a, b, stop = null) =>
  pairedNote(
    {
      actions: [20],
      pairs: [
        [open, open],
        [a, b],
      ],
      recorded: 28,
      stop,
    },
    1,
  );

test("the position distinguishes legal continuations, wins, draws and the move limit", () => {
  assert.equal(pairResult(open), "27 legal moves");
  assert.equal(pairResult({ ...open, legal: 1 }), "1 legal move");
  assert.equal(pairResult(win), "Player 1 wins");
  assert.equal(pairResult({ ...win, outcome: -1 }), "Player 2 wins");
  assert.equal(pairResult(draw), "Draw");
  assert.equal(pairResult({ ...draw, limit: true }), "Move limit");
});

test("shared replay explains which ending changes and when the line breaks", () => {
  assert.match(last(win, open), /let play continue/);
  assert.match(last(open, win, "ended"), /continued to move 28/);
  assert.match(last(win, draw), /different result/);
  assert.match(last(win, win), /Same board and result/);
  assert.match(last(open, open, "illegal"), /illegal/);
  assert.match(last(open, open, "player"), /different player/);
  assert.match(last(open, { ...open, board: [[-1, 1]] }), /boards differ/);
  assert.match(last({ ...open, different_choices: true }, open), /different choices/);
  assert.match(last(open, { ...open, legal: 20 }), /different numbers/);
  assert.match(last(win, { ...win, board: [[-1, 1]] }), /Different boards, same result/);
});
