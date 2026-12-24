import assert from "node:assert/strict";
import test from "node:test";

import {
  checkedDefense,
  checkedReplies,
  defenseSummary,
  followWins,
  replySummary,
} from "../src/selfplay/dashboard/static/studio-replies.js";

const before = { player: 1, moves: [2, 3, 7], legal: [0, 1] };
const scan = {
  player: 1,
  replies: 4,
  rows: [
    { action: 0, result: "exposed", wins: [1, 5] },
    { action: 1, result: "exposed", wins: [6] },
  ],
};
const next = { player: 0, moves: [2, 3, 7, 0], legal: [1, 5] };

test("a check belongs to a position and all of its legal choices", () => {
  assert.equal(checkedReplies(before, { ...before, scan }), scan);
  for (const changed of [
    { scan: null },
    { scan: { ...scan, player: 0 } },
    { player: 0 },
    { moves: [2, 4, 7] },
    { moves: [2, 3] },
    { scan: { ...scan, rows: scan.rows.slice(1) } },
  ]) {
    assert.throws(() => checkedReplies(before, { ...before, scan, ...changed }), /different position/);
  }
});

test("show exact counters only on the next position of the same line", () => {
  const marked = followWins(before, next, scan);
  assert.deepEqual(
    marked.rows.map((r) => r.action),
    [1, 5],
  );
  assert.match(replySummary(marked), /Player 1 has 2 winning moves/);
  for (const edit of [
    { player: 1 },
    { outcome: "p2" },
    { moves: [2, 3] },
    { moves: [2, 8, 7, 0] },
    { legal: [1] },
  ])
    assert.equal(followWins(before, { ...next, ...edit }, scan), null);
  assert.equal(followWins(before, next, null), null);
  assert.equal(followWins(before, next, marked), null);
});

test("an instant loss and an exposed reply are different findings", () => {
  const summary = (...results) => replySummary({ player: 1, rows: results.map((result) => ({ result })) });
  assert.match(replySummary(scan), /Every move lets Player 1/);
  assert.match(summary("loss", "loss"), /gives Player 1 an immediate win/);
  assert.match(summary("open", "loss", "exposed"), /2 of 3/);
  assert.match(summary("draw", "draw"), /draw/);
  assert.match(summary("open", "open"), /No move wins/);
  assert.match(summary("again", "open"), /actions checked/);
  assert.match(summary("limit", "again"), /actions checked/);
  assert.match(summary("win", "exposed"), /Player 2 has 1 winning move\./);
});

test("the rules must reproduce the archived winning reply", () => {
  const origin = { move: 3, number: 8, defense: { player: 1, choices: 2, played: 0, reply: 1 } };
  const data = { ...before, scan, start: 3, game_number: 8 };
  assert.equal(checkedDefense(data, origin), scan);
  for (const changes of [
    { start: 2 },
    { game_number: 7 },
    { outcome: "p2" },
    { moves: [2, 3] },
    { scan: { ...scan, rows: [{ ...scan.rows[0], wins: [2] }, scan.rows[1]] } },
  ]) {
    assert.throws(() => checkedDefense({ ...data, ...changes }, origin), /reproduce/);
  }
  for (const edit of [{ player: 0 }, { choices: 3 }, { reply: 6 }, { played: 1 }]) {
    assert.throws(
      () => checkedDefense(data, { ...origin, defense: { ...origin.defense, ...edit } }),
      /reproduce/,
    );
  }
});
test("distinguish an inescapable finish from an available one-move block", () => {
  const layout = { targets: new Set([1]), location: (n) => ["A", "B"][n] };
  const summary = (...states) =>
    defenseSummary({ player: 1, rows: states.map((result, action) => ({ action, result })) }, layout);
  assert.match(summary("exposed", "exposed"), /No escape/);
  assert.equal(summary("exposed", "open"), "Only B blocks the immediate win.");
  assert.equal(summary("open", "loss"), "1 move blocks the immediate win.");
  assert.match(summary("exposed", "open", "draw"), /2 moves block/);
  assert.match(summary("exposed", "win"), /Player 2 has 1 winning move/);
  for (const remaining of ["again", "limit"])
    assert.doesNotMatch(summary("exposed", remaining), /escape|blocks/);
});
