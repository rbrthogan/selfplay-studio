import { strict as assert } from "node:assert";
import test from "node:test";

import { canPrint, printChoices, printSnapshot } from "../src/selfplay/dashboard/static/studio-print.js";

const viewer = (frame, prior = { board: [[0]] }) => ({
  frames: [prior, frame],
  cursor: 1,
  finish: "clay",
  last: "g22",
  job: { title: "Four in a Row", game: "connect4", id: "private-run-ID", markdown: "private-draft" },
});

test("replay prints require a rectangular grid or a valid ring layout", () => {
  assert.equal(canPrint({}), false);
  for (const frame of [
    {},
    { text: "ASCII" },
    { fen: "8/8/8/8/8/8/8/8" },
    { board: [] },
    { board: [[]] },
    { board: "text" },
    { board: [[1], [1, -1]] },
    { board: [[true]] },
    { board: [new Array(20).fill(0)] },
    { board: [[0]], hex: true },
    { board: [[0, 1]], board_layout: "rings" },
  ]) {
    assert.equal(canPrint(viewer(frame)), false);
    assert.throws(() => printSnapshot(viewer(frame)), /grid or ring/);
  }
  assert.ok(canPrint(viewer({ board: [[-1, 0, 1, 2, 3]] })));
});

test("the played move always has a space even outside the five leading candidates", () => {
  const move = {
    action_id: 5,
    visits: 2,
    total_visits: 255,
    candidates: [67, 62, 47, 38, 25].map((visits, id) => ({ id, visits })),
  };
  const rows = printChoices(move, null, "connect4");
  assert.deepEqual(rows, [
    { label: "F", visits: 2, played: true },
    { label: "A", visits: 67, played: false },
    { label: "B", visits: 62, played: false },
    { label: "Other", visits: 124, played: false },
  ]);
  assert.equal(
    rows.reduce((n, r) => n + r.visits, 0),
    255,
  );
  assert.deepEqual(printChoices({ ...move, total_visits: 221 }, null, "connect4"), []);
  assert.deepEqual(printChoices({ ...move, action_id: 1 }, null, "connect4"), []);
  assert.deepEqual(printChoices({ ...move, visits: 0 }, null, "connect4"), []);
});

test("an opening position, move limit, draw and recorded winner stay distinct", () => {
  const state = viewer({ board: [[1]], action: "A", action_id: 0, turn: 1, player: 0 });
  assert.equal(printSnapshot({ ...state, cursor: 0 }).move, "Initial position");
  const shot = printSnapshot(state);
  assert.equal(shot.outcome, null);
  assert.equal(shot.move, "A1");
  assert.equal(shot.source, "Evaluation  /  Game 022");
  assert.doesNotMatch(JSON.stringify(shot), /private-/);
  for (const [outcome, label] of [
    [null, "Move limit"],
    [0, "Draw"],
    [1, "Player 1 wins"],
    [-1, "Player 2 wins"],
  ]) {
    state.frames[1].outcome = outcome;
    assert.equal(printSnapshot(state).outcome, label);
  }
});

test("Orrery labels indicate the chosen socket and where its stone landed", () => {
  const empty = () => ({
    board: [new Array(12).fill(0), new Array(12).fill(0), new Array(12).fill(0)],
    board_layout: "rings",
    action_layout: "cells",
  });
  const placed = {
    ...empty(),
    player: 0,
    action: "Clock",
    action_id: 11,
    total_visits: 63,
    visits: 63,
    rotation: { ring: 0, steps: 1 },
  };
  placed.board[0][0] = 1;
  const state = viewer(placed, empty());
  state.job = {
    game: "designed",
    title: "Orrery",
    samples: [
      { stage: "Training", game: 37 },
      { stage: "Evaluation", game: 6 },
    ],
  };
  const shot = printSnapshot({ ...state, last: "s1" });
  assert.equal(shot.move, "Outer 11 → 12");
  assert.equal(shot.source, "Training  /  Replay 001");
  assert.deepEqual(shot.choices, [{ label: "Outer 11", visits: 63, played: true }]);
  assert.equal(printSnapshot({ ...state, last: "s2" }).source, "Evaluation  /  Game 006");
});

test("custom names are bounded and cannot rearrange visible source labels", () => {
  const state = viewer({ board: [[1]], action: "A" });
  state.job.title = "A\n\u202eB\u0000C\t" + "x".repeat(500);
  const title = printSnapshot(state).title;
  assert.ok(title.length <= 256);
  assert.match(title, /^A B C x+$/);
});
