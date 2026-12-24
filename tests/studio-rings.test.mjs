import test from "node:test";
import assert from "node:assert/strict";
import { dialMarks, ringBoard, shiftedColumn } from "../src/selfplay/dashboard/static/studio-rings.js";
import { changedAt } from "../src/selfplay/dashboard/static/studio-delight.js";
import { actionName } from "../src/selfplay/dashboard/static/studio-board.js";
import { Table, TableProjection } from "../src/selfplay/dashboard/static/studio-table.js";

function board(rows = 3, cols = 12) {
  return { board_layout: "rings", board: Array.from({ length: rows }, () => Array(cols).fill(0)) };
}

test("search, openings and the board share a clock coordinate system", () => {
  const clock = { ...board(), action_layout: "cells" };
  assert.equal(actionName("designed", clock, 0), "Outer 12");
  assert.equal(actionName("designed", clock, 23), "Middle 11");
  assert.equal(actionName("designed", clock, 25), "Inner 1");
  assert.equal(actionName("designed", board(), 25), "Action 25");
  assert.equal(actionName("designed", { ...board(2, 8), action_layout: "cells" }, 10), "C1");
  assert.equal(actionName("connect4", {}, undefined, "E"), "E");
  assert.equal(actionName("go9x9", { board: board(9, 9).board }, 81), "Pass");
});

test("all sockets fit their own grooves and map back to their cell", () => {
  for (let rows = 1; rows <= 5; rows++)
    for (let cols = 4; cols <= 16; cols++) {
      const dial = ringBoard(board(rows, cols));
      const centers = [];
      for (let i = 0; i < rows * cols; i++) {
        const row = Math.floor(i / cols),
          col = i % cols;
        const p = dial.at(row, col);
        assert.deepEqual(dial.cell(p.x, p.y), { row, col });
        for (const q of centers) assert.ok(Math.hypot(p.x - q.x, p.y - q.y) > 1);
        centers.push(p);
      }
      assert.equal(dial.cell(0, 0), null);
      assert.ok(centers[0].y > 0 && Math.abs(centers[0].x) < 1e-8);
      assert.ok(centers[1].x > 0);
    }
  assert.equal(ringBoard({ board: [[0]] }), null);
  assert.equal(ringBoard(board(6, 12)), null);
  assert.equal(ringBoard(board(3, 3)), null);
  assert.equal(ringBoard(board(2, 17)), null);
});

test("orbiting stones point to their original placement through a wrap and reversal", () => {
  const first = board(),
    second = board(),
    third = board();
  first.board[0][11] = 1;
  second.rotation = { ring: 0, steps: 1 };
  second.board[0][0] = 1;
  second.board[0][11] = 1;
  third.rotation = { ring: 0, steps: -2 };
  third.board[0][10] = 1;
  third.board[0][9] = 1;
  const frames = [board(), first, second, third];
  assert.equal(changedAt(frames, 3, 0, 10), 1);
  assert.equal(changedAt(frames, 3, 0, 9), 2);
  assert.equal(shiftedColumn(second, 0, 11), 0);
  assert.equal(shiftedColumn(second, 0, 0, -1), 11);
  assert.equal(shiftedColumn(second, 1, 11), 11);
  second.rotation.steps = 12;
  assert.equal(shiftedColumn(second, 0, 2), 2);
});

test("the moving ring and the stationary rings have independent hit regions", () => {
  const frame = board();
  const dial = ringBoard(frame);
  const projection = new TableProjection();
  const canvas = { x: 0, y: 0, width: 640, height: 600 };
  const side = dial.edge * 2;
  projection.fit({ w: side, h: side, dial, view: { angle: 0.45, tilt: 0.64 } }, canvas, canvas);
  frame.board[1][11] = -1;
  frame.board[2][4] = 1;
  const table = Object.assign(Object.create(Table.prototype), {
    ...frame,
    dial,
    rows: 3,
    cols: 12,
    kind: "rings",
    offset: 0,
    landing: null,
    projection,
    canvas: { getBoundingClientRect: () => ({ x: 0, y: 0 }) },
    spin: { ring: 1, steps: 1 },
    changed: new Set(),
  });
  const locate = (row, col) => {
    const p = dial.at(row, col);
    const point = projection.project(p.x, p.y, 0.168);
    return table.pieceAt(point.x, point.y);
  };
  assert.equal(locate(1, 11).col, 11);
  assert.equal(locate(1, 10), null);
  table.landing = 1;
  table.offset = 1;
  assert.deepEqual(table.position(1, 11), dial.at(1, 10));
  assert.equal(locate(1, 11), null);
  assert.equal(locate(2, 4).col, 4);
});

test("a move can land at 12 and give the other player a win at 9", () => {
  const f = {
    ...board(),
    action_layout: "cells",
    action_id: 23,
    rotation: { ring: 1, steps: 1 },
    outcome: -1,
  };
  f.board[1][0] = 1;
  for (const row of f.board) row[9] = -1;
  const dial = ringBoard(f);
  assert.deepEqual(dialMarks(f, dial, new Set([9, 21, 33])), { hand: 0, wins: [9] });
  assert.deepEqual(dialMarks(f, dial, new Set([9, 21])), { hand: 0, wins: [] });
  assert.deepEqual(dialMarks({ ...f, outcome: 1 }, dial, new Set([9, 21, 33])), { hand: 0, wins: [] });
  for (const row of f.board) row[3] = -1;
  assert.deepEqual(dialMarks(f, dial, new Set([9, 21, 33, 3, 15, 27])), { hand: 0, wins: [3, 9] });
});

test("hand requires a known cell and a rotation on the same row", () => {
  const f = { ...board(), action_layout: "cells", action_id: 24, rotation: { ring: 2, steps: -1 } };
  const dial = ringBoard(f);
  assert.equal(dialMarks(f, dial).hand, 11);
  for (const extra of [
    { action_layout: "other" },
    { action_id: 36 },
    { action_id: 23 },
    { action_id: null },
    { rotation: { ring: 2, steps: 0 } },
  ])
    assert.equal(dialMarks({ ...f, ...extra }, dial).hand, null);
});
