import assert from "node:assert/strict";
import test from "node:test";

import { actionName, caption } from "../src/selfplay/dashboard/static/studio-board.js";
import { changedAt } from "../src/selfplay/dashboard/static/studio-delight.js";
import {
  defaultFinish, palettes, playerColors, stoneColor, transition, withLayout,
} from "../src/selfplay/dashboard/static/studio-position.js";
import { Table } from "../src/selfplay/dashboard/static/studio-table.js";
import { Matrix4 } from "../src/selfplay/dashboard/static/studio-three.js";
import { playTransition, tryLayout } from "../src/selfplay/dashboard/static/studio-try.js";

const grid = (board, props) => ({ board, action_layout: "cells", ...props });
const start = grid([[0, 0, 0], [0, 0, 0]], { black_player: 0 });
const open = grid([[0, 0, 0], [0, 1, 0]], {
  player: 0, black_player: 0, action_id: 4, action: "4", action_labels: { 6: "Trade sides" },
});
const swap = grid([[0, 0, 0], [0, -1, 0]], { player: 1, black_player: 1, action_id: 6, action: "6" });
const push = grid([[0, 0, 0], [1, 0, -1]], { player: 0, black_player: 1, action_id: 3, action: "3" });

test("playing, seeking, replaying and inspecting a push agree across a swap", () => {
  const live = playTransition({ frame: swap, moves: [4, 6], player: 0 }, { frame: push, moves: [4, 6, 3] });
  assert.deepEqual(live, transition(swap, push));
  assert.deepEqual([...live.mark], [3]);
  assert.deepEqual(live.slides.get(5), { start: 4, dx: 1, dy: 0 });
  assert.equal(transition(open, swap).changed.size, 0);
  assert.equal(changedAt([start, open, swap, push], 3, 1, 2), 1);
  assert.equal(changedAt([start, open, swap, push], 3, 1, 0), 3);
  assert.equal(caption(swap, open, "designed"), "Trade sides");
  assert.equal(actionName("designed", open, 6), "Trade sides");
  assert.equal(caption(push, swap, "designed"), "A1 · B1 → C1");
  assert.equal(defaultFinish("designed", start), "gold");
  assert.equal(defaultFinish("designed", grid([[0]])), "ink");
  for (const colors of Object.values(palettes)) {
    assert.equal(playerColors(open, colors)[0], playerColors(swap, colors)[1]);
    assert.equal(stoneColor(swap, 2), 2);
    assert.equal(stoneColor(swap, 3), 3);
  }
});

test("simultaneous pushes track equal-color chains and exits on a rectangular grid", () => {
  const a = grid([[0, 1, 0, 0, 0], [-1, 0, 1, 1, 0], [0, -1, 0, 0, 0]]);
  const b = grid([[0, 0, 0, 0, 0], [0, -1, 0, 1, 1], [0, 0, 0, 0, 0]], {
    player: 1, action_id: 6,
  });
  const result = transition(a, b);
  assert.deepEqual([...result.mark], [6]);
  assert.deepEqual([...result.slides.keys()], [8, 9]);
  assert.deepEqual([...result.exits.keys()], [5, 11, 1]);
  assert.deepEqual(result.exits.get(1), { stone: 1, dx: 0, dy: -1 });
  assert.equal(transition(a, { ...b, stone_moves: [] }).slides.size, 0);
  assert.equal(transition({ board: a.board }, b).exits.size, 0);
  assert.equal(transition(a, { ...b, player: 0 }).exits.size, 0);
  assert.equal(transition(a, { ...b, stacks: [] }).exits.size, 0);
  b.board[0][0] = 1;
  assert.equal(transition(a, b).slides.size, 0);
});

test("declared transfers work with opaque actions and reject conflicting or partial histories", () => {
  const a = { board: [[1, -1, 0], [0, 0, 0]] };
  const b = { board: [[0, 0, 0], [0, 0, 1]], action_id: 800, stone_moves: [[0, 5], [1, null]] };
  const motion = transition(a, b);
  assert.deepEqual(motion.slides.get(5), { start: 0, dx: 2, dy: 1 });
  assert.equal(motion.exits.size, 1);
  for (const stone_moves of [null, [], [[0, 5]], [[0, 5], [1, 5]], [[0, 5], [0, null]], [[-1, 4]]]) {
    const invalid = transition(a, { ...b, stone_moves });
    assert.equal(invalid.slides.size + invalid.exits.size, 0);
  }
});

test("custom columns support gravity, insertion into a full column, and opaque fallbacks", () => {
  const board = [[0, 1], [0, -1], [0, 1]];
  const state = { game: "designed", legal: [0, 1] };
  for (const mapping of [{ action_layout: "columns" }, { action_labels: ["Column 1", "Column 2"] }]) {
    const frame = { board, ...mapping };
    assert.deepEqual(tryLayout({ ...state, frame }).menu, []);
    const terminal = withLayout({ board, action_labels: {} }, frame);
    assert.equal(tryLayout({ ...state, frame: terminal, legal: [] }).columns, true);
    const drop = transition(frame, { action_id: 0, player: 1, board: [[0, 1], [0, -1], [-1, 1]] });
    assert.equal(drop.drop, 4);
    assert.equal(drop.distance, 3);
    const pushed = { action: "1", action_id: 1, player: 0, board: [[0, 1], [0, 1], [0, -1]] };
    const motion = transition(frame, pushed);
    assert.deepEqual([...motion.mark], [1]);
    assert.deepEqual([...motion.slides.keys()], [3, 5]);
    assert.deepEqual(motion.exits.get(5), { dx: 0, dy: 1, stone: 1 });
    assert.equal(caption(pushed, frame, "designed"), "B · pushed");
    pushed.board[0][0] = 1;
    assert.equal(transition(frame, pushed).slides.size, 0);
  }
  for (const action_labels of [{}, { 0: "Column 1" }, { 0: "Column 2", 1: "Column 1" }])
    assert.deepEqual(tryLayout({ ...state, frame: { board, action_labels } }).menu, [0, 1]);
});

test("WebGL places the same physical pieces at the start, midpoint and end of motion", () => {
  const instances = {};
  for (const key of [1, -1, "shadow", "mark"]) {
    instances[key] = {
      instanceMatrix: {}, points: [],
      setMatrixAt(i, m) { this.points[i] = m.elements.slice(12, 15); },
    };
  }
  const table = Object.assign(Object.create(Table.prototype), {
    instances, transform: new Matrix4(), build() {}, invalidate() {}, finishLine() {},
  });
  table.set(swap, open, "designed");
  assert.equal(instances[1].count, 1);
  assert.equal(instances.mark.count, 0);
  table.set(push, swap, "designed");
  for (const t of [0, 0.6, 1]) {
    table.place(t, 1);
    const [x, y, z] = instances[1].points[0];
    assert.equal(y, -0.5);
    if (t === 0 || t === 1) assert.equal(x, t);
    else assert.ok(x > 0 && x < 1 && z > 0);
    assert.equal(instances.mark.points[0][0], -1);
  }
  const out = grid([[0, 0, 0], [0, -1, 0]], { action_id: 4, player: 1, black_player: 1 });
  table.set(out, push, "designed");
  table.place(0.6, 1);
  assert.equal(instances[1].count + instances[-1].count, 3);
  table.place(1, 1);
  assert.equal(instances[1].count + instances[-1].count, 1);
});
