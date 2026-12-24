import test from "node:test";
import assert from "node:assert/strict";
import { actionName, targetCell } from "../src/selfplay/dashboard/static/studio-board.js";
import { gobblets, reserves } from "../src/selfplay/dashboard/static/studio-gobblet.js";
import { changedAt } from "../src/selfplay/dashboard/static/studio-delight.js";
import { defaultFinish, palettes, playerColors, transition } from "../src/selfplay/dashboard/static/studio-position.js";
import { printChoices } from "../src/selfplay/dashboard/static/studio-print.js";
import { exampleShape } from "../src/selfplay/dashboard/static/studio-tiers.js";

function position(first, second, action_id) {
  const stacks = [first, second, [-4], [4], ...Array.from({ length: 12 }, () => [])];
  const cells = stacks.map((s) => Math.sign(s.at(-1) || 0));
  return { action_id, stacks, board: [0, 4, 8, 12].map(i => cells.slice(i, i + 4)) };
}

test("Gobblet reserve counts include every covered size", () => {
  const frame = position([-3, 4], [3], 48);
  assert.deepEqual(reserves(frame.stacks, 0), [2, 3, 4]);
  assert.deepEqual(reserves(frame.stacks, 1), [2, 4, 4]);
  assert.deepEqual(reserves(Array(16).fill([]), 0), [4, 4, 4]);
  assert.deepEqual(exampleShape(null, "gobblet", "Gobblet"), [4, 4]);
  assert.equal(defaultFinish("gobblet", frame), "leaf");
  assert.deepEqual(playerColors(frame, palettes.leaf), palettes.leaf);
});

test("Gobblet lift reveals the old square and covers a friendly piece with the same color", () => {
  const previous = position([-3, 4], [3], 48);
  const frame = position([-3], [3, 4], 65);
  const lifted = gobblets(frame, previous, 0);
  assert.deepEqual(lifted.map(p => p.n), [-3, 3, -4, 4, 4]);
  assert.deepEqual([lifted.at(-1).x, lifted.at(-1).z], [0, 0]);
  const midway = gobblets(frame, previous, .42).at(-1);
  assert.ok(midway.x > 0 && midway.x < 1 && midway.z > .43 && midway.lean > 0);
  const settled = gobblets(frame, previous, 1);
  assert.deepEqual(settled.map(p => p.n), [-3, 4, -4, 4]);
  assert.deepEqual([...transition(previous, frame, "gobblet").mark], [1]);
  assert.equal(changedAt([previous, frame], 1, 0, 1), 1);
});

test("Gobblet visits distinguish reserve sizes and sources on the same square", () => {
  const frame = position([-3, 4], [3], 48);
  const ids = [1, 17, 33, 49, 65];
  assert.deepEqual(ids.map(id => actionName("gobblet", frame, id)),
    ["S → B4", "M → B4", "L → B4", "XL → B4", "A4 → B4"]);
  assert.equal(targetCell("gobblet", frame, 1), null);
  const candidates = ids.map(id => ({ id, visits: 4 }));
  const next = { ...frame, candidates, action_id: 65, visits: 4, total_visits: 20 };
  assert.equal(printChoices(next, frame, "gobblet")[0].label, "A4 → B4");
});
