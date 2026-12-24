import test from "node:test";
import assert from "node:assert/strict";
import { actionName, targetCell } from "../src/selfplay/dashboard/static/studio-board.js";
import { coveredOwls, remaining } from "../src/selfplay/dashboard/static/studio-canopy.js";
import { printChoices } from "../src/selfplay/dashboard/static/studio-print.js";
import { hintRows, tryLayout, turnHint } from "../src/selfplay/dashboard/static/studio-try.js";
import { exampleShape } from "../src/selfplay/dashboard/static/studio-tiers.js";

const game = "canopy";
const frame = {
  board: [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
  stacks: [[1, -2, 3], [], [], [], [-1], [], [], [], []],
};

test("reserve counts include buried pieces, listed in reveal order", () => {
  assert.deepEqual(exampleShape(null, game, "Canopy"), [3, 3]);
  assert.deepEqual([0, 1, 2].map((k) => remaining(frame.stacks, 0, k)), [1, 2, 1]);
  assert.deepEqual([0, 1, 2].map((k) => remaining(frame.stacks, 1, k)), [1, 1, 2]);
  assert.deepEqual(coveredOwls(frame.stacks).map(({cell, name}) => [cell, name]), [
    ["A3", "Medium Tide"], ["A3", "Small Ember"],
  ]);
});

test("visits to the same nest retain separate source labels", () => {
  const legal = [1, 10, 19, 28];
  const labels = ["Small → B3", "Medium → B3", "Large → B3", "A3 → B3"];
  const state = { game, frame, legal, labels };
  assert.deepEqual(tryLayout(state).menu, legal);
  assert.equal(targetCell(game, frame, 1), null);
  assert.deepEqual(legal.map((id) => actionName(game, frame, id)), ["S → B3", "M → B3", "L → B3", "A3 → B3"]);
  const candidates = legal.map((id) => ({ id, visits: 4 }));
  assert.deepEqual(hintRows(state, { candidates, action: 28, total: 16 }).map((r) => r.name), labels);
  const next = { ...frame, candidates, action_id: 28, visits: 4, total_visits: 16 };
  assert.equal(printChoices(next, frame, game)[0].label, "A3 → B3");
  assert.match(turnHint({ ...state, player: 1, outcome: "p2" }), /uncovered/);
});
