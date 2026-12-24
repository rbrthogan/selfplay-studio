import test from "node:test";
import assert from "node:assert/strict";
import {
  coreBytes,
  exampleShape,
  formatMemory,
  searchDetails,
} from "../src/selfplay/dashboard/static/studio-tiers.js";

test("the device check identifies CPU search support and the GPU upload separately", () => {
  const tree = { native_tree_available: true, native_connect4_available: false };
  assert.equal(searchDetails({}), "");
  assert.equal(searchDetails({ native_tree_available: false, search_upload: null }), "Python tree search");
  assert.match(searchDetails(tree), /Native tree search.*Python board encoding/);
  assert.match(searchDetails({ ...tree, native_connect4_available: true }), /Native Four in a Row/);
  assert.match(searchDetails({ ...tree, native_othello_available: true }), /Native Othello available/);
  assert.match(searchDetails({ ...tree, native_othello_available: false }), /Python Othello rules/);
  assert.match(searchDetails({ native_grid_available: true }), /Native grid groups/);
  assert.match(searchDetails({ winograd_support: "available" }), /available for eligible models/);
  assert.match(searchDetails({ winograd_support: "missing" }), /missing from this build/);
  assert.match(searchDetails({ winograd_support: "disabled" }), /disabled/);
  assert.match(searchDetails({ winograd_support: "runtime" }), /needs PyTorch/);
  assert.match(searchDetails({ ...tree, search_upload: "pinned" }), /Pinned GPU uploads/);
  assert.match(searchDetails({ ...tree, search_upload: "blocking" }), /Blocking GPU uploads/);
  assert.match(searchDetails({ search_upload: "unverified" }), /unverified/);
});

test("the guide counts one frozen search policy only on a shared device", () => {
  const spec = { learner_bytes_per_cell: 10, learner_fixed_bytes: 90, search_copy_bytes: 30 };
  assert.equal(coreBytes(spec, 6, 7, false), 510);
  assert.equal(coreBytes(spec, 6, 7, true), 540);
  assert.equal(coreBytes(spec, 3, 12, true), 480);
  assert.equal(formatMemory(32 * 1024), "32 KiB");
  assert.equal(formatMemory(24 * 2 ** 20), "24 MiB");
  assert.equal(formatMemory(1.25 * 2 ** 30), "1.25 GiB");
});

test("board hints use the active draft before the last replay and leave unknown prose untouched", () => {
  const board = Array.from({ length: 6 }, () => Array(7));
  const examples = {
    "orrery-offline": "Orbits",
    "orrery-ii-offline": "Spokes",
    "lanterns-offline": "Squares",
  };
  assert.deepEqual(exampleShape(board), [6, 7]);
  assert.deepEqual(exampleShape(board, null, "Orbits", examples), [3, 12]);
  assert.deepEqual(exampleShape(board, null, "Spokes", examples), [3, 12]);
  assert.deepEqual(exampleShape(board, null, "Squares", examples), [5, 5]);
  assert.deepEqual(exampleShape(board, "tictactoe", "Custom prose"), [3, 3]);
  assert.deepEqual(exampleShape(board, null, "Custom prose"), [9, 9]);
  assert.deepEqual(exampleShape([[], [1, 2]]), [9, 9]);
});
