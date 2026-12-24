import assert from "node:assert/strict";
import test from "node:test";

import {
  captureLine,
  checkedLine,
  draftPlaytest,
  playtestFinding,
  lineNote,
  hintRows,
  nextTarget,
  playTitle,
  playtestRevision,
  playTransition,
  tryLayout,
  turnHint,
} from "../src/selfplay/dashboard/static/studio-try.js";

const grid = (rows, cols) => Array.from({ length: rows }, () => Array(cols).fill(0));

test("an arbitrary move ID does not imply a cell, even if it fits", () => {
  const state = { game: "designed", frame: { board: grid(2, 2) }, legal: [0, 1, 2], notes: "Pick a tile." };
  let layout = tryLayout(state);
  assert.equal(layout.targets.size, 0);
  assert.deepEqual(layout.menu, [0, 1, 2]);
  assert.equal(turnHint(state, layout), state.notes);
  state.frame.action_layout = "cells";
  state.frame.board[0][1] = 3;
  layout = tryLayout(state);
  assert.deepEqual([...layout.targets], [0, 2]);
  assert.deepEqual(layout.menu, [1]);
  assert.equal(layout.location(2), "A1");
});

test("a placement grid leaves only the named swap off the board", () => {
  const board = grid(7, 7);
  board[3][3] = 1;
  const legal = Array.from({ length: 50 }, (_, i) => i).filter((i) => i !== 24);
  const state = {
    game: "designed", player: 1, black_player: 0, moves: [24], legal,
    frame: { board, action_layout: "cells" },
    labels: legal.map((i) => i === 49 ? "Swap colors" : ""),
  };
  const layout = tryLayout(state);
  assert.equal(layout.targets.size, 48);
  assert.equal(layout.targets.has(24), false);
  assert.equal(layout.location(24), "D4");
  assert.deepEqual(layout.menu, [49]);
  assert.match(turnHint(state, layout), /white stone or swap colors/i);
  assert.equal(hintRows(state, { candidates: [{ id: 49, visits: 1 }], total: 1 })[0].name, "Swap colors");
  assert.equal(playTitle("Ripple is a 2-player abstract strategy game where every stone"), "Ripple");
  assert.equal(playTitle("Four in a Row"), "Four in a Row");
});

test("a chain can slide and leave the board, but unrelated changes never animate as pushes", () => {
  const state = (moves, cells) => ({
    game: "designed", player: 0, moves, legal: [1],
    frame: { action_layout: "cells", board: [cells] },
  });
  const initial = state([], [-1, 0, 1, -1, 0]);
  const after = state([1], [0, 1, 0, 1, -1]);
  const motion = playTransition(initial, after);
  assert.deepEqual([...motion.exits.keys()], [0]);
  assert.deepEqual([...motion.slides.keys()], [3, 4]);
  assert.equal(playTransition(after, initial), undefined);
  assert.equal(playTransition(initial, { ...after, moves: [5] }).slides.size, 0);
  assert.equal(playTransition(initial, state([1], [0, 1, 0, 1, 1])).slides.size, 0);
});

test("columns, legal cells and off-board actions keep their own coordinates", () => {
  const columns = tryLayout({ game: "connect4", frame: { board: grid(6, 7) }, legal: [5, 6, 0] });
  assert.equal(columns.location(6), "Column G");
  assert.equal(nextTarget(columns, 0, "ArrowLeft"), 6);
  assert.equal(nextTarget(columns, 6, "ArrowRight"), 0);
  assert.equal(nextTarget(columns, 0, "ArrowDown"), 5);
  const go = tryLayout({ game: "go9x9", frame: { board: grid(9, 9) }, legal: [0, 8, 18, 81] });
  assert.equal(go.location(8), "J9");
  assert.equal(nextTarget(go, 0, "ArrowDown"), 18);
  assert.equal(nextTarget(go, 0, "End"), 18);
  assert.equal(nextTarget(go, 18, "Home"), 0);
  assert.deepEqual(go.menu, [81]);
  assert.deepEqual(tryLayout({ game: "chess", frame: { text: "test" }, legal: [42] }).menu, [42]);
});

test("Orrery follows the actual turning ring, including wraparound", () => {
  const frame = {
    board: grid(3, 12),
    board_layout: "rings",
    action_layout: "cells",
    rotation: { ring: 1, steps: 1 },
  };
  const state = { frame, game: "designed", legal: [0, 12, 24, 35], moves: [23] };
  const layout = tryLayout(state);
  assert.equal(layout.location(12), "Middle ring · 12 o’clock");
  assert.equal(nextTarget(layout, 12, "ArrowUp"), 0);
  assert.equal(nextTarget(layout, 12, "ArrowDown"), 24);
  assert.equal(turnHint(state, layout), "Middle ring · 11 → 12 o’clock");
  state.moves = [12];
  state.frame.rotation.steps = -1;
  assert.equal(turnHint(state, layout), "Middle ring · 12 → 11 o’clock");
  state.moves = [24];
  assert.equal(turnHint(state, layout), "Pick a socket. Play both sides.");
});

test("a dense board always has a native alternative to small touch targets", () => {
  const state = {
    game: "designed",
    frame: { board: grid(19, 19), action_layout: "cells" },
    legal: [0, 260, 360],
  };
  const layout = tryLayout(state);
  assert.deepEqual([...layout.targets], state.legal);
  assert.deepEqual(layout.menu, state.legal);
  assert.equal(layout.location(360), "S1");
});

test("hints show shares of the whole new search on the pre-move grid", () => {
  const ring = {
    game: "designed",
    frame: {
      board: grid(3, 12),
      action_layout: "cells",
      board_layout: "rings",
      rotation: { ring: 1, steps: 1 },
    },
    labels: [],
    legal: [0, 12, 23, 32, 35],
  };
  const rows = hintRows(ring, {
    total: 255,
    action: 23,
    candidates: [
      { id: 23, visits: 67, value: -0.5 },
      { id: 12, visits: 44, value: -0.4 },
      { id: 35, visits: 1, value: 0 },
      { id: 4, visits: 1, value: 0 },
    ],
  });
  assert.equal(rows[0].name, "Middle ring · 11 o’clock");
  assert.deepEqual(
    rows.map(({ percent }) => percent),
    ["26%", "17%", "<1%"],
  );
  assert.deepEqual(
    rows.map(({ picked }) => picked),
    [true, false, false],
  );
  assert.equal(rows[0].value, -0.5);
});

test("actions without a spatial mapping retain their legal move labels", () => {
  const state = { game: "chess", frame: { text: "test" }, legal: [5, 33], labels: ["e4", "d4"] };
  const reply = { total: 8, action: 33, candidates: [{ id: 33, visits: 8, value: 1 }] };
  assert.equal(hintRows(state, reply)[0].name, "d4");
  assert.equal(hintRows({ ...state, labels: [] }, reply)[0].name, "Action 33");
  assert.deepEqual(hintRows(state, { ...reply, candidates: [] }), []);
});

test("replaying a line in a revised draft only keeps validated action IDs and the visible board", () => {
  const board = [[0, 1, -1]];
  const frames = [
    { board },
    { board, action_id: 2 },
    { board, action_id: 0, outcome: 1, private: "ignored" },
  ];
  const state = { job: { id: "origin" }, last: "g3", cursor: 2, frames };
  const line = captureLine(state, "origin");
  assert.deepEqual(line, { number: 3, moves: [2, 0], board: JSON.stringify(board), outcome: "p1" });
  for (const delta of [
    { cursor: 0 },
    { cursor: 3 },
    { cursor: 1.75 },
    { loading: "g3" },
    { last: "s3" },
    { last: "g0" },
    { last: "g3/1" },
    { frames: [{ board }, { board }, { board, action_id: 43 }] },
  ]) {
    assert.equal(captureLine({ ...state, ...delta }, "origin"), undefined);
  }
  assert.equal(captureLine(state, "other"), undefined);
  const position = { moves: [2, 0], frame: { board }, outcome: null, legal: [1, 3, 7] };
  assert.match(lineNote(line, position), /original ended here.*3 legal moves/);
  assert.match(lineNote(line, { ...position, legal: [1] }), /One legal move/);
  assert.match(lineNote(line, { ...position, outcome: "p1" }), /Same board and result/);
  assert.match(lineNote(line, { ...position, outcome: "p2" }), /Player 1 wins/);
  assert.match(lineNote(line, { ...position, frame: { board: [[1, 0, -1]] } }), /different board/);
  assert.equal(lineNote(line, { ...position, moves: [2, 1] }), "");
  assert.equal(lineNote(line, { ...position, moves: [2] }), "");
  assert.equal(lineNote(null, position), "");
  assert.equal(captureLine({ ...state, cursor: 1 }, "origin").outcome, null);
});

function testPosition() {
  const calls = [];
  const viewer = {
    job: { id: "origin" },
    last: "g4",
    frames: [{}, { action_id: 2 }, { action_id: 1 }, { action_id: 0 }],
    jump: (i) => calls.push(["jump", i]),
    revise: (...args) => calls.push(["revise", ...args]),
  };
  const origin = { id: "origin", number: 4, move: 1 };
  const state = {
    game_number: 4,
    start: 1,
    max_moves: 512,
    moves: [2, 1, 3, 0],
    outcome: "p2",
    frame: { board: [[-1, -1, 1, 1]], private: "ignored" },
  };
  return { viewer, origin, state, calls };
}

test("Retest this variation takes the tried line into the draft without touching the replay", () => {
  for (const defense of [null, { played: 1, reply: 0 }]) {
    const { viewer, origin, state, calls } = testPosition();
    const revision = playtestRevision(viewer, { ...origin, defense });
    const choice = revision(state);
    assert.equal(choice.branchAt, 3);
    state.moves.pop();
    state.frame.board[0][0] = 0;
    choice.apply();
    const line = { number: 4, branchAt: 3, moves: [2, 1, 3, 0], board: "[[-1,-1,1,1]]", outcome: "p2" };
    assert.deepEqual(calls, [["revise", line]]);
    const next = { moves: line.moves, frame: { board: JSON.parse(line.board) }, legal: [1], outcome: null };
    assert.match(lineNote(line, next), /Your variation ended here.*One legal move/);
    next.outcome = "draw";
    assert.match(lineNote(line, next), /Your variation · Player 2 wins/);
    assert.match(lineNote({ ...line, outcome: null }, next), /Your variation was still in play/);
  }
});

test("undoing a variation restores the original defense shortcut and ordinary replay behavior", () => {
  const { viewer, origin, state, calls } = testPosition();
  const revision = playtestRevision(viewer, { ...origin, defense: { played: 1, reply: 0 } });
  assert.equal(revision(state).branchAt, 3);
  const undo = { ...state, moves: [2, 1], outcome: null };
  assert.equal(playtestRevision(viewer, origin)(undo), undefined);
  revision(undo).apply();
  assert.deepEqual(calls, [["jump", 3], ["revise"]]);
});

test("a variation must match the saved prefix, move bounds and current replay", () => {
  const { viewer, origin, state, calls } = testPosition();
  const revision = playtestRevision(viewer, origin);
  for (const delta of [
    { moves: [0, 3] },
    { moves: [2, -1] },
    { moves: [2, 3, 2 ** 31] },
    { moves: [2, 0.1] },
    { moves: [2, "1"] },
    { moves: [2, undefined, 0] },
    { moves: [2, ...Array(512).fill(3)], max_moves: 513 },
    { max_moves: 3 },
    { game_number: 5 },
    { start: 0 },
    { frame: {} },
    { outcome: "invalid" },
  ]) {
    assert.equal(revision({ ...state, ...delta }), undefined);
  }
  const ready = revision({ ...state, moves: [2, ...Array(511).fill(3)] });
  viewer.loading = "g7";
  ready.apply();
  viewer.loading = null;
  viewer.last = "g7";
  ready.apply();
  viewer.last = "g4";
  viewer.frames = [...viewer.frames];
  ready.apply();
  assert.deepEqual(calls, []);
});

test("edit a checked draft with the same moves and no saved rules or guessed comparison", () => {
  const job = { status: "ready", id: "edited", pause_after_build: true, playtest_moves: [5, 6] };
  const neutral = { pause: true, line: { moves: [5, 6] } };
  const context = { moves: [5, 6], number: 7, board: "[[1,-1]]", outcome: null };
  assert.deepEqual(draftPlaytest(job), neutral);
  assert.deepEqual(draftPlaytest(job, { ...context, moves: [6, 5] }), neutral);
  assert.deepEqual(draftPlaytest(job, { ...context, comparison: "a", build: "b" }), {
    pause: true,
    line: context,
  });
  assert.deepEqual(draftPlaytest({ ...job, playtest_moves: [] }), { pause: true });
  assert.deepEqual(draftPlaytest({ ...job, status: "needs_input" }), neutral);
  assert.equal(draftPlaytest({ status: "needs_input" }), undefined);
  assert.equal(draftPlaytest({ ...job, status: "completed" }), undefined);
});

test("a paused build compares the designer's position only for the identical line", () => {
  const prior = { moves: [2, 8], number: 3, outcome: "p1", board: "[[1,-1]]", branchAt: 2 };
  const job = { id: "second", playtest_moves: [2, 8] };
  const resting = { moves: [2, 8], frame: { board: [[1, -1]] }, legal: [4, 9], player: 1, outcome: null };
  const line = checkedLine(job, prior);
  assert.equal(line.branchAt, 2);
  assert.deepEqual(playtestFinding(line, resting), {
    title: "Play continues.",
    detail: "Your variation ended here. 2 legal moves remain.",
  });
  const reloaded = checkedLine(job);
  assert.deepEqual(reloaded, { build: "second", moves: [2, 8] });
  assert.equal(playtestFinding(reloaded, resting).detail, "Player 2 has 2 legal moves.");
  assert.equal(checkedLine(job, { ...prior, moves: [2, 7] }).board, undefined);
  assert.match(playtestFinding(line, { ...resting, frame: { board: [[1, 0]] } }).detail, /different board/);
  assert.equal(playtestFinding(line, { ...resting, outcome: "p2" }).title, "Player 2 wins");
});
