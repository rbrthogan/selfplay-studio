import test from "node:test";
import assert from "node:assert/strict";
import {
  beforeMove,
  pace,
  contact,
  finishHold,
  pendingSearch,
} from "../src/selfplay/dashboard/static/studio-tempo.js";

const split = {
  candidates: [
    { id: 2, visits: 102 },
    { id: 6, visits: 100 },
  ],
  visits: 102,
  total_visits: 255,
  action_id: 2,
  value: 0.9,
  player: 0,
};
test("live playback leaves the last move visible before following the next recording", () => {
  for (const outcome of [1, -1, 0, null]) {
    const frame = { outcome };
    assert.deepEqual(
      ["0.5", "1", "2", "4", "8"].map((speed) => finishHold(speed, frame)),
      [2100, 1500, 1000, 0, 0],
    );
    assert.equal(finishHold("auto", frame, 1800), 1800);
    assert.equal(finishHold("auto", frame, 350), 1600);
  }
  assert.equal(finishHold("auto", {}), 0);
  assert.equal(finishHold("1", null), 0);
});
test("manual speed stays constant when a game heats up", () => {
  for (const speed of [0.5, 1, 2, 4, 8])
    assert.deepEqual(pace(String(speed), split), { ms: 720 / speed, note: "" });
});
test("auto gives a close pair of moves time to read", () => {
  const base = pace("auto", {});
  assert.equal(base.note, "");
  assert(pace("auto", split).ms > base.ms);
  assert.equal(pace("auto", split).note, "2 visits apart");
  const tie = {
    ...split,
    candidates: [
      { id: 2, visits: 100 },
      { id: 5, visits: 100 },
    ],
  };
  assert.equal(pace("auto", tie).note, "Tied for first");
  assert.deepEqual(
    pace("auto", {
      ...split,
      candidates: [
        { id: 2, visits: 1 },
        { id: 5, visits: 1 },
      ],
    }),
    base,
  );
  assert.deepEqual(pace("auto", { ...split, total_visits: 0 }), base);
});
test("the value comparison uses Player 1’s perspective across moves and multi-action turns", () => {
  assert.equal(pace("auto", split, { player: 1, value: -0.8 }).note, "2 visits apart");
  assert.equal(pace("auto", split, { player: 1, value: 0.8 }).note, "Value swing");
  assert.equal(pace("auto", split, { player: 0, value: 0 }).note, "Value swing");
  assert.equal(pace("auto", split, {}).note, "2 visits apart");
});
test("a rare sampled move uses its real visit count, even outside the list", () => {
  const surprise = { ...split, action_id: 4, visits: 1, candidates: [split.candidates[0]] };
  assert.equal(pace("auto", surprise).note, "Played at <1%");
  assert.equal(pace("auto", { ...surprise, visits: 0 }).note, "");
});
test("contact follows the footprint of a stone, with an extra detent only on animated rotation", () => {
  const board = { board: [Array(7)], outcome: -1 };
  const mark = contact("connect4", board, { col: 0 }, 1, true, false);
  assert.equal(mark.pan, -1);
  assert(mark.delay > 0 && mark.delay < 0.306 && mark.win);
  const dial = { board_layout: "rings", board: [Array(12)] };
  const rotated = contact("designed", dial, { col: 3 }, "auto", true, true);
  assert.equal(rotated.pan, 1);
  assert(rotated.rotation > rotated.delay && rotated.rotation < 0.352);
  const still = contact("designed", dial, { col: 9 }, 4, false, false);
  assert.deepEqual([still.pan, still.delay, still.rotation, still.win], [-1, 0, 0, false]);
  assert.equal(contact("chess", {}, null, 2, false, false).pan, 0);
});

test("Auto can show the next close pair without revealing a sampled move or its landing", () => {
  const concealed = pendingSearch(split);
  assert.equal(concealed.note, "2 visits apart");
  assert.deepEqual(concealed.search, {
    candidates: split.candidates,
    player: split.player,
    value: split.value,
    total_visits: 255,
  });
  const sample = { ...split, action_id: 1, visits: 1, outcome: 1, board: [[1]], shift: 2 };
  assert.deepEqual(pendingSearch(sample), concealed);
  const other = pendingSearch({
    ...sample,
    candidates: [
      { id: 2, visits: 67 },
      { id: 1, visits: 46 },
    ],
  });
  assert.equal(other.note, "21 visits apart");
  assert(other.ms < concealed.ms);
});
test("Auto passes over one-sided, speculative and invalid pairs", () => {
  for (const [first, second, id = 6] of [
    [255, 0],
    [100, 59],
    [2, 1],
    [1, 1],
    [243, 240],
    [78, 80],
    [90, 90, 2],
  ]) {
    assert.equal(
      pendingSearch({
        ...split,
        candidates: [
          { id: 2, visits: first },
          { id, visits: second },
        ],
      }),
      null,
    );
  }
  for (const frame of [
    undefined,
    {},
    { ...split, player: null },
    { ...split, total_visits: NaN },
    { ...split, candidates: [] },
  ])
    assert.equal(pendingSearch(frame), null);
});

test("a single replay rewinds even a forced move and masks the played ID and outcome", () => {
  const forced = {
    player: 0,
    total_visits: 255,
    candidates: [{ id: 3, visits: 255 }],
    action_id: 3,
    outcome: 1,
  };
  const again = beforeMove(forced, true);
  assert.equal(again.single, true);
  assert.ok(again.ms > beforeMove(forced, false).ms);
  assert.equal(again.search.action_id, undefined);
  assert.equal(again.search.outcome, undefined);
  assert.equal(again.search.candidates[0].visits, 255);
  assert.equal(beforeMove({}, true).ms, beforeMove({}, false).ms);
});
