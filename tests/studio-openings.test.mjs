import test from "node:test";
import assert from "node:assert/strict";
import {
  canInspectOpenings,
  openingChoices,
  openingShare,
} from "../src/selfplay/dashboard/static/studio-openings.js";

const first = {
  sample: 1,
  tier: "Small",
  rows: 6,
  cols: 7,
  layout: "columns",
  player: 0,
  action_id: 5,
  visits: 20,
  total_visits: 159,
  candidates: [
    { id: 0, visits: 28 },
    { id: 4, visits: 28 },
    { id: 6, visits: 26 },
    { id: 1, visits: 21 },
    { id: 5, visits: 20 },
  ],
};

test("opening history preserves ties, different sampled moves and the full denominator", () => {
  const entry = openingChoices(first, "connect4");
  assert.deepEqual(
    entry.leaders.map((r) => r.name),
    ["A", "E"],
  );
  assert.equal(entry.played.name, "F");
  assert.equal(openingChoices(first, "designed").played.name, "F");
  assert.equal(entry.played.share, 20 / 159);
  assert.equal(openingShare(entry), 28 / 159);
  assert.equal(openingShare(entry, { ...first, id: 6 }), 26 / 159);
  assert.equal(entry.excess, 36);
  assert.equal(openingShare(entry, { ...first, id: 2 }), null);
  const forced = openingChoices(
    { ...first, action_id: 3, visits: 159, candidates: [{ id: 3, visits: 159 }] },
    "connect4",
  );
  assert.equal(openingShare(forced, { ...first, id: 2 }), 0);
  assert.equal(openingShare(forced, { ...first, id: 3 }), 1);
  assert.equal(openingShare(forced, { ...first, id: 2, player: 1 }), null);
});

test("the sixth choice is shown before a dial rotates", () => {
  const ring = { ...first, layout: "rings", rows: 3, cols: 12, player: 1, action_id: 19, visits: 2 };
  const entry = openingChoices(ring, "designed");
  assert.equal(entry.choices.length, 6);
  assert.equal(entry.played.name, "Middle 7");
  assert.equal(entry.leaders[0].name, "Outer 12");
  assert.equal(openingShare(entry, { ...ring, id: 19 }), 2 / 159);
  assert.equal(openingShare(entry, { ...first, id: 0 }), null);
  assert.equal(entry.excess, 34);
});

test("opening view uses training recordings and verified geometry", () => {
  const training = { stage: "Training" },
    sample = { game: "connect4", samples: [training, training] };
  assert.equal(canInspectOpenings(sample), true);
  assert.equal(canInspectOpenings({ ...sample, samples: [training, { stage: "Evaluation" }] }), false);
  assert.equal(canInspectOpenings({ ...sample, retest_of: "source" }), false);
  assert.equal(canInspectOpenings({ id: "offline", openings: [first, first] }), true);
  assert.equal(canInspectOpenings({ id: "offline", openings: [] }), false);
  for (const broken of [
    { total_visits: 100 },
    { visits: 2 },
    { layout: "cells" },
    { player: 2 },
    { rows: 0 },
    { cols: 4 },
  ])
    assert.equal(openingChoices({ ...first, ...broken }, "connect4"), null);
});
