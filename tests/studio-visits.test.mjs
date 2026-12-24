import test from "node:test";
import assert from "node:assert/strict";
import {
  legalVisits,
  predictions,
  rankedVisits,
  selectionEvidence,
  visitPercent,
} from "../src/selfplay/dashboard/static/studio-visits.js";

const round = (counts, action_id = 0) => ({
  action_id,
  total_visits: counts.reduce((sum, n) => sum + n, 0),
  visits: counts[action_id],
  candidates: counts.slice(0, 5).map((visits, id) => ({ id, visits, value: 0.1 * id })),
});

test("shown visit counts use the entire distribution even if the player sampled outside the leaders", () => {
  const f = round([91, 40, 37, 29, 25, 22, 11], 5);
  const before = JSON.stringify(f);
  const rows = rankedVisits(f);
  assert.equal(rows.length, 6);
  assert.equal(rows.filter((r) => r.played).length, 1);
  assert.deepEqual(rows[5], { id: 5, visits: 22, value: null, played: true });
  assert.equal(visitPercent(rows[5].visits, f.total_visits), "9%");
  assert.equal(
    rows.reduce((n, r) => n + r.visits, 0),
    244,
  );
  assert.equal(JSON.stringify(f), before);
});

test("a rounded label never conceals a second option", () => {
  for (const [a, b, c] of [
    [255, 255, "100%"],
    [254, 255, ">99%"],
    [1, 255, "<1%"],
    [0, 255, "0%"],
    [1, 2, "50%"],
    [44, 255, "17%"],
    [1, 0, "—"],
    [4, 3, "—"],
  ])
    assert.equal(visitPercent(a, b), c);
  assert.deepEqual(rankedVisits({ total_visits: 0 }), []);
});

test("prediction rounds are unique, skip the visible answer, tied leaders, one option and missing search data", () => {
  const frames = [{}, round([2, 1]), round([6, 3, 1]), round([3, 3, 2]), round([1]), {}, round([4, 3])];
  assert.deepEqual(predictions(frames, 2), [6, 1]);
  assert.deepEqual(predictions(frames, 4), [6, 1, 2]);
  assert.deepEqual(predictions([], 1), []);
  assert.deepEqual(predictions([{}, round([8, 1])], 1), []);
});

test("visit leaders are sorted by counts without duplicating the played move", () => {
  const f = round([44, 67, 46, 45, 21, 16, 16]);
  const result = rankedVisits(f);
  assert.equal(result.length, 5);
  assert.equal(result[0].id, 1);
  assert.equal(result[3].played, true);
  assert.equal(result[3].value, 0);
  assert.equal(result.filter((r) => r.played).length, 1);
});

test("a complete reply list includes every visit, a played move outside five and a real zero", () => {
  const values = [91, 40, 37, 29, 25, 22, 11, 0];
  const f = round(values, 5);
  f.distribution = values.map((n, id) => [id, n, n ? 0.1 * id : null]);
  const before = JSON.stringify(f);
  assert.deepEqual(
    legalVisits(f).map((r) => r.visits),
    values,
  );
  assert.equal(legalVisits(f)[5].played, true);
  assert.equal(legalVisits(f)[5].value, 0.5);
  assert.equal(legalVisits(f)[7].value, null);
  assert.equal(legalVisits(f).filter((r) => r.played).length, 1);
  assert.equal(rankedVisits(f).length, 6);
  assert.equal(JSON.stringify(f), before);
});

test("incomplete or inconsistent alternatives never become apparent zeroes", () => {
  const counts = [2, 2, 2, 1, 1, 1, 0];
  const f = round(counts, 5);
  const items = counts.map((n, i) => [i, n, n ? i * 0.1 : null]);
  assert.deepEqual(legalVisits(f), []);
  assert.equal(legalVisits({ ...f, distribution: items }).length, 7);
  for (const candidates of [
    null,
    {},
    [null, ...f.candidates.slice(1)],
    f.candidates.slice(1),
    f.candidates.slice(0, 4),
  ])
    assert.deepEqual(legalVisits({ ...f, distribution: items, candidates }), []);
  assert.deepEqual(legalVisits({ ...f, distribution: items, action_id: 6, visits: 0 }), []);
  for (const distribution of [
    [...items, [2 ** 31, 0, null]],
    items.slice(0, 5),
    [items[1], items[0], ...items.slice(2)],
    [...items, [5, 0, null]],
    [...items, [7, 0, 1]],
    [...items, [7, -1, null]],
    [...items, [7, 1, null]],
    [...items, [7, 0, NaN]],
    [...items, null],
    [...items, []],
    [...items.slice(0, 5), [5, 1, 1.02]],
    Array.from({ length: 65 }, (_, i) => items[i] ?? [i, 0, null]),
  ])
    assert.deepEqual(legalVisits({ ...f, distribution }), []);
  assert.equal(rankedVisits(f).length, 6);
});

test("opening probabilities use action IDs, complete counts and a verified replay draw", () => {
  const f = {
    total_visits: 10,
    action_id: 4,
    visits: 5,
    candidates: [
      { id: 4, visits: 5, value: 0.1 },
      { id: 9, visits: 3, value: 0.2 },
      { id: 1, visits: 2, value: 0.3 },
    ],
    distribution: [
      [9, 3, 0.2],
      [4, 5, 0.1],
      [1, 2, 0.3],
      [3, 0, null],
    ],
    opening_draw: 0.625095466604667,
  };
  const before = JSON.stringify(f);
  const proof = selectionEvidence(f);
  assert.equal(proof.kind, "sample");
  assert.deepEqual(
    proof.bands.map((b) => b.id),
    [1, 4, 9],
  );
  const [a, b, c] = proof.bands;
  assert.equal(a.start, 0);
  assert.equal(a.end, b.start);
  assert.equal(b.end, c.start);
  assert.equal(c.end, 1);
  assert.equal(selectionEvidence({ ...f, opening_draw: a.end }).kind, "sample");
  for (const opening_draw of [null, true, undefined, -0.01, 0, 0.02, b.end, 1, Infinity, NaN])
    assert.equal(selectionEvidence({ ...f, opening_draw }), null);
  assert.equal(selectionEvidence({ ...f, distribution: undefined }), null);
  assert.equal(selectionEvidence({ ...f, leader_tie: 2 }), null);
  assert.equal(JSON.stringify(f), before);
});

test("a sampled tie differs from a tie decided by the lowest action number", () => {
  const f = round([2, 2, 2, 1]);
  f.distribution = f.candidates.map((c) => [c.id, c.visits, c.value]);
  assert.equal(selectionEvidence(f), null);
  assert.deepEqual(selectionEvidence({ ...f, leader_tie: 3 }), { kind: "tie", size: 3 });
  assert.equal(selectionEvidence({ ...f, leader_tie: 3, action_id: 1 }), null);
  assert.equal(selectionEvidence({ ...f, leader_tie: 2 }), null);
  assert.equal(selectionEvidence({ ...f, opening_draw: 0 }).kind, "sample");
  const one = round([1]);
  one.distribution = [[0, 1, 0]];
  assert.equal(selectionEvidence({ ...one, opening_draw: 0.37 }), null);
});
