import test from "node:test";
import assert from "node:assert/strict";
import { openingReading, optimalityReading } from "../src/selfplay/dashboard/static/studio-report.js";

test("opening labels distinguish recorded values, standard and explicit zero", () => {
  const standard = { opening_moves: 1, standard_opening_moves: 1, opening_median_moves: 8.5, opening_limit: 6 };
  const read = openingReading(standard);
  assert.equal(read.label, "1 move · Standard");
  assert.match(read.details.join(" "), /8.5 moves/);
  assert.match(read.details.join(" "), /12%/);
  assert.equal(openingReading({ ...standard, opening_moves: 0 }).label, "None · Custom");
  assert.equal(openingReading({ opening_moves: 6 }).label, "6 moves");
  assert.equal(openingReading({}), null);
});

const perfect = {
  status: "perfect", policy: "greedy", reason: null, checked: 1600,
  decisions: 1600, mistakes: 0, guarantees: [true, true],
};

test("a perfect result covers every reachable decision and either side", () => {
  const { label, details } = optimalityReading(perfect);
  assert.equal(label, "Perfect play");
  assert.match(details[0], /1,600 of 1,600/);
  assert.match(details[1], /every reply as either player/);
});

test("a guarantee from the opening can coexist with mistakes elsewhere", () => {
  const imperfect = { ...perfect, status: "imperfect", mistakes: 1 };
  const { label, details } = optimalityReading(imperfect);
  assert.equal(label, "1 mistake");
  assert.match(details[0], /1,599 of 1,600/);
  assert.match(details[1], /either player/);
  const read = (guarantees) => optimalityReading({ ...imperfect, guarantees }).details[1];
  assert.match(read([true, false]), /Player 1 only/);
  assert.match(read([false, true]), /Player 2 only/);
  assert.match(read([false, false]), /worse result/);
});

test("search evidence requires a separate policy and a known search budget", () => {
  const proof = { ...perfect, policy: "search", simulations: 384 };
  assert.equal(optimalityReading(proof), null);
  assert.equal(optimalityReading(proof, "search").label, "Perfect play");
  assert.equal(optimalityReading({ ...proof, simulations: 0 }, "search"), null);
});

test("partial checks cannot certify a model, even with no mistakes", () => {
  const check = { ...perfect, status: "inconclusive", reason: "time_limit", checked: 121, guarantees: null };
  assert.equal(optimalityReading(check).label, "Inconclusive");
  assert.match(optimalityReading(check).details[0], /limits/);
  assert.doesNotMatch(optimalityReading({ ...check, reason: "<script>" }).details.join(" "), /<script>/);
});

test("missing and contradictory saved results are omitted", () => {
  assert.equal(optimalityReading(undefined), null);
  for (const fields of [
    { checked: 0, decisions: 0 }, { checked: 25 }, { checked: 1601 }, { reason: "depth_limit" },
    { decisions: "1600" }, { mistakes: 1 }, { status: "imperfect" }, { policy: "mcts" },
    { guarantees: [] }, { guarantees: null }, { guarantees: [true, false] }, { guarantees: [1, 1] },
  ]) assert.equal(optimalityReading({ ...perfect, ...fields }), null);
});
