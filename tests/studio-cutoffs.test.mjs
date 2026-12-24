import test from "node:test";
import assert from "node:assert/strict";
import { cutoffPosition } from "../src/selfplay/dashboard/static/studio-cutoffs.js";

import { indexReading, scoreText } from "../src/selfplay/dashboard/static/studio-report.js";

test("a tiny positive Bushnell index remains distinct from zero", () => {
  assert.equal(scoreText(null), "—");
  assert.equal(scoreText(0), "0.000");
  assert.equal(scoreText(0.00024), "<0.001");
  assert.equal(scoreText(0.0009), "<0.001");
  assert.equal(scoreText(0.001), "0.001");
  assert.equal(scoreText(1 / 500, 2), "<0.01");
  assert.equal(scoreText(0.000002, 5), "<0.00001");
  assert.equal(scoreText(0.00842), "0.008");
  assert.equal(scoreText(0.00024, 5), "0.00024");
  assert.equal(scoreText(0.00024, 2), "<0.01");
  assert.equal(scoreText(-0.002, 2), ">−0.01");
  assert.equal(scoreText(0, 5), "0.00000");
});

test("a sweep and repeated games do not identify the cause of a low score", () => {
  const reading = (length, volume, tension) =>
    indexReading({
      games: 500,
      P0_Win_Percentage: 100,
      distinct_lines: length === 1 / 500 ? 2 : 1,
      Mean_Effective_Game_Length: length,
      normalized_decision_volume: volume,
      normalized_tension: tension,
    });
  assert.match(reading(0, 0, 0), /zero effective turns/);
  assert.match(reading(1 / 500, 0, 0), /some turns counted/);
  assert.match(reading(10, 0.1, 0), /^Tension is zero/);
  assert.match(reading(10, 0.1, -0.02), /^Tension is negative/);
  assert.match(reading(10, 0.000002, 0.1), /^Decision volume is lower/);
  assert.match(reading(10, 0.1, 0.000002), /^Tension is lower/);
});

const decision = (turn, q) => ({
  turn,
  total_visits: 8,
  value: 0.1,
  action_id: 1,
  candidates: [
    { id: 8, visits: 4, value: q },
    { id: 1, visits: 4, value: 0.1 },
  ],
});

test("replay cutoff uses absolute first-maximum Q, keeps equalities and ignores temporary crossings", () => {
  const point = { moves: 4, turns: 4 };
  const frames = [{}, decision(1, -0.98), decision(2, 0.84), decision(3, -0.85), decision(4, 0.97)];
  assert.deepEqual(cutoffPosition(frames, point, 0.84), { effective: 0, move: 1 });
  assert.deepEqual(cutoffPosition(frames, point, 0.85), { effective: 2, move: 3 });
  assert.deepEqual(cutoffPosition(frames, point, 0.86), { effective: 3, move: 4 });
  assert.deepEqual(cutoffPosition(frames, point, 1), { effective: 4, move: 4 });
});

test("multiple decisions form one turn and the first move of the decisive stretch is reachable", () => {
  const point = { moves: 5, turns: 3 };
  const frames = [
    {},
    decision(1, -0.97),
    decision(1, 0.1),
    decision(2, 0.81),
    decision(2, 0.95),
    decision(3, 0.98),
  ];
  assert.deepEqual(cutoffPosition(frames, point, 0.85), { effective: 2, move: 5 });
  assert.deepEqual(cutoffPosition(frames, point, 0.8), { effective: 0, move: 1 });
  assert.deepEqual(cutoffPosition(frames, point, 1), { effective: 3, move: 5 });
});

test("zero visits imply zero Q and incomplete replays have no cutoff strip", () => {
  const point = { moves: 2, turns: 2 };
  const frames = [{}, { turn: 1, total_visits: 0, candidates: [] }, decision(2, 0.9)];
  assert.deepEqual(cutoffPosition(frames, point, 0.85), { effective: 1, move: 2 });
  assert.equal(cutoffPosition(frames, { moves: 2, turns: 1 }, 0.85), null);
  assert.equal(cutoffPosition(frames.slice(1), point, 0.85), null);
  assert.equal(cutoffPosition(frames, undefined, 0.85), null);
  assert.equal(cutoffPosition([{}, decision(2, 1), decision(3, 1)], point, 0.85), null);
  assert.equal(cutoffPosition([{}, decision(1, 1), decision(2, undefined)], point, 0.85), null);
});
