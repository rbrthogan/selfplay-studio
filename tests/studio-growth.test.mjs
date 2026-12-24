import test from "node:test";
import assert from "node:assert/strict";
import {
  compareMastery,
  masteryLayout,
  outcomeRates,
  masterySeries,
  growthNote,
  masteryHistory,
  sizeHistory,
} from "../src/selfplay/dashboard/static/studio-growth.js";

test("legacy and updated mastery rows separate capped games exactly once", () => {
  const old = { games: 500, truncated: 254, P0_Draw_Percentage: 62.8 };
  const expected = { draws: 12, capped: 50.8 };
  assert.deepEqual(outcomeRates(old), expected);
  assert.deepEqual(outcomeRates({ ...old, P0_Draw_Percentage: 12, P0_Truncated_Percentage: 50.8 }), expected);
  assert.equal(old.P0_Draw_Percentage, 62.8);
});

function sample() {
  return {
    curriculum: true,
    profile: "extended",
    status: "completed",
    stage: "Results",
    scales: [
      { tier: "Small", channels: 64, blocks: 4, after_step: 0 },
      { tier: "Medium", channels: 128, blocks: 8, after_step: 204527 },
    ],
    stages: ["Small", "Medium", "Large"].map((tier) => ({ tier })),
    growth: [
      { tier: "Nano", channels: 32, blocks: 2, simulations: 64, parameters: 42138 },
      { tier: "Small", channels: 64, blocks: 4, simulations: 160, parameters: 305370 },
      { tier: "Medium", channels: 128, blocks: 8, simulations: 256, parameters: 2381658 },
      { tier: "Large", channels: 192, blocks: 12, simulations: 384, parameters: 7998938 },
      { tier: "XLarge", channels: 256, blocks: 16, simulations: 512, parameters: 18926682 },
    ],
    checks: [
      { tier: "Small", promote: false, consecutive_plateau_checks: 1 },
      { tier: "Small", promote: true, consecutive_plateau_checks: 2 },
      { tier: "Medium", promote: false, consecutive_plateau_checks: 0 },
    ],
    recipe: { plateau_expected_score_threshold: 0.6 },
  };
}

test("actual changes and available sizes have independent labels", () => {
  const job = sample(),
    state = sizeHistory(job);
  assert.equal(state.cap, "Large");
  assert.equal(state.last, "Medium");
  assert.deepEqual(state.path, ["Small", "Medium"]);
  assert.deepEqual(
    state.rows.map((r) => r.state),
    ["Outside this run", "Reached", "Reached", "Not reached", "Above the limit"],
  );
  const change = growthNote(job, state, state.rows[2]);
  assert.match(change.heading, /Small → Medium after update 204,527/);
  assert.match(change.detail, /60%/);
  assert.match(growthNote(job, state, state.rows.at(-1)).detail, /XL has 7.9× as many parameters/);
  assert.match(growthNote(job, state, state.rows[1]).detail, /moved up to Medium/);
  job.status = "running";
  job.stage = "Training";
  assert.deepEqual(
    sizeHistory(job).rows.map((r) => r.state),
    ["Outside this run", "Reached", "Training now", "Planned", "Above the limit"],
  );
  job.stage = "Evaluation";
  assert.equal(sizeHistory(job).rows[2].state, "Reached");
  assert.equal(sizeHistory(job).rows[3].state, "Not reached");
});

test("unknown old shapes and missing match histories retain actual boundaries with no invented totals", () => {
  const job = sample();
  delete job.checks;
  for (const row of job.growth) row.parameters = null;
  const state = sizeHistory(job);
  const event = growthNote(job, state, state.rows[2]);
  assert.match(event.heading, /204,527/);
  assert.doesNotMatch(event.detail, /checks|%/);
  assert.doesNotMatch(growthNote(job, state, state.rows[3]).detail, /parameter|×/);
});

test("no staged size display on previews, retests or corrupt dimensions", () => {
  const job = sample();
  for (const entry of [
    { profile: "preview" },
    { retest: true },
    { retest_of: "source" },
    { scales: [] },
    { growth: [] },
    { growth: [job.growth[0], job.growth[0]] },
    { scales: [{ ...job.scales[0], after_step: 300000 }, job.scales[1]] },
  ])
    assert.equal(sizeHistory({ ...job, ...entry }), null);
  for (const bad of [{ channels: 1e10 }, { blocks: -1 }, { parameters: -10 }, { simulations: 1.5 }]) {
    const row = sample();
    Object.assign(row.growth[0], bad);
    assert.equal(sizeHistory(row), null);
  }
});
test("mastery compares actual end-of-tier checkpoints with one final evaluation", () => {
  const job = sample();
  const base = {
    games: 500,
    distinct_lines: 40,
    most_common_count: 155,
    Mean_Tension: 0.123,
    Mean_Effective_Decision_Volume: 12.5,
  };
  job.mastery = [
    { ...base, tier: "Small", training_steps: 204527 },
    { ...base, tier: "Medium", training_steps: 262000, distinct_lines: 6, most_common_count: 488 },
  ];
  job.metrics = { ...job.mastery[1] };
  assert.deepEqual(masteryHistory(job), job.mastery); // raw measures without a reference
  for (const change of [{ tier: "Large" }, { games: 300 }, { training_steps: 0 }, { most_common_count: 1 }]) {
    const mastery = [{ ...job.mastery[0], ...change }, job.mastery[1]];
    assert.equal(masteryHistory({ ...job, mastery }), null);
  }
  assert.equal(masteryHistory({ ...job, mastery: job.mastery.slice(1) }), null);
  assert.equal(masteryHistory({ ...job, retest_of: "source" }), null);
  job.metrics.Mean_Tension = 12;
  assert.equal(masteryHistory(job), null);
});
function campaign() {
  const job = sample();
  const base = {
    games: 500,
    distinct_lines: 40,
    most_common_count: 155,
    Mean_Tension: 1,
    Mean_Effective_Decision_Volume: 10,
    bushnell_index: 0.5,
  };
  job.mastery = [
    { ...base, tier: "Small", training_steps: 128, training_games: 500 },
    { ...base, tier: "Small", training_steps: 204527, training_games: 1000 },
    { ...base, tier: "Medium", training_steps: 262000, training_games: 4000 },
  ];
  job.metrics = { ...job.mastery.at(-1), reference: { decision_volume: 20, tension: 2 } };
  return job;
}

test("mastery uses the published sample, preserves tier ends and supports early checkpoints", () => {
  const job = campaign();
  job.opening_check = { version: 1, points: job.mastery.map((r) => ({ ...r, bushnell_index: 8 })) };
  const series = masterySeries(job);
  assert.deepEqual(series.counts, [500, 1000, 4000]);
  assert.equal(series.axis, "games");
  assert.equal(series.rows.at(-1).bushnell_index, job.metrics.bushnell_index);
  const { x, y } = masteryLayout([series], (r) => r.bushnell_index);
  assert.ok(Math.abs(x(1000) - 100 / 3) < 1e-10);
  assert.ok(y(0.5) > 0 && y(0.5) < 100);
  job.mastery.splice(1, 1);
  assert.equal(masterySeries(job), null);
});

test("older reports use complete iteration counts or fall back to updates without estimating", () => {
  const job = campaign();
  job.mastery.shift();
  delete job.mastery[0].training_games;
  job.learner_times = [
    { tier: "Small", games: 989, updates: 204527 },
    { tier: "Medium", games: 3002, updates: 57473 },
  ];
  const series = masterySeries(job);
  assert.deepEqual(series.counts, [989, 3991]);
  assert.equal(series.partial, 9);
  for (const change of [{ games: 3012 }, { updates: 1 }, { tier: "Small" }, { games: -1 }]) {
    const fallback = masterySeries({
      ...job,
      learner_times: [job.learner_times[0], { ...job.learner_times[1], ...change }],
    });
    assert.equal(fallback.axis, "updates");
    assert.deepEqual(fallback.counts, [204527, 262000]);
    assert.equal(compareMastery(series, fallback), null);
  }
});

test("paired curves rescale every point and share signed axes without changing saved scores", () => {
  const selected = masterySeries(campaign()),
    other = masterySeries(campaign());
  other.rows[0].Mean_Tension = -0.5;
  other.rows[1].Mean_Effective_Decision_Volume = 20;
  const peer = compareMastery(selected, other);
  assert.deepEqual(
    peer.rows.map((r) => r.bushnell_index),
    [0, 2 / 3, 0.5],
  );
  assert.equal(other.rows[0].bushnell_index, 0.5);
  const { y } = masteryLayout([selected, peer], (r) => r.Mean_Tension);
  assert.ok(y(-0.5) < 100 && y(-0.5) > y(0) && y(0) > y(1));
  delete selected.metrics.reference;
  assert.equal(compareMastery(selected, other).rows[1].bushnell_index, null);
});
