import test from "node:test";
import assert from "node:assert/strict";
import {
  checkComparison, checkHistory, countedForPlateau,
} from "../src/selfplay/dashboard/static/studio-checks.js";

const small = { tier: "Small", status: "running", confirmations: 0 };
const medium = { tier: "Medium", status: "pending" };
const job = {
  status: "running",
  stage: "Training",
  profile: "curriculum",
  tier: "Small",
  stages: [small, medium],
  recipe: {
    plateau_confirmations_required: 3,
    lag_games: 16,
    plateau_expected_score_threshold: 0.6,
    chunk_minutes: 60,
    minimum_dwell_minutes: 20,
  },
  position_checks: true,
  check_window: { positions: 8192, target: 32768, start: 3100 },
  checks: [
    { tier: "Small", reason: "minimum_dwell" },
    { tier: "Medium", short: 0.1, long: 1 },
  ],
};

test("count only paired, played matches on the chosen tier, including zero scores", () => {
  const view = checkHistory(job, "Small");
  assert.equal(view.checks.length, 0);
  assert.equal(view.fraction, 0.25);
  assert.equal(view.next, "Next check in 24,576 positions");
  const checks = [...job.checks, { tier: "Small", short: 0, long: 1, iteration: 34 }];
  assert.equal(checkHistory({ ...job, checks }, "Small").checks.length, 1);
  assert.equal(checkHistory(job, "Medium").next, undefined);
  assert.equal(checkHistory({ ...job, status: "stopped" }, "Small").next, undefined);
});

test("the cutoff follows the run settings including offline reports and legacy runs", () => {
  const offline = (threshold) => checkHistory({
    ...job, recipe: undefined, comparison_settings: { plateau_expected_score_threshold: threshold },
  }, "Small");
  assert.equal(checkHistory(job, "Small").threshold, 0.6);
  for (const threshold of [0, 0.5, 0.625, 1]) assert.equal(offline(threshold).threshold, threshold);
  for (const threshold of [undefined, null, NaN, -1, 2]) assert.equal(offline(threshold).threshold, undefined);
});

test("the recorded plateau decision distinguishes low scores from eligible checks", () => {
  const scores = { short: 0.5, long: 0.6 };
  for (const reason of ["transfer_warmup", "flat_values", "lag_improving", "checked"])
    assert.equal(countedForPlateau({ ...scores, reason }), false);
  for (const reason of ["lag_plateau", "plateau_confirmed", "final_plateau_confirmed"])
    assert.equal(countedForPlateau({ ...scores, reason }), true);
  assert.equal(countedForPlateau({ ...scores, consecutive_plateau_checks: 2 }), true);
  assert.equal(countedForPlateau({ ...scores, consecutive_plateau_checks: 0 }), false);
});

test("blended volume shows measured progress and a games estimate after sampling", () => {
  const view = (progress, games, decisions) => checkHistory({
    ...job,
    check_schedule: "games_and_decisions",
    check_window: { game_target: 1536, decision_target: 32768, games, decisions, progress, start: 3100 },
  }, "Small");
  assert.equal(view(0, 0, 0).next, "0% to next check");
  assert.equal(view(0.5, 768, 16384).next, "50% to next check · about 768 games left");
  assert.match(view(0.5, 768, 16384).detail, /768 games · 16,384 decisions/);
  assert.equal(view(1.02, 1560, 33580).fraction, 1);
  assert.equal(view(1.02, 1560, 33580).next, "Preparing comparison games");
});

test("in-progress matches override collection, without adding a result", () => {
  const controller = { phase: "long_lag_match", progress: { completed_games: 8 }, reference_iteration: 43 };
  const view = checkHistory({ ...job, controller }, "Small");
  assert.equal(view.checks.length, 0);
  assert.equal(view.fraction, 0.75);
  const checks = [...job.checks, { tier: "Small", short: 0.5, long: 1, iteration: 43 }];
  const match = checkHistory({ ...job, checks, controller }, "Small");
  assert.equal(match.next, "Match 2/2 vs Check 1 · 8/16 games");
  const first = checkHistory({ ...job, controller: { ...controller, reference_iteration: 0 } }, "Small");
  assert.match(first.next, /vs Small start/);
  assert.match(view.next, /2\/2 vs iteration 43 · 8\/16/);
});

test("preserve timed schedules and avoid promising a comparison on the final benchmark tier", () => {
  const old = { ...job, position_checks: false, elapsed_training: 1200 };
  assert.match(checkHistory(old, "Small").next, /40 min/);
  const extended = { ...old, profile: "extended", stages: [small] };
  assert.match(checkHistory(extended, "Small").next, /No checks/);
});

test("rolling checks replace the probe with observed speed and respect interval changes", () => {
  const view = (games, progress, seconds, buffers = 1) => checkHistory({
    ...job,
    check_schedule: "rolling_buffers",
    check_plan: { tiers: { Small: { estimated_games: 400 } } },
    check_window: { game_target: 384 * buffers, progress, games, decisions: games * 20,
      start: 100, seconds, buffers },
  }, "Small");
  assert.equal(view(0, 0, 0).next, "0% to next check · about 400 games left");
  assert.equal(view(10, 0.01, 100, 2).next, "1% to next check · about 790 games left");
  assert.equal(view(200, 0.5, 75).next, "50% to next check · about 2 min");
  assert.match(view(200, 0.5, 75).detail, /about 200 games left/);
  assert.match(view(80, 0.25, 1220, 3).next, /1 hr 1 min/);
  assert.match(view(80, 0.25, 1220, 3).detail, /3 buffers/);
  assert.equal(view(450, 1.05, 170).next, "Preparing comparison games");
});

test("saved four-buffer schedules use only the current self-play interval for ETA", () => {
  const view = checkHistory({
    ...job,
    stages: [{ ...small, wall_seconds: 900 }],
    checks: [{ tier: "Small", short: 0.5, long: 0.6, stage_elapsed_minutes: 10 }],
    chunk_elapsed_seconds: 120,
    check_window: { game_target: 1536, games: 750, decisions: 15000, progress: 0.5, start: 20 },
  }, "Small");
  assert.equal(view.next, "50% to next check · about 7 min");
});

test("comparison versions follow exact candidates on the selected size", () => {
  const checks = [
    { tier: "Medium", iteration: 1399, short_iteration: 1260, short_step: 8443, long_iteration: 0 },
    { tier: "Medium", iteration: 1946 },
    { tier: "Medium", iteration: 2501, short_iteration: 1946, long_iteration: 1399,
      step: 16857, short_step: 13086, long_step: 9334 },
  ];
  const selected = checkComparison(checks, 2);
  assert.equal(selected.short.name, "Check 2");
  assert.equal(selected.long.name, "Check 1");
  assert.equal(selected.tested.step, 16857);
  const early = checkComparison(checks, 0);
  assert.equal(early.short.name, "step 8,443");
  assert.equal(early.long.name, "Medium start");
  const other = checkComparison([{ tier: "Small", iteration: 1260 }, ...checks], 1);
  assert.equal(other.short.name, "step 8,443");
  assert.equal(checkComparison([], 0), null);
});
