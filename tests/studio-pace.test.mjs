import test from "node:test";
import assert from "node:assert/strict";
import { learnerBreakdown, searchBreakdown, stageStatus } from "../src/selfplay/dashboard/static/studio-pace.js";

test("the last timed tier runs to its limit without waiting for any plateau matches", () => {
  const start = { status: "running", confirmations: 1 };
  const last = { status: "pending", confirmations: 0 };
  const job = {
    stages: [start, last],
    status: "running",
    stage: "Training",
    profile: "extended",
    recipe: { plateau_confirmations_required: 2 },
  };
  assert.equal(stageStatus(job, start), "1 / 2 in a row");
  assert.equal(stageStatus(job, last), "Waiting");
  assert.equal(stageStatus({ ...job, status: "failed" }, last), "Not reached");
  start.status = "completed";
  last.status = "running";
  assert.equal(stageStatus(job, start), "Completed");
  assert.equal(stageStatus(job, last), "Training to time limit");
  assert.equal(stageStatus({ ...job, status: "stopped" }, last), "Stopped");
  assert.equal(stageStatus({ ...job, status: "failed" }, last), "Interrupted");
  assert.equal(stageStatus({ ...job, stage: "Evaluation" }, last), "Time limit reached");
  assert.equal(stageStatus({ ...job, status: "completed" }, last), "Time limit reached");
  job.profile = "curriculum";
  job.recipe.plateau_confirmations_required = 3;
  assert.equal(stageStatus(job, last), "No checks yet");
  job.checks = [{ short: 0.8, long: 0 }];
  assert.equal(stageStatus(job, last), "0 / 3 in a row");
  job.stop_reason = "final_plateau_confirmed";
  assert.equal(stageStatus({ ...job, stage: "Evaluation" }, last), "Plateau confirmed");
});

test("a transfer shows warm-up separately from completed plateau checks", () => {
  const first = { tier: "Small", status: "running", confirmations: 0 };
  const promoted = { tier: "Medium", status: "running", confirmations: 0 };
  const job = {
    stages: [first, promoted],
    status: "running",
    stage: "Training",
    tier: "Medium",
    recipe: { post_transfer_warmup_checks: 3, plateau_confirmations_required: 3 },
    checks: [{ tier: "Medium", reason: "missing_checkpoint" }],
  };
  assert.equal(stageStatus(job, first), "No checks yet");
  assert.equal(stageStatus(job, promoted), "Warm-up 0 / 3");
  const check = { tier: "Medium", short: 0, long: 0.5, reason: "transfer_warmup" };
  job.checks.push(check, check);
  assert.equal(stageStatus(job, promoted), "Warm-up 2 / 3");
  job.checks.push(check);
  assert.equal(stageStatus(job, promoted), "Warm-up complete");
  job.checks.push({ ...check, reason: "lag_plateau" });
  promoted.confirmations = 1;
  assert.equal(stageStatus(job, promoted), "1 / 3 in a row");
  job.checks.push({ ...check, reason: "flat_values" });
  promoted.confirmations = 0;
  assert.equal(stageStatus(job, promoted), "Plateau streak reset");
  job.status = "stopped";
  job.stop_reason = "flat_values";
  assert.equal(stageStatus(job, promoted), "Review model");
  assert.equal(stageStatus({ ...job, stop_reason: null }, promoted), "Stopped");
});

const small = {
  tier: "Small",
  seconds: 100,
  updates: 2700,
  games: 725,
  training: 45,
  waiting: 35,
  checkpoint: 19,
  concurrentActorTime: 225,
};

test("learner shares and rates all use completed iterations on the learner clock", () => {
  const view = learnerBreakdown(small);
  assert.deepEqual(view.shares, [0.35, 0.45, 0.19, 0.01]);
  assert.equal(view.gameRate, 7.25);
  assert.equal(view.stepRate, 27);
  assert.deepEqual(view.times, [35, 45, 19, 1]);
  assert.equal(learnerBreakdown({ ...small, seconds: 99 }).times[3], 0);
});

test("incomplete or inconsistent time readings are omitted", () => {
  for (const broken of [
    { seconds: 0 },
    { updates: 0 },
    { games: -5 },
    { waiting: undefined },
    { training: NaN },
    { checkpoint: 21 },
  ])
    assert.equal(learnerBreakdown({ ...small, ...broken }), null);
});

test("search engines describe finished games, including fallbacks and partial reporting", () => {
  const view = (search_backends) => searchBreakdown({ games: 12, search_backends });
  assert.equal(view({ "Metal hybrid FP32": 12 }), "Self-play games finished · 12 on Metal hybrid FP32");
  assert.equal(view({ "Metal Winograd FP32": 12 }), "Self-play games finished · 12 on Metal Winograd FP32");
  assert.equal(view({ PyTorch: 1, MPSGraph: 10 }), "Self-play games finished · 10 on MPSGraph · 1 on PyTorch · 1 unreported");
  for (const counts of [undefined, {}, { unknown: 12 }, { PyTorch: -1 }, { PyTorch: 3.5 }, { MPSGraph: 10, PyTorch: 3 }])
    assert.equal(view(counts), "");
});
