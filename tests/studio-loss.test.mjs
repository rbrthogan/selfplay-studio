import test from "node:test";
import assert from "node:assert/strict";
import { lossClock, lossPins, lossWindows } from "../src/selfplay/dashboard/static/studio-report.js";

const scales = (...stops) =>
  stops.map((after_step, i) => ({ after_step, tier: ["Small", "Medium", "Large", "XLarge"][i] }));

test("the time view uses observed reading times and preserves promotion steps", () => {
  const steps = [8, 1020, 204527, 204532, 216781];
  const job = {
    scales: scales(0, 204527),
    training_steps: 216781,
    loss_curve: steps.map((step, i) => [(steps[i - 1] ?? 0) + 1, step]),
    loss_elapsed: [0, 51.987, 4863.498, 4903.717, 7196.658],
  };
  const clock = lossClock(job);
  assert.equal(clock(0), 0);
  assert.equal(clock(204527), 4863.498);
  assert.equal(clock(204528), undefined);
  const view = (axis) => lossWindows(job.scales, job.training_steps, steps, job.loss_curve, axis);
  assert.deepEqual(
    view(clock).map((w) => [w.share, w.count]),
    [
      ["67.6%", 204527],
      ["32.4%", 12254],
    ],
  );
  assert.deepEqual(
    view().map((w) => w.share),
    ["94.3%", "5.7%"],
  );
  const staged = { ...job, scales: scales(0, 1020, 204527, 204532) };
  const windows = lossWindows(staged.scales, job.training_steps, steps, job.loss_curve, lossClock(staged));
  assert.deepEqual(
    windows.map((w) => w.share),
    ["0.7%", "66.9%", "0.6%", "31.9%"],
  );
});

test("preview, partial, missing and out-of-order clocks keep the step axis", () => {
  const job = {
    scales: scales(0, 12),
    training_steps: 16,
    loss_curve: [
      [1, 4],
      [5, 12],
      [13, 16],
    ],
    loss_elapsed: [0, 3, 5],
  };
  assert.equal(lossClock({}), null);
  for (const loss_elapsed of [
    undefined,
    [],
    [0, 1],
    [1, 3, 5],
    [0, 5, 4],
    [0, 2, 2],
    [0, null, 2],
    [0, 1, Infinity],
  ]) {
    assert.equal(lossClock({ ...job, loss_elapsed }), null);
  }
  assert.equal(lossClock({ ...job, training_steps: 18 }), null);
  assert.equal(lossClock({ ...job, scales: scales(0, 11) }), null);
  assert.equal(
    lossClock({
      ...job,
      loss_curve: [
        [1, 4],
        [6, 12],
        [13, 16],
      ],
    }),
    null,
  );
});

test("a narrow stage keeps its exact update share even in a sparse chart", () => {
  const view = lossWindows(scales(0, 204527), 216781, [4, 203774, 204527, 204531, 207002, 216781]);
  assert.deepEqual(
    view.map((w) => [w.tier, w.first, w.last, w.count, w.share]),
    [
      ["Small", 0, 2, 204527, "94.3%"],
      ["Medium", 3, 5, 12254, "5.7%"],
    ],
  );
});

test("chart windows never count the transfer step twice", () => {
  const rows = [
    [1, 4],
    [5, 28],
    [29, 32],
    [33, 40],
    [41, 46],
  ];
  const steps = rows.map((r) => r[1]);
  const view = lossWindows(scales(0, 28, 40), 46, steps, rows);
  assert.deepEqual(
    view.map((w) => [w.start, w.end, w.first, w.last]),
    [
      [0, 28, 0, 1],
      [28, 40, 2, 3],
      [40, 46, 4, 4],
    ],
  );
  assert.equal(
    view.reduce((n, w) => n + w.count, 0),
    46,
  );
});

test("a new scale cannot claim a step before its first update", () => {
  const stages = scales(0, 100000);
  const shares = (steps) => lossWindows(stages, steps.at(-1), steps).map((w) => w.share);
  assert.deepEqual(shares([4, 100000]), ["100%", "0%"]);
  assert.deepEqual(shares([4, 100000, 100002]), [">99.9%", "<0.1%"]);
});

test("incomplete or inconsistent loss logs keep the ordinary chart", () => {
  const staged = scales(0, 40);
  assert.deepEqual(lossWindows(staged, 48, undefined), []);
  assert.deepEqual(lossWindows(staged, 48, [8, 24, 48]), []);
  assert.deepEqual(lossWindows(staged, 48, [8, 40, 44]), []);
  assert.deepEqual(lossWindows(staged, 48, [40, 40, 48]), []);
  assert.deepEqual(
    lossWindows(
      staged,
      48,
      [40, 48],
      [
        [1, 40],
        [39, 48],
      ],
    ),
    [],
  );
  assert.deepEqual(lossWindows(scales(0), 48, [8, 40, 48]), []);
  assert.deepEqual(lossWindows(scales(0, 40, 30), 48, [8, 40, 48]), []);
  assert.deepEqual(lossWindows(scales(1, 40), 48, [8, 40, 48]), []);
});

test("reference positions use the selected axis even inside a mean interval", () => {
  const comparison = {
    tier: "Medium",
    long: { step: 40, elapsed: 30 },
    short: { step: 50, elapsed: 35 },
    tested: { step: 80, elapsed: 60 },
  };
  const full = { origin: 0, end: 100, points: [[0, 10], [338, 90]] };
  const xs = (options) => lossPins(comparison, options).map((p) => Math.round(p.x));
  assert.deepEqual(xs(full), [135, 169, 270]);
  const times = new Map([[0, 0], [40, 30], [100, 90]]);
  assert.deepEqual(xs({ ...full, clock: (n) => times.get(n) }), [113, 131, 225]);
  assert.deepEqual(xs({ ...full, origin: 40, tier: "Medium" }), [0, 56, 225]);
  assert.deepEqual(xs({ ...full, tier: "Small" }), []);
  assert.deepEqual(lossPins(undefined, full), []);
  assert.deepEqual(lossPins({ ...comparison, short: { iteration: 2 } }, full), []);
});
