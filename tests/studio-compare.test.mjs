import test from "node:test";
import { turnSeries, turnShare } from "../src/selfplay/dashboard/static/studio-turns.js";
import assert from "node:assert/strict";
import {
  compareScale,
  comparisonHash,
  comparisonLink,
  comparisonOption,
  outcomeData,
  pairReadings,
  pairReference,
  runLabels,
} from "../src/selfplay/dashboard/static/studio-compare.js";
import {
  computeLabel,
  firstCheckpointWarning,
  predictionNote,
  referenceLabel,
} from "../src/selfplay/dashboard/static/studio-report.js";

test("paired reports name a shared reference without assuming the other index equals one", () => {
  const peer = { id: "original", bushnell_index: 1 };
  assert.equal(pairReference(null, peer), "");
  const text = pairReference({ reference_run: peer.id }, peer);
  assert.match(text, /other run is the reference.*index is 1/);
  assert.match(pairReference({ reference_run: "human-games-20260813" }, peer), /August 2026/);
  assert.match(pairReference({ reference_run: "go9x9-xl-202612" }, peer), /Go 9×9 XL as 1\.000/);
  for (const reference of [{ reference_run: "private-name" }, { reference_run: peer.id }, {}]) {
    const note = pairReference(reference, { ...peer, bushnell_index: 0.62 });
    assert.match(note, /this run’s reference.*saved index may differ/);
    assert.doesNotMatch(note, /private-name|index is 1/);
  }
});

test("saved reports identify the runtime independently of the viewer's hardware", () => {
  const row = { device: "cuda:0", search_device: "cuda:1" };
  assert.equal(computeLabel({ ...row, accelerator_runtime: "ROCm" }), "ROCm:0 / ROCm:1");
  assert.equal(computeLabel({ ...row, accelerator_runtime: "CUDA" }), "CUDA:0 / CUDA:1");
  assert.equal(computeLabel({ device: "mps" }, true), "Apple GPU");
  assert.equal(computeLabel({ ...row, device: "cpu", accelerator_runtime: "ROCm" }), "CPU / ROCm:1");
  assert.equal(computeLabel({ ...row, metrics: { torch_version: "2.10.0+rocm7.1" } }), "ROCm:0 / ROCm:1");
  assert.equal(computeLabel(row), "cuda:0 / cuda:1");
});

test("a model check describes a fixed network output without inferring the chosen move", () => {
  const p = { source: "search", positions: 128, policies: 1, values: 120 };
  assert.match(predictionNote(p), /move scores were constant across 128 positions/);
  assert.match(predictionNote({ ...p, source: "replay", values: 1 }), /Both predictions/);
  assert.match(predictionNote({ ...p, policies: 125, values: 1 }), /same value/);
  for (const c of [
    undefined,
    {},
    { ...p, policies: 2 },
    { ...p, positions: 63, values: 2 },
    { ...p, positions: 513 },
    { ...p, source: "replay", positions: 513 },
    { ...p, values: 135 },
    { ...p, values: false },
    { ...p, source: "training" },
  ]) {
    assert.equal(predictionNote(c), "");
  }
});

test("a tiny raw value range flags a score without erasing the exact counts", () => {
  const old = { source: "search", positions: 64, policies: 61, values: 3 };
  const check = { ...old, value_span: 1e-6 };
  assert.equal(predictionNote(old), "");
  assert.match(predictionNote(check), /nearly constant across 64 positions.*move scores varied/);
  const both = predictionNote({ ...check, policies: 1 });
  assert.match(both, /nearly constant.*move scores were constant/);
  assert.doesNotMatch(both, /varied|identical/);
  assert.match(predictionNote({ ...check, values: 1 }), /same value/);
  assert.equal(predictionNote({ ...check, positions: 63 }), "");
  for (const value_span of [null, true, "1e-8", -1e-8, 0, 1.001e-6, Infinity, NaN]) {
    assert.equal(predictionNote({ ...old, value_span }), "");
  }
  const replay = { ...check, source: "replay", value_span: 2 ** -27 };
  const point = { label: "Trial", prediction_check: replay };
  assert.match(comparisonOption(point), /Provisional/);
  const lag = { tier: "Small", iteration: 42, short: 0.3, prediction_check: check };
  assert.equal(firstCheckpointWarning([{ ...lag, prediction_check: replay }]), "");
  assert.match(firstCheckpointWarning([lag]), /Iteration 42.*nearly constant/);
});

test("the first warning follows controller order across tier resets, never a replay", () => {
  const p = { source: "search", positions: 512, policies: 1, values: 512 };
  const first = { tier: "Small", iteration: 370, short: 0, long: 0.5, prediction_check: p };
  const checks = [
    { ...first, prediction_check: undefined },
    { ...first, prediction_check: { ...p, source: "replay" } },
    { ...first, prediction_check: { ...p, policies: 510 } },
    { ...first, prediction_check: { ...p, positions: 63, values: 63 } },
  ];
  assert.equal(firstCheckpointWarning(checks), "");
  const later = { ...first, tier: "Medium", iteration: 52 };
  const note = firstCheckpointWarning([...checks, first, later]);
  assert.match(note, /Small · Iteration 370/);
  assert.match(note, /constant across 512 positions. Position values varied/);
  assert.doesNotMatch(note, /Medium/);
  assert.match(predictionNote({ ...p, policies: 3, values: 1 }), /move scores varied/);
  assert.doesNotMatch(predictionNote({ ...p, values: 1 }), /varied/);
});

test("My runs flags an unselected provisional result without losing duplicate labels", () => {
  const current = { label: "Dial", profile: "preview", seed: 7 };
  const p = { source: "replay", positions: 64, policies: 1, values: 64 };
  const peer = { ...current, prediction_check: p };
  const normal = { ...current, prediction_check: { ...p, policies: 2 } };
  const labels = runLabels([current, peer, normal]);
  const option = (run) => comparisonOption(run, labels.get(run));
  assert.match(option(peer), /^Dial · Provisional · .*#2$/);
  for (const run of [current, normal]) assert.doesNotMatch(option(run), /Provisional/);
});

test("runs with identical titles and times stay distinguishable in the picker and in the chart", () => {
  const left = { label: "Dial", profile: "preview", created: 1797100000, seed: 0 };
  const right = { ...left, seed: 7 };
  const other = { ...left, label: "Lanterns" };
  const when = runLabels([left, right, other]);
  assert.match(when.get(left), /seed 0$/);
  assert.match(when.get(right), /seed 7$/);
  assert.doesNotMatch(when.get(other), /seed|#/);
  const retry = { ...left };
  const again = runLabels([left, retry, right]);
  assert.equal(new Set(again.values()).size, 3);
  assert.match(again.get(retry), /#2$/);
});

test("the comparison scale shows zero and extends below it for negative tension", () => {
  const scale = compareScale([{ t: 1.5 }, { t: -0.5 }, { t: 0.25 }], "t");
  assert.equal(scale.zero, 25);
  assert.equal(scale.at(-0.5), 0);
  assert.equal(scale.at(0.25), 37.5);
  assert.equal(scale.at(1.5), 100);
  assert.equal(compareScale([{ t: -3 }], "t").zero, 100);
});

test("zero and unmeasured scores keep a finite origin", () => {
  const scale = compareScale([{ t: 0 }, { t: null }], "t");
  assert.equal(scale.zero, 0);
  assert.equal(scale.at(0), 0);
});

test("the comparison shares one ratio scale across the dynamics, using unrounded measurements", () => {
  const current = {
    decision_volume: 102.83924685404176,
    tension: 0.5345758514364711,
    effective_length: 25.56,
    bushnell_index: 0.2057063162876108,
  };
  const previous = {
    decision_volume: 1.526116359216151,
    tension: 0.013701016567348888,
    effective_length: 0.916,
    bushnell_index: 0.003880082485600404,
  };
  const { rows, scale } = pairReadings(current, previous, true);
  assert.deepEqual(
    rows.map((r) => r.key),
    Object.keys(current),
  );
  assert.deepEqual(
    rows.map((r) => r.change),
    ["+101.31", "+0.521", "+24.64", "+0.202"],
  );
  assert.deepEqual(
    rows.map((r) => r.multiple.toFixed(1)),
    ["67.4", "39.0", "27.9", "53.0"],
  );
  assert.equal(scale.at(rows[0].multiple), 100);
  assert.ok(scale.at(rows[1].multiple) > scale.at(rows[2].multiple));
  const reverse = pairReadings(previous, current, false);
  assert.equal(reverse.rows.length, 3);
  assert.equal(reverse.scale.at(1), 100);
  assert.equal(reverse.rows[0].change, "-101.31");
});

test("signed changes preserve negative tension, tiny gaps and missing effective turns", () => {
  const a = { decision_volume: 2, tension: -0.25, effective_length: 10 };
  const b = { decision_volume: 0, tension: 0.25, effective_length: null };
  const { rows, scale } = pairReadings(a, b, null);
  assert.equal(scale, null);
  assert.deepEqual(
    rows.map((r) => r.change),
    ["+2.00", "-0.500", "—"],
  );
  assert.ok(rows.every((r) => r.multiple === null));
  const near = { ...a, tension: 0.00005 };
  assert.equal(pairReadings(near, { ...near, tension: 0 }, false).rows[1].change, "↑<0.001");
  assert.equal(pairReadings({ ...near, tension: 0 }, near, false).rows[1].change, "↓<0.001");
  const same = pairReadings(near, near, false);
  assert.equal(same.rows[1].multiple, 1);
  assert.equal(same.rows[1].change, "0.000");
});

test("move limits have their own category for old and new results", () => {
  for (const draws of [5, 2]) {
    const row = { games: 500, outcomes: { first: 483, second: 12, draws, truncated: 3 } };
    assert.deepEqual(outcomeData(row).counts, [483, 12, 2, 3]);
    assert.deepEqual(outcomeData(row).rates, ["96.6%", "2.4%", "0.4%", "0.6%"]);
  }
  const clean = { games: 2, outcomes: { first: 1, second: 0, draws: 1 } };
  assert.deepEqual(outcomeData(clean, true).counts, [1, 0, 1, 0]);
});

test("comparison outcomes use the actual sample size and refuse partial counts", () => {
  const counts = { first: 483, second: 12, draws: 5 };
  const source = { games: 500, outcomes: counts };
  const result = outcomeData(source);
  assert.deepEqual(result.counts, [483, 12, 5]);
  assert.deepEqual(result.rates, ["96.6%", "2.4%", "1.0%"]);
  for (const row of [
    { games: 500 },
    { ...source, games: 499 },
    { ...source, games: 0 },
    { games: 500, outcomes: { first: 300, second: 201, draws: -1 } },
    { games: 500, outcomes: { first: 334.5, second: 165.5, draws: 0 } },
    { games: 500, outcomes: { first: 500, second: 0, draws: null } },
  ])
    assert.equal(outcomeData(row), null);
});

test("a rare alternative result cannot disappear into 0 or 100 percent", () => {
  assert.deepEqual(outcomeData({ games: 10000, outcomes: { first: 9999, second: 1, draws: 0 } }).rates, [
    ">99.9%",
    "<0.1%",
    "0%",
  ]);
});

test("a rate of 99.95 percent stays below 100 in both comparison views", () => {
  const row = { games: 2000, outcomes: { first: 1999, second: 1, draws: 0 } };
  assert.equal(turnShare(1999, 2000), ">99.9%");
  assert.deepEqual(outcomeData(row).rates, [">99.9%", "0.1%", "0%"]);
});

test("the built-in scale has a stable date label separate from the comparison games", () => {
  const reference = {
    reference_run: "human-games-20260813",
    x_reference_game: "chess",
    y_reference_game: "go9x9",
  };
  assert.equal(referenceLabel({ reference }), "August 2026");
  assert.equal(referenceLabel({ reference: { reference_run: "go9x9-xl-202612" } }), "Go 9×9 XL");
  assert.equal(referenceLabel({ reference: { reference_game: "othello" } }), "Othello");
  assert.equal(referenceLabel({}), "");
});

test("comparison links accept two different local runs without inferring model lineage", () => {
  const id = "1a".repeat(16);
  const peer = "ef".repeat(16);
  for (const first of [id, "demo"]) {
    assert.deepEqual(comparisonLink("#" + first + "/compare/" + peer), { id: first, peer });
  }
  for (const invalid of [
    id,
    "demo",
    "../" + peer,
    peer.toUpperCase(),
    peer + "?x",
    peer + "/move/1",
    peer.slice(1),
  ]) {
    assert.equal(comparisonLink("#" + id + "/compare/" + invalid), null);
  }
  assert.equal(comparisonLink("#/compare/" + peer), null);
  assert.equal(comparisonLink("#../other/compare/" + peer), null);
});

test("comparison links remember the recorded side, game and move within the local limits", () => {
  const id = "13".repeat(16);
  const peer = "ef".repeat(16);
  const pair = "#" + id + "/compare/" + peer;
  for (const [source, side] of [
    [id, "this"],
    [peer, "other"],
  ]) {
    for (const [game, move] of [
      [1, 0],
      [3, 9],
      [10000, 512],
    ]) {
      const replay = { id: source, game, move };
      const hash = comparisonHash(id, peer, replay);
      assert.equal(hash, pair + "/" + side + "/game/" + game + "/move/" + move);
      assert.deepEqual(comparisonLink(hash), { id, peer, replay });
    }
  }
  for (const invalid of [
    "0/move/4",
    "01/move/3",
    "10001/move/0",
    "1/move/-1",
    "3/move/513",
    "3/move/1/x",
  ]) {
    assert.equal(comparisonLink(pair + "/this/game/" + invalid), null);
  }
  assert.equal(comparisonLink(pair + "/third/game/3/move/9"), null);
  assert.equal(comparisonHash(id, peer, { id: "ab".repeat(16), game: 3, move: 9 }), pair);
  assert.equal(comparisonLink("#demo/compare/" + peer + "/this/game/1/move/1"), null);
});

test("turn shares keep a single late game visible", () => {
  assert.deepEqual(
    [0, 1, 7, 9999, 10000].map((n) => turnShare(n, 10000)),
    ["0.0%", "<0.1%", "0.1%", ">99.9%", "100.0%"],
  );
});

test("turn comparison preserves games decided at the start and unequal lengths", () => {
  const point = { games: 4, average_length: 2.5, effective_length: 1.25 };
  const counts = { played: [0, 1, 1, 1, 1], effective: [2, 0, 1, 1] };
  assert.deepEqual(turnSeries(point, counts), { played: [4, 4, 3, 2, 1], effective: [4, 2, 2, 1] });
  for (const bad of [
    null,
    { ...counts, played: [0, 1, 1, 1] },
    { ...counts, effective: [2, 0, 1.5, 0.5] },
    { ...counts, played: [0, 1, 2, -1, 2] },
    { ...counts, effective: [4] },
    { ...counts, played: [0, 1, 1, 1, 0, 1] },
  ])
    assert.equal(turnSeries(point, bad), null);
  assert.equal(
    turnSeries(
      { games: 4, average_length: 1, effective_length: 1 },
      { played: [0, 4], effective: [2, 0, 2] },
    ),
    null,
  );
  assert.deepEqual(
    turnSeries({ games: 1, average_length: 1, effective_length: 0 }, { played: [0, 1], effective: [1] }),
    { played: [1, 1], effective: [1] },
  );
});
