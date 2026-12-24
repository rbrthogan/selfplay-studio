import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { classicComparison, localClassics } from "../src/selfplay/dashboard/static/studio-compare.js";

const read = (file) =>
  JSON.parse(readFileSync(new URL("../src/selfplay/studio/" + file + ".json", import.meta.url)));
const { historical, normalization } = read("human-games");
const classics = read("classic-games");
// Exercise local fallbacks with a deterministic test-only curriculum.
const tiers = ["Nano", "Micro", "Small", "Medium", "Large", "XLarge"];
const mastery = Array.from({ length: 12 }, (_, i) => ({
  tier: tiers[Math.floor(i / 2)],
  games: 500,
  training_games: 100 * (i + 1),
  training_steps: 40 * (i + 1),
  distinct_lines: 10,
  most_common_count: 70,
  Mean_Effective_Decision_Volume: 8 + i / 10,
  Mean_Stakes: 0.02,
  Mean_Tension: 0.18,
}));
const ttt = {
  game: "tictactoe",
  status: "completed",
  profile: "curriculum",
  curriculum: true,
  value_guard: 3,
  mastery,
  scales: tiers.map((tier, i) => ({ tier, after_step: i * 80 })),
  metrics: {
    ...mastery.at(-1),
    game: "tictactoe",
    mcts_simulations: 384,
    training_simulations: 384,
    opening_moves: 1,
    standard_opening_moves: 1,
    seed: 7,
    decisive_threshold: 0.85,
  },
};
const data = {
  historical,
  classics: [ttt],
  reference: normalization.decision_tension,
  selected: { game: "designed", label: "My game", bushnell_index: 0.1 },
};
const job = { metrics: { game: "designed", Mean_Stakes: -0.02 } };

test("ship only complete curves with actual game counts, separate from the August sample", () => {
  const view = classicComparison(job, { ...data, classics });
  assert.deepEqual(classics.map((r) => r.game), read("human-games").human_games);
  assert.deepEqual(view.pending, []);
  assert.deepEqual(view.notes, classics.map((run) => run.comparison_note).filter(Boolean));
  assert.equal(view.curves.length, classics.length);
  assert.equal(new Set(classics.map((r) => r.game)).size, classics.length);
  assert.equal(view.points.length, 6);
  assert.equal(view.points[0].stakes, -0.02);
  for (const run of classics) {
    const classic = view.points.find((p) => p.game === run.game);
    if (run.game === "checkers" && run.metrics.max_moves === 175)
      assert.match(run.comparison_note, /earlier draw rules/);
    if (run.metrics.most_common_count > run.metrics.games / 2)
      assert.match(run.comparison_note, /same move sequence/);
    assert.equal(classic.stakes, run.metrics.Mean_Stakes);
    assert.equal(classic.source, "Nano–XL");
    assert.ok(Math.abs(classic.bushnell_index - run.metrics.bushnell_index) < 1e-14);
    assert.equal(run.value_guard, 3);
    if (run.game === "tictactoe") assert.equal(run.metrics.opening_moves, 1);
    const curve = view.curves.find((c) => c.metrics.game === run.game);
    assert.equal(curve.rows.length, 12);
    assert.deepEqual([...new Set(curve.rows.map((r) => r.tier))], tiers);
    for (const [i, row] of curve.rows.entries()) {
      assert.equal(row.games, 500);
      assert.ok(Math.abs(row.bushnell_index - run.mastery[i].bushnell_index) < 1e-12);
      const outcomes = ["Win", "Draw", "Loss", "Truncated"]
        .map((key) => row["P0_" + key + "_Percentage"])
        .reduce((a, b) => a + b);
      assert.ok(Math.abs(outcomes - 100) < 1e-12);
      assert.equal(row.P0_Truncated_Percentage, (100 * row.truncated) / row.games);
    }
    assert.equal(curve.counts.at(-1), run.metrics.training_games);
    assert.deepEqual(curve.counts, run.mastery.map((r) => r.training_games));
    for (const field of ["id", "created", "evaluations", "path", "design", "learner_times"])
      assert.ok(!(field in run));
  }
});

test("show one mark for the selected classic, but retain a baseline for a different run of that game", () => {
  const d = { ...data, selected: { game: "tictactoe" } };
  const same = classicComparison(structuredClone(ttt), d);
  assert.equal(same.points.length, 5);
  assert.equal(same.curves.length, 0);
  assert.equal(same.pending.length, 4);
  const different = structuredClone(ttt);
  different.mastery[0].Mean_Tension *= 2;
  const variant = classicComparison(different, d);
  assert.equal(variant.points.length, 6);
  assert.equal(variant.curves.length, 1);
});

test("every checkpoint and endpoint uses the selected reference, without changing the shipped scores", () => {
  const original = JSON.stringify(ttt);
  const reference = { decision_volume: 10, tension: 2 };
  const view = classicComparison(job, { ...data, reference });
  for (const r of view.curves[0].rows) {
    const x = r.Mean_Effective_Decision_Volume / 10;
    const y = r.Mean_Tension / 2;
    assert.ok(Math.abs(r.bushnell_index - (2 * x * y) / (x + y)) < 1e-12);
  }
  assert.equal(view.points[1].bushnell_index, view.curves[0].rows.at(-1).bushnell_index);
  assert.equal(JSON.stringify(ttt), original);
  const raw = classicComparison(job, { ...data, reference: null });
  assert.equal(raw.curves[0].rows[0].bushnell_index, null);
  assert.equal(raw.points[1].bushnell_index, null);
});

test("replace the matching archive when a local classic completes, leaving unknown stakes missing", () => {
  const d = { ...data, classics: [] };
  const empty = classicComparison(job, d);
  assert.equal(empty.pending.length, 5);
  assert.ok(empty.points.slice(1).every((p) => !("stakes" in p) && p.source === "Aug 2026"));
  const local = classicComparison(job, d, [ttt, structuredClone(ttt)]);
  assert.equal(local.curves.length, 1);
  assert.equal(local.curves[0].counts.length, 12);
  assert.deepEqual(local.curves[0].counts, ttt.mastery.map((r) => r.training_games));
  assert.equal(local.points.length, 6);
  assert.equal(local.points[1].source, "Nano–XL");
  assert.equal(local.points[1].stakes, ttt.metrics.Mean_Stakes);
  const all = historical.points.map(({ game }) => ({ ...ttt, game, metrics: { ...ttt.metrics, game } }));
  const full = classicComparison(job, d, all);
  assert.equal(full.pending.length, 0);
  assert.equal(full.curves.length, 5);
  assert.equal(new Set(full.points.map((p) => p.color)).size, 6);
});

test("newer partial or missing local results cannot hide an older complete baseline", async () => {
  const local = ["gone", "short", "full", "older"].map((id) => ({
    ...ttt.metrics,
    profile: "curriculum",
    id,
  }));
  const calls = [];
  const load = async (id) => {
    calls.push(id);
    if (id === "gone") throw new Error("archived");
    return { ...ttt, id, scales: id === "short" ? ttt.scales.slice(1) : ttt.scales };
  };
  const found = await localClassics({ ...data, classics: [], local }, load);
  assert.deepEqual(
    found.map((r) => r.id),
    ["full"],
  );
  assert.deepEqual(await localClassics({ ...data, local }, load), []);
  assert.deepEqual(calls, ["gone", "short", "full"]);
});

test("exclude interrupted, provisional and mismatched runs from the classic set", () => {
  const metrics = (overrides) => ({ ...ttt, metrics: { ...ttt.metrics, ...overrides } });
  const invalid = [
    { ...ttt, status: "running" },
    { ...ttt, profile: "preview" },
    { ...ttt, retest: true },
    { ...ttt, legacy_ko: true },
    { ...ttt, custom_budget: true },
    { ...ttt, max_minutes: 10 },
    { ...ttt, stop_reason: "timeout" },
    { ...ttt, scales: ttt.scales.slice(1) },
    { ...ttt, mastery: ttt.mastery.slice(0, -1) },
    { ...ttt, mastery: ttt.mastery.map((r) => ({ ...r, training_games: null })) },
    metrics({ games: 32 }),
    metrics({ seed: 8 }),
    metrics({ training_simulations: 128 }),
    metrics({ mcts_simulations: 128 }),
    metrics({ opening_moves: 6 }),
    metrics({ decisive_threshold: 0.95 }),
    metrics({ prediction_check: { source: "search", positions: 512, policies: 512, values: 1 } }),
  ];
  for (const run of invalid) {
    const view = classicComparison(job, { ...data, classics: [] }, [run]);
    assert.equal(view.curves.length, 0);
    assert.equal(view.pending.length, 5);
  }
});
