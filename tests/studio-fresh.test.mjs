import test from "node:test";
import assert from "node:assert/strict";
import {
  canReference,
  draftPlan,
  freshTraining,
  restorePlan,
} from "../src/selfplay/dashboard/static/studio-retest.js";

test("undo restores the saved plan and preserves local compute preferences", () => {
  const first = {
    profile: "extended",
    seed: 0,
    evaluation_games: 199,
    max_minutes: 43.5,
    max_tier: "XLarge",
    reference_id: "original",
  };
  const draft = draftPlan({ ...first, device: "cpu", warm_next: false });
  assert.deepEqual(draft, first);
  const local = { device: "gpu", search_device: "same", warm_next: true };
  const preview = { ...local, profile: "preview", seed: 41 };
  const restored = restorePlan(Object.freeze(preview), Object.freeze(draft));
  assert.deepEqual(restored, { ...local, ...first });
  assert.deepEqual(restorePlan(restored, draftPlan(preview)), preview);
  assert.deepEqual(restorePlan(restored, { profile: "preview" }), { ...local, profile: "preview" });
});

test("an index reference needs a usable saved summary as well as a completed run", () => {
  assert.equal(canReference({ status: "completed", can_reference: true }), true);
  for (const r of [
    { status: "completed", can_reference: false },
    { status: "completed", bushnell_index: 1 },
    { status: "running", can_reference: true },
    null,
  ])
    assert.equal(canReference(r), false);
});

const game = {
  status: "completed",
  id: "local",
  title: "Test",
  seed: 7,
  method: "embedded",
  artifacts: ["design.md"],
};

test("a fresh run reuses local rules and proposes a different training seed", () => {
  for (const method of ["embedded", "builtin"]) {
    assert.deepEqual(freshTraining({ ...game, method }), { file: "design.md", seed: 8 });
  }
  for (const method of ["cached", "chatgpt"]) {
    assert.equal(freshTraining({ ...game, method }), undefined);
    const ready = { ...game, method, artifacts: ["design.md", "rules.js", "game.md"] };
    assert.deepEqual(freshTraining(ready), { file: "game.md", seed: 8 });
  }
  assert.equal(freshTraining({ ...game, id: "demo" }), undefined);
  assert.equal(freshTraining({ ...game, status: "stopped" }), undefined);
  assert.equal(freshTraining({ ...game, artifacts: [] }), undefined);
});

test("a re-evaluation keeps its training seed even when its evaluation uses another", () => {
  const prior = Object.freeze({ ...game, seed: 8, retest_of: "old", training_seed: 7 });
  const seen = [
    { title: game.title, seed: 9 },
    { title: game.title, training_seed: 10, seed: 12 },
    { title: "Other", seed: 11 },
  ];
  assert.equal(freshTraining(prior, seen).seed, 11);
  assert.equal(freshTraining({ ...game, seed: 0 }).seed, 1);
  assert.equal(freshTraining({ ...game, seed: 2 ** 31 - 1 }).seed, 0);
  assert.equal(freshTraining({ ...game, seed: 2 ** 31 }), undefined);
});
