import assert from "node:assert/strict";
import test from "node:test";
import { buildSummary, renderBuild } from "../src/selfplay/dashboard/static/studio-builder.js";

const draft = { kind: "draft", state: "passed", request: 1 };
const tests = { kind: "test", state: "passed", request: 2 };
const first = {
  kind: "probe",
  state: "failed",
  checks: [
    { name: "One spoke", passed: true },
    { name: "Two spokes", passed: false },
  ],
};
const repair = { kind: "repair", state: "running", request: 3 };
const job = {
  build_mode: "agent",
  status: "running",
  stage: "Implementation",
  build_steps: [draft, tests, first, repair],
  requests: 3,
  build_limit: 5,
};

test("engine history only appears with a coherent build record and request budget", () => {
  assert.equal(buildSummary(null), null);
  for (const patch of [
    { build_mode: "direct" },
    { build_limit: null },
    { build_limit: -1 },
    { requests: 6 },
    { requests: "3" },
    { build_steps: [] },
    { build_steps: [null] },
    { build_steps: "no data" },
    { build_steps: [{ kind: "constructor", state: "passed" }] },
    { build_steps: [{ kind: "draft", state: "unknown" }] },
    { build_steps: [{ ...first, checks: [null] }] },
    { build_steps: [{ ...first, checks: [{ name: "One spoke", passed: "false" }] }] },
  ]) {
    assert.equal(buildSummary({ ...job, ...patch }), null);
  }
});

test("local test positions never count as plan requests", () => {
  assert.deepEqual(buildSummary(job), {
    live: true,
    title: "Engine build",
    requests: 3,
    limit: 5,
    passed: 1,
    total: 2,
  });
  const start = buildSummary({ ...job, build_steps: [draft], requests: 1 });
  assert.equal(start.total, 0);
  assert.equal(start.passed, 0);
  assert.equal(buildSummary({ ...job, stage: "Validation" }).live, true);
});

test("a repaired engine reports only its last local test and keeps the failed pass", () => {
  const steps = [
    draft,
    tests,
    first,
    { ...repair, state: "passed" },
    { kind: "verify", state: "passed" },
    { kind: "probe", state: "passed", checks: first.checks.map((c) => ({ ...c, passed: true })) },
    { kind: "review", state: "passed", request: 4 },
    { kind: "ready", state: "passed" },
  ];
  assert.deepEqual(buildSummary({ ...job, requests: 4, build_steps: steps }), {
    live: false,
    title: "Engine ready",
    requests: 4,
    limit: 5,
    passed: 2,
    total: 2,
  });
  assert.equal(first.checks[1].passed, false);
});

test("the summary explains an interrupted build even when the last tests passed", () => {
  const successful = {
    ...first,
    state: "passed",
    checks: first.checks.map((c) => ({ ...c, passed: true })),
  };
  for (const [patch, title] of [
    [{ stage: "Training" }, "Engine build"],
    [{ status: "needs_input" }, "Ruling needed"],
    [{ status: "failed" }, "Build incomplete"],
    [{ status: "stopped" }, "Build incomplete"],
    [{ stopping: true }, "Build incomplete"],
  ]) {
    const view = buildSummary({ ...job, build_steps: [draft, tests, successful], ...patch });
    assert.equal(view.live, false);
    assert.equal(view.title, title);
    assert.equal(view.passed, 2);
  }
});

test("polling respects the chosen disclosure and clears old history on switching runs", (t) => {
  const make = (tag) => ({
    tag,
    dataset: {},
    children: [],
    append(...items) {
      this.children.push(...items);
    },
    replaceChildren(...items) {
      this.children = items;
    },
    setAttribute(k, v) {
      this[k] = v;
    },
    addEventListener(name, fn) {
      this[name] = fn;
    },
    closest() {
      return null;
    },
  });
  const old = globalThis.document;
  globalThis.document = { createElement: make };
  t.after(() => {
    if (old) globalThis.document = old;
    else delete globalThis.document;
  });
  const box = make("div");
  renderBuild(box, job);
  const [disclosure] = box.children;
  const [summary, list] = disclosure.children;
  const row = list.children.at(-1);
  assert.equal(disclosure.open, true);
  assert.equal(row["aria-current"], "step");
  renderBuild(box, structuredClone(job));
  assert.equal(list.children.at(-1), row);
  summary.click();
  disclosure.open = false;
  renderBuild(box, {
    ...job,
    requests: 4,
    build_steps: [
      ...job.build_steps.slice(0, -1),
      { ...repair, state: "passed" },
      { kind: "review", state: "running", request: 4 },
    ],
  });
  assert.equal(box.children[0].children[0], summary);
  assert.equal(disclosure.open, false);
  assert.equal(list.children.length, 5);
  renderBuild(box, { ...job, id: "another" });
  assert.equal(box.children[0].open, true);
  renderBuild(box, null);
  assert.equal(box.hidden, true);
  assert.deepEqual(box.children, []);
});
