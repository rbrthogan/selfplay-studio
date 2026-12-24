import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { codeFor, examplesFor } from "../src/selfplay/dashboard/static/studio-api.js";

const origin = "http://127.0.0.1:8000";
const id = "ab".repeat(16);
const completed = { status: "completed", id, title: "A user-entered title", markdown: "PRIVATE" };
const find = (entries, key) => entries.find((x) => x.key === key);

test("the script in the release is the same one Studio offers on its default port", async () => {
  const file = await readFile(new URL("../examples/studio-file.py", import.meta.url), "utf8");
  assert.equal(file, codeFor(find(examplesFor("http://127.0.0.1:8873"), "file"), "python") + "\n");
});

test("a port override preserves the local host of the downloaded script", () => {
  for (const host of ["127.0.0.1", "localhost", "[::1]"]) {
    const url = "http://" + host + ":8875";
    const code = codeFor(find(examplesFor(url), "file"), "python");
    assert.ok(code.includes('base = "' + url + '/api/studio"'));
    assert.ok(code.includes('base = f"http://' + host + ':{args.port}/api/studio"'));
  }
});

test("Python file and built-in snippets run a GPU preview, report a watch URL and await metrics", () => {
  for (const key of ["file", "four"]) {
    const entry = find(examplesFor(origin), key);
    const code = codeFor(entry, "python");
    assert.match(code, /X-Selfplay/);
    assert.match(code, /gpu/);
    assert.match(code, /Watch live/);
    assert.match(code, /Provisional score[\s\S]*print\(note, file=sys\.stderr\)/);
    assert.match(code, /while result\["status"\] == "running"/);
    assert.match(code, /result = read\(job \+ "\/metrics"\)/);
    assert.equal(code.includes('Path("design.md")'), key === "file");
    assert.match(codeFor(entry, "curl"), /--data-binary/);
  }
});
test("run-specific snippets use only validated local paths and the displayed position", () => {
  const routes = examplesFor(origin, completed, "g22", 8);
  assert.equal(find(routes, "report").path, "/" + id + "/report.html?game=22&move=8");
  assert.equal(find(routes, "game").path, "/" + id + "/games/22");
  assert.equal(find(routes, "metrics").path, "/" + id + "/metrics");
  assert.match(
    codeFor(find(routes, "metrics"), "python"),
    /Provisional score[\s\S]*print\(note, file=sys\.stderr\)/,
  );
  assert.equal(find(routes, "sample"), undefined);
  assert.match(codeFor(find(routes, "report"), "python"), /sys\.stdout\.buffer\.write/);
  for (const entry of routes) {
    for (const lang of ["python", "curl"]) {
      const code = codeFor(entry, lang);
      assert.ok(code.includes(origin));
      assert.doesNotMatch(code, /PRIVATE|user-entered title|local\.key|use_chatgpt|X-Selfplay-User/);
    }
  }
  const live = examplesFor(origin, { status: "running", id }, "s93", 0);
  assert.equal(find(live, "metrics"), undefined);
  assert.equal(find(live, "sample").path, "/" + id + "/replay/93");
  assert.ok(find(examplesFor(origin, completed, "g1", 0), "report"));
});
test("the API guide cannot construct an external command or mistake the bundled replay for a run", () => {
  for (const entry of [
    "https://example.com",
    "http://localhost:8888/more",
    "http://127.0.0.1:80@other",
    "http://localhost:1234'",
  ]) {
    assert.throws(() => examplesFor(entry, completed), /local API/);
  }
  for (const host of ["http://[::1]:8873", "http://localhost", origin]) {
    assert.equal(examplesFor(host, { ...completed, id: "demo" }, "g1", 0).length, 6);
    assert.equal(examplesFor(host, { ...completed, id: id + "/extra" }, "g1", 0).length, 6);
    assert.equal(find(examplesFor(host, completed, "g1'", 0), "game"), undefined);
    assert.equal(find(examplesFor(host, completed, "g1", -1), "report"), undefined);
  }
});

const paired = {
  ...completed,
  profile: "extended",
  seed: 0,
  max_minutes: 12.5,
  max_tier: "Large",
  evaluation_games: 500,
  metrics: {
    games: 500,
    Mean_Effective_Decision_Volume: 0,
    Mean_Tension: -1,
    reference: { reference_run: "human-games-20260813" },
  },
  expected_connection: "PRIVATE",
  use_chatgpt: true,
  method: "chatgpt",
};
const budgetFor = (job) => find(examplesFor(origin, job), "compare");

test("a missing reference blocks only the script that would depend on it", () => {
  const metrics = { ...paired.metrics, reference: { reference_run: "cd".repeat(16) } };
  const run = { ...paired, metrics };
  const entries = examplesFor(origin, run, "g1", 1, true);
  assert.ok(budgetFor(run));
  assert.equal(find(entries, "compare"), undefined);
  assert.ok(find(entries, "file"));
  assert.ok(find(entries, "metrics"));
});

test("compare a new file reuses limits and links an independent GPU run", () => {
  const entry = budgetFor(paired);
  const url = new URL(entry.url);
  assert.equal(url.pathname, "/api/studio/markdown");
  assert.deepEqual(Object.fromEntries(url.searchParams), {
    device: "gpu",
    search_device: "same",
    profile: "extended",
    max_minutes: "12.5",
    max_tier: "Large",
    evaluation_games: "500",
    seed: "0",
    compare_with: id,
  });
  assert.match(entry.title, /12\.5 min/);
  const code = codeFor(entry, "python");
  assert.ok(code.includes('"/compare/' + id + '"'));
  assert.ok(code.includes("file=sys.stderr"));
  assert.ok(code.includes("print(json.dumps(result, indent=2))"));
  assert.match(code, /Path\("design\.md"\)/);
  for (const lang of ["python", "curl"]) {
    const text = codeFor(entry, lang);
    assert.ok(text.includes(entry.path));
    assert.doesNotMatch(text, /PRIVATE|chatgpt|local\.key|X-Selfplay-User|user-entered/);
  }
  const ref = "cd".repeat(16);
  const other = budgetFor({
    ...paired,
    profile: "curriculum",
    max_minutes: null,
    metrics: { ...paired.metrics, reference: { reference_run: ref } },
  });
  assert.equal(new URL(other.url).searchParams.get("reference_id"), ref);
  assert.match(other.title, /no time cap/);
  const preview = budgetFor({
    ...paired,
    profile: "preview",
    max_minutes: null,
    max_tier: null,
    seed: undefined,
    metrics: { ...paired.metrics, seed: 7 },
  });
  assert.equal(new URL(preview.url).searchParams.get("seed"), "7");
  assert.doesNotMatch(preview.path, /max_(tier|minutes)/);
});

test("incomplete budgets and untrusted fields never become comparison scripts", () => {
  for (const corrupt of [
    { id: [id] },
    { id: id + "\n" },
    { status: "running" },
    { retest_of: id },
    { retest: true },
    { seed: -1 },
    { seed: 2 ** 31 },
    { seed: "5" },
    { seed: 0.1 },
    { seed: NaN },
    { max_minutes: "1&use_chatgpt=true" },
    { max_minutes: 0 },
    { max_minutes: null },
    { max_minutes: Infinity },
    { max_tier: "Large&use_chatgpt=true" },
    { max_tier: ["Large"] },
    { profile: "preview" },
    { profile: "extended#" },
    { evaluation_games: 1.5 },
    { evaluation_games: 5 },
    { evaluation_games: 10001, metrics: { ...paired.metrics, games: 10001 } },
    { metrics: null },
    { metrics: { ...paired.metrics, reference: { reference_run: "hello'" } } },
    { metrics: { ...paired.metrics, Mean_Tension: NaN } },
    { metrics: { ...paired.metrics, Mean_Effective_Decision_Volume: null } },
  ])
    assert.equal(budgetFor({ ...paired, ...corrupt }), undefined, JSON.stringify(corrupt));
});


test("the piece examples use local read-only routes and need no run", () => {
  const list = examplesFor(origin);
  const piece = find(list, "piece");
  assert.equal(piece.path, "/pieces/try");
  assert.equal(find(list,"schema").path, "/pieces");
  assert.match(codeFor(piece, "curl"), /Glider/);
  assert.match(codeFor(piece, "python"), /read\("\/pieces\/try", payload\)/);
});
