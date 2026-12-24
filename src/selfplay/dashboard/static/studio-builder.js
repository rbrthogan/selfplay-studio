// Only the latest test describes the current engine. Keep earlier results
// beside the attempts that produced them, including failures before a repair.
const stages = {
  draft: "Write the engine",
  verify: "Check the rules locally",
  test: "Predict test positions",
  probe: "Play the test positions",
  repair: "Revise the engine",
  review: "Review the results",
  clarify: "Ask for a ruling",
  ready: "Engine ready",
  exhausted: "Request limit reached",
};

const states = {
  passed: "Passed",
  failed: "Failed",
  waiting: "Waiting",
  running: "In progress",
  stopped: "Interrupted",
};

function validStep(step) {
  if (!Object.hasOwn(stages, step?.kind) || !Object.hasOwn(states, step.state)) return false;
  return (
    step.checks == null ||
    (Array.isArray(step.checks) &&
      step.checks.every((c) => typeof c?.passed === "boolean" && typeof c.name === "string" && c.name))
  );
}

export function buildSummary(job) {
  if (job?.build_mode !== "agent" || !Array.isArray(job.build_steps)) return null;
  const steps = job.build_steps;
  const { requests, build_limit: limit } = job;
  if (
    !steps.length ||
    !Number.isSafeInteger(limit) ||
    limit <= 0 ||
    !Number.isSafeInteger(requests) ||
    requests < 0 ||
    requests > limit ||
    !steps.every(validStep)
  )
    return null;
  const last = steps.at(-1);
  const ready = last.kind === "ready" && last.state === "passed";
  const live =
    job.status === "running" &&
    !job.stopping &&
    !ready &&
    ["Implementation", "Validation"].includes(job.stage);
  let title = "Engine build";
  if (ready) title = "Engine ready";
  else if (last.state === "waiting" || job.status === "needs_input") title = "Ruling needed";
  else if (last.kind === "exhausted" || ["failed", "stopped"].includes(job.status) || job.stopping)
    title = "Build incomplete";
  const checks = steps.findLast((s) => s.checks?.length)?.checks || [];
  const passed = checks.filter((c) => c.passed).length;
  return { live, title, requests, limit, passed, total: checks.length };
}

function node(tag, name, text) {
  const el = document.createElement(tag);
  el.className = name;
  if (text) el.textContent = text;
  return el;
}

function mark(state, request) {
  const numbered = Number.isSafeInteger(request) && request > 0;
  const el = node("span", numbered ? "buildMark buildCall" : "buildMark");
  el.dataset.state = state;
  const source = numbered ? `ChatGPT request ${request}` : "Local";
  el.append(node("span", "visuallyHidden", `${source} · ${states[state]}. `));
  if (numbered) {
    const n = node("span", "buildNumber", String(request));
    n.setAttribute("aria-hidden", "true");
    el.append(n);
  }
  return el;
}

function stepRow(step, live, hasHeading) {
  const state = !live && step.state === "running" ? "stopped" : step.state;
  const row = node("li", "buildStep");
  row.dataset.state = state;
  if (state === "running") row.setAttribute("aria-current", "step");
  // The live heading already names the active task. Show where it runs.
  let text = step.detail || stages[step.kind];
  if (state === "running" && hasHeading) text = step.request ? "Waiting for ChatGPT" : "Running locally";
  if (state === "stopped") text = "Interrupted";
  const detail = node("div", "buildDetail", text);
  detail.dir = "auto";
  row.append(mark(state, step.request), detail);
  if (step.checks?.length) {
    const cases = node("ul", "buildCases");
    cases.setAttribute("aria-label", "Local test positions");
    for (const check of step.checks) {
      const item = node("li", "buildCase");
      item.dataset.state = check.passed ? "passed" : "failed";
      const name = node("span", "buildCaseName", check.name);
      name.dir = "auto";
      if (!check.passed && check.detail) name.append(node("span", "buildDifference", check.detail));
      item.append(mark(item.dataset.state), name);
      cases.append(item);
    }
    row.append(cases);
  }
  return row;
}

const panels = new WeakMap();
function mount(container, id, live) {
  const details = node("details", "engineBuild");
  const summary = node("summary", "buildHead");
  const title = node("span", "buildHeading");
  const tokens = node("span", "buildSlots");
  tokens.setAttribute("aria-hidden", "true");
  const usage = node("span", "buildUsage");
  const score = node("span", "buildScore");
  score.setAttribute("role", "status");
  summary.append(title, tokens, usage, score);
  const list = node("ol", "buildTrail");
  list.setAttribute("aria-label", "Engine build history");
  details.append(summary, list);
  details.open = live;
  const panel = { id, details, title, tokens, usage, score, list, live, touched: false };
  summary.addEventListener("click", () => (panel.touched = true));
  container.replaceChildren(details);
  panels.set(container, panel);
  return panel;
}

export function renderBuild(container, job) {
  const view = buildSummary(job);
  container.hidden = !view;
  if (!view) {
    if (panels.delete(container)) container.replaceChildren();
    return;
  }
  const { live, title, requests, limit, passed, total } = view;
  let panel = panels.get(container);
  if (!panel || panel.id !== job.id) panel = mount(container, job.id, live);
  const stamp = JSON.stringify([live, title, requests, limit, job.build_steps]);
  if (stamp === panel.stamp) return;
  panel.stamp = stamp;

  // Keep the disclosure mounted and respect a viewer's choice across polls.
  if (panel.live && !live && !panel.touched) panel.details.open = false;
  panel.live = live;
  panel.title.textContent = title;
  panel.usage.textContent = `${requests} of ${limit} ChatGPT requests`;
  panel.tokens.replaceChildren();
  if (limit <= 10) {
    for (let i = 1; i <= limit; i++) panel.tokens.append(node("i", i <= requests ? "used" : "available"));
  }
  const result = total ? `Last local test · ${passed} of ${total} positions passed` : "";
  panel.score.hidden = !result;
  panel.score.dataset.state = passed === total ? "passed" : "failed";
  if (panel.score.textContent !== result) panel.score.textContent = result;
  const hasHeading = !!container.closest("#training");
  panel.list.replaceChildren(...job.build_steps.map((step) => stepRow(step, live, hasHeading)));
}
