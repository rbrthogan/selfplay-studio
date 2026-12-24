import { $, node } from "./studio-board.js";

const count = (n) => n.toLocaleString("en-US");
const score = (n) => Number((100 * n).toFixed(1)) + "%";
const played = (c) => Number.isFinite(c.short) && Number.isFinite(c.long);

// Scores alone cannot tell us whether this was a warm-up or a model-check reset.
export function countedForPlateau(check) {
  if (Number.isInteger(check.consecutive_plateau_checks))
    return check.consecutive_plateau_checks > 0;
  return [
    "lag_plateau", "plateau_confirmed", "final_plateau_confirmed", "plateau_confirmed_run_forever",
  ].includes(check.reason);
}

function priorCheck(checks, tier, iteration, before = checks.length) {
  return Number.isSafeInteger(iteration)
    ? checks.findIndex((c, i) => i < before && c.tier === tier && c.iteration === iteration)
    : -1;
}

function savedModel(checks, tier, iteration) {
  const prior = priorCheck(checks, tier, iteration);
  if (prior >= 0) return "Check " + (prior + 1);
  if (iteration === 0) return tier + " start";
  return Number.isSafeInteger(iteration) ? "iteration " + count(iteration) : "the saved model";
}

function waitLabel(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  if (seconds < 60) return Math.ceil(seconds) + " sec";
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return minutes + " min";
  const rest = minutes % 60;
  return Math.floor(minutes / 60) + " hr" + (rest ? " " + rest + " min" : "");
}

export function checkHistory(job, tier) {
  const stage = job.stages?.find((s) => s.tier === tier);
  const checks = (job.checks || []).filter((c) => c.tier === tier && played(c));
  const plan = job.recipe || job.comparison_settings || {};
  const threshold = plan.plateau_expected_score_threshold;
  const view = {
    checks,
    warmup: job.stages?.indexOf(stage) > 0 ? plan.post_transfer_warmup_checks || 0 : 0,
    streak: stage?.confirmations ?? checks.at(-1)?.consecutive_plateau_checks ?? 0,
    required: plan.plateau_confirmations_required,
    threshold: Number.isFinite(threshold) && threshold >= 0 && threshold <= 1 ? threshold : undefined,
    games: plan.lag_games,
  };
  if (
    job.status !== "running" ||
    job.stage !== "Training" ||
    job.stopping ||
    tier !== job.tier ||
    stage?.status !== "running"
  )
    return view;
  if (job.profile === "extended" && stage === job.stages.at(-1))
    return { ...view, next: "Training to the time limit. No checks on this tier." };
  if (job.controller) {
    const { reference_iteration, progress, phase } = job.controller;
    const batch = phase === "short_lag_match" ? 1 : 2;
    const done = progress?.completed_games || 0;
    return {
      ...view,
      next: `Match ${batch}/2 vs ${savedModel(checks, tier, reference_iteration)} · ${done}/${view.games} games`,
      fraction: (batch - 1 + done / view.games) / 2,
    };
  }
  if (job.position_checks) {
    const w = job.check_window;
    if (w?.game_target && Number.isFinite(w.progress)) {
      const fraction = Math.min(1, w.progress);
      const left = fraction > 0 ? Math.ceil(w.games * (1 - fraction) / fraction) : 0;
      const planned = job.check_plan?.tiers?.[tier]?.estimated_games * w.buffers;
      const sampled = w.games >= 32 && fraction > 0;
      const remaining = sampled ? left : Math.max(0, planned - w.games);
      const estimate = remaining ? ` · about ${count(remaining)} games left` : "";
      // Older windows have no iteration clock. Their stage clock excludes comparison games.
      const last = checks.at(-1)?.stage_elapsed_minutes ?? 0;
      const elapsed = w.seconds ?? (stage.wall_seconds + job.chunk_elapsed_seconds - 60 * last);
      const time = sampled && waitLabel(elapsed * (1 - fraction) / fraction);
      const cadence = w.buffers > 1 ? ` · ${w.buffers} buffers` : "";
      return {
        ...view,
        fraction,
        next: fraction === 1
          ? "Preparing comparison games"
          : `${Math.floor(fraction * 100)}% to next check${time ? " · about " + time : estimate}`,
        detail: `${count(w.games)} games · ${count(w.decisions)} decisions${cadence}` +
          (time ? estimate : ` counted since ${savedModel(checks, tier, w.start)}`),
      };
    }
    if (!w?.target) return { ...view, next: "Preparing self-play" };
    const left = Math.max(0, w.target - w.positions);
    return {
      ...view,
      fraction: Math.min(1, w.positions / w.target),
      next: !left ? "Preparing comparison games" : `Next check in ${count(left)} positions`,
      detail: `${count(w.positions)} / ${count(w.target)} new positions · since ${savedModel(checks, tier, w.start)}`,
    };
  }
  if (!plan.chunk_minutes) return view;
  const seconds =
    job.chunk_elapsed_seconds ??
    Math.max(
      0,
      (job.elapsed_training || 0) - job.stages.reduce((s, row) => s + (row.wall_seconds || 0), 0),
    );
  const minutes = plan.chunk_minutes;
  const dwell = stage === job.stages.at(-1) ? plan.final_stage_dwell_minutes : plan.minimum_dwell_minutes;
  const chunks = Math.max(1, Math.ceil(((dwell || 0) - (stage.wall_seconds || 0) / 60) / minutes));
  const left = chunks * minutes - seconds / 60;
  if (job.max_minutes && job.elapsed_training / 60 + left >= job.max_minutes)
    return { ...view, next: "Time limit due before the next check." };
  return {
    ...view,
    next: left > 0 ? `Next check in about ${Math.ceil(left)} min` : "Preparing next check",
  };
}

function chart({ checks, threshold }, selected, pick) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 300 116");
  svg.setAttribute("aria-hidden", "true");
  const add = (tag, attrs, value) => {
    const el = document.createElementNS(svg.namespaceURI, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (value) el.textContent = value;
    svg.append(el);
  };
  const left = 41, right = 287;
  const spacing = (right - left) / (checks.length - 1);
  const x = (index) => left + spacing * index;
  const y = (v) => 94 - v * 86;
  const hasCutoff = Number.isFinite(threshold);
  // Give the cutoff priority over the 50% tick when their labels would overlap.
  for (const v of [0, 0.5, 1]) {
    if (!hasCutoff || Math.abs(y(v) - y(threshold)) > 12)
      add("text", { x: 28, y: y(v) + 3, "text-anchor": "end" }, score(v));
    const parity = v === 0.5 && !hasCutoff;
    if (v !== threshold)
      add("line", { x1: left, x2: right, y1: y(v), y2: y(v), class: parity ? "parity" : "" });
  }
  const counted = [];
  const half = Math.min(9, spacing * 0.44);
  for (const [i, check] of checks.entries()) {
    if (!countedForPlateau(check)) continue;
    counted.push(i + 1);
    add("rect", { x: x(i) - half, y: 8, width: 2 * half, height: 86, class: "plateauBand" });
    add("line", { x1: x(i) - half, x2: x(i) + half, y1: 94, y2: 94, class: "plateauBase" });
  }
  if (counted.length) {
    svg.removeAttribute("aria-hidden");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Checks counting toward a plateau include " + counted.join(", "));
  }
  if (hasCutoff) {
    const cutoff = y(threshold);
    add("text", { x: 28, y: cutoff + 3, "text-anchor": "end", class: "cutoff" }, score(threshold));
    add("line", { x1: left, x2: right, y1: cutoff, y2: cutoff, class: "cutoff" });
  }
  add("text", { x: 0, y: 111 }, "Check");
  const stride = Math.ceil(23 / spacing);
  for (let i = 0; i < checks.length; i++) {
    // Leave room for the selected number when a long run has sparse ticks.
    if (i !== selected && (i % stride || Math.abs(i - selected) * spacing < 23))
      continue;
    add("text", {
      x: x(i), y: 111, "text-anchor": "middle", class: i === selected ? "picked" : "",
    }, i + 1);
  }
  add("line", { x1: x(selected), x2: x(selected), y1: 5, y2: 98, class: "cursor" });
  // Separate nearby markers horizontally without moving either score up or down.
  const markX = (i, key) => {
    const check = checks[i];
    if (spacing < 18 || Math.abs(y(check.short) - y(check.long)) >= 7) return x(i);
    const offset = i === selected ? 5.3 : 3.6;
    return x(i) + (key === "short" ? offset : -offset);
  };
  for (const key of ["long", "short"]) {
    const points = checks.map((c, i) => markX(i, key) + "," + y(c[key])).join(" ");
    add("polyline", { class: key, points });
  }
  for (const key of ["long", "short"]) {
    for (const [i, c] of checks.entries()) {
      if (checks.length > 40 && i !== selected) continue;
      const r = i === selected ? 4 : 2.6;
      const marker = hasCutoff && c[key] <= threshold ? key + " below" : key;
      const cx = markX(i, key), cy = y(c[key]);
      if (key === "short") add("circle", { cx, cy, r, class: marker });
      else
        add("rect", {
          x: cx - r,
          y: cy - r,
          width: 2 * r,
          height: 2 * r,
          class: marker,
          transform: `rotate(45 ${cx} ${cy})`,
        });
    }
  }
  svg.onclick = (event) => {
    const bounds = svg.getBoundingClientRect();
    const relative = ((300 * (event.clientX - bounds.left)) / bounds.width - left) / (right - left);
    pick(Math.round(Math.min(1, Math.max(0, relative)) * (checks.length - 1)));
  };
  const key = node("div", "checkKey");
  if (hasCutoff) key.append(node("span", "belowKey", "At or below " + score(threshold)));
  if (counted.length) key.append(node("span", "plateauKey", "Counted toward plateau"));
  return key.children.length ? [svg, key] : [svg];
}

// A reference can be a previous candidate, the tier bootstrap, or a snapshot
// made between checks. Only the first of those has a check number.
export function checkComparison(checks, index) {
  const check = checks[index];
  if (!check) return null;
  const version = (key) => {
    const iteration = check[key + "_iteration"];
    const step = check[key + "_step"];
    const prior = priorCheck(checks, check.tier, iteration, index);
    const label = prior >= 0 ? "Check " + (prior + 1)
      : iteration === 0 ? "Start"
      : Number.isSafeInteger(step) && step < 100000 ? "Step " + count(step)
      : key === "short" ? "Recent" : "Older";
    const name = prior >= 0 ? label
      : iteration === 0 ? check.tier + " start"
      : Number.isSafeInteger(step) ? "step " + count(step)
      : Number.isSafeInteger(iteration) ? "iteration " + count(iteration)
      : label.toLowerCase() + " model";
    return { key, label, name, prior, iteration, step, elapsed: check[key + "_elapsed"] };
  };
  return {
    tier: check.tier,
    short: version("short"),
    long: version("long"),
    tested: { key: "tested", label: "Check " + (index + 1), step: check.step, elapsed: check.elapsed },
  };
}

function readout(check, version, threshold) {
  const { key, name } = version;
  const column = node("div", key);
  column.append(node("strong", check[key] <= threshold ? "below" : "", score(check[key])),
    node("b", "", "vs " + name));
  const games = check[key + "_games"];
  const steps = check.step - version.step;
  if (games) column.append(node("span", "", count(games) + " games back"));
  else if (steps > 0) column.append(node("span", "", count(steps) + " steps back"));
  else if (check[key + "_positions"])
    column.append(node("span", "", count(check[key + "_positions"]) + " positions back"));
  return column;
}

function matchDetails(check, comparison) {
  const table = node("table");
  const body = table.createTBody();
  const add = (name, values) => {
    if (!values.some(Boolean)) return;
    const row = body.insertRow();
    const label = node("th", "", name);
    label.scope = "row";
    row.append(label);
    for (const value of values) row.insertCell().textContent = value ?? "—";
  };
  const names = [comparison.short, comparison.long];
  const numbers = (key) => names.map((v) => {
    const value = check[v.key + "_" + key];
    return Number.isFinite(value) ? count(value) : null;
  });
  const head = table.createTHead().insertRow();
  for (const title of ["Opponent", ...names.map((v) => v.label)]) head.append(node("th", "", title));
  add("Step", numbers("step"));
  add("Iteration", numbers("iteration"));
  add("Games back", numbers("games"));
  add("Decisions back", numbers("decisions"));
  add("Positions back", numbers("positions"));
  add("Wins / draws / losses", names.map(({ key }) => check[key + "_record"]?.join(" / ")));
  return table;
}

function mount(root, { button }) {
  const head = node("div", "reportHead");
  const help = button("?", null);
  help.setAttribute("aria-label", "How checkpoint scores and promotions work");
  head.append(node("h3", "", "Against earlier versions"), help);
  const select = node("select");
  select.setAttribute("aria-label", "Compare versions of this model size");
  const summary = node("div", "checkSummary");
  summary.append(select, node("span"));
  const browse = node("div", "checkBrowse");
  const previous = button("‹", null),
    next = button("›", null);
  previous.setAttribute("aria-label", "Previous check");
  next.setAttribute("aria-label", "Next check");
  browse.append(node("b"), previous, next);
  const details = node("details", "matchDetails");
  details.append(node("summary", "", "Match details"), node("table"));
  root.replaceChildren(
    head,
    summary,
    node("div", "checkNext"),
    node("div", "checkPlot"),
    browse,
    node("div", "checkScores"),
    node("p", "hint"),
    details,
  );
  root.dataset.tier = "";
  root.dataset.index = "";
}

// Preserve focus and follow the newest result until someone chooses an older one.
export function showChecks(job, helpers) {
  const root = $("checkHistory");
  if (!root) return;
  const tiers = (job.stages || [])
    .map((s) => s.tier)
    .filter((t) => t === job.tier || job.checks?.some((c) => c.tier === t && played(c)));
  root.hidden =
    !tiers.length ||
    !!job.retest_of ||
    !!job.retest ||
    !!job.unreadable ||
    (!job.recipe && !job.checks?.some(played));
  if (root.hidden) return;
  if (!root.children.length || root.dataset.run !== job.id) {
    mount(root, helpers);
    root.dataset.run = job.id;
  }
  const [head, summary, pending, plot, browse, scores, rule, details] = root.children;
  const [select, status] = summary.children;
  const tier = tiers.includes(root.dataset.tier) ? root.dataset.tier : job.tier || tiers.at(-1);
  const data = checkHistory(job, tier);
  const { checks, required, threshold, streak, games, warmup } = data;
  if (select.dataset.options !== tiers.join()) {
    select.replaceChildren(...tiers.map((t) => new Option(t, t)));
    select.dataset.options = tiers.join();
  }
  select.disabled = tiers.length === 1;
  select.value = tier;
  select.onchange = () => {
    root.dataset.tier = select.value === job.tier ? "" : select.value;
    root.dataset.index = "";
    helpers.onPick(showChecks(job, helpers));
  };
  const total = checks.length;
  const progress = required ? ` · Plateau ${streak}/${required}` : "";
  status.textContent = warmup && total < warmup
    ? `Warm-up · ${total} of ${warmup} checks`
    : total ? `${total} check${total === 1 ? "" : "s"}${progress}` : "No checks yet";
  const warmupNote = warmup
    ? `After a size change, check ${warmup + 1} is the first that can count toward a plateau.`
    : "";
  const cutoff =
    Number.isFinite(threshold) && required
      ? `Both scores must be ${score(threshold)} or less for ${required} checks in a row.`
      : "";
  const sample = games ? `${games} games per opponent.` : "";
  const w = job.check_window;
  const explanation = [];
  const rolling = job.check_schedule === "rolling_buffers";
  if (rolling || job.check_schedule === "games_and_decisions") {
    explanation.push(
      "Each new self-play game counts once. Moves with at least two legal options count as decisions. Forced moves add no decisions, and each game has a cap so a few long games cannot dominate.",
      "The bar averages progress toward the game and decision targets. Either share can exceed 100%. The time estimate covers self-play until the matches begin.",
      rolling
        ? "The first check comes after one replay buffer of fresh play. Later checks wait one to four buffers, aiming to spend at most 20% of training time on matches. Studio uses the last three checks at this size to estimate the cost."
        : "The earlier versions come from halfway through and the start of this check.",
    );
    if (rolling)
      explanation.push(
        "Once enough history exists, opponents come from two and four buffers ago. The first check uses the midpoint and start. After 32 games, the observed pace replaces the probe estimate.",
      );
    if (tier === job.tier && w?.game_target)
      explanation.push(
        `${tier} uses ${count(w.game_target)} games and ${count(w.decision_target)} decisions as targets, with up to ${count(w.decision_cap)} decisions per game. Games count draws too. Replaying training examples adds nothing.`,
      );
  } else {
    explanation.push(job.position_checks
      ? "Every four replay buffer capacities of new self-play positions, the learner faces the versions saved halfway through and at the start. Reusing positions for training adds nothing to the count."
      : "Checks run at training chunk boundaries once the minimum training time and checkpoint history are available.");
  }
  head.lastChild.onclick = () =>
    helpers.info(
      "Against earlier versions",
      "Each check plays the current model against two saved versions of the same size. A win earns 1 point, a draw ½ and a loss 0. At 50% the versions scored equally.",
      "Choose a check to see its two opponents on the training loss curve. A check number identifies a model tested earlier at this size. Start is the initial model. A step identifies an opponent saved between checks.",
      "Each iteration can contain several optimizer steps. The loss curve counts those steps across all sizes. The scores come from games against the earlier models.",
      ...explanation,
      ...(warmup ? [warmupNote] : []),
      [
        sample,
        cutoff,
        "A higher score resets the streak. A confirmed plateau moves training to the next size or ends it at the final size.",
      ].join(" "),
    );
  pending.hidden = !data.next;
  if (data.next) {
    pending.replaceChildren(node("b", "", data.next));
    if (Number.isFinite(data.fraction)) {
      const rail = node("div");
      const fill = node("i");
      fill.style.width = 100 * data.fraction + "%";
      rail.append(fill);
      pending.append(rail);
    }
    if (data.detail) pending.append(node("span", "", data.detail));
  }
  rule.textContent = total
    ? [sample, "50% is even.", cutoff].filter(Boolean).join(" ")
    : [sample, warmupNote || cutoff].join(" ");
  plot.hidden = total < 2;
  browse.hidden = scores.hidden = details.hidden = !total;
  if (!total) return;
  const index = root.dataset.index === "" ? total - 1 : Math.min(total - 1, Number(root.dataset.index));
  const selectCheck = (i) => {
    root.dataset.tier = i === total - 1 && tier === job.tier ? "" : tier;
    root.dataset.index = i === total - 1 ? "" : String(i);
    helpers.onPick(showChecks(job, helpers));
  };
  const chosen = checks[index];
  const [label, prev, next] = browse.children;
  const comparison = checkComparison(checks, index);
  const at = Number.isSafeInteger(chosen.step) ? " · Step " + count(chosen.step)
    : Number.isFinite(chosen.iteration) ? " · Iteration " + count(chosen.iteration) : "";
  label.textContent = `Check ${index + 1} of ${total}${at}`;
  prev.hidden = next.hidden = total < 2;
  prev.disabled = index === 0;
  next.disabled = index === total - 1;
  prev.onclick = () => selectCheck(index - 1);
  next.onclick = () => selectCheck(index + 1);
  if (chosen.reason === "flat_values") {
    rule.textContent = "Position values were constant or nearly constant. This check reset the plateau streak.";
  } else if (chosen.reason === "transfer_warmup") {
    rule.textContent = `Warm-up result. ${warmupNote} ${sample}`;
  } else if (chosen.reason === "lag_improving" && Number.isFinite(threshold)) {
    const ahead = [comparison.short, comparison.long].filter((v) => chosen[v.key] > threshold);
    const who = ahead.length === 1 ? ahead[0].name : "both opponents";
    rule.textContent = `Above ${score(threshold)} against ${who}. The plateau streak resets.`;
  } else if (chosen.promote || chosen.reason === "plateau_confirmed") {
    rule.textContent = `Plateau confirmed. Studio moved up a size. ${sample}`;
  }
  scores.replaceChildren(
    readout(chosen, comparison.short, threshold), readout(chosen, comparison.long, threshold),
  );
  const caption = [sample, Number.isFinite(chosen.iteration) && `Tested at iteration ${count(chosen.iteration)}.`]
    .filter(Boolean).join(" ");
  const table = matchDetails(chosen, comparison);
  if (caption) table.createCaption().textContent = caption;
  details.lastChild.replaceWith(table);
  // Avoid replacing a chart under a pointer on each live update.
  if (!plot.hidden) {
    const points = checks.map((c) => [c.short, c.long, countedForPlateau(c)].join("/"));
    const stamp = [tier, index, threshold, ...points].join(",");
    if (plot.dataset.stamp !== stamp) {
      plot.replaceChildren(...chart(data, index, (i) => plot.pick(i)));
      plot.dataset.stamp = stamp;
    }
    plot.pick = selectCheck;
  }
  return comparison;
}
