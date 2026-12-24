import { $, node } from "./studio-board.js";

const number = (n) => n.toLocaleString("en");
const percent = (v) => Number((100 * v).toFixed(1)) + "%";
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const shortName = (s) => ({ XLarge: "XL", XXLarge: "XXL" })[s] || s;
const compact = { Small: "S", Medium: "M", Large: "L" };

// Base the history on actual scale boundaries. A planned stage, including
// the ceiling, is never evidence that its weights were trained.
export function sizeHistory(job) {
  if (
    !job.curriculum ||
    job.retest ||
    job.retest_of ||
    job.profile === "preview" ||
    !job.scales?.length ||
    !Array.isArray(job.growth) ||
    !job.growth.length ||
    job.growth.length > 7
  )
    return null;
  const specs = new Map();
  for (const row of job.growth) {
    if (
      !row?.tier ||
      specs.has(row.tier) ||
      !Number.isInteger(row.blocks) ||
      row.blocks < 1 ||
      row.blocks > 32 ||
      !Number.isInteger(row.channels) ||
      row.channels < 1 ||
      row.channels > 512 ||
      !Number.isSafeInteger(row.simulations) ||
      row.simulations <= 0 ||
      (row.parameters != null && (!Number.isSafeInteger(row.parameters) || row.parameters < 1))
    )
      return null;
    specs.set(row.tier, row);
  }
  const plan = job.stages?.map((s) => s.tier) || job.tiers || [];
  const cap = plan.at(-1) || job.max_tier;
  const visited = job.scales;
  let previous = -1;
  for (const scale of visited) {
    const row = specs.get(scale.tier);
    if (
      !row ||
      row.blocks !== scale.blocks ||
      row.channels !== scale.channels ||
      !Number.isSafeInteger(scale.after_step) ||
      scale.after_step < 0 ||
      scale.after_step < previous
    )
      return null;
    previous = scale.after_step;
  }
  const last = visited.at(-1);
  const rows = job.growth.map((row, i) => {
    const k = visited.findIndex((s) => s.tier === row.tier);
    const active = k === visited.length - 1 && job.status === "running" && job.stage !== "Evaluation";
    const above = i > job.growth.findIndex((s) => s.tier === cap) && specs.has(cap);
    const state = active
      ? "Training now"
      : k >= 0
        ? "Reached"
        : above
          ? "Above the limit"
          : !plan.includes(row.tier)
            ? "Outside this run"
            : job.status === "running" && job.stage !== "Evaluation"
              ? "Planned"
              : "Not reached";
    return {
      ...row,
      state,
      reached: k >= 0,
      transition: k > 0 ? { from: visited[k - 1], step: visited[k].after_step } : null,
      start: k === 0,
      next: k >= 0 ? visited[k + 1] : null,
    };
  });
  return { rows, cap: specs.has(cap) ? cap : null, path: visited.map((s) => s.tier), last: last.tier };
}

export function growthNote(job, state, row) {
  if (row.transition) {
    const { from, step } = row.transition;
    const change = (job.checks || []).find((c) => c.tier === from.tier && c.promote);
    const checks = change?.consecutive_plateau_checks;
    const levels = job.recipe?.plateau_expected_score_threshold;
    const description =
      Number.isInteger(checks) && checks > 0 && Number.isFinite(levels)
        ? `In ${checks} consecutive checks, the learner scored at most ${percent(levels)} against each of two earlier versions. `
        : "";
    return {
      heading: `${shortName(from.tier)} → ${shortName(row.tier)} after update ${number(step)}`,
      detail: description + "Studio carried the learned weights and past games into the larger model.",
    };
  }
  if (row.start) {
    const probe = job.probe;
    const more =
      probe?.start_tier === row.tier &&
      [probe.avg_game_length, probe.avg_branching_factor].every((v) => Number.isFinite(v) && v > 0)
        ? `In the initial test, games averaged ${+probe.avg_game_length.toFixed(1)} moves with ${+probe.avg_branching_factor.toFixed(1)} legal options per move. `
        : "";
    const next = row.next
      ? `Studio moved up to ${shortName(row.next.tier)} after update ${number(row.next.after_step)}.`
      : state.cap === row.tier
        ? `This was also the size limit for this run.`
        : `Studio compares the learner with earlier versions to decide when to grow.`;
    return { heading: `This run started at ${shortName(row.tier)}`, detail: more + next };
  }
  const latest = state.rows.find((s) => s.tier === state.last);
  const both = row.parameters && latest.parameters;
  const factor = both
    ? Math.max(latest.parameters / row.parameters, row.parameters / latest.parameters)
    : null;
  const bigger = both ? row.parameters > latest.parameters : row.channels > latest.channels;
  const scale = factor
    ? `${shortName((bigger ? row : latest).tier)} has ${number(+factor.toFixed(1))}× as many parameters as ${shortName((bigger ? latest : row).tier)}. `
    : "";
  const time =
    row.state === "Planned"
      ? "The learner can move up if progress stalls and time remains."
      : `The learner ${job.status === "running" && job.stage !== "Evaluation" ? "is at" : "reached"} ${shortName(state.last)}${state.cap ? " with a limit of " + shortName(state.cap) : ""}.`;
  return { heading: shortName(row.tier) + " compared with " + shortName(state.last), detail: scale + time };
}

// One machined plate per residual block. The studs describe its width,
// not activity from a game position. Rendering is idle between interactions.
function modelView(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return () => {};
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const w = 336,
    h = 264;
  const density = clamp(window.devicePixelRatio || 1, 1.8, 3);
  canvas.width = Math.round(w * density);
  canvas.height = Math.round(h * density);
  const plane = (x, y, r, rot, colour, border) => {
    ctx.save();
    ctx.transform(Math.cos(rot), Math.sin(rot) * 0.39, -Math.sin(rot), Math.cos(rot) * 0.39, x, y);
    ctx.beginPath();
    ctx.roundRect(-r, -r, r * 2, r * 2, 8);
    ctx.fillStyle = colour;
    ctx.fill();
    if (border) {
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = border;
      ctx.stroke();
    }
    ctx.restore();
  };
  function render({ channels, blocks, spread, turn }) {
    ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const rot = -0.45 + turn * 0.28;
    const r = 44 + 43 * Math.sqrt(channels / 384);
    const pitch = 3.36 + Math.min(17, 74 / Math.max(1, blocks - 1)) * spread;
    const height = pitch * (blocks - 1);
    const cx = 166;
    const base = 138 + height * 0.48;
    ctx.save();
    ctx.translate(cx, 213);
    ctx.scale(1, 0.27);
    const shadow = ctx.createRadialGradient(0, 0, r * 0.24, 0, 0, r * 1.51);
    shadow.addColorStop(0, "#000b");
    shadow.addColorStop(1, "#0000");
    ctx.fillStyle = shadow;
    ctx.fillRect(-169, -145, 342, 290);
    ctx.restore();
    // Registration marks and rails stay anchored to the stack.
    const half = r * (Math.abs(Math.sin(rot)) + Math.cos(rot));
    for (const sign of [-1, 1]) {
      const x = Math.round(cx + sign * (half + 15)) + 0.5;
      const len = Math.max(9, height);
      ctx.strokeStyle = "#b7e0da66";
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(x, base - len);
      ctx.lineTo(x, base);
      ctx.stroke();
      for (let i = 0; i < Math.round(blocks); i++) {
        const y = base - i * pitch,
          reach = i === 0 || i === Math.round(blocks) - 1 ? 5 : 2;
        ctx.fillStyle = reach === 5 ? "#fbe3c2" : "#adbfb5a6";
        ctx.fillRect(x - reach, y, reach * 2, 0.95);
      }
    }
    const n = Math.max(1, Math.round(blocks));
    const top = ctx.createLinearGradient(81, 210, 226, 22);
    top.addColorStop(0, "#bc320c");
    top.addColorStop(0.65, "#ff5222");
    top.addColorStop(1, "#ff8b51");
    for (let i = 0; i < n; i++) {
      const y = base - i * pitch,
        last = i === n - 1;
      plane(cx, y + 3, r, rot, "#701e0a", "#360e04");
      plane(cx, y, r, rot, last ? top : "#cb3514", last ? "#ffa47a" : "#ff7548");
      if (spread < 0.2 && !last) continue;
      ctx.save();
      ctx.transform(Math.cos(rot), Math.sin(rot) * 0.39, -Math.sin(rot), Math.cos(rot) * 0.39, cx, y);
      const points = Math.round(channels / 4);
      const cols = [8, 12, 16, 32, 48, 64, 96].includes(points)
        ? { 8: 4, 12: 4, 16: 4, 32: 8, 48: 8, 64: 8, 96: 12 }[points]
        : Math.ceil(Math.sqrt(points));
      const rows = Math.ceil(points / cols);
      const pitchX = (1.76 * r) / cols,
        pitchY = (1.76 * r) / rows;
      const radius = clamp(Math.min(pitchX, pitchY) * 0.255, 2.4, 6);
      for (let k = 0; k < points; k++) {
        const a = ((k % cols) - (cols - 1) / 2) * pitchX,
          b = (Math.floor(k / cols) - (rows - 1) / 2) * pitchY;
        if (!last && Math.abs(a) < r - 24 && Math.abs(b) < r - 24) continue;
        ctx.beginPath();
        ctx.arc(a, b + 1.6, radius, 0, Math.PI * 2);
        ctx.fillStyle = "#ff9867";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(a, b, radius, 0, Math.PI * 2);
        ctx.fillStyle = last ? "#882a0d" : "#942505";
        ctx.fill();
      }
      ctx.restore();
    }
  }
  let frame = 0,
    value = null;
  return (next, fast = false) => {
    if (frame) cancelAnimationFrame(frame);
    const initial = value || { ...next, spread: 0, turn: 0 };
    const start = performance.now(),
      length = still.matches || fast ? 0 : 465;
    function draw(now) {
      const f = length ? 1 - Math.pow(1 - clamp((now - start) / length, 0, 1), 3) : 1;
      const blend = (k) => initial[k] + f * (next[k] - initial[k]);
      value = {
        channels: blend("channels"),
        blocks: blend("blocks"),
        spread: blend("spread"),
        turn: blend("turn"),
      };
      render(value);
      frame = f < 1 && canvas.isConnected ? requestAnimationFrame(draw) : 0;
    }
    draw(start);
  };
}
function openGrowth(job, state, initial, info) {
  const box = node("section", "growthPanel");
  const hero = node("div", "growthHero");
  const details = node("div", "growthDetails");
  const stage = node("span", "growthState");
  const name = node("strong", "growthTitle");
  const count = node("div", "growthCount");
  const attributes = node("dl", "growthMeasures");
  const facts = ["Channels", "Blocks", "Simulations / move"].map((label) => {
    const row = node("div"),
      value = node("dd");
    row.append(node("dt", "", label), value);
    attributes.append(row);
    return value;
  });
  details.append(stage, name, count, attributes);
  const scene = node("button", "growthView");
  scene.type = "button";
  scene.title = "Collapse or separate the blocks";
  const canvas = node("canvas");
  canvas.setAttribute("aria-hidden", "true");
  const control = node("span");
  scene.append(canvas, control);
  hero.append(details, scene);
  const strip = node("div", "growthStrip");
  strip.setAttribute("role", "radiogroup");
  strip.setAttribute("aria-label", "Inspect a model size");
  const key = node("div", "growthKey");
  key.append(node("span", "", state.path.map(shortName).join(" → ")));
  key.append(node("span", "", state.cap ? "Limit set to " + shortName(state.cap) : "This run"));
  const text = node("div", "growthReadout");
  text.setAttribute("aria-live", "polite");
  text.setAttribute("aria-atomic", "true");
  const heading = node("h3"),
    note = node("p");
  text.append(heading, note);
  const dimensions = node(
    "p",
    "growthHelp",
    "Each plate is a block. Each dot stands for four channels. More channels can track more patterns at once. More blocks let the learner combine them.",
  );
  box.append(hero, strip, key, text, dimensions);
  let current = initial,
    spread = 1,
    turn = 0;
  const paint = modelView(canvas);
  function shape(fast = false) {
    paint({ ...state.rows[current], spread, turn }, fast);
    control.textContent = spread ? "Stack blocks" : "Separate blocks";
    scene.setAttribute("aria-label", control.textContent);
  }
  scene.onclick = () => {
    spread = 1 - spread;
    shape();
  };
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  scene.onpointermove = (event) => {
    if (!still.matches && event.pointerType === "mouse" && !event.buttons) {
      const bounds = scene.getBoundingClientRect();
      turn = clamp((2 * (event.clientX - bounds.left)) / bounds.width - 1, -1, 1);
      shape(true);
    }
  };
  scene.onpointerleave = () => {
    if (turn) {
      turn = 0;
      shape();
    }
  };
  const items = state.rows.map((row, i) => {
    const choice = node("button");
    choice.type = "button";
    choice.setAttribute("role", "radio");
    choice.setAttribute("aria-label", row.tier + ", " + row.state.toLowerCase());
    choice.dataset.trained = String(row.reached);
    choice.dataset.limit = String(state.cap === row.tier);
    const title = shortName(row.tier);
    const label = node("span", "", title);
    label.dataset.short = compact[title] || title;
    choice.append(label);
    choice.onclick = () => select(i, true);
    choice.onkeydown = (event) => {
      const n = items.length;
      const next = {
        ArrowLeft: (i + n - 1) % n,
        ArrowRight: (i + 1) % n,
        ArrowUp: (i + n - 1) % n,
        ArrowDown: (i + 1) % n,
        Home: 0,
        End: n - 1,
      }[event.key];
      if (!Number.isInteger(next)) return;
      event.preventDefault();
      select(next, true);
    };
    strip.append(choice);
    return choice;
  });
  function select(index, focus) {
    current = index;
    items.forEach((item, i) => {
      item.tabIndex = i === index ? 0 : -1;
      item.setAttribute("aria-checked", String(i === index));
    });
    const row = state.rows[index];
    const { heading: title, detail } = growthNote(job, state, row);
    const parameters = row.parameters ? number(row.parameters) + " parameters" : null;
    stage.textContent = row.state;
    stage.dataset.planned = String(!row.reached);
    name.textContent = row.tier;
    count.hidden = !parameters;
    count.textContent = parameters || "";
    items[index].setAttribute(
      "aria-description",
      [
        parameters,
        row.channels + " channels",
        row.blocks + " blocks",
        row.simulations + " simulations per move",
      ]
        .filter(Boolean)
        .join(", "),
    );
    facts[0].textContent = number(row.channels);
    facts[1].textContent = number(row.blocks);
    facts[2].textContent = number(row.simulations);
    heading.textContent = title;
    note.textContent = detail;
    if (focus) items[index].focus({ preventScroll: true });
    shape();
  }
  info("Inside the learner", box);
  select(initial, false);
}

export function offerGrowth(job, info) {
  const button = $("exploreLearner");
  const state = sizeHistory(job);
  button.hidden = !state;
  button.onclick = state
    ? () => {
        const hovered = button.dataset.tier;
        const index = state.rows.findIndex(
          (row) => row.tier === (state.path.includes(hovered) ? hovered : state.last),
        );
        openGrowth(job, state, index, info);
      }
    : null;
}

// Only use measured checkpoints. Every trained tier must still have its endpoint,
// and the last observation must describe the games in the replay viewer.
export function masteryHistory(job) {
  const rows = job?.mastery,
    m = job?.metrics,
    scales = job?.scales;
  if (
    !m ||
    !job.curriculum ||
    job.retest ||
    job.retest_of ||
    !Array.isArray(rows) ||
    !Array.isArray(scales) ||
    !scales.length ||
    rows.length < 2 ||
    scales.length > 7 ||
    rows.length > 2 * scales.length ||
    new Set(scales.map((s) => s?.tier)).size !== scales.length
  )
    return null;
  let stage = 0,
    previous = 0;
  for (const r of rows) {
    const scale = scales[stage],
      end = scales[stage + 1]?.after_step ?? m.training_steps;
    if (
      !r ||
      !scale ||
      typeof r.tier !== "string" ||
      r.tier !== scale.tier ||
      !Number.isSafeInteger(r.training_steps) ||
      r.training_steps <= previous ||
      !(r.training_steps > scale.after_step && r.training_steps <= end) ||
      r.games !== m.games ||
      !Number.isSafeInteger(r.games) ||
      r.games < 1 ||
      !Number.isInteger(r.distinct_lines) ||
      r.distinct_lines < 1 ||
      !Number.isInteger(r.most_common_count) ||
      r.most_common_count < 1 ||
      r.most_common_count * r.distinct_lines < r.games ||
      r.most_common_count + r.distinct_lines > r.games + 1 ||
      !Number.isFinite(r.Mean_Effective_Decision_Volume) ||
      !Number.isFinite(r.Mean_Tension)
    )
      return null;
    previous = r.training_steps;
    if (previous === end) stage++;
  }
  const last = rows.at(-1);
  if (
    stage !== scales.length ||
    last.tier !== m.tier ||
    last.distinct_lines !== m.distinct_lines ||
    last.Mean_Tension !== m.Mean_Tension ||
    last.Mean_Effective_Decision_Volume !== m.Mean_Effective_Decision_Volume ||
    (last.bushnell_index ?? null) !== (m.bushnell_index ?? null)
  )
    return null;
  return rows;
}

export function masterySeries(job) {
  const rows = masteryHistory(job);
  if (!rows) return null;
  const total = job.metrics.training_games;
  const games = rows.map((r) => r.training_games);
  const series = { rows, title: job.title, metrics: job.metrics };
  if (games.at(-1) === total && games.every((n, i) => Number.isSafeInteger(n) && n > (games[i - 1] ?? 0)))
    return { ...series, counts: games, axis: "games" };

  // Older tier-only reports recorded games per completed learner iteration.
  // Never guess where partial collections occurred or mix the two counters.
  const times = job.learner_times;
  if (Array.isArray(times) && times.length === rows.length && Number.isSafeInteger(total)) {
    let count = 0,
      steps = 0;
    const counts = [];
    for (const [i, t] of times.entries()) {
      if (
        !t ||
        t.tier !== rows[i].tier ||
        !Number.isSafeInteger(t.games) ||
        t.games < 1 ||
        !Number.isSafeInteger(t.updates) ||
        steps + t.updates !== rows[i].training_steps
      )
        break;
      steps += t.updates;
      count += t.games;
      counts.push(count);
    }
    if (counts.length === rows.length && Number.isSafeInteger(count) && count <= total)
      return { ...series, counts, axis: "games", partial: total - count };
  }
  return { ...series, counts: rows.map((r) => r.training_steps), axis: "updates" };
}

// Recalculate from the raw axes. Saved indices may use a different reference.
export function compareMastery(current, other) {
  if (current?.axis !== "games" || other?.axis !== "games") return null;
  const ref = current.metrics.reference;
  const rows = other.rows.map((r) => {
    const x = r.Mean_Effective_Decision_Volume / ref?.decision_volume;
    const y = r.Mean_Tension / ref?.tension;
    const index =
      !Number.isFinite(x) || !Number.isFinite(y)
        ? null
        : Math.min(x, y) <= 0
          ? 0
          : Math.min(x, y) * (2 / (1 + Math.min(x, y) / Math.max(x, y)));
    return { ...r, bushnell_index: index };
  });
  return { ...other, rows };
}

export function masteryLayout(series, read, percentage = false) {
  const counts = series.flatMap((s) => s.counts);
  const values = series.flatMap((s) => s.rows.map(read));
  const first = Math.min(...counts),
    last = Math.max(...counts);
  const lo = Math.min(...values),
    hi = Math.max(...values);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.15;
  const bottom = lo >= 0 ? Math.max(0, lo - pad) : lo - pad;
  const top = percentage && hi <= 100 ? Math.min(100, hi + pad) : hi + pad;
  const x = (n) => (100 * Math.log(n / first)) / Math.log(last / first);
  const y = (v) => (100 * (top - v)) / (top - bottom);
  return { first, last, bottom, top, x, y };
}

function drawCurve(graph, series, metric, value, format, scoreText) {
  const [key, label, places] = metric;
  const read = (r) => value(r, key);
  const { first, last, bottom, top, x, y } = masteryLayout(series, read, places === "%");
  const paired = series.length > 1;
  const unit = series[0].axis === "games" ? "self-play games" : "training updates";
  const plot = node("div", "tierPlot");
  const readings = node("div", "curveReadings");
  const ticks = node("div", "curveTicks");
  const tick = (v) =>
    places === "%" ? percent(v / 100) : places ? scoreText(v, places) : number(+v.toFixed(1));
  for (const height of [top, (top + bottom) / 2, bottom]) {
    const grid = node("span", "curveGrid", tick(height));
    grid.style.top = y(height) + "%";
    plot.append(grid);
  }
  const mid = Math.round(Math.sqrt(first * last));
  const sparse = !paired && series[0].counts.every((n, i, counts) => !i || x(n) - x(counts[i - 1]) >= 28);
  const marks = sparse ? series[0].counts : [first, ...(x(mid) > 30 && x(mid) < 70 ? [mid] : []), last];
  for (const [i, count] of marks.entries()) {
    const tick = node("span", "", number(count));
    if (sparse) tick.append(node("strong", "", shortName(series[0].rows[i].tier)));
    tick.style.left = x(count) + "%";
    ticks.append(tick);
  }
  const dots = [];
  graph.classList.toggle("manyCurves", series.length > 2);
  const marksBySeries = [];
  let highlighted = null;
  const highlight = (active) => {
    if (series.length <= 2 || active === highlighted) return;
    highlighted = active;
    for (const [i, marks] of marksBySeries.entries())
      for (const mark of marks) mark.classList.toggle("dimCurve", active !== null && active !== i);
  };
  graph.onpointerleave = () => highlight(null);
  graph.onfocusout = () => highlight(null);
  for (const [index, s] of series.entries()) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    path.setAttribute("viewBox", "0 0 100 100");
    path.setAttribute("preserveAspectRatio", "none");
    path.setAttribute("aria-hidden", "true");
    const line = document.createElementNS(path.namespaceURI, "polyline");
    const coords = s.rows.map((r, i) => [x(s.counts[i]), y(read(r))]);
    line.setAttribute("points", coords.map((pair) => pair.join(",")).join(" "));
    line.setAttribute("vector-effect", "non-scaling-stroke");
    path.append(line);
    if (index) path.classList.add("peerCurve");
    if (s.color) path.style.color = s.color;
    if (series.length > 2 && index)
      path.style.strokeDasharray = ["", "6 3", "2 2", "8 2 2 2", "10 3", "3 2 3 4"][index];
    plot.append(path);
    const name = !paired
      ? ""
      : series[0].title === series[1].title
        ? index
          ? "Other run"
          : "This run"
        : s.title;
    const row = node("div", index ? "peerCurve" : "");
    if (s.color) row.style.color = s.color;
    const marks = [path, row];
    marksBySeries.push(marks);
    if (series.length > 2) {
      row.tabIndex = 0;
      row.onfocus = row.onpointerenter = row.onclick = () => highlight(index);
    }
    const title = node("strong"),
      detail = node("span"),
      amount = node("b");
    row.append(title, detail, amount);
    readings.append(row);
    let active = -1;
    const show = (i) => {
      active = i;
      const r = s.rows[i];
      title.textContent = name || (s.color ? s.title : r.tier);
      detail.textContent =
        (paired || s.color ? r.tier + " · " : "") +
        number(s.counts[i]) +
        (paired || s.color ? "" : " " + unit);
      amount.textContent = format(r, metric);
    };
    show(s.rows.length - 1);
    for (const [i, r] of s.rows.entries()) {
      const [left, height] = coords[i];
      if (!paired && s.rows[i + 1] && s.rows[i + 1].tier !== r.tier) {
        const rule = node("span", "curveChange");
        rule.style.left = left + "%";
        plot.append(rule);
      }
      const dot = node("button", index ? "peerCurve" : "");
      if (s.color) dot.style.color = s.color;
      marks.push(dot);
      dot.type = "button";
      dot.style.left = left + "%";
      dot.style.top = height + "%";
      dot.title = [name, r.tier, number(s.counts[i]) + " " + unit, label + " " + format(r, metric)]
        .filter(Boolean)
        .join(" · ");
      dot.setAttribute("aria-label", dot.title);
      dot.setAttribute("aria-pressed", String(i === s.rows.length - 1));
      const inspect = () => {
        highlight(index);
        if (active === i) return;
        show(i);
        for (const p of dots)
          if (p.index === index) p.dot.setAttribute("aria-pressed", String(p.dot === dot));
      };
      dot.onfocus = dot.onclick = dot.onpointerenter = inspect;
      dots.push({ dot, index, inspect, left, height });
      plot.append(dot);
    }
  }
  plot.onpointermove = (event) => {
    if (event.pointerType !== "mouse" || event.target.tagName === "BUTTON") return;
    const box = plot.getBoundingClientRect();
    const d = (p) =>
      Math.hypot(
        event.clientX - box.left - (box.width * p.left) / 100,
        event.clientY - box.top - (box.height * p.height) / 100,
      );
    dots.reduce((a, b) => (d(a) < d(b) ? a : b)).inspect();
  };
  const axis = node(
    "div",
    "curveAxis",
    (unit === "self-play games" ? "Self-play games" : "Training updates") + " · log scale",
  );
  graph.replaceChildren(plot, ticks, axis, readings);
}

// Early reports folded unfinished games into draws. Keep the saved figures intact.
export function outcomeRates(metrics) {
  const capped = metrics.P0_Truncated_Percentage ?? (metrics.truncated && metrics.games
    ? (100 * metrics.truncated) / metrics.games
    : 0);
  const draws = metrics.P0_Draw_Percentage;
  return { draws: metrics.P0_Truncated_Percentage == null ? Math.max(0, draws - capped) : draws, capped };
}

export function renderMastery(job, info, scoreText, peer = null) {
  const panel = $("mastery");
  if (!panel) return;
  const current = masterySeries(job);
  const prior = panel.dataset.run === job?.id ? panel.querySelector(".tierControl select")?.value : null;
  panel.dataset.run = job?.id || "";
  const classics = Array.isArray(peer);
  const others = classics ? peer : peer ? [peer] : [];
  const own =
    classics && current ? { ...current, title: job.title + " · This run", color: "var(--red)" } : current;
  const series = own ? [own, ...others] : others;
  const rows = series[0]?.rows;
  panel.replaceChildren();
  panel.hidden = !rows;
  if (!rows) {
    if (job?.mastery_unavailable) {
      panel.hidden = false;
      panel.append(
        node("p", "muted", "Earlier tiers could not be evaluated. Only the final result is shown."),
      );
    }
    return;
  }
  const m = job.metrics;
  const all = series.flatMap((s) => s.rows);
  const measures = [
    ["bushnell_index", "Bushnell index", 3],
    ["Mean_Effective_Decision_Volume", "Decision volume", 2],
    ["Mean_Tension", "Tension", 3],
    ["distinct_lines", "Distinct sequences"],
    ["most_common_count", "Top sequence", "%"],
    ["P0_Draw_Percentage", "Draws", "%"],
    ["P0_Win_Percentage", "Player 1 wins", "%"],
    ["P0_Loss_Percentage", "Player 2 wins", "%"],
    ["average_game_length", "Average turns", 2],
    ["Mean_Effective_Game_Length", "Effective turns", 2],
    ["Average_Effective_Branching_Factor", "Effective branching", 2],
    ["Mean_Shannon_Entropy", "Entropy (bits)", 3],
    ["Mean_Stakes", "Mean stakes", 4],
    ["Average_Value_Volatility", "Value volatility", 3],
    ["Average_Decisiveness_Percentage", "Before decision", "%"],
    ["truncated", "Move limit reached"],
    ["training_steps", "Training updates"],
  ].filter(([key]) => all.every((r) => Number.isFinite(r[key])));
  const value = (r, key) => {
    if (key === "P0_Draw_Percentage") return outcomeRates(r).draws;
    if (key === "most_common_count") return (100 * r[key]) / r.games;
    if (key === "Average_Decisiveness_Percentage") return 100 * r[key];
    return r[key];
  };
  const format = (r, [key, , places]) =>
    places === "%" ? percent(value(r, key) / 100) : places ? scoreText(r[key], places) : number(r[key]);
  const head = node("div", "reportHead");
  const tableButton = node("button", "link", "All checkpoints");
  tableButton.type = "button";
  tableButton.setAttribute("aria-haspopup", "dialog");
  function readings({ rows, counts, axis, partial, metrics: m, title }) {
    const table = node("table", "tierReadings");
    const tr = table.createTHead().insertRow();
    for (const title of ["Measure", ...rows.map((r) => r.tier)]) {
      const th = node("th", "", title);
      th.scope = "col";
      tr.append(th);
    }
    const body = table.createTBody();
    if (axis === "games") {
      const line = body.insertRow(),
        label = node("th", "", "Self-play games");
      label.scope = "row";
      line.append(label);
      for (const count of counts) line.insertCell().textContent = number(count);
    }
    for (const metric of measures) {
      const line = body.insertRow(),
        label = node("th", "", metric[1]);
      label.scope = "row";
      line.append(label);
      for (const r of rows) {
        const td = line.insertCell();
        td.textContent = format(r, metric);
        td.title = r.tier + " · " + value(r, metric) + (metric[2] === "%" ? "%" : "");
      }
    }
    const wrap = node("div", "tierReadingsWrap");
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", title + " metrics by checkpoint");
    wrap.append(table);
    const opening =
      m.opening_moves == null
        ? "Opening settings unavailable."
        : m.opening_moves
          ? "Samples the first " + number(m.opening_moves) + (m.opening_moves === 1 ? " move." : " moves.")
          : "Plays a most visited move from the start.";
    return [
      node("h3", "", title),
      node(
        "p",
        "muted",
        [
          number(m.games) + " games per checkpoint",
          m.mcts_simulations && number(m.mcts_simulations) + " simulations per move",
          m.seed != null && "Seed " + m.seed,
          m.max_moves && number(m.max_moves) + " move limit",
        ]
          .filter(Boolean)
          .join(" · "),
      ),
      wrap,
      opening +
        (partial
          ? " Counts cover completed learner iterations. The run total includes " +
            number(partial) +
            (partial === 1 ? " additional game." : " additional games.")
          : ""),
    ];
  }
  tableButton.onclick = () =>
    info(
      "Mastery curve",
      "Each checkpoint plays itself under its run’s final evaluation settings. Each doubling takes the same horizontal space. The Bushnell index measures game dynamics. Playing strength can rise as the index falls.",
      ...(series.length > 1 && m.reference ? ["All curves use the current run’s index reference."] : []),
      ...series.flatMap(readings),
      "Top sequence is the share of games with the most common complete move order at that checkpoint.",
    );
  head.append(node("h3", "", "Mastery curve"), tableButton);
  const control = node("div", "tierControl");
  const select = node("select");
  select.setAttribute("aria-label", "Mastery curve metric");
  for (const [key, label] of measures) select.add(new Option(label, key));
  if (measures.some(([key]) => key === prior)) select.value = prior;
  const count = [...new Set(series.map((s) => number(s.metrics.games)))].join(" / ");
  control.append(select, node("span", "muted", count + " games per point"));
  const graph = node("div", "tierGraph");
  select.onchange = () => drawCurve(graph, series, measures[select.selectedIndex], value, format, scoreText);
  select.onchange();
  panel.append(head, control, graph);
  if (peer && !classics) {
    const other = peer.metrics;
    const differences = [];
    if (m.opening_moves !== other.opening_moves) {
      const counts = [m.opening_moves, other.opening_moves].map((n) => n ?? "unknown");
      differences.push("sampled opening moves (" + counts.join(" vs ") + ")");
    }
    if (m.mcts_simulations !== other.mcts_simulations) differences.push("search budgets");
    if (m.decisive_threshold !== other.decisive_threshold) differences.push("decisive cutoffs");
    if (differences.length)
      panel.append(node("p", "muted", "Runs differ in " + differences.join(", ") + "."));
  }
}
