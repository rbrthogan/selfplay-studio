import { masterySeries, compareMastery, renderMastery } from "./studio-growth.js";
import { ruleReplay } from "./studio-rule-replay.js";
import { lengthComparison, turnShare } from "./studio-turns.js";
import { $, node, icon } from "./studio-board.js";
import { button, info, integer, fmt, scoreText, runPlan, predictionNote, GO_REFERENCE } from "./studio-report.js";

// A position selects a recorded game on one side. Opening the link must
// still wait for an explicit click before running either set of rules.
export function comparisonLink(hash) {
  const match =
    /^#(demo|[0-9a-f]{32})\/compare\/([0-9a-f]{32})(?:\/(this|other)\/game\/([1-9]\d{0,4})\/move\/(0|[1-9]\d{0,2}))?$/.exec(
      hash,
    );
  if (!match || match[1] === match[2]) return null;
  const [, id, peer, side, game, move] = match;
  if (!side) return { id, peer };
  if (id === "demo" || Number(game) > 10000 || Number(move) > 512) return null;
  return { id, peer, replay: { id: side === "this" ? id : peer, game: Number(game), move: Number(move) } };
}

export function comparisonHash(id, peer, replay) {
  const pair = `#${id}/compare/${peer}`;
  if (!replay || (replay.id !== id && replay.id !== peer)) return pair;
  const hash = `${pair}/${replay.id === id ? "this" : "other"}/game/${replay.game}/move/${replay.move}`;
  return comparisonLink(hash) ? hash : pair;
}

const measures = {
  bushnell_index: "Bushnell index",
  decision_volume: "Decision volume",
  tension: "Tension",
};

// Raw tension can be negative. Keep the zero of the scale in view on both sides.
export function compareScale(points, key) {
  const values = points.map((point) => point[key]).filter(Number.isFinite);
  const min = Math.min(0, ...values),
    max = Math.max(0, ...values);
  const at = (x) => 100 * ((x - min) / (max - min || 1));
  return { at, zero: at(0) };
}

function runLabel(p) {
  const date = p.created
    ? new Date(p.created * 1000).toLocaleString("en-GB", {
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "";
  return [runPlan(p), p.retest ? integer(p.mcts_simulations) + " sims · seed " + p.seed : "", date]
    .filter(Boolean)
    .join(" · ");
}

// Only expand ambiguous labels. Local runs are in library order.
export function runLabels(runs) {
  const labels = new Map(runs.map((r) => [r, runLabel(r)]));
  const groups = new Map();
  for (const run of runs) {
    const key = run.label + " · " + labels.get(run);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(run);
  }
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    const seeds = new Set(group.map((r) => r.training_seed ?? r.seed));
    for (const [i, run] of group.entries()) {
      const seed = run.training_seed ?? run.seed;
      const bySeed = seeds.size === group.length && !run.retest && Number.isInteger(seed);
      labels.set(run, labels.get(run) + (bySeed ? " · seed " + seed : " · #" + (i + 1)));
    }
  }
  return labels;
}

export function comparisonOption(run, label) {
  return [run.label, predictionNote(run.prediction_check) ? "Provisional" : "", label]
    .filter(Boolean)
    .join(" · ");
}

const resultKeys = ["first", "second", "draws"];
const resultLabels = ["First seat wins", "Second seat wins", "Draws", "Move limit"];

// Only draw individual games when full-precision rates give exact counts.
// A point has no replay order here. Each column groups its own results.
export function outcomeData(row, includeLimit = false) {
  const n = row.games;
  const counts = resultKeys.map((k) => row.outcomes?.[k]);
  const capped = row.outcomes?.truncated ?? 0;
  if (includeLimit || capped) {
    // Support comparison data embedded in older offline exports.
    if (counts[0] + counts[1] + counts[2] === n && Number.isInteger(counts[2])) counts[2] -= capped;
    counts.push(capped);
  }
  if (
    !Number.isInteger(n) ||
    n < 1 ||
    n > 10000 ||
    counts.some((c) => !Number.isInteger(c) || c < 0) ||
    counts.reduce((total, count) => total + count, 0) !== n
  )
    return null;
  const rates = counts.map((c) => (c === 0 ? "0%" : c === n ? "100%" : turnShare(c, n)));
  return { n, counts, rates };
}

function badges(canvas, stats, selected, individual) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { counts, n } = stats;
  const w = 340,
    h = individual ? 69 : 14;
  canvas.width = 3 * w;
  canvas.height = 3 * h;
  ctx.scale(3, 3);
  const columns = n === 500 ? 50 : Math.min(n, Math.max(14, Math.ceil(Math.sqrt(n * 5))));
  const rows = Math.ceil(n / columns);
  const stride = Math.min(w / columns, h / rows, 23);
  let index = 0;
  for (let i = 0; i < counts.length; i++) {
    ctx.fillStyle = ["#272724", "#a76008", "#77756e", "#277174"][i];
    ctx.globalAlpha = i === selected ? 1 : 0.22;
    if (!individual) {
      ctx.fillRect((index * w) / n, 0, (counts[i] * w) / n, h);
      index += counts[i];
      continue;
    }
    const size = stride * (i === selected ? 0.421 : 0.34);
    for (let k = 0; k < counts[i]; k++, index++) {
      const x = ((index % columns) + 0.5) * stride,
        y = (h - rows * stride) / 2 + (Math.floor(index / columns) + 0.5) * stride;
      ctx.beginPath();
      ctx.arc(x, y, size, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

function outcomeView(first, second) {
  const includeLimit = Boolean(first.outcomes?.truncated || second.outcomes?.truncated);
  const stats = [first, second].map((row) => outcomeData(row, includeLimit));
  if (stats.some((s) => !s)) return null;
  const dots = stats.every((s) => s.n <= 500);
  const root = node("section", "outcomeView");
  const controls = node("div", "outcomeControls");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "Inspect results for both runs");
  const split = node("div", "outcomeColumns");
  split.setAttribute("aria-live", "polite");
  split.setAttribute("aria-atomic", "true");
  const charts = [first, second].map((r, i) => {
    const col = node("div");
    const title = first.label !== second.label ? r.label : i ? "Other run" : "This run";
    const label = node("h4", "", title);
    const heading = node("div");
    const value = node("strong");
    const count = node("span");
    heading.append(value, count);
    const chart = node("canvas");
    chart.setAttribute("aria-hidden", "true");
    heading.className = "outcomeAmount";
    col.append(label, heading, chart);
    split.append(col);
    return { col, value, count, chart };
  });
  const switchers = resultLabels.slice(0, stats[0].counts.length).map((label, i) => {
    const choice = button(label, () => mark(i), "outcomeChoice");
    choice.prepend(node("span", ""));
    controls.append(choice);
    return choice;
  });
  const extra = [];
  if (includeLimit) extra.push("Games at the move limit ended without a result.");
  const key = node(
    "p",
    "outcomeNote",
    [
      dots
        ? "One dot per game, grouped by outcome."
        : "The bars show each result as a share of the games played.",
      ...extra,
    ].join(" "),
  );
  root.append(
    node("h3", "", "Seat outcomes"),
    node(
      "p",
      "outcomeNote",
      "The same model plays both seats in each run. Win rates are separate from the index.",
    ),
    controls,
    split,
    key,
  );
  function mark(index) {
    switchers.forEach((b, i) => b.setAttribute("aria-pressed", String(i === index)));
    stats.forEach((s, i) => {
      const { col, value, count, chart } = charts[i];
      const active = integer(s.counts[index]),
        total = integer(s.n);
      value.textContent = s.rates[index];
      count.textContent = active + " of " + total;
      col.setAttribute("role", "group");
      col.setAttribute("aria-label", resultLabels[index]);
      badges(chart, s, index, dots);
    });
  }
  mark(1);
  return root;
}

function signedChange(delta, places) {
  if (delta && Math.abs(delta) < 10 ** -places)
    return (delta < 0 ? "↓" : "↑") + scoreText(Math.abs(delta), places);
  return (delta > 0 ? "+" : "") + scoreText(delta, places);
}

// A common multiplier scale lets the eye compare relative movement across
// different units. Zero baselines and negative tension need signed changes.
export function pairReadings(left, right, reference) {
  const fields = [
    ["decision_volume", "Decision volume", "Spread across moves", 2],
    ["tension", "Tension", "Top move vs. average", 3],
    ["effective_length", "Effective turns", "Until play stays decisive", 2],
  ];
  if (reference) fields.push(["bushnell_index", "Bushnell index", "Both measures, scaled", 3]);
  const rows = fields.map(([key, label, meaning, places]) => {
    const a = left[key],
      b = right[key];
    const valid = Number.isFinite(a) && Number.isFinite(b);
    const change = valid ? signedChange(a - b, places) : "—";
    const multiple = valid && a >= 0 && b > 0 ? a / b : null;
    return { key, label, meaning, places, change, multiple };
  });
  const scale = rows.every((r) => Number.isFinite(r.multiple))
    ? compareScale([...rows, { multiple: 1 }], "multiple")
    : null;
  return { rows, scale };
}

function pairRuler(scale, selected, other) {
  const track = node("span", "pairRuler");
  track.setAttribute("aria-hidden", "true");
  if (![selected, other].every(Number.isFinite)) return track;
  const a = scale.at(selected),
    b = scale.at(other);
  track.style.setProperty("--origin", scale.zero + "%");
  track.style.setProperty("--selected", a + "%");
  track.style.setProperty("--other", b + "%");
  const line = node("i");
  line.style.left = Math.min(a, b) + "%";
  line.style.width = Math.abs(a - b) + "%";
  track.append(line, node("i", "pairHere"), node("i", "pairOther"));
  return track;
}

export function pairReference(reference, right) {
  if (!reference) return "";
  if (right.id && reference.reference_run === right.id && right.bushnell_index === 1)
    return "The other run is the reference, so its Bushnell index is 1 here.";
  if (reference.reference_run === GO_REFERENCE)
    return "Both indices use Go 9×9 XL as 1.000. The other run’s saved index may differ.";
  const scale = reference.reference_run === "human-games-20260813" ? "the August 2026" : "this run’s";
  return `Both indices use ${scale} reference. The other run’s saved index may differ.`;
}

function pairDynamics(left, right, reference, choose) {
  const { rows, scale } = pairReadings(left, right, reference);
  const table = node("table", "pairDynamics");
  table.setAttribute("aria-label", "Game dynamics");
  const head = table.createTHead().insertRow();
  const intro = node("th");
  intro.append(node("h3", "", "Game dynamics"), node("small", "", "Each model plays itself."));
  head.append(intro);
  const sameTitle = left.label === right.label;
  const current = sameTitle ? "This run" : left.label;
  const other = sameTitle ? "Other run" : right.label;
  for (const point of [left, right]) {
    const header = node("th");
    const here = point === left;
    const label = here ? current : other;
    const title = !here && choose ? button(label, () => choose(right.id)) : node("span", "", label);
    if (title.tagName === "BUTTON") title.append(icon("arrow"));
    title.prepend(node("i", here ? "pairHere" : "pairOther"));
    header.append(title, node("small", "", integer(point.games) + " games"));
    head.append(header);
  }
  const mode = node("select");
  mode.setAttribute("aria-label", "Comparison units");
  mode.add(new Option("Change", "change"));
  mode.add(new Option("Ratio", "ratio"));
  mode.options[1].disabled = !scale;
  if (scale) mode.value = "ratio";
  const compare = node("th");
  compare.append(mode);
  head.append(compare);
  for (const th of head.cells) th.scope = "col";
  const body = table.createTBody();
  const changes = rows.map(({ key, label, meaning, places, change, multiple }) => {
    const row = body.insertRow();
    const title = node("th");
    title.scope = "row";
    const box = node("div");
    const text = node("span", "", label);
    text.append(node("small", "", meaning));
    title.append(box);
    row.append(title);
    for (const point of [left, right]) row.insertCell().textContent = scoreText(point[key], places);
    const result = row.insertCell();
    return (ratio) => {
      const ruler = ratio
        ? pairRuler(scale, multiple, 1)
        : pairRuler(compareScale([left, right], key), left[key], right[key]);
      box.replaceChildren(text, ruler);
      result.textContent = ratio ? scoreText(multiple, multiple >= 10 ? 1 : 2) + "×" : change;
    };
  });
  const note = node("p", "pairDirection");
  note.setAttribute("aria-live", "polite");
  function update() {
    const ratio = mode.value === "ratio";
    for (const change of changes) change(ratio);
    note.textContent = ratio
      ? `${current} ÷ ${other}. Diamonds mark 1× on a shared scale. Ratios use unrounded scores.`
      : `${current} − ${other}. Each row uses its own scale.`;
    if (!scale) note.textContent += " Ratios need a positive baseline and nonnegative scores in every row.";
  }
  mode.onchange = update;
  update();
  const shared = pairReference(reference, right);
  return shared ? [table, note, node("p", "pairDirection", shared)] : [table, note];
}

function pairTable(left, right, reference) {
  const table = node("table", "pairTable");
  const head = table.createTHead().insertRow();
  const sameTitle = left.label === right.label;
  head.append(
    node("th", "", "Run details"),
    node("th", "", sameTitle ? "This run" : left.label),
    node("th", "", sameTitle ? "Other run" : right.label),
  );
  for (const cell of head.cells) cell.scope = "col";
  const body = table.createTBody();
  const amount = (n) => (Number.isFinite(n) ? integer(n) : "—");
  const fields = [
    ["Plan", runPlan],
    ["Training games", (p) => amount(p.training_games)],
    ["Optimizer updates", (p) => amount(p.training_steps)],
    ["Final model", (p) => p.tier || (p.profile === "preview" ? "Preview" : "—")],
    ["Training seed", (p) => p.training_seed ?? "—"],
    ["Evaluation seed", (p) => p.seed ?? "—"],
    ["Simulations per move", (p) => amount(p.mcts_simulations)],
    ["Sampled opening moves", (p) => amount(p.opening)],
    ["Evaluation games", (p) => amount(p.games)],
    [
      "First-player wins",
      (p) =>
        outcomeData(p)?.rates[0] ??
        (Number.isFinite(p.first_player_win_percent) ? fmt(p.first_player_win_percent, 1) + "%" : "—"),
    ],
    ["Second-player wins", (p) => outcomeData(p)?.rates[1] ?? "—"],
    ["Draws", (p) => outcomeData(p)?.rates[2] ?? "—"],
    ["Reached move limit", (p) => amount(p.outcomes?.truncated)],
    ["Turns per game", (p) => fmt(p.average_length, 2)],
    ["Decisive cutoff", (p) => fmt(p.decisive_threshold, 2)],
    ["Effective turns", (p) => scoreText(p.effective_length, 2)],
    ["Decision volume", (p) => scoreText(p.decision_volume, 3)],
    ["Tension", (p) => scoreText(p.tension, 4)],
  ];
  if (reference) fields.push(["Bushnell index", (p) => scoreText(p.bushnell_index, 5)]);
  for (const [label, show] of fields) {
    const values = [show(left), show(right)];
    if (values.every((v) => v === "—")) continue;
    const tr = body.insertRow();
    const name = node("th", "", label);
    name.scope = "row";
    tr.append(name);
    for (const text of values) tr.insertCell().textContent = text;
  }
  return table;
}

function historicalGames(data) {
  // A few archived reports predate the removal of the unconverged Chess result.
  return data.historical.points.filter((p) => p.game !== "chess");
}

function scoreBar(scale, score) {
  const track = node("div", "compareTrack");
  track.setAttribute("aria-hidden", "true");
  const bar = node("div");
  const end = scale.at(score);
  bar.style.left = Math.min(scale.zero, end) + "%";
  bar.style.width = Math.abs(end - scale.zero) + "%";
  bar.classList.toggle("negative", end < scale.zero);
  track.style.setProperty("--origin", scale.zero + "%");
  track.append(bar);
  return track;
}

// Match the Standard Nano → XLarge recipe. An archived score has neither a
// mean stake nor a learning curve, so it can only supply the two original axes.
const classicColors = {
  tictactoe: "#177263",
  connect4: "#315caf",
  checkers: "#945e06",
  othello: "#83408a",
  go9x9: "#394c55",
};

function eligible(p) {
  return (
    p.profile === "curriculum" &&
    !p.retest &&
    !p.custom_budget &&
    p.max_minutes == null &&
    p.tier === "XLarge" &&
    p.games === 500 &&
    p.mcts_simulations === 384 &&
    p.seed === 7 &&
    (p.training_seed ?? p.seed) === 7 &&
    p.decisive_threshold === 0.85 &&
    !predictionNote(p.prediction_check)
  );
}

function classicSeries(run, reference) {
  const m = run?.metrics;
  if (
    !m ||
    run.status !== "completed" ||
    run.legacy_ko ||
    run.retest_of ||
    (run.stop_reason && run.stop_reason !== "final_plateau_confirmed") ||
    !eligible({ ...run, ...m }) ||
    m.training_simulations !== 384 ||
    !Number.isFinite(m.Mean_Stakes) ||
    !Number.isInteger(m.standard_opening_moves) ||
    m.opening_moves !== m.standard_opening_moves ||
    (run.retest_standard_opening != null && m.opening_moves !== run.retest_standard_opening) ||
    !Array.isArray(run.scales) ||
    run.scales.map((s) => s?.tier).join() !== "Nano,Micro,Small,Medium,Large,XLarge"
  )
    return null;
  const series = masterySeries(run);
  if (series?.axis !== "games" || series.partial) return null;
  return compareMastery({ axis: "games", metrics: { reference } }, series);
}

export function classicComparison(job, data, runs = []) {
  const current = {
    ...data.selected,
    stakes: job.metrics.Mean_Stakes,
    source:
      job.id === "demo"
        ? "Example"
        : predictionNote(job.metrics.prediction_check)
          ? "This run · provisional"
          : "This run",
    current: true,
    color: "var(--red)",
  };
  const points = [current],
    curves = [],
    pending = [],
    notes = [];
  const library = new Map();
  // Shipped measurements take precedence. Studio lists local runs newest first.
  for (const run of [...(data.classics ?? []), ...runs, job]) {
    const game = run?.metrics?.game;
    if (!game || library.has(game)) continue;
    const series = classicSeries(run, data.reference);
    if (!series) continue;
    library.set(game, series);
    if (run.comparison_note) notes.push(run.comparison_note);
  }
  const own = classicSeries(job, data.reference);
  for (const previous of historicalGames(data)) {
    const { game } = previous;
    const label = game === "tictactoe" ? "Tic-tac-toe" : previous.label;
    const color = classicColors[game];
    const series = library.get(game);
    if (!series) {
      points.push({ ...previous, color, source: "Aug 2026" });
      pending.push(label);
      continue;
    }
    const m = series.metrics;
    // A report of the benchmark itself only needs one mark and one curve.
    if (
      own &&
      current.game === game &&
      own.rows.length === series.rows.length &&
      own.rows.every(
        (r, i) =>
          r.training_games === series.counts[i] &&
          r.Mean_Stakes === series.rows[i].Mean_Stakes &&
          r.Mean_Tension === series.rows[i].Mean_Tension &&
          r.Mean_Effective_Decision_Volume === series.rows[i].Mean_Effective_Decision_Volume,
      )
    )
      continue;
    curves.push({ ...series, title: label, color });
    points.push({
      game,
      label,
      color,
      source: "Nano–XL",
      stakes: m.Mean_Stakes,
      decision_volume: m.Mean_Effective_Decision_Volume,
      tension: m.Mean_Tension,
      bushnell_index: series.rows.at(-1).bushnell_index,
    });
  }
  return { points, curves, pending, notes };
}

export async function localClassics(data, loadRun) {
  if (!loadRun) return [];
  // Local results are newest first. A later short curriculum or a stale
  // library entry must not displace a complete run of the same game.
  const find = async ({ game }) => {
    if (data.classics?.some((run) => run.game === game)) return null;
    for (const p of data.local) {
      if (p.game !== game || !eligible(p)) continue;
      try {
        const run = await loadRun(p.id);
        if (run?.id === p.id && run.metrics?.game === game && classicSeries(run, data.reference)) return run;
      } catch {
        // The run can be archived between the library and detail requests.
      }
    }
    return null;
  };
  return (await Promise.all(historicalGames(data).map(find))).filter(Boolean);
}

function classicName(p) {
  const name = node("span", "", p.label);
  name.append(" ", node("small", "", p.source));
  return name;
}

function classicBars(points, key) {
  const chart = node("div", "archivePlot");
  const scale = compareScale(points, key);
  for (const p of points.filter((p) => Number.isFinite(p[key])).sort((a, b) => b[key] - a[key])) {
    const row = node("div", p.current ? "isCurrent" : "");
    row.style.setProperty("--series", p.color);
    row.append(classicName(p), scoreBar(scale, p[key]), node("b", "", scoreText(p[key], 4)));
    chart.append(row);
  }
  return chart;
}

function classicScatter(points, key) {
  const volume = key === "decision_volume";
  const xName = volume ? "Decision volume" : "Mean stakes";
  const measured = points.filter((p) => Number.isFinite(p[key]) && Number.isFinite(p.tension));
  const graph = node("div", "tierGraph classicScatter");
  const plot = node("div", "tierPlot");
  const ticks = node("div", "curveTicks");
  const table = node("div", "classicValues");
  table.append(
    node("span", "", "Game"),
    node("span", "", volume ? "Volume" : "Stakes"),
    node("span", "", "Tension"),
  );
  const range = (field) => {
    const values = measured.map((p) => p[field]);
    const lo = Math.min(0, ...values),
      hi = Math.max(0, ...values);
    // Give boundary points room and round ticks outwards, including negative tension.
    if (lo === hi) return { lo: 0, span: 1 };
    const step = 10 ** Math.floor(Math.log10(hi - lo)) / 5;
    const min = Math.floor((lo * 1.05) / step) * step;
    return { lo: min, span: Math.ceil((hi * 1.05) / step) * step - min };
  };
  const x = range(key),
    y = range("tension");
  for (const f of [0, 0.5, 1]) {
    const line = node("span", "curveGrid", scoreText(y.lo + f * y.span, 3));
    line.style.top = (1 - f) * 100 + "%";
    plot.append(line);
    const tick = node("span", "", scoreText(x.lo + f * x.span, volume ? 1 : 4));
    tick.style.left = f * 100 + "%";
    ticks.append(tick);
  }
  const pairs = [];
  const highlight = (point) => {
    for (const { p, row, dot } of pairs) {
      row.classList.toggle("highlight", p === point);
      dot?.setAttribute("aria-pressed", String(p === point));
    }
  };
  for (const p of points) {
    const show = () => highlight(p);
    const here = measured.includes(p);
    const row = here ? button("", show) : node("div");
    row.className = "classicRow" + (p.current ? " isCurrent" : "");
    row.style.setProperty("--series", p.color);
    const a = scoreText(p[key], volume ? 2 : 5),
      b = scoreText(p.tension, 4);
    row.append(classicName(p), node("b", "", a), node("b", "", b));
    table.append(row);
    if (!here) continue;
    const dot = button("", show, p.current ? "" : "peerCurve");
    dot.style.left = (100 * (p[key] - x.lo)) / x.span + "%";
    dot.style.top = 100 * (1 - (p.tension - y.lo) / y.span) + "%";
    dot.style.color = p.color;
    dot.title = [p.label, p.source, xName + " " + a, "Tension " + b].join(" · ");
    dot.setAttribute("aria-label", dot.title);
    dot.onfocus = dot.onpointerenter = row.onfocus = row.onpointerenter = show;
    pairs.push({ p, row, dot });
    plot.append(dot);
  }
  highlight(measured[0]);
  if (measured.length)
    graph.append(node("div", "classicY", "Tension"), plot, ticks, node("div", "curveAxis", xName));
  graph.append(table);
  return graph;
}

function classicChart(root, data, comparison, open) {
  const { points, pending, notes } = comparison;
  const head = node("div", "reportHead");
  const explore = button("Compare games ↗", () => open(key === "stakes" ? "tension" : key), "link");
  explore.setAttribute("aria-haspopup", "dialog");
  head.append(node("h3", "", "Classic games"), explore);
  const control = node("div", "classicTabs");
  control.setAttribute("role", "group");
  control.setAttribute("aria-label", "Compare with classic games");
  const chart = node("div");
  const note = node("p", "muted");
  let key;
  const show = (field) => {
    key = field;
    root.parentNode.dataset.measure = field;
    for (const tab of control.children) tab.setAttribute("aria-pressed", String(tab.value === key));
    chart.replaceChildren(key === "bushnell_index" ? classicBars(points, key) : classicScatter(points, key));
    const explanation =
      key === "stakes"
        ? "Stakes are averaged per turn. Tension weights stakes by effective game length." +
          (pending.length ? " August results have no recorded mean stakes." : "")
        : pending.length
          ? "August scores cover 500 games each. Their training budgets are unknown."
          : "Each classic played 500 evaluation games at XLarge.";
    const baseline = key === "bushnell_index" && data.reference?.reference_run === GO_REFERENCE
      ? "Go 9×9 XL sets the reference at 1.000."
      : "";
    note.textContent = [baseline, explanation, ...notes].filter(Boolean).join(" ");
  };
  for (const [field, label] of [
    ["bushnell_index", "Bushnell index"],
    ["stakes", "Stakes vs tension"],
    ["decision_volume", "Volume vs tension"],
  ]) {
    if (field === "bushnell_index" && !data.reference) continue;
    const tab = button(label, () => show(field));
    tab.value = field;
    control.append(tab);
  }
  const previous = root.parentNode.dataset.measure;
  show(
    [...control.children].some((tab) => tab.value === previous)
      ? previous
      : data.reference
        ? "bushnell_index"
        : "decision_volume",
  );
  root.append(head, control, chart, note);
}

function curvePicker(job, data, loadRun, { curves, pending }) {
  const panel = $("mastery");
  const current = masterySeries(job);
  if (!panel || current?.axis === "updates") return;
  if (!current && !curves.length) {
    renderMastery(job, info, scoreText);
    return;
  }
  const peers = current && loadRun ? data.local.filter((p) => p.profile === "curriculum" && !p.retest) : [];
  const labels = runLabels(peers);
  const pick = node("select");
  pick.setAttribute("aria-label", "Compare mastery curves");
  pick.add(new Option("All classic games", "all"));
  if (current) pick.add(new Option("This run only", ""));
  for (const p of peers) {
    const duplicate = peers.some((q) => q !== p && q.label === p.label);
    pick.add(new Option(comparisonOption(p, duplicate ? labels.get(p) : ""), p.id));
  }
  const label = node("label", "curvePicker", "Compare with");
  const note = node("p", "muted");
  note.setAttribute("role", "status");
  label.append(pick);
  const draw = (peer, message = "") => {
    const focused = document.activeElement === pick;
    renderMastery(job, info, scoreText, peer);
    if (pick.length > 1) panel.querySelector(".reportHead").after(label);
    if (focused) pick.focus({ preventScroll: true });
    note.textContent = message;
    if (message) panel.append(note);
  };
  let request = 0;
  pick.onchange = async () => {
    const token = ++request;
    const id = pick.value;
    $("gameContext").dataset.peer = id;
    if (id === "all") {
      const messages = [];
      if (!current) messages.push("This run has no recorded curve. Showing measured classics.");
      if (pending.length) messages.push("Awaiting curves for " + pending.join(", ") + ".");
      draw(curves, messages.join(" "));
      return;
    }
    if (!id) return draw(null);
    draw(null, "Loading checkpoints…");
    try {
      const other = await loadRun(id);
      if (token !== request || !pick.isConnected) return;
      const peer = other.id === id && compareMastery(current, masterySeries(other));
      if (!peer) {
        note.textContent =
          "This run has no curve with recorded game counts. Compare its final score in Compare games.";
        return;
      }
      draw(
        peer,
        predictionNote(other.metrics.prediction_check)
          ? "The other run’s model check flagged a provisional score."
          : "",
      );
    } catch {
      if (token === request) note.textContent = "Couldn’t load the other run. Select it again to retry.";
    }
  };
  const previous = $("gameContext").dataset.peer;
  if ([...pick.options].some((option) => option.value === previous)) pick.value = previous;
  else if (data.curve && compareMastery(current, masterySeries(data.curve))) pick.value = data.curve.id;
  pick.onchange();
}

// A failed or delayed comparison must never block the score or a replay.
export async function showGameContext(job, load, open, loadRun) {
  const panel = $("gameContext");
  if (!panel) return;
  const root = node("div");
  if (panel.dataset.run !== job.id) {
    panel.dataset.run = job.id;
    delete panel.dataset.measure;
    delete panel.dataset.peer;
  }
  panel.replaceChildren(root);
  panel.hidden = true;
  if (!job.metrics || !load) return;
  let data;
  try {
    data = await load();
  } catch {
    return;
  }
  if (!root.isConnected || data.selected.id !== job.id) return;
  const runs = await localClassics(data, loadRun);
  if (!root.isConnected) return;
  const comparison = classicComparison(job, data, runs);
  classicChart(root, data, comparison, open);
  panel.hidden = false;
  curvePicker(job, data, loadRun, comparison);
}

// Keep the comparison handy when a designer closes it to inspect a replay.
// Only remember the last live view in this tab. An explicit link takes priority.
let lastView;
export function compareGames(data, choose, align, savePair, loadTurns) {
  const { selected, local, reference } = data;
  const benchmarks = historicalGames(data);
  let key = data.historyMetric || (reference ? "bushnell_index" : "decision_volume");
  const panel = node("div", "gameCompare");
  const controls = node("div", "compareTop");
  const tabs = node("div", "compareTabs");
  tabs.setAttribute("role", "group");
  tabs.setAttribute("aria-label", "Measurement");
  for (const [field, label] of Object.entries(measures)) {
    if (field === "bushnell_index" && !reference) continue;
    const b = button(label, () => {
      if (key !== field) {
        key = field;
        render(true);
      }
    });
    b.dataset.measure = field;
    tabs.append(b);
  }
  const sources = node("select", "compareSource");
  sources.setAttribute("aria-label", "Compare with");
  sources.add(new Option("Historical games", "historical"));
  const bundled = selected.id === "offline";
  const previousView =
    !bundled && !data.focusPeer && lastView?.run === selected.id && local.some((p) => p.id === lastView.peer)
      ? lastView
      : null;
  const initialPeer = data.focusPeer || previousView?.peer || data.peerId || data.compare_with;
  if (!bundled) {
    sources.add(new Option("My runs (" + integer(local.length) + ")", "local"));
    sources.options[1].disabled = local.length === 0;
  }
  if (local.length) {
    sources.add(
      new Option(bundled && selected.label !== local[0].label ? "Both designs" : "Two runs", "pair"),
    );
    if (bundled || local.some((p) => p.id === initialPeer)) sources.value = "pair";
  }
  if (previousView) sources.value = previousView.source;
  if (data.historyMetric) sources.value = "historical";
  sources.disabled = sources.options.length === 1;
  const picker = node("div", "pairPick");
  const peer = node("select");
  peer.setAttribute("aria-label", "Other run");
  const labels = runLabels([selected, ...local]);
  for (const run of local) peer.add(new Option(comparisonOption(run, labels.get(run)), run.id));
  const same =
    local.find((p) => p.id === initialPeer) ||
    local.find((p) => p.profile === selected.profile && p.games === selected.games);
  if (same) peer.value = same.id;
  const include = node("label");
  const showHistory = node("input");
  showHistory.type = "checkbox";
  showHistory.checked = previousView?.history ?? (bundled && !data.focusPeer);
  include.append(showHistory, document.createTextNode("Include historical games"));
  if (!bundled) picker.append(peer);
  picker.append(include);
  const extra = node("div", "pairFacts");
  peer.onchange = showHistory.onchange = () => render(false);
  sources.onchange = () => render(false);
  controls.append(tabs, sources, picker);
  const dynamics = node("div", "pairOverview");
  const plot = node("div", "comparePlot");
  const rows = node("div", "compareRows");
  const notes = node("div", "compareNotes");
  const header = node("div", "compareRow compareHead");
  header.append(
    node("span", "", "Design"),
    node("span", "", "Games"),
    node("span"),
    node("span", "", "Value"),
  );
  const state = node("p", "visuallyHidden");
  state.setAttribute("role", "status");
  function render(reorder = false) {
    const previous = new Map();
    if (reorder && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      for (const el of rows.children) previous.set(el.dataset.id, el.getBoundingClientRect().top);
    }
    if (!bundled) {
      lastView = {
        run: selected.id,
        source: sources.value,
        peer: peer.value,
        history: showHistory.checked,
      };
    }
    const mine = sources.value === "local";
    for (const b of tabs.children) b.setAttribute("aria-pressed", b.dataset.measure === key);
    const other = sources.value === "pair" && local.find((p) => p.id === peer.value);
    const history = !mine && (!other || showHistory.checked);
    picker.hidden = extra.hidden = dynamics.hidden = !other;
    plot.hidden = Boolean(other && !history);
    if (other && !plot.contains(tabs)) plot.prepend(tabs);
    if (!other && !controls.contains(tabs)) controls.prepend(tabs);
    // Changing axes does not change the inspected outcome or its keyboard focus.
    if (!other) {
      extra.replaceChildren();
      dynamics.replaceChildren();
      delete extra.dataset.compared;
    } else if (extra.dataset.compared !== other.id) {
      extra.dataset.compared = other.id;
      dynamics.replaceChildren(...pairDynamics(selected, other, reference, !bundled && choose));
      if (loadTurns || data.lengths)
        dynamics.append(lengthComparison(selected, other, loadTurns || ((id) => data.lengths[id])));
      if (bundled && data.boards) {
        const { source: id, number: game, move } = data.boards;
        const replay = ruleReplay(selected, other, 0, null, null, { id, game, move, boards: data.boards });
        dynamics.append(replay.box);
      }
      if (!bundled && savePair) dynamics.append(savePair(other));
      const outcomes = outcomeView(selected, other);
      extra.replaceChildren(...(outcomes ? [outcomes] : []), pairTable(selected, other, reference));
    }
    const points = [
      selected,
      ...(mine ? local : []),
      ...(other ? [other] : []),
      ...(history ? benchmarks : []),
    ].sort((a, b) => b[key] - a[key]);
    const scale = compareScale(points, key);
    rows.replaceChildren();
    for (const point of points) {
      const active = point === selected;
      const row = node("div", "compareRow" + (active ? " isCurrent" : point === other ? " isPeer" : ""));
      row.dataset.id = point.id || point.game;
      const name = node("div", "comparedGame");
      const title =
        !active && !bundled && point.id
          ? button(point.label, () => choose(point.id))
          : node("span", "", point.label);
      if (title.tagName === "BUTTON") title.append(icon("arrow"));
      name.append(title);
      if (active) name.append(node("small", "", point.id === "demo" ? "Example" : "This run"));
      if (point === other) name.append(node("small", "", "Other run"));
      const warning = predictionNote(point.prediction_check);
      if (warning) {
        const flag = node("small", "provisional", "Provisional");
        flag.title = warning;
        name.append(flag);
      }
      if (mine || (other && point.id && !bundled))
        name.append(node("small", "compareDate", labels.get(point)));
      const track = scoreBar(scale, point[key]);
      const value = scoreText(point[key], key === "decision_volume" ? 2 : 3);
      row.append(name, node("span", "comparedCount", integer(point.games)), track, node("b", "", value));
      rows.append(row);
    }
    const search = selected.mcts_simulations,
      alternative = other?.mcts_simulations;
    const context = !(search && alternative)
      ? "The table below lists the training and search settings recorded for these runs."
      : search === alternative
        ? `Both runs used ${integer(search)} search simulations per move in evaluation.`
        : `This run used ${integer(search)} search simulations per move in evaluation. The other used ${integer(alternative)}.`;
    const detail = history
      ? "August 2026 self-play. Each historical game has 500 evaluations. Training budgets are unknown."
      : mine
        ? "Finished runs on this machine. Open a game to inspect its training and search settings."
        : context;
    const hint =
      key === "bushnell_index"
        ? "Every score uses this run’s reference scale. Model strength can change the result."
        : key === "decision_volume"
          ? "Decision volume multiplies each game’s average visit entropy across all turns by its effective length."
          : "Tension multiplies the most visited move’s average advantage across all turns by each game’s effective length.";
    const reading = plot.hidden
      ? "Decision volume tracks how widely search visits spread across moves. Tension tracks how much the most visited move gains over the average. Both are weighted by effective turns."
      : hint;
    notes.replaceChildren(node("p", "", detail), node("p", "", reading));
    for (const point of [other, selected]) {
      const caution = predictionNote(point?.prediction_check);
      if (!caution) continue;
      const title =
        selected.label === other?.label ? (point === selected ? "This run" : "Other run") : point.label;
      const note = node("p", "pairCaution");
      note.append(node("strong", "", title), " · ", caution, " Treat these results as provisional.");
      notes.prepend(note);
    }
    if (bundled && other)
      notes.prepend(
        node(
          "p",
          "pairModel",
          data.boards
            ? "This file includes replays from this run, a summary of the other run and one line played under both rules."
            : selected.label === other.label
              ? "Replays from this run. The other run includes only a summary."
              : `This file includes ${selected.label} replays and a summary of ${other.label}.`,
        ),
      );
    if (other && (other.same_model || (!bundled && other.id === data.peerId))) {
      const existing = notes.querySelector(".pairModel");
      if (existing) existing.append(" Both evaluations used the same saved model.");
      else notes.prepend(node("p", "pairModel", "Both evaluations used the same saved model."));
    }
    if (
      align &&
      other &&
      !bundled &&
      Number.isInteger(other.seed) &&
      Number.isInteger(other.mcts_simulations) &&
      Number.isInteger(other.games) &&
      (selected.seed !== other.seed || search !== alternative || selected.games !== other.games)
    ) {
      const match = button("Copy the other run’s evaluation settings", () => align(other), "link pairMatch");
      match.title = "Review the game count, simulations, opening moves and seed before starting.";
      match.append(icon("arrow"));
      notes.append(match);
    }
    state.textContent = plot.hidden
      ? `Game dynamics · ${selected.label} and ${other.label}`
      : `${measures[key]} · ${sources.selectedOptions[0].label} · ${points.length} rows`;
    if (previous.size) {
      const shifts = Array.from(
        rows.children,
        (el) => previous.get(el.dataset.id) - el.getBoundingClientRect().top,
      );
      Array.from(rows.children).forEach((el, i) => {
        if (shifts[i])
          el.animate([{ transform: `translateY(${shifts[i]}px)` }, { transform: "translateY(0px)" }], {
            duration: 380,
            easing: "cubic-bezier(.16,1,.3,1)",
          });
      });
    }
  }
  plot.append(header, rows);
  panel.append(controls, dynamics, plot, notes, extra, state);
  render();
  info("Compare games", panel);
  if (bundled && data.boards) {
    const saved = dynamics.querySelector(".savedRuleReplay");
    saved?.scrollIntoView({ block: "center" });
    saved?.querySelector("summary")?.focus({ preventScroll: true });
  }
}
