import { $, node } from "./studio-board.js";

// Compare the saved number to a diagnostic reading, without editing the score,
// changing a reference or running any user-provided rules in this page.
// Rounding an early decision to zero can make a rare unsettled game disappear.
export function scoreText(value, places = 3) {
  if (!Number.isFinite(value)) return "—";
  const unit = (10 ** -places).toFixed(places);
  if (value && Math.abs(value) < Number(unit)) return value < 0 ? ">−" + unit : "<" + unit;
  return value.toFixed(places);
}
const fixed = (number, places = 2) => scoreText(number, places);
function add(tag, root, attrs = {}) {
  const shape = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) shape.setAttribute(k, String(v));
  root.append(shape);
  return shape;
}
function action(text, click) {
  const el = node("button", "link", text);
  el.type = "button";
  el.onclick = click;
  return el;
}

// Evaluation replays preserve the first maximum in the raw visit vector,
// including ties. Bushnell uses the first decision of each real turn.
// A dip back below the cutoff keeps every turn through that dip in the length.
export function cutoffPosition(frames, point, cutoff) {
  if (!point?.turns || point.moves !== frames?.length - 1) return null;
  let turns = 0,
    effective = 0,
    move;
  for (let i = 1; i < frames.length; ++i) {
    const f = frames[i];
    if (turns && f.turn === turns) continue;
    turns++;
    if (f.turn !== turns || !Number.isInteger(f.total_visits) || f.total_visits < 0) return null;
    const value = f.total_visits === 0 ? 0 : f.candidates?.[0]?.value;
    if (!Number.isFinite(value)) return null;
    if (Math.abs(value) < cutoff) {
      effective = turns;
      move = undefined;
    } else move ??= i;
  }
  return turns === point.turns ? { effective, move: move ?? point.moves } : null;
}

function replayStrip(viewer, saved) {
  const { job, frames, last } = viewer;
  if (!last?.startsWith("g") || !viewer.done || viewer.loading) return;
  const point = viewer.points?.find((p) => p.game === Number(last.slice(1)));
  const start = cutoffPosition(frames, point, saved);
  if (!start || start.effective !== point.effective_turns) return;

  const name = "Game " + point.game;
  let target;
  const button = action("", () => {
    if (viewer.job?.id !== job.id || viewer.last !== last || viewer.loading || viewer.frames !== frames) {
      button.disabled = true;
      button.removeAttribute("aria-label");
      button.textContent = "The replay changed. Reopen this view to inspect it.";
      return;
    }
    $("info").close();
    viewer.jump(target);
    $("seek").focus({ preventScroll: true });
    $("viewer").scrollIntoView({ block: "nearest" });
  });
  button.classList.add("cutReplay");
  const count = node("strong"),
    jump = node("span", "cutTarget");
  button.append(node("b", "", name), count);

  // The ink tick stays on the saved length while the orange needle travels.
  const svg = add("svg", button, {
    viewBox: "0 0 460 25",
    preserveAspectRatio: "none",
    "aria-hidden": true,
  });
  const step = 452 / point.turns,
    x = (i) => 4 + i * step;
  const track = { x1: x(0), y1: 12, y2: 12, "stroke-width": 12 };
  if (step > 5) track["stroke-dasharray"] = step - 2 + " 2";
  add("line", svg, { ...track, x2: x(point.turns), stroke: "#d9d8cd" });
  const fill = add("line", svg, { ...track, stroke: "#176c54" });
  const reference = x(start.effective);
  add("path", svg, { d: `M${reference} 6 V22 m-4 0 h8`, stroke: "#272721", "stroke-width": 2 });
  const needle = add("path", svg, { d: "M-4 0 H4 L0 5 Z M-1.25 4 H1.25 V18 H-1.25 Z", fill: "#fb4c1b" });
  button.append(node("span", "cutSaved", "Saved " + start.effective), jump);
  function show(cutoff) {
    if (button.disabled) return "";
    const { effective, move } = cutoffPosition(frames, point, cutoff);
    target = move;
    count.textContent = `${effective} / ${point.turns} effective turns`;
    const where = effective === point.turns ? "Final move " : "Decisive from move ";
    jump.textContent = where + move + " →";
    button.setAttribute(
      "aria-label",
      `${name}, ${count.textContent}. Saved length ${start.effective}. ${where}${move}. Jump to move ${move}.`,
    );
    fill.setAttribute("x2", x(effective));
    needle.setAttribute("transform", `translate(${x(effective)} 0)`);
    return `, ${name}, ${effective} of ${point.turns} effective turns`;
  }
  return { button, show };
}

export async function exploreCutoffs(viewer, m, info, back) {
  const run = viewer.job;
  viewer.pause();
  const panel = node("section", "cutStudy");
  const hint = node("p", "muted", "Reading the recorded searches…");
  hint.setAttribute("role", "status");
  const leave = action("← Reading the index", () => {
    back();
    document.querySelector(".cutJump")?.focus({ preventScroll: true });
  });
  panel.append(hint, leave);
  info("Decisive cutoff", panel);
  try {
    const rows = run.cutoffs || (await viewer.request(`/${run.id}/cutoffs`));
    if (!panel.isConnected || !$("info").open || viewer.job?.id !== run.id) return;
    const initial = rows.findIndex((r) => r.cutoff === m.decisive_threshold);
    if (initial < 0 || rows.length !== 51) throw Error("This run has no saved cutoff reading.");
    const saved = rows[initial];
    const label = node("label", "cutLabel", "Try a different cutoff");
    label.htmlFor = "cutProbe";
    const readout = node("strong");
    label.append(readout);
    const chart = node("div", "cutPlot");
    const width = 460,
      height = 118,
      left = 10,
      right = 450,
      base = height - 9;
    const svg = add("svg", chart, { viewBox: "0 0 " + width + " " + height, "aria-hidden": true });
    const px = (i) => left + ((right - left) * i) / 50;
    const ceiling = Math.max(1, ...rows.map((r) => r.turns));
    const py = (i) => base - ((base - 10) * rows[i].turns) / ceiling;
    for (const fraction of [0, 0.5, 1]) {
      const y = base - (base - 10) * fraction;
      add("line", svg, { x1: left, x2: right, y1: y, y2: y, stroke: "#c3c0b5", "stroke-dasharray": "2 3" });
    }
    const coords = rows.map((r, i) => px(i) + "," + py(i)).join(" L");
    add("path", svg, {
      d: "M" + coords + " L" + right + "," + base + " H" + left + " Z",
      fill: "#15715618",
      stroke: "none",
    });
    add("path", svg, {
      d: "M" + coords,
      fill: "none",
      stroke: "#176c54",
      "stroke-width": 3,
      "stroke-linejoin": "round",
    });
    add("line", svg, {
      x1: px(initial),
      x2: px(initial),
      y1: 2,
      y2: base,
      stroke: "#20221b",
      "stroke-dasharray": "3 3",
      "stroke-width": 1.5,
    });
    add("circle", svg, {
      cx: px(initial),
      cy: py(initial),
      r: 5,
      fill: "#282722",
      stroke: "#fff9e9",
      "stroke-width": 2,
    });
    const marker = add("line", svg, { y1: 2, y2: base, stroke: "#ef4616", "stroke-width": 1.7 });
    const dot = add("circle", svg, { r: 6, fill: "#ff4d1e", stroke: "#fff9e9", "stroke-width": 2 });
    const probe = node("input");
    probe.id = "cutProbe";
    probe.type = "range";
    probe.min = ".50";
    probe.max = "1";
    probe.step = ".01";
    chart.append(probe);
    const ticks = node("div", "cutTicks");
    for (let i = 0; i < rows.length; i += 10) ticks.append(node("span", "", fixed(rows[i].cutoff)));
    const legend = node("div", "cutLegend");
    legend.append(
      node("span", "", "Mean effective turns"),
      action("Reset to " + fixed(saved.cutoff), () => select(initial)),
    );
    const table = node("table", "cutTable");
    const titles = table.createTHead().insertRow();
    const body = table.createTBody();
    for (const item of ["Measure", "Saved", "Exploring"]) titles.append(node("th", "", item));
    const displays = [];
    const row = (name, key, format = (number) => fixed(number)) => {
      const tr = body.insertRow(),
        title = node("th", "", name);
      title.scope = "row";
      tr.append(title);
      tr.insertCell().textContent = format(saved[key]);
      const value = tr.insertCell();
      displays.push((r) => (value.textContent = format(r[key])));
    };
    row("Decisive from start", "decisive", (n) => n + " / " + m.games);
    row("Effective turns", "turns");
    row("Decision volume", "volume", (n) => fixed(n, 3));
    row("Tension", "tension", (n) => fixed(n, 4));
    if (Number.isFinite(saved.index)) row("Bushnell index", "index", (n) => fixed(n, 5));
    const replay = replayStrip(viewer, saved.cutoff);
    function select(i) {
      const r = rows[i];
      probe.value = String(r.cutoff);
      readout.textContent = fixed(r.cutoff);
      dot.setAttribute("cx", px(i));
      dot.setAttribute("cy", py(i));
      marker.setAttribute("x1", px(i));
      marker.setAttribute("x2", px(i));
      for (const draw of displays) draw(r);
      const detail = replay?.show(r.cutoff) || "";
      probe.setAttribute(
        "aria-valuetext",
        fixed(r.cutoff) +
          ", " +
          fixed(r.turns) +
          " effective turns, " +
          r.decisive +
          " decisive from the start" +
          (Number.isFinite(r.index) ? ", index " + fixed(r.index, 5) : "") +
          detail,
      );
    }
    probe.oninput = () => select(Math.round(100 * probe.valueAsNumber) - 50);
    select(initial);
    hint.textContent =
      "Effective length counts through the last turn where the absolute value of the most visited move is below the cutoff. At 1.00, values of exactly +1 or −1 still count as decisive.";
    const note = node(
      "p",
      "cutNote",
      "This reuses the same " +
        m.games +
        " games and holds the reference values fixed. Your saved score and game comparisons stay at " +
        fixed(saved.cutoff) +
        ".",
    );
    panel.replaceChildren(hint, label, chart, ticks, legend, table, note, leave);
    if (replay) table.before(replay.button);
    probe.focus({ preventScroll: true });
  } catch (e) {
    hint.textContent = e.message || "This run has no cutoff readings.";
  }
}
