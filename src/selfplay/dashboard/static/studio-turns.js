import { node } from "./studio-board.js";

// Index n holds the number of games that reached at least turn n.
// Counts, never individual move sequences, travel with a paired export.
export function turnSeries(point, counts) {
  const games = point?.games;
  if (!Number.isInteger(games) || games < 1 || games > 10000) return null;
  const rows = {};
  for (const [key, mean] of [
    ["played", point.average_length],
    ["effective", point.effective_length],
  ]) {
    const bins = counts?.[key];
    if (!Array.isArray(bins) || !bins.length || bins.length > 4097) return null;
    const series = new Array(bins.length);
    let sum = 0,
      total = 0;
    for (let i = bins.length - 1; i >= 0; i--) {
      const n = bins[i];
      if (!Number.isInteger(n) || n < 0 || n > games) return null;
      sum += n;
      total += i * n;
      series[i] = sum;
    }
    if (sum !== games || !Number.isFinite(mean) || Math.abs(total / games - mean) > 1e-5) return null;
    rows[key] = series;
  }
  if (rows.played[1] !== games || rows.effective.some((n, i) => n > (rows.played[i] || 0))) return null;
  return rows;
}

export function turnShare(count, games) {
  if (count > 0 && count * 2000 < games) return "<0.1%";
  if (count < games && (games - count) * 2000 <= games) return ">99.9%";
  return ((100 * count) / games).toFixed(1) + "%";
}

function shape(root, tag, attr) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attr)) el.setAttribute(k, String(v));
  root.append(el);
  return el;
}

function lengthChart(body, players, series) {
  const controls = node("div", "turnOptions");
  const mode = node("select");
  mode.setAttribute("aria-label", "Length measure");
  const marks = players.map((p) => p.decisive_threshold);
  const comparable = Number.isFinite(marks[0]) && marks[0] === marks[1];
  if (comparable) mode.add(new Option("Effective turns", "effective"));
  mode.add(new Option("Turns played", "played"));
  const value = node("strong");
  controls.append(value, mode);
  const results = node("div", "turnValues");
  const fields = players.map((p, i) => {
    const row = node("div");
    const label = players[0].label === players[1].label ? ["This run", "Other run"][i] : p.label;
    const name = node("span", "", label);
    const rate = node("strong");
    const count = node("small");
    row.append(name, rate, count);
    results.append(row);
    return { rate, count, label };
  });
  const chart = node("div", "turnPlot");
  const svg = shape(chart, "svg", {
    viewBox: "0 0 720 160",
    preserveAspectRatio: "none",
    "aria-hidden": "true",
  });
  const slider = node("input");
  slider.type = "range";
  const size = Math.max(...series.map((s) => s.played.length - 1));
  slider.min = "1";
  slider.max = String(size);
  slider.value = "1";
  slider.setAttribute("aria-label", "Minimum number of turns");
  const note = node("p", "turnNote");
  const ticks = node("div", "turnMarks");
  ticks.setAttribute("aria-hidden", "true");
  const tag = node("b");
  ticks.append(tag);
  const x = (t) => ((t - 1) * 720) / Math.max(1, size - 1);
  const labels = [];
  const columns = Math.min(4, size - 1);
  for (let k = 0; k <= columns; k++) {
    const n = Math.round((k * (size - 1)) / Math.max(1, columns)) + 1;
    const label = node("span", "", String(n));
    label.style.left = x(n) / 7.2 + "%";
    ticks.append(label);
    labels.push([label, n]);
  }
  const y = (t, i) => 160 - (160 * (series[i][mode.value][t] || 0)) / players[i].games;
  for (const n of [100, 50, 0]) {
    const label = node("small", "", n + "%");
    label.setAttribute("aria-hidden", "true");
    label.style.top = 100 - n + "%";
    chart.append(label);
  }
  const dots = [0, 1].map(() => node("i"));
  const cursor = node("span");
  chart.append(cursor, ...dots, slider);
  function move() {
    const n = Number(slider.value);
    value.textContent = `At least ${n} ${n === 1 ? "turn" : "turns"}`;
    cursor.style.left = x(n) / 7.2 + "%";
    tag.textContent = String(n);
    tag.style.left = cursor.style.left;
    for (const [label, t] of labels) label.hidden = Math.abs(x(t) - x(n)) < 100;
    const text = [value.textContent, mode.selectedOptions[0].label];
    for (const [i, p] of players.entries()) {
      const amount = series[i][mode.value][n] || 0;
      const rate = turnShare(amount, p.games);
      fields[i].rate.textContent = rate;
      fields[i].count.textContent = amount.toLocaleString("en") + " of " + p.games.toLocaleString("en");
      dots[i].style.left = cursor.style.left;
      dots[i].style.top = y(n, i) / 1.6 + "%";
      text.push(fields[i].label + " " + fields[i].count.textContent);
    }
    slider.setAttribute("aria-valuetext", text.join(". "));
  }
  function draw() {
    svg.replaceChildren();
    for (const n of [0, 40, 80, 120, 160]) shape(svg, "path", { d: "M0 " + n + "h720", class: "turnGrid" });
    for (const i of [0, 1]) {
      let d = "M0 " + y(1, i);
      for (let t = 2; t <= size; t++) d += "H" + x(t) + "V" + y(t, i);
      shape(svg, "path", { d, class: "turnSeries side" + i });
    }
    const explanation =
      mode.value === "effective"
        ? `Count through the last turn the model judged close (below ${marks[0]}). A game judged decisive throughout has zero effective turns.`
        : "This counts every turn played, including turns after the model saw a lasting lead.";
    note.textContent =
      explanation +
      (comparable ? "" : " The runs have different or missing cutoffs, so only played turns are shown.");
    move();
  }
  slider.oninput = move;
  slider.onpointermove = (event) => {
    if (event.pointerType !== "mouse" || event.buttons) return;
    const rect = svg.getBoundingClientRect();
    const n = 1 + Math.round(((event.clientX - rect.left) * (size - 1)) / rect.width);
    if (Number(slider.value) !== n) {
      slider.value = String(n);
      move();
    }
  };
  mode.onchange = draw;
  body.replaceChildren(controls, results, chart, ticks, note);
  draw();
}

export function lengthComparison(left, right, load) {
  const box = node("details", "pairLengths");
  const title = node("summary", "", "How long do choices matter?");
  const body = node("div", "turnBody");
  box.append(title, body);
  let requested = false;
  box.ontoggle = async () => {
    if (!box.open || requested) return;
    requested = true;
    body.textContent = "Loading turn counts…";
    try {
      const players = [left, right];
      const series = await Promise.all(players.map(async (p) => turnSeries(p, await load(p.id))));
      if (!box.isConnected) return;
      if (series.some((s) => !s)) throw Error("Missing turn counts");
      lengthChart(body, players, series);
    } catch {
      requested = false;
      body.textContent = "Both runs need complete turn counts to show this chart.";
    }
  };
  return box;
}
