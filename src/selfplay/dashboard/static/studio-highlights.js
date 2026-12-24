import { $, node, icon, actionName } from "./studio-board.js";
import { visitPercent } from "./studio-visits.js";
import { printPosition } from "./studio-delight.js";

const count = (n) => Number.isSafeInteger(n) && n > 0;
const signed = (n) => (n < 0 ? "−" : "+") + Math.abs(n).toFixed(2);
const p1 = (f) =>
  Number.isFinite(f?.value) && (f.player === 0 || f.player === 1)
    ? f.player === 0
      ? f.value
      : -f.value
    : null;

// Frames show the board after a move, with a value from the search before
// that move. Compare consecutive searches, never a made-up starting zero or
// the result at the end. Multiple decisions by the same player are valid.
export function highlights(frames) {
  const end = frames.length - 1;
  if (end < 1) return [];
  let swing, close, choice;
  for (let i = 1; i <= end; ++i) {
    const f = frames[i],
      before = i > 1 ? p1(frames[i - 1]) : null,
      after = p1(f);
    if (before != null && after != null) {
      const size = Math.abs(after - before);
      if (size > (swing?.size ?? 0)) swing = { index: i, kind: "swing", before, after, size };
    }
    // Both training and evaluation save up to five leaders and the actual
    // move separately. Only the full root total is a valid denominator.
    const total = f.total_visits;
    const [first, second] = f.candidates || [];
    if (!count(total) || !count(first?.visits) || first.visits > total) continue;
    if (
      count(second?.visits) &&
      first.id !== second.id &&
      first.visits >= second.visits &&
      first.visits + second.visits <= total
    ) {
      const gap = (first.visits - second.visits) / total;
      if (gap < (close?.gap ?? Infinity)) close = { index: i, kind: "close", first, second, total, gap };
    }
    // A played move can be absent from the five leaders. Only count it here
    // if another move had strictly more visits. The selection rule is unknown.
    if (
      count(f.visits) &&
      f.visits < first.visits &&
      f.visits + first.visits <= total &&
      f.action_id !== first.id
    ) {
      const share = f.visits / total;
      if (share < (choice?.share ?? Infinity))
        choice = { index: i, kind: "choice", first, played: f.visits, total, share };
    }
  }
  if (swing && +swing.before.toFixed(2) === +swing.after.toFixed(2)) swing = null;
  const last = frames[end];
  const finish = { index: end, kind: "end", outcome: last.outcome };
  const grouped = new Map();
  for (const event of [close, choice, swing, finish]) {
    if (!event) continue;
    if (!grouped.has(event.index)) grouped.set(event.index, { index: event.index, events: [] });
    grouped.get(event.index).events.push(event);
  }
  return [...grouped.values()].sort((a, b) => a.index - b.index);
}

function describe(event, label, action) {
  const { kind, first, second, played, total, before, after, outcome } = event;
  if (kind === "swing")
    return [
      "Largest value swing",
      `P1 ${signed(before)} → ${signed(after)} at moves ${event.index - 1}–${event.index}`,
    ];
  if (kind === "close") {
    const gap = first.visits - second.visits;
    return [
      gap ? (gap === 1 ? "One visit apart" : `Leaders ${gap} visits apart`) : "Tied for most visits",
      `${label(first.id)} got ${first.visits} · ${label(second.id)} got ${second.visits} · ${total} visits in all`,
      [
        [first.id, first.visits / total],
        [second.id, second.visits / total],
      ],
    ];
  }
  if (kind === "choice")
    return [
      `Played with ${visitPercent(played, total)} of visits`,
      `${played} of ${total} visits · ${label(first.id)} led with ${first.visits}`,
      [
        [action, played / total],
        [first.id, first.visits / total],
      ],
    ];
  if (outcome === null) return ["Move limit reached"];
  if (outcome === 0) return ["Draw"];
  if (outcome === 1 || outcome === -1) return [`Player ${outcome > 0 ? 1 : 2} wins`];
  return ["Last recorded move"];
}

function valueStrip(sheet, frames, moments) {
  const values = frames.slice(1).map(p1);
  if (values.length < 2 || values.includes(null)) return () => {};
  const legend = node("div", "highlightLegend"),
    current = node("span");
  legend.append(node("span", "", "Player 1’s value"), current);
  const strip = node("div", "highlightStrip");
  strip.setAttribute("aria-hidden", "true");
  const x = (i) => (100 * (i - 1)) / (values.length - 1);
  const y = (v) => 50 - 40 * Math.max(-1, Math.min(1, v));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 1000 100");
  svg.setAttribute("preserveAspectRatio", "none");
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  line.setAttribute("vector-effect", "non-scaling-stroke");
  line.setAttribute("points", values.map((v, k) => `${x(k + 1) * 10},${y(v)}`).join(" "));
  svg.append(line);
  strip.append(svg);
  sheet.append(legend, strip);
  function place(el, i) {
    el.style.left = x(i) + "%";
    el.style.top = y(values[i - 1]) + "%";
  }
  for (const { index } of moments) {
    const dot = node("i");
    place(dot, index);
    strip.append(dot);
  }
  const marker = node("i", "highlightCursor");
  strip.append(marker);
  return (i) => {
    place(marker, i);
    current.textContent = `Move ${i} · ${signed(values[i - 1])}`;
  };
}

// A real last defense needs a win by the mover and an opponent's decision
// immediately before it. Some games give the same person successive actions.
export function lastDefense(frames) {
  const end = frames.length - 1;
  if (end < 2) return null;
  const finish = frames[end],
    defense = frames[end - 1];
  const winner = finish.outcome === 1 ? 0 : finish.outcome === -1 ? 1 : null;
  if (
    winner == null ||
    finish.player !== winner ||
    defense.player !== 1 - winner ||
    !Array.isArray(defense.distribution) ||
    defense.distribution.length < 2 ||
    defense.distribution.length > 64 ||
    !defense.distribution.some(([id]) => id === defense.action_id) ||
    !Number.isInteger(finish.action_id)
  )
    return null;
  return {
    move: end - 2,
    player: defense.player,
    played: defense.action_id,
    reply: finish.action_id,
    choices: defense.distribution.length,
  };
}

export function showHighlights(viewer, info) {
  const { frames, preview, job, last } = viewer;
  const moments = highlights(frames);
  if (!moments.length) return;
  const sheet = node("div", "highlights");
  const trace = valueStrip(sheet, frames, moments);
  trace(viewer.cursor || moments[0].index);
  const colors = preview.colors[viewer.finish] || preview.colors.clay;
  let jumped = false;
  for (const { index, events } of moments) {
    const f = frames[index],
      prior = frames[index - 1];
    const label = (id) => actionName(job.game, prior, id);
    const row = node("button", "highlightMove");
    row.type = "button";
    row.dataset.move = index;
    if (index === viewer.cursor) row.setAttribute("aria-current", "step");
    const print = node("canvas");
    print.setAttribute("aria-hidden", "true");
    printPosition(print, f, prior, job.game, colors);
    const copy = node("span", "highlightCopy");
    const caption = preview.move(f, prior, job.game);
    const head = node(
      "span",
      "highlightMeta",
      `Move ${String(index).padStart(2, "0")} · P${f.player + 1} · ${caption}`,
    );
    copy.append(head);
    for (const event of events) {
      const [title, detail, shares] = describe(event, label, f.action_id);
      copy.append(node("strong", "", title));
      if (detail) copy.append(node("span", "highlightDetail", detail));
      if (shares) {
        const bar = node("span", "highlightBar");
        bar.setAttribute("aria-hidden", "true");
        for (const [id, share] of shares) {
          const part = node("i", id === f.action_id ? "played" : "");
          part.style.width = share * 100 + "%";
          bar.append(part);
        }
        copy.append(bar);
      }
    }
    row.append(print, copy, icon("arrow"));
    row.onfocus = row.onpointerenter = () => trace(index);
    row.onclick = () => {
      if (viewer.job?.id !== job.id || viewer.last !== last || !viewer.frames[index]) {
        info("Replay changed", "Open highlights again to see the current game.");
        return;
      }
      jumped = true;
      $("info").close();
      viewer.jump(index);
    };
    sheet.append(row);
  }
  const defense = viewer.checkDefense && lastDefense(frames);
  if (defense) {
    const button = node("button", "checkDefense");
    button.type = "button";
    button.setAttribute("aria-haspopup", "dialog");
    const text = node("span", "highlightCopy");
    text.append(
      node("strong", "", `Could Player ${defense.player + 1} block the win?`),
      node("span", "highlightDetail", `Check ${defense.choices} defenses at move ${defense.move + 1}`),
    );
    button.append(icon("find"), text, icon("arrow"));
    button.onclick = () => {
      if (viewer.loading || viewer.job?.id !== job.id || viewer.last !== last || !viewer.checkDefense) {
        info("Replay changed", "Open highlights again to see the current game.");
        return;
      }
      viewer.checkDefense(defense);
    };
    sheet.append(button);
  }
  const tips = ["Select a move to jump there."];
  if (sheet.querySelector(".highlightBar"))
    tips.push(
      "Bars show visit shares in label order. Orange marks a played move in the pair. Pale gray covers all other moves.",
    );
  if (sheet.querySelector(".highlightLegend")) tips.push("Values are search estimates before each move.");
  sheet.append(node("p", "highlightHelp", tips.join(" ")));
  // A live replay can keep receiving new moves while this sheet is open.
  // Don't switch games mid-inspection. Restore follow mode on dismissal.
  if (viewer.follow && job.status === "running") {
    viewer.follow = false;
    viewer.followState();
    $("info").addEventListener(
      "close",
      () => {
        if (
          !jumped &&
          viewer.job?.id === job.id &&
          viewer.job.status === "running" &&
          viewer.last === last
        ) {
          viewer.follow = true;
          viewer.followState();
        }
      },
      { once: true },
    );
  }
  info("Highlights", sheet);
}
