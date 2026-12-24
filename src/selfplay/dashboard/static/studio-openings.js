// A sample is one real opening search. The tape is ordered by recording,
// never by confidence or by the time at which an actor's model was saved.
import { $, node, icon, actionName } from "./studio-board.js";
import { rankedVisits, visitPercent } from "./studio-visits.js";
import { ringBoard } from "./studio-rings.js";

const count = (n) => n.toLocaleString("en");
const ink = "#242622",
  vermilion = "#fb4c1b",
  paper = "#fff9e8";
const tierColors = ["#2e706f", "#a26025", "#635692", "#8e574e", "#58617a"];

export function openingChoices(record, game) {
  const { rows, cols, layout, player, action_id, visits, total_visits } = record || {};
  const slots = layout === "columns" ? cols : rows * cols;
  if (
    ![rows, cols].every((n) => Number.isSafeInteger(n) && n >= 1 && n <= 19) ||
    !["cells", "columns", "rings"].includes(layout) ||
    ![0, 1].includes(player) ||
    !Number.isInteger(total_visits) ||
    total_visits <= 0 ||
    !Number.isInteger(visits) ||
    visits <= 0 ||
    !Array.isArray(record.candidates) ||
    record.candidates.length > 5 ||
    (game !== "designed" && (layout === "columns") !== (game === "connect4")) ||
    !Number.isInteger(action_id) ||
    action_id < 0 ||
    action_id >= slots
  )
    return null;
  const frame = { board: Array.from({ length: rows }, () => Array(cols).fill(0)), action_layout: "cells" };
  if (layout === "rings") frame.board_layout = "rings";
  if (layout === "columns") frame.action_layout = "columns";
  const ring = ringBoard(frame);
  if (layout === "rings" && !ring) return null;
  const ranked = rankedVisits(record);
  const played = ranked.find((r) => r.played);
  const excess = total_visits - ranked.reduce((n, r) => n + r.visits, 0);
  if (!played || played.visits !== visits || excess < 0 || ranked.some((r) => r.id >= slots)) return null;
  const choices = ranked.map((r) => ({
    ...r,
    share: r.visits / total_visits,
    name: actionName(game, frame, r.id),
  }));
  const max = choices[0].visits;
  if (!max) return null;
  const leaders = choices.filter((r) => r.visits === max);
  return { record, choices, played: choices.find((r) => r.played), leaders, excess, ring };
}

// Anything beyond the recorded leaders and the sampled move is an unknown
// count unless *all* visits have already been accounted for. A missing
// action can also be illegal in this particular starting position.
export function openingShare(entry, selected) {
  if (!selected) return entry.leaders[0].share;
  const r = entry.record;
  if (
    r.cols !== selected.cols ||
    r.rows !== selected.rows ||
    r.layout !== selected.layout ||
    r.player !== selected.player
  )
    return null;
  const choice = entry.choices.find((v) => v.id === selected.id);
  return choice ? choice.share : entry.excess === 0 ? 0 : null;
}

function paintMap(canvas, entry) {
  const {
    record: { rows, cols, layout },
    choices,
    ring,
  } = entry;
  const c = canvas.getContext("2d");
  if (!c) return;
  canvas.width = canvas.height = 600;
  const compact = window.matchMedia("(max-width: 535px)").matches;
  c.fillStyle = ink;
  c.fillRect(0, 0, canvas.width, canvas.height);
  c.translate(300, 300);
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.lineCap = "round";
  const byId = new Map(choices.map((v) => [v.id, v]));
  function disk(x, y, r, fill, line, w) {
    c.beginPath();
    c.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (line) {
      c.lineWidth = w;
      c.strokeStyle = line;
      c.stroke();
    }
  }
  if (layout === "columns") {
    const pitch = 525 / cols;
    for (let id = 0; id < cols; id++) {
      const x = pitch * (id + 0.5 - cols / 2),
        row = byId.get(id);
      const color = row?.played ? vermilion : paper;
      const h = row?.share * 350 || 0;
      c.fillStyle = "#3a3b36";
      for (let i = 0; i < 6; i++) disk(x, 120 - i * 61, pitch * 0.33, "#393b35");
      if (row) {
        c.fillStyle = color;
        c.beginPath();
        c.roundRect(x - 16, 120 - h, 32, h + 13, 16);
        c.fill();
        c.font = "500 27px Plex,monospace";
        if (!compact) c.fillText(visitPercent(row.visits, entry.record.total_visits), x, 76 - h);
      }
      c.font = compact ? "600 49px Onest,sans-serif" : "600 32px Onest,sans-serif";
      c.fillStyle = row ? color : "#96988e";
      c.fillText(String.fromCharCode(65 + id), x, 201);
      if (row?.played) disk(x, 253, 9, vermilion);
    }
  } else {
    const scale = ring ? 280 / ring.edge : 504 / Math.max(rows, cols);
    if (ring) {
      for (let i = 0; i < rows; i++) disk(0, 0, ring.radius(i) * scale, null, "#62655a", 2);
      c.font = compact ? "500 38px Plex,monospace" : "500 27px Plex,monospace";
      c.fillStyle = paper;
      for (let i = 0; i < cols; i++) {
        const angle = ring.angle * i;
        c.fillText(
          cols === 12 ? i || 12 : String.fromCharCode(65 + i),
          276 * Math.sin(angle),
          -276 * Math.cos(angle),
        );
      }
    }
    for (let r = 0; r < rows; r++)
      for (let col = 0; col < cols; col++) {
        const { x, y } = ring ? ring.at(r, col) : { x: col - (cols - 1) / 2, y: (rows - 1) / 2 - r };
        const v = byId.get(r * cols + col),
          xx = x * scale,
          yy = -y * scale;
        disk(xx, yy, scale * 0.385, "#3e403a");
        if (v) {
          const color = v.played ? vermilion : paper;
          disk(xx, yy, Math.sqrt(v.share) * scale * 0.38, color);
          if (v.played) disk(xx, yy, scale * 0.455, null, vermilion, Math.max(3, scale * 0.052));
        }
      }
    if (!ring) {
      c.font = "500 22px Plex,monospace";
      c.fillStyle = paper;
      for (let i = 0; i < cols; i++)
        c.fillText(String.fromCharCode(65 + i), scale * (i - (cols - 1) / 2), (scale * rows) / 2 + 21);
      for (let i = 0; i < rows; i++)
        c.fillText(
          entry.game === "tictactoe" ? i + 1 : rows - i,
          (-scale * cols) / 2 - 23,
          scale * (i - (rows - 1) / 2),
        );
    }
  }
}

function showOpeningTape(viewer, job, records, { button, info }) {
  const entries = records.map((r) => openingChoices(r, job.game)).filter(Boolean);
  if (entries.length < 2) {
    info(
      "First moves",
      "Two recorded training games with first-move visits are needed to compare openings. This run has too few supported recordings.",
    );
    return;
  }
  const dialog = $("info");
  const page = node("div", "openingTape");
  const stamp = node("div", "tapeStamp"),
    game = node("b"),
    phase = node("span");
  stamp.append(game, phase);
  const view = node("div", "tapeView"),
    canvas = node("canvas"),
    caption = node("div", "tapeCaption");
  canvas.setAttribute("aria-hidden", "true");
  const leader = node("div", "firstLead"),
    percent = node("strong"),
    top = node("span");
  leader.append(percent, top);
  const bars = node("div", "firstVotes"),
    actual = node("div", "firstPlayed");
  caption.append(leader, bars, actual);
  view.append(canvas, caption);
  const chart = node("div", "tapeChart"),
    cursor = node("i", "tapeCursor"),
    timeline = node("div", "firstBars");
  const spot = node("input");
  spot.type = "range";
  spot.min = 0;
  spot.max = entries.length - 1;
  spot.value = 0;
  spot.setAttribute("aria-label", "Training recording");
  chart.append(timeline, cursor, spot);
  const border = node("div", "tapeTrack"),
    left = node("b", "", "Top visit share"),
    current = node("output");
  const clear = button(
    "Reset",
    () => {
      follow(null);
      clear.hidden = true;
      spot.focus();
    },
    "link",
  );
  clear.hidden = true;
  const share = node("b", "currentShare");
  const hint = node("span", "pinHint", "Select a move above to follow it");
  border.append(left, share, clear, hint, current);
  const gap = node(
    "small",
    "unlisted",
    "Striped gaps mean the move has no separate count in that recording.",
  );
  gap.hidden = true;
  const tierList = node("div", "tapeTiers");
  const controls = node("div", "tapeControls");
  const series = new Map();
  let selected = null;
  let pos = 0,
    timer = 0;
  entries.forEach((v, i) => {
    const label = v.record.tier || "Preview";
    if (!series.has(label)) {
      const color = tierColors[series.size % tierColors.length];
      series.set(label, color);
      const tier = button(label, () => seek(i));
      tier.style.setProperty("--level", color);
      tier.title = "Go to the first " + label + " recording";
      tierList.append(tier);
    }
    const bar = node("i");
    bar.style.height = v.leaders[0].share * 100 + "%";
    bar.style.backgroundColor = series.get(label);
    timeline.append(bar);
  });
  function follow(row) {
    stop();
    const r = entries[pos].record;
    selected =
      row && row.id !== selected?.id
        ? {
            id: row.id,
            name: row.name,
            layout: r.layout,
            cols: r.cols,
            rows: r.rows,
            player: r.player,
          }
        : null;
    left.textContent = selected ? selected.name + " share" : "Top visit share";
    clear.hidden = !selected;
    hint.hidden = !!selected;
    let missing = 0;
    entries.forEach((v, i) => {
      const part = openingShare(v, selected),
        bar = timeline.children[i];
      bar.classList.toggle("unknown", part === null);
      if (part === null) missing++;
      bar.style.height = part === null ? "100%" : 100 * part + "%";
      bar.style.visibility = part === 0 ? "hidden" : "";
    });
    gap.hidden = !missing;
    if (missing)
      gap.textContent = `${missing} striped ${missing === 1 ? "gap marks a recording" : "gaps mark recordings"} without a separate count for this move or with a different starting layout or player.`;
    for (const child of bars.querySelectorAll("button"))
      child.setAttribute("aria-pressed", String(Number(child.dataset.action) === selected?.id));
    updateShare(entries[pos]);
  }
  function updateShare(entry) {
    const value = openingShare(entry, selected);
    share.textContent = selected
      ? value === null
        ? "—"
        : visitPercent(Math.round(value * entry.record.total_visits), entry.record.total_visits)
      : "";
    share.hidden = !selected;
    if (selected && value !== null) {
      share.title = `${Math.round(value * entry.record.total_visits)} of ${entry.record.total_visits} visits`;
    } else share.removeAttribute("title");
  }
  if (series.size < 2) tierList.hidden = true;
  const keys = ["first", "prev", "play", "next", "last"];
  const buttons = keys.map((key, i) => {
    const cmd = button("", () => {
      if (key === "play") {
        if (timer) {
          stop();
          return;
        }
        if (pos === entries.length - 1) seek(0);
        timer = window.setInterval(
          () => {
            if (!dialog.open || !page.isConnected || viewer.job.id !== job.id || document.hidden) {
              stop();
              return;
            }
            if (pos === entries.length - 1) {
              stop();
              return;
            }
            display(pos + 1);
            if (pos === entries.length - 1) stop();
          },
          Math.max(140, Math.min(700, Math.round(15000 / entries.length))),
        );
        playState();
      } else seek([0, pos - 1, 0, pos + 1, entries.length - 1][i]);
    });
    cmd.append(icon(key));
    cmd.title = [
      "First recording",
      "Previous recording",
      "Play changes",
      "Next recording",
      "Last recording",
    ][i];
    cmd.setAttribute("aria-label", cmd.title);
    controls.append(cmd);
    return cmd;
  });
  function playState() {
    const b = buttons[2];
    b.title = timer ? "Pause changes" : "Play changes";
    b.setAttribute("aria-label", b.title);
    b.replaceChildren(icon(timer ? "pause" : "play"));
  }
  function stop() {
    if (timer) {
      clearInterval(timer);
      timer = 0;
      playState();
    }
  }
  function seek(i) {
    stop();
    display(Math.min(entries.length - 1, Math.max(0, i)));
  }
  function display(i) {
    pos = i;
    const entry = entries[i],
      { record: r, leaders, choices, played } = entry;
    const total = r.total_visits;
    const name = r.tier || "Preview";
    game.textContent = `${name} · ${r.game ? "Game " + count(r.game) : "Recording " + count(r.sample)}`;
    phase.textContent = `P${r.player + 1} · ${count(total)} visits`;
    percent.textContent = visitPercent(leaders[0].visits, total);
    top.textContent = leaders.length > 1 ? "Tie for first" : leaders[0].name + " leads";
    actual.textContent = `Played ${played.name} · ${played.visits}/${total}`;
    const rows = choices.map((v) => {
      const x = button("", () => follow(v), v.played ? "sampled" : "");
      x.dataset.action = v.id;
      x.setAttribute("aria-pressed", String(selected?.id === v.id));
      const track = node("span"),
        fill = node("i");
      fill.style.width = v.share * 100 + "%";
      track.append(fill);
      x.append(node("b", "", v.name), track, node("span", "", visitPercent(v.visits, total)));
      x.title = `${v.name} · ${v.visits} of ${total} visits${v.played ? " · played" : ""}`;
      x.setAttribute("aria-label", "Follow " + x.title);
      return x;
    });
    updateShare(entry);
    if (entry.excess) rows.push(node("small", "", `Other moves · ${count(entry.excess)} visits`));
    bars.replaceChildren(...rows);
    current.textContent = `${i + 1} / ${entries.length}`;
    canvas.classList.toggle("columns", r.layout === "columns");
    paintMap(canvas, { ...entry, game: job.game });
    cursor.style.left = (100 * (i + 0.5)) / entries.length + "%";
    spot.value = i;
    spot.setAttribute(
      "aria-valuetext",
      `${i + 1} of ${entries.length}, ${game.textContent}. ${top.textContent}, ${percent.textContent}. ${actual.textContent}`,
    );
    buttons[0].disabled = buttons[1].disabled = !pos;
    buttons[3].disabled = buttons[4].disabled = i + 1 === entries.length;
    [...tierList.children].forEach((b) =>
      b.setAttribute("aria-pressed", b.textContent === name ? "true" : "false"),
    );
  }
  spot.oninput = () => seek(+spot.value);
  const nav = node("div", "tapeNav");
  nav.append(controls, tierList);
  page.append(stamp, view, border, chart, nav, gap);
  const matters = node(
    "p",
    "tapeNotes",
    `Each bar shows the leading move’s share of visits in one recorded training game. Select a move to track its share instead. A blank bar means zero recorded visits. The horizontal axis follows the selected recordings in order, with unequal intervals between them. Orange marks the move played on the map.`,
  );
  const guide = node("details", "tapeGuide");
  guide.append(
    node("summary", "", "How to read the openings"),
    matters,
    node(
      "p",
      "tapeNotes",
      `Studio samples up to 128 training openings. The map shows up to five leading choices and the played move, before any rotation. Empty marks can include moves with unlisted visits. Exploration noise and different starting positions can change the ranking. The percentages describe search visits. They do not predict a win.`,
    ),
  );
  page.append(guide);
  if (job.id !== "offline") {
    const open = button(
      "See this move",
      async () => {
        stop();
        if (viewer.job.id !== job.id) return;
        const r = entries[pos].record,
          key = "s" + r.sample;
        dialog.close();
        viewer.follow = false;
        viewer.followState();
        await viewer.load(key, false);
        if (viewer.job.id !== job.id || viewer.last !== key || viewer.loading || viewer.follow) return;
        viewer.jump(1);
        if (!viewer.search) $("searchView").click();
        if (matchMedia("(max-width: 860px)").matches) $("viewer").scrollIntoView({ block: "start" });
        $("play").focus({ preventScroll: true });
      },
      "wide",
    );
    open.append(icon("arrow"));
    page.append(open);
  }
  dialog.addEventListener("close", stop, { once: true });
  display(0);
  info("First moves", page);
}

export async function inspectOpenings(viewer, helpers) {
  const job = viewer.job;
  if (!job) return;
  const wait = node("p", "", "Reading recorded opening searches…");
  helpers.info("First moves", wait);
  const ready = () => $("info").open && wait.isConnected && viewer.job.id === job.id;
  try {
    const records = job.id === "offline" ? job.openings || [] : await viewer.request(`/${job.id}/openings`);
    if (ready()) showOpeningTape(viewer, job, records, helpers);
  } catch (error) {
    console.warn("Opening history could not be displayed", error);
    if (ready())
      helpers.info("First moves", "These opening records are unavailable. Reopen this view to try again.");
  }
}

export function canInspectOpenings(job) {
  if (job.id === "offline" && job.openings?.length >= 2) return true;
  return (
    !job.retest_of &&
    !job.retest &&
    job.id !== "demo" &&
    job.id !== "offline" &&
    ["connect4", "tictactoe", "designed"].includes(job.game) &&
    job.samples?.filter((s) => s?.stage === "Training").length >= 2
  );
}
