// A snapshot is one complete or in-progress game. No game code runs in the browser.
import { symbols, chessCells, chessNames, mountPiece } from "./studio-pieces.js";
import { animateStone, columnBoard, columnTarget, defaultFinish, palettes, playerColors, transition, withLayout } from "./studio-position.js";
import { DesignSheet, ReplayPreview, printPosition, winningPattern } from "./studio-delight.js";
import { rankedVisits, visitPercent } from "./studio-visits.js";
import { TableSound } from "./studio-sound.js";
import { gobbletMove, gobbletTable, replayReserves } from "./studio-gobblet.js";
import { canopyMove, canopyTable } from "./studio-canopy.js";
import { beforeMove, contact, finishHold, pace, pendingSearch } from "./studio-tempo.js";
import { dialMarks, drawDial, ringBoard, ringName, shiftedColumn } from "./studio-rings.js";

export const $ = (id) => document.getElementById(id);

// A replay link is applied once, so a quiet status refresh cannot rewind play.
export function replayLink(hash) {
  const match = /^#(?:(demo|[0-9a-f]{32})\/)?game\/([1-9]\d{0,4})\/move\/(0|[1-9]\d{0,2})$/.exec(hash);
  return match ? { id: match[1], game: Number(match[2]), move: Number(match[3]) } : null;
}
export function node(tag, name, text) {
  const item = document.createElement(tag);
  if (name) item.className = name;
  if (text !== undefined) item.textContent = text;
  return item;
}
export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

const playbackKeys = ["first", "prev", "play", "next", "last", "seek", "speed"];
const number = (n) => n.toLocaleString("en");
const pad = (n) => String(n).padStart(2, "0");
const clamp = (n, lo, hi) => Math.max(lo, Math.min(n, hi));
const prefersStill = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const on = ($item, flag) => $item.setAttribute("aria-pressed", String(flag));
const signed = (n, digits = 2) => (n < 0 ? "−" : "+") + Math.abs(n).toFixed(digits);
const fromPlayerOne = (f) => (f.player === 1 ? -1 : 1) * (f.value || 0);
const renderer = import("./studio-table.js").catch(() => null);
export { palettes };

export function miniature(board, layout) {
  const el = node("span", "mini");
  el.setAttribute("aria-hidden", "true");
  if (!Array.isArray(board?.[0])) {
    el.append(icon("file"));
    return el;
  }
  const frame = { board, board_layout: layout };
  if (ringBoard(frame)) {
    const print = node("canvas");
    printPosition(print, frame, null, "designed", ["#ff501b", "#fff6de", "", "#20394b", "#102234"]);
    el.classList.add("dialPrint");
    el.append(print);
    return el;
  }
  const cols = Math.max(...board.map((r) => r.length));
  el.style.gridTemplateColumns = `repeat(${cols},minmax(0,1fr))`;
  if (cols >= 9) el.style.gap = ".5px";
  for (const row of board)
    for (let i = 0; i < cols; i++) {
      const dot = node("i");
      dot.dataset.n = row[i] ?? 3;
      el.append(dot);
    }
  return el;
}

function flatBoard(frame, prior, game, pattern, palette, animate, stretch) {
  const motion = transition(prior, frame, game);
  const dial = ringBoard(frame);
  const el = $("board");
  el.hidden = false;
  el.replaceChildren();
  el.className = "";
  if (game === "gobblet" && frame.stacks) {
    el.className = "gobblet";
    gobbletTable(el, frame, { prior, animate, stretch, colors: palette });
    return;
  }
  if (game === "canopy" && frame.stacks) {
    el.className = "canopy";
    canopyTable(el, frame, { prior, animate, stretch });
    return;
  }
  if (frame.fen) {
    el.className = "chess";
    el.style.setProperty("--cols", 8);
    chessCells(frame.fen).forEach((piece, i) => {
      const role = chessNames[piece.toLowerCase()];
      const square = node("span", "square", symbols[role] || "");
      square.classList.toggle("ivory", !!piece && piece === piece.toUpperCase());
      square.classList.toggle("dark", (i + (i >> 3)) % 2 === 1);
      el.append(square);
    });
    return;
  }
  if (frame.text || !frame.board) {
    el.append(node("pre", "", frame.text || ""));
    return;
  }
  const cols = Math.max(...frame.board.map((r) => r.length));
  el.style.setProperty("--cols", cols);
  el.style.setProperty("--rows", frame.board.length);
  el.className = frame.hex
    ? "hex"
    : game === "go9x9"
      ? "grid go"
      : game === "checkers"
        ? "grid checkers"
        : "grid";
  if (dial) {
    const dark = ["ink", "leaf"].includes($("viewer").dataset.finish);
    el.className = "rings";
    el.style.setProperty("--span", dial.edge * 2);
    const art = node("canvas", "dial");
    art.width = art.height = 1024;
    art.setAttribute("aria-hidden", "true");
    drawDial(
      art,
      dial,
      dark ? "#efd19a" : "#614518",
      dark ? "#947853" : "#ecd098",
      dialMarks(frame, dial, pattern),
      dark,
    );
    el.append(art);
  }
  const coordinates = !dial && !frame.hex && game === "designed" &&
    (frame.action_layout === "cells" || columnBoard(game, frame));
  if (coordinates) el.classList.add("coordinates");
  frame.board.forEach((row, y) =>
    row.forEach((n, x) => {
      const cell = node("span", "cell");
      cell.dataset.n = n;
      cell.dataset.row = y;
      cell.dataset.col = x;
      if (coordinates && (!x || !y)) {
        const axis = node("span", "axis");
        axis.setAttribute("aria-hidden", "true");
        if (!x) axis.dataset.rank = frame.board.length - y;
        if (!y) axis.dataset.file = String.fromCharCode(65 + x);
        cell.append(axis);
      }
      if (dial) {
        const p = dial.at(y, x);
        cell.style.left = 50 + (50 * p.x) / dial.edge + "%";
        cell.style.top = 50 - (50 * p.y) / dial.edge + "%";
      }
      if (pattern?.has(y * cols + x)) cell.classList.add("winningCell");
      if (frame.hex && !x) cell.style.gridColumnStart = String(cols - row.length + 1);
      if (game === "checkers") cell.classList.toggle("dark", (x + y) % 2 === 1);
      const id = y * cols + x;
      let token;
      if (n === 1 || n === -1) {
        if (frame.stacks || frame.piece_types) {
          cell.setAttribute("aria-label", cellName(game, {row: y, col: x}, frame) + " · Player " + (n === 1 ? 1 : 2));
          mountPiece(cell, frame, id, palette, animate && frame.action_id === id, pattern?.has(id));
          el.append(cell);
          return;
        }
        token = node("i");
        token.classList.toggle("king", Boolean(frame.kings?.includes(y * cols + x)));
        token.classList.toggle(
          "marked",
          game !== "designed" && frame.winning?.length
            ? frame.winning.includes(y * cols + x)
            : motion.mark.has(id),
        );
        if (animate && motion.mark.has(id)) {
          token.classList.add("stonePlace");
          token.style.setProperty("--stretch", stretch);
        }
        cell.append(token);
      }
      if (animate) animateStone(cell, token, motion, id, 0.79, stretch);
      el.append(cell);
    }),
  );
}

export function caption(frame, previous, game) {
  if (frame.action == null) return "Initial position";
  const label = previous?.action_labels?.[frame.action_id] || frame.action;
  if (!previous?.board || !frame.board || !["connect4", "designed"].includes(game)) return label;
  if (frame.selected_cell != null) {
    const cell = targetCell(game, previous, frame.selected_cell);
    if (cell) return "Select " + cellName(game, cell, frame);
  }
  if (previous.selected_cell != null && targetCell(game, previous, frame.action_id))
    return cellName(game, targetCell(game, previous, frame.action_id), frame);
  if (frame.board_layout === "rings" && previous.action_layout === "cells") {
    const cell = targetCell(game, previous, frame.action_id);
    if (cell) {
      const start = cellName(game, cell, frame);
      const col = shiftedColumn(frame, cell.row, cell.col);
      if (col === cell.col) return start;
      const end = frame.board[0].length === 12 ? col || 12 : cellName(game, { row: cell.row, col }, frame);
      return start + " → " + end;
    }
  }
  if (columnBoard(game, previous)) {
    const { drop, exits } = transition(previous, frame, game);
    if (drop != null) {
      const col = String.fromCharCode(65 + frame.action_id);
      return exits.size ? col + " · pushed" : col + (frame.board.length - Math.floor(drop / frame.board[0].length));
    }
  }
  if (previous.action_layout === "cells") {
    const cell = targetCell(game, previous, frame.action_id);
    if (!cell) return label;
    const name = cellName(game, cell, frame);
    const { slides, exits, pushed } = transition(previous, frame);
    const count = slides.size + exits.size;
    if (count === 1 && slides.size) {
      const [end, { start }] = slides.entries().next().value;
      const at = (id) => cellName(game, targetCell(game, previous, id), frame);
      return name + " · " + at(start) + " → " + at(end);
    }
    if (count) return name + " · " + (exits.size ? exits.size + " off" : count + (pushed ? " pushed" : " moved"));
    return name;
  }
  if (previous.action_labels?.[frame.action_id]) return label;
  let changed = [];
  frame.board.forEach((r, y) =>
    r.forEach((p, x) => {
      if (Math.abs(p) === 1 && previous.board[y]?.[x] !== p)
        changed.push(String.fromCharCode(65 + x) + (frame.board.length - y));
    }),
  );
  return changed.length === 1 ? changed[0] : label;
}

// Candidate percentages use the full root visit count, including unlisted actions.
// Only project known encodings. An arbitrary action ID need not be a board index.
export function targetCell(game, prior, id) {
  const board = prior?.board;
  const cols = board?.[0]?.length;
  if (!cols || !Number.isInteger(id) || id < 0) return null;
  if (columnBoard(game, prior)) return columnTarget(game, prior, id);
  if (!["go9x9", "tictactoe", "othello"].includes(game) && prior.action_layout !== "cells") return null;
  if (id >= board.length * cols) return null;
  return { row: Math.floor(id / cols), col: id % cols };
}

// Use the same coordinates as the letters and numbers on the tray.
export function cellName(game, { row, col }, frame) {
  const rows = frame.board.length;
  if (frame.board_layout === "rings" && frame.board[0].length === 12)
    return ringName(rows, row) + " " + (col || 12);
  const x = game === "go9x9" ? "ABCDEFGHJ"[col] : String.fromCharCode(65 + col);
  return x + (game === "tictactoe" || game === "othello" ? row + 1 : rows - row);
}

export function actionName(game, frame, id, fallback) {
  if (!Number.isInteger(id) || id < 0) return fallback || "Unknown move";
  if (game === "gobblet" && id < 320) return gobbletMove(id);
  if (game === "canopy" && id < 108) return canopyMove(id);
  if (game === "connect4" || (columnBoard(game, frame) && id < frame.board[0].length))
    return String.fromCharCode(65 + id);
  if (["go9x9", "othello"].includes(game) && id === frame?.board?.length ** 2) return "Pass";
  const cell = targetCell(game, frame, id);
  return cell ? cellName(game, cell, frame) : frame?.action_labels?.[id] || fallback || "Action " + id;
}

function searchMarks(viewer, frame, previous, flat) {
  const layer = $("searchLayer"),
    choices = $("choices"),
    toggle = $("searchView");
  const table = viewer.table;
  viewer.visitSize.disconnect();
  let firstBadge;
  toggle.hidden = !viewer.frames.some((f) => f.candidates?.length);
  layer.replaceChildren();
  choices.replaceChildren();
  toggle.removeAttribute("aria-description");
  choices.hidden = layer.hidden = true;
  if (table) table.labels = null;
  if (!viewer.search || !frame?.candidates?.length || !frame.total_visits) return;
  const pins = [];
  const labels = [];
  for (const { id, visits, played } of rankedVisits(frame)) {
    const share = (100 * visits) / frame.total_visits;
    const text = visitPercent(visits, frame.total_visits);
    const before = targetCell(viewer.job.game, previous, id);
    const cell = viewer.ahead
      ? before
      : before && { row: before.row, col: shiftedColumn(frame, before.row, before.col) };
    const pass = ["go9x9", "othello"].includes(viewer.job.game) && id === previous?.board?.length ** 2;
    labels.push(`${actionName(viewer.job.game, previous, id)} · ${text}${played ? ", played" : ""}`);
    const square =
      flat && cell && $("board").querySelector(`.cell[data-row="${cell.row}"][data-col="${cell.col}"]`);
    const pinned = cell && (!flat || (square && square.dataset.n !== "3"));
    const label = pinned
      ? cellName(viewer.job.game, before, previous)
      : pass
        ? "Pass"
        : viewer.job.game === "connect4"
          ? String.fromCharCode(65 + id)
          : actionName(viewer.job.game, previous, id, "#" + id);
    const item = node("span", played ? "played" : "");
    if (pinned) item.classList.add("pinned");
    item.append(node("b", "", label), node("span", "", text));
    item.dataset.choice = id;
    if (pinned && previous.board_layout === "rings" && previous.board[0].length === 12) {
      // Keep move labels legible when all six placements share a narrow row.
      const place = previous.board.length === 3 ? label[0] + "·" : "R" + (before.row + 1) + "·";
      item.firstElementChild.dataset.compact = place + (before.col || 12);
      item.title = label + " · " + text;
    }
    item.style.setProperty("--share", share + "%");
    choices.append(item);
    if (!pinned) continue;
    const badge = node("span", "visitBadge" + (played ? " played" : ""));
    firstBadge ??= badge;
    badge.dataset.choice = id;
    badge.style.setProperty("--share", share + "%");
    badge.append(node("b", "", text));
    if (square) {
      badge.setAttribute("aria-hidden", "true");
      square.append(badge);
    } else {
      layer.append(badge);
      pins.push({ ...cell, played, badge });
    }
  }
  toggle.setAttribute(
    "aria-description",
    (viewer.ahead ? "Next move. " : "Most visited moves. ") + labels.join(". "),
  );
  if (pins.length) {
    table.labels = pins;
    layer.hidden = false;
    table.invalidate();
  }
  if (choices.childElementCount) choices.hidden = false;
  if (firstBadge) viewer.visitSize.observe(firstBadge, { box: "border-box" });
}

// The labels sit above a moving WebGL canvas. Hit-test their live projection
// as well as flat-board labels, without intercepting drag-to-turn gestures.
class VisitPointer {
  constructor(viewer) {
    this.viewer = viewer;
    this.area = $("area");
    this.card = node("div", "visitTip");
    this.card.hidden = true;
    this.card.setAttribute("aria-hidden", "true");
    $("viewer").append(this.card);
    $("choices").onclick = (e) => {
      const option = e.target.closest("[data-choice]");
      if (option) viewer.inspectVisible(+option.dataset.choice);
    };
  }
  at(e) {
    if (!this.viewer.search) return;
    for (const badge of $("viewer").querySelectorAll(".visitBadge")) {
      const r = badge.getBoundingClientRect();
      if (
        r.width &&
        Math.hypot((e.clientX - r.left) / r.width - 0.5, (e.clientY - r.top) / r.height - 0.5) <= 0.51
      )
        return { badge, r };
    }
  }
  hide() {
    if (!this.badge) return;
    this.badge.classList.remove("reading");
    this.badge = null;
    this.card.hidden = true;
    delete this.area.dataset.reading;
    this.area.title = this.title;
  }
  show({ badge, r }) {
    if (this.badge === badge) return;
    this.hide();
    const v = this.viewer,
      f = v.ahead?.search || v.frames[v.cursor],
      prior = v.frames[v.cursor - (v.ahead ? 0 : 1)];
    const c = rankedVisits(f).find((c) => c.id === +badge.dataset.choice);
    if (!c) return;
    this.title = this.area.title;
    this.area.removeAttribute("title");
    this.area.dataset.reading = "";
    this.badge = badge;
    badge.classList.add("reading");
    const name = actionName(v.job.game, prior, c.id);
    const head = node("b", "", name + (c.played ? " · Played" : ""));
    const visits = `${number(c.visits)} of ${number(f.total_visits)} visits`;
    const value = Number.isFinite(c.value) ? ` · Q ${signed(c.value, 3)}` : "";
    this.card.replaceChildren(head, node("span", "", visits + value));
    const box = $("viewer").getBoundingClientRect();
    this.card.hidden = false;
    const height = this.card.offsetHeight,
      half = this.card.offsetWidth / 2;
    const x = r.left - box.left + r.width / 2;
    // Keep the other percentages visible whenever a clear side is available.
    const left = clamp(x, half + 8, box.width - half - 8);
    const above = r.top - box.top - height - 8,
      below = r.bottom - box.top + 8;
    const peers = [...$("viewer").querySelectorAll(".visitBadge")]
      .filter((el) => el !== badge)
      .map((el) => el.getBoundingClientRect());
    const limit = $("deck").getBoundingClientRect().top - box.top;
    const score = (top) => {
      if (top < 0 || top + height > limit) return Infinity;
      return peers.filter(
        (p) =>
          p.top < box.top + top + height &&
          p.bottom > box.top + top &&
          p.left < box.left + left + half &&
          p.right > box.left + left - half,
      ).length;
    };
    this.card.style.left = left + "px";
    this.card.style.top = (above < 2 || score(below) < score(above) ? below : above) + "px";
  }
}

function signal(frames) {
  const el = $("signal"),
    n = frames.length - 1,
    ns = el.namespaceURI;
  el.replaceChildren();
  if (n < 1) return;
  const draw = (name, attrs) => {
    const part = document.createElementNS(ns, name);
    for (const [k, v] of Object.entries(attrs)) part.setAttribute(k, v);
    el.append(part);
  };
  el.setAttribute("viewBox", "0 0 1000 60");
  const x = (i) => (1000 * i) / n,
    y = (i) => 30 - 26 * fromPlayerOne(frames[i]);
  let d = "M0 30";
  for (let i = 0; i <= n; i++) {
    const X = x(i);
    if (i > 0) {
      const m = (x(i - 1) + X) / 2;
      d += ` C${m},${y(i - 1)} ${m},${y(i)} ${X},${y(i)}`;
    }
  }
  draw("path", { d: d + " L1000,30 Z", class: "waveArea" });
  draw("path", { d: "M0 30H1000", class: "zero" });
  const step = Math.max(1, Math.ceil(n / 120));
  for (let i = 0; i <= n; i += step) {
    const h = i % 5 ? 3 : 6;
    draw("path", { d: `M${x(i)} 60v-${h}`, class: "tick" });
  }
  draw("path", { d, class: "waveLine" });
}

export class Viewer {
  constructor(request) {
    this.request = request;
    this.frames = [];
    this.serial = 0;
    this.paused = true;
    this.ahead = null;
    this.cursor = 0;
    this.follow = true;
    this.frameNumber = -1;
    this.sequence = 0;
    this.job = null;
    this.fallback = false;
    this.flat = false;
    this.winStatus = node("span", "visuallyHidden");
    this.winStatus.setAttribute("role", "status");
    $("viewer").append(this.winStatus);
    $("sample").onchange = (e) => this.select(e.target.value);
    $("follow").onclick = () => {
      this.follow = !this.follow;
      this.followState();
      if (this.follow) this.load("s" + this.job.sample, true);
    };
    $("seek").oninput = (e) => this.jump(+e.target.value);
    this.badges = new VisitPointer(this);
    this.preview = new ReplayPreview(this, { $, node, caption, fromPlayerOne, signed, palettes });
    this.designSheet = new DesignSheet({ $, node, icon });
    this.sound = new TableSound();
    const sound = $("sound");
    sound.hidden = !TableSound.supported();
    sound.onclick = async () => {
      if (sound.disabled || sound.hidden) return;
      const enable = !this.sound.enabled;
      sound.disabled = true;
      try {
        const active = await this.sound.setEnabled(enable);
        sound.title = active ? "Mute move sounds (M)" : "Turn on move sounds (M)";
        if (enable && !active) sound.title = "Move sounds unavailable. Try again (M)";
        on(sound, active);
      } finally {
        sound.disabled = false;
      }
    };
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this.sound.cancel();
    });
    $("speed").onchange = () => {
      if (this.ahead && !this.ahead.single) {
        this.ahead = null;
        this.paint(false);
      } else this.readPace();
      this.schedule();
    };
    $("play").onclick = () => this.toggle();
    $("first").onclick = () => this.jump(0);
    $("prev").onclick = () => this.jump(this.cursor - 1);
    $("next").onclick = () => this.jump(this.cursor + 1, false, true);
    $("last").onclick = () => this.jump(this.frames.length - 1);
    $("expand").onclick = () => this.focusMode(!document.body.classList.contains("focus"));
    $("palette").onclick = () => {
      const keys = ["clay", "milk", "ink", "leaf", "gold"];
      this.manualFinish = true;
      this.finish = keys[(keys.indexOf(this.finish) + 1) % keys.length];
      this.paint(false);
    };
    $("angle").onclick = () => {
      this.preview.hide();
      this.flat = !this.flat;
      this.table?.cameraView(this.flat);
      this.angleButton();
    };
    // Tilt and viewport size both affect how much space percentages have.
    // The projected badges share one diameter, including on the flat board.
    this.visitSize = new ResizeObserver(([entry]) => {
      const badge = entry.target;
      const size = badge.offsetWidth;
      if (!size) return;
      requestAnimationFrame(() => {
        if (badge.isConnected) $("viewer").classList.toggle("compactVisits", size < 17);
      });
    });
    this.search = false;
    $("searchView").onclick = () => {
      this.search = !this.search;
      on($("searchView"), this.search);
      $("searchView").querySelector("span").textContent = this.search ? "Visit share" : "Visits";
      $("searchView").title = this.search
        ? "Hide search visits. Select a percentage to inspect that move."
        : "Show search visits";
      $("searchView").setAttribute("aria-label", this.search ? "Hide search visits" : "Show search visits");
      if (!this.search && !this.ahead?.single) this.ahead = null;
      if (this.search && !this.cursor && !this.ahead && this.frames.length > 1) {
        if ($("speed").value === "auto") this.ahead = pendingSearch(this.frames[1]);
        if (!this.ahead && this.paused) this.cursor = 1;
      }
      this.paint(false);
      this.schedule();
    };
    $("visits").onclick = () => this.inspectVisible();
    $("moveText").onclick = () => this.repeatMove();
    document.addEventListener("keydown", (e) => {
      if (
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        document.querySelector("dialog[open]") ||
        /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)
      )
        return;
      if (e.key === "Escape") this.focusMode(false);
      if (!this.frames.length) return;
      const actions = {
        ArrowLeft: "prev",
        ArrowRight: "next",
        Home: "first",
        End: "last",
        f: "expand",
        h: "highlights",
        m: "sound",
        r: "moveText",
      };
      if (e.key === " " && !/BUTTON|A/.test(e.target.tagName)) actions[" "] = "play";
      if (actions[e.key]) {
        e.preventDefault();
        if (!(e.repeat && e.key === "r")) $(actions[e.key]).click();
      }
    });
    this.init();
  }
  async init() {
    const [module] = await Promise.all([renderer, document.fonts.load("600 16px Archivo")]);
    if (module) {
      try {
        this.table = new module.Table(
          $("table"),
          $("area"),
          () => {
            this.flat = false;
            this.angleButton();
          },
          () => {
            this.fallback = true;
            this.paint(false);
          },
        );
      } catch {
        this.fallback = true;
      }
    } else this.fallback = true;
    if (this.frames.length) this.paint(false);
  }
  angleButton() {
    const el = $("angle");
    el.replaceChildren(icon(this.flat ? "angle" : "top"));
    el.title = this.flat ? "Return to perspective" : "View from above";
    el.setAttribute("aria-label", el.title);
  }
  focusMode(focus) {
    document.body.classList.toggle("focus", focus);
    const el = $("expand");
    el.replaceChildren(icon(focus ? "collapse" : "expand"));
    el.title = focus ? "Exit expanded view" : "Expand replay";
    el.setAttribute("aria-label", el.title);
    if (focus) {
      delete $("focusRun").dataset.phase;
      this.focusReading?.(this.job);
      el.focus();
    }
    this.preview.hide();
    this.table?.invalidate();
  }
  async sync(job, initialGame) {
    const changed = this.job?.id !== job.id;
    // A newly submitted job only learns which table to use after validation.
    if (changed || (job.game && !this.job?.game)) {
      this.manualFinish = false;
      this.finish = defaultFinish(job.game);
    }
    const complete = job.status === "completed";
    const fresh = changed || this.job.status !== job.status;
    // In expanded view a newly finished run gets a link to the score.
    // Finish watching this game instead of cutting to a new one mid-move.
    if (!changed && fresh && complete && document.body.classList.contains("focus")) this.follow = false;
    // A user who paused or chose a replay owns that position. Finishing the
    // run changes the index, but shouldn't take them to an unrelated game.
    const pinned =
      !changed && !this.follow && this.last?.startsWith("s") && Number(this.last.slice(1)) <= job.sample;
    this.job = job;
    // A pending run has no replay controls. Leave expanded view so its
    // questions and the rest of the workspace remain reachable.
    if (!complete && !job.sample && document.body.classList.contains("focus")) this.focusMode(false);
    this.designSheet.sync(job);
    if (fresh) {
      this.sequence++;
      this.serial++;
      this.loading = null;
      if (!pinned) {
        this.last = null;
        this.pause();
        this.follow = job.status === "running";
      }
      this.retryKey = null;
      this.indexed = false;
      this.points = [];
      this.optionsKey = "";
      if (!pinned) this.waiting(this.placeholder(job, "Loading game…"));
      if (changed) {
        this.flat = false;
        this.angleButton();
        this.table?.cameraView(false);
      }
      this.onPlot([], null);
    }
    if (complete && !this.indexed) {
      const epoch = this.sequence;
      try {
        const points = job.points || (await this.request(`/${job.id}/games`));
        if (epoch !== this.sequence) return;
        this.points = points;
        this.onPlot(points, job.metrics);
      } catch (error) {
        if (epoch !== this.sequence) return;
        // An older run may only have samples. A connection error should
        // instead retry the index on the next normal Studio refresh.
        if (error.status !== 404 && error.status !== 409) throw error;
      }
      this.indexed = true;
    }
    if (pinned && complete && this.last?.startsWith("s")) {
      // The completed index replaces recorded evaluation samples with
      // their full games. Keep the same move when switching that one key.
      const sample = job.samples?.[Number(this.last.slice(1)) - 1];
      if (
        sample?.stage === "Evaluation" &&
        this.points.some((g) => g.available && g.game === sample.game)
      ) {
        this.last = "g" + sample.game;
        this.onSelect(sample.game);
        this.done = false;
      }
    }
    this.makeMenu();
    if (!job.sample && !this.points.length) {
      this.waiting(this.placeholder(job, "Waiting for the first move"));
      return;
    }
    const newest = "s" + job.sample;
    const evalGame =
      (initialGame && this.points.find((p) => p.game === initialGame && p.available)) ||
      this.points.find((p) => p.available);
    const choice = complete && evalGame ? "g" + evalGame.game : newest;
    // Let a sampled game play out. The next refresh takes the most recent
    // sample, so even at half speed the viewer never builds up a backlog.
    if (!fresh && this.follow && !this.paused && this.last && newest !== this.last) {
      if (!this.done) await this.load(this.last, true, true);
      return;
    }
    if (!this.last || (this.follow && newest !== this.last)) {
      if (!this.loading) await this.load(this.retryKey || choice, this.follow);
    } else if (!this.done && (job.status === "running" || (pinned && fresh) || this.last.startsWith("g"))) {
      // An older sample can still be growing while new games are recorded.
      await this.load(this.last, this.follow, true);
    }
    this.followState();
  }
  makeMenu() {
    const el = $("sample"),
      job = this.job;
    const stamp = [job.id, job.sample, this.points.length].join();
    if (this.optionsKey === stamp) return;
    this.optionsKey = stamp;
    el.replaceChildren();
    const group = (label, items) => {
      if (!items.length) return;
      const g = node("optgroup");
      g.label = label;
      g.append(...items);
      el.append(g);
    };
    const numberLabel = (n) => (this.points.length > 99 ? String(n).padStart(3, "0") : pad(n));
    const games = this.points.filter((p) => p.available);
    group(
      "Evaluation",
      games.map(
        (p) => new Option(`Game ${numberLabel(p.game)} / ${numberLabel(this.points.length)}`, "g" + p.game),
      ),
    );
    const earlier = [];
    for (let i = 1; i <= job.sample; i++) {
      const s = job.samples?.[i - 1];
      if (s?.stage === "Evaluation" && games.some((g) => g.game === s.game)) continue;
      let name = s?.stage === "Evaluation" ? "Evaluation" : s?.tier || "Self-play";
      earlier.push(
        new Option(name + " · " + (s?.tier ? "Replay " + pad(i) : "Game " + number(s?.game || i)), "s" + i),
      );
    }
    group("Recorded samples", earlier.reverse());
    if (!el.options.length) el.add(new Option("Preparing replay", ""));
    el.disabled = el.options.length < 2;
    if (this.last) el.value = this.last;
  }
  async openLinked({ game, move }) {
    const row = this.points.find((p) => p.game === game);
    const key = "g" + game,
      id = this.job.id;
    if (!row?.available || move > row.moves) return false;
    if (this.last !== key) {
      this.follow = false;
      this.followState();
      await this.load(key, false);
    }
    if (this.job?.id !== id || this.last !== key || this.frames.length <= move) return false;
    this.jump(move);
    return true;
  }
  select(key) {
    this.follow = false;
    this.followState();
    this.load(key, false);
  }
  async load(key, autoplay, same = false) {
    if (this.loading === key) return;
    const job = this.job,
      seq = ++this.serial;
    this.loading = key;
    this.retryKey = null;
    const n = +key.slice(1),
      final = key.startsWith("g");
    if (!same) {
      this.sound.cancel();
      this.pause();
    }
    try {
      const payload =
        job.id === "demo"
          ? (final ? job.evaluations : job.replays)[n - 1]
          : await this.request(`/${job.id}/${final ? "games" : "replay"}/${n}`);
      if (seq !== this.serial || !payload?.frames?.length) return;
      // A slow request can finish after a pause, seek or inspection.
      // Let a longer recording extend the timeline, without taking it over.
      if (autoplay && !this.follow && this.last && this.last !== key && $("sample").value !== key) return;
      const keep = this.last === key && (same || (autoplay && !this.follow));
      const play = autoplay && this.follow;
      this.last = key;
      this.done = payload.done;
      $("sample").value = key;
      if (keep && this.frames.length === payload.frames.length) return;
      const first = payload.frames[0];
      this.frames = !first.action_layout && columnBoard(null, first)
        ? payload.frames.map((frame) => withLayout(frame, first))
        : payload.frames;
      if (!this.manualFinish) this.finish = defaultFinish(this.job.game, this.frames[0]);
      if (!keep || !this.frames[this.cursor + 1]) this.ahead = null;
      const end = this.frames.length - 1;
      if (keep) this.cursor = Math.min(this.cursor, end);
      else this.cursor = play ? Math.max(0, end - 10) : Math.max(0, Math.floor(end * 0.64));
      signal(this.frames);
      this.preview.markPeak();
      this.onSelect(final ? n : null);
      this.paint(false);
      if (play && !prefersStill() && this.paused && this.cursor < end) {
        this.paused = false;
        this.schedule();
      } else if (play && prefersStill()) this.jump(end, true);
      this.controls();
    } catch (error) {
      if (seq === this.serial && !same) {
        this.last = null;
        if (!this.follow && (!error.status || error.status >= 500)) this.retryKey = key;
        this.waiting(error.status === 404 ? "Waiting for this replay…" : error.message);
      }
    } finally {
      if (seq === this.serial) this.loading = null;
    }
  }
  placeholder(job, fallback) {
    if (job.status === "failed" || job.status === "stopped") return "No game was recorded";
    return job.detail || fallback;
  }
  waiting(message) {
    this.sound.cancel();
    this.winStatus.textContent = "";
    this.preview.hide();
    this.frames = [];
    this.ahead = null;
    $("viewer").removeAttribute("data-considering");
    $("viewer").classList.remove("compactVisits");
    this.preview.markPeak();
    this.cursor = 0;
    $("table").hidden = $("board").hidden = $("deck").hidden = true;
    replayReserves($("stage"));
    searchMarks(this);
    $("waiting").hidden = false;
    $("waiting").textContent = message;
    $("angle").hidden = $("palette").hidden = true;
    this.makeMenu();
    this.controls();
  }
  followState() {
    $("follow").hidden = this.job?.status !== "running" || !this.last;
    $("follow").lastElementChild.textContent = this.follow ? "Following" : "Follow live";
    $("follow").title = this.follow ? "Following the live game" : "Follow the latest live game";
    on($("follow"), this.follow);
  }
  controls() {
    const last = this.frames.length - 1;
    for (const key of playbackKeys) $(key).disabled = last < 1;
    $("highlights").hidden = last < 1;
    if (this.cursor <= 0) $("first").disabled = $("prev").disabled = true;
    if (this.cursor >= last) $("next").disabled = $("last").disabled = true;
    const name = this.paused ? "Play replay" : "Pause replay";
    $("play").setAttribute("aria-label", name);
    $("play").replaceChildren(icon(this.paused ? "play" : "pause"));
    this.followState();
    this.onPosition?.();
  }
  repeatMove() {
    if (this.ahead) return this.jump(this.cursor + 1, false, true, this.ahead.single ? 2.4 : 1);
    if (!this.cursor || !this.frames[this.cursor]) return;
    this.sound.cancel();
    this.follow = false;
    this.paused = false;
    this.ahead = beforeMove(this.frames[this.cursor], this.search);
    this.cursor--;
    this.paint(false);
    this.schedule();
  }
  inspectVisible(id) {
    const playing = !this.paused && !this.ahead?.single;
    if (this.ahead) this.jump(this.cursor + 1, true);
    this.inspectMove(this.frames[this.cursor], id, playing);
  }
  readPace() {
    this.tempo =
      this.ahead || pace($("speed").value, this.frames[this.cursor], this.frames[this.cursor - 1]);
    $("tempoNote").textContent = this.tempo.note;
  }
  paint(animate, audible = false, stretch = 1) {
    this.preview.hide();
    const i = this.cursor,
      n = this.frames.length - 1,
      frame = this.frames[i],
      previous = this.frames[i - 1];
    if (!frame) return;
    $("waiting").hidden = true;
    $("deck").hidden = false;
    const view = $("viewer");
    view.toggleAttribute("data-considering", !!this.ahead);
    const palette = playerColors(frame, palettes[this.finish] || palettes.clay);
    view.dataset.finish = this.finish;
    document.documentElement.style.setProperty("--p1", palette[0]);
    document.documentElement.style.setProperty("--p2", palette[1]);
    $("palette").title = palette[2] + " · Change finish";
    replayReserves($("stage"), this.job.game === "gobblet" && frame.stacks ? frame : null, palette);
    const grid = Boolean(frame.board && !frame.hex && !["checkers", "canopy"].includes(this.job.game));
    const detailed = this.job.game === "designed" && Boolean(frame.stacks || frame.piece_types);
    const flat = detailed || this.fallback || !this.table || !grid;
    $("table").hidden = flat;
    // Keep the visits button in place while the renderer loads. A device
    // without WebGL can still change the board finish and inspect the search.
    $("angle").hidden = detailed || this.fallback || !grid;
    $("angle").disabled = !this.table;
    $("palette").hidden = !grid;
    $("area").title = flat ? "" : "Drag to turn the board. Double-click to reset.";
    $("board").style.setProperty(
      "--tray",
      frame.board_layout === "rings" && this.finish === "ink" ? "#20394b" : palette[3],
    );
    $("board").style.setProperty("--rim", palette[4]);
    $("board").hidden = !flat;
    const pattern = winningPattern(this.job.game, frame);
    const speed = $("speed").value;
    const moving = animate && !prefersStill() && (stretch > 1 || speed === "auto" || +speed <= 2);
    if (flat) flatBoard(frame, previous, this.job.game, pattern, palette, moving, stretch);
    else {
      if ($("board").childElementCount) $("board").replaceChildren();
      this.table.set(frame, previous, this.job.game, moving, this.finish, stretch);
    }
    this.readPace();
    if (audible && this.sound.enabled && i && !document.hidden) {
      const game = this.job.game;
      const cell = targetCell(game, previous, frame.action_id);
      const landing = !flat && this.table.landing != null;
      const hit = contact(
        game,
        frame,
        cell,
        stretch > 1 ? 1 : $("speed").value,
        landing,
        landing && this.table.spin,
      );
      this.sound.place({ ...hit, delay: hit.delay * stretch, rotation: hit.rotation * stretch, previous });
    }
    const search = this.ahead?.search || frame;
    searchMarks(this, search, this.ahead ? frame : previous, flat);
    const text = $("moveText");
    const player = search.player == null ? null : search.player + 1;
    const action = this.ahead ? "Next move " + pad(i + 1) : caption(frame, previous, this.job.game);
    const next = this.ahead ? "Reveal move " + (i + 1) : "Next move";
    $("next").title = next;
    $("next").setAttribute("aria-label", next);
    $("table").setAttribute(
      "aria-label",
      `Move ${i}, ${action}. Drag the board to rotate it. Select a piece to jump to its last change.`,
    );
    text.replaceChildren();
    if (player) {
      const who = node("b", "", "Player " + player);
      who.dataset.compact = "P" + player;
      text.append(node("span", "chip p" + player), who);
    }
    text.disabled = !i && !this.ahead;
    text.title = text.disabled ? "" : this.ahead ? "Reveal this move (R)" : "Replay this move (R)";
    text.append(node("span", "action", action));
    if (!text.disabled) text.append(icon(this.ahead ? "play" : "retest"));
    let announcement = "";
    if ("outcome" in frame) {
      const result =
        frame.outcome == null
          ? "Move limit"
          : frame.outcome === 0
            ? "Draw"
            : `Player ${frame.outcome > 0 ? 1 : 2} wins`;
      text.append(node("span", "winner", result));
      if (pattern) {
        const cols = frame.board[0].length;
        const names = [...pattern]
          .sort((a, b) => a - b)
          .map((id) => cellName(this.job.game, { row: Math.floor(id / cols), col: id % cols }, frame));
        announcement =
          names.length > 12
            ? `${result}. Winning pattern covers ${names.length} cells.`
            : `${result}. Winning cells ${names.join(", ")}.`;
      }
    }
    const describe = player ? `Player ${player}, ${action}` : action;
    text.setAttribute(
      "aria-label",
      text.disabled
        ? action
        : `${text.title} · ${describe} ${announcement || text.querySelector(".winner")?.textContent || ""}`.trim(),
    );
    if (this.winStatus.textContent !== announcement) this.winStatus.textContent = announcement;
    $("rootValue").textContent =
      (i || this.ahead) && Number.isFinite(search.value) ? "P1 value " + signed(fromPlayerOne(search)) : "";
    $("visits").title = this.ahead ? "Reveal and inspect the next move" : "Inspect this move";
    $("visits").hidden = (!i && !this.ahead) || !Number.isFinite(search.total_visits);
    $("visits").textContent = $("visits").hidden
      ? ""
      : this.ahead
        ? `${number(search.total_visits)} visits`
        : `${number(frame.visits)}/${number(frame.total_visits)} visits`;
    $("cursor").replaceChildren(
      node("span", "", "Move"),
      node("b", "", pad(i)),
      node("span", "", "/ " + pad(n)),
    );
    $("seek").max = n;
    $("seek").value = i;
    const readout =
      i || this.ahead
        ? `, Player ${player}, ${action}${Number.isFinite(search.value) ? ", Player 1 value " + signed(fromPlayerOne(search)) : ""}`
        : ", initial position";
    $("seek").setAttribute("aria-valuetext", `Move ${i} of ${n}${readout}`);
    $("highlights").setAttribute("aria-label", `Highlights · Move ${i} of ${n}`);
    $("peak").setAttribute("aria-current", String(i > 0 && i === this.preview.peakIndex));
    $("needle").style.left = (100 * i) / Math.max(1, n) + "%";
    this.controls();
  }
  jump(i, keepFollowing = false, audible = false, stretch = 1) {
    this.sound.cancel();
    this.pause();
    if (!keepFollowing) this.follow = false;
    const before = this.cursor;
    this.ahead = null;
    this.cursor = clamp(i, 0, this.frames.length - 1);
    this.paint(this.cursor === before + 1, audible && this.cursor === before + 1, stretch);
  }
  pause() {
    this.paused = true;
    clearTimeout(this.timer);
    this.controls();
  }
  toggle() {
    if (!this.paused) {
      this.follow = false;
      this.pause();
      return;
    }
    if (this.cursor >= this.frames.length - 1) this.jump(0);
    this.preview.hide();
    this.paused = false;
    this.controls();
    this.schedule();
  }
  schedule() {
    clearTimeout(this.timer);
    if (this.paused) return;
    if (this.cursor >= this.frames.length - 1) {
      // While playback owns the current game, sync() defers the next
      // recording. A pause, seek or explicit selection still takes priority.
      const hold =
        this.follow && this.done && this.job?.status === "running"
          ? finishHold($("speed").value, this.frames[this.cursor], this.tempo?.ms)
          : 0;
      if (hold) this.timer = setTimeout(() => this.pause(), hold);
      else this.pause();
      return;
    }
    this.timer = setTimeout(() => {
      if (!document.hidden && !document.querySelector("dialog[open]")) {
        if (this.ahead?.single) return this.repeatMove();
        this.ahead =
          !this.ahead && this.search && $("speed").value === "auto"
            ? pendingSearch(this.frames[this.cursor + 1])
            : null;
        if (this.ahead) this.paint(false);
        else {
          this.cursor++;
          this.paint(true, true);
        }
      }
      this.schedule();
    }, this.tempo?.ms ?? 720);
  }
}
