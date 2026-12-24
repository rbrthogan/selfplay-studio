// A shareable plate of one position. Paint the recorded cells at print resolution
// so the image is independent of viewport, animation, camera and WebGL support.
import { $, node, icon, actionName, caption, palettes } from "./studio-board.js";
import { paintPiece } from "./studio-pieces.js";
import { defaultFinish, playerColors, slideProgress, stoneColor, transition } from "./studio-position.js";
import { winningPattern } from "./studio-delight.js";
import { dialMarks, paintMarks, ringArtwork, ringBoard, ringSteps } from "./studio-rings.js";
import { rankedVisits, visitPercent } from "./studio-visits.js";

import { ReplayColors, ReplayGIF } from "./studio-gif.js";
import { pendingSearch } from "./studio-tempo.js";
import { paintGobblet, printReserves } from "./studio-gobblet.js";
import { paintCanopy } from "./studio-canopy.js";

const ink = "#20211d",
  paper = "#f4f1e7",
  red = "#ee4619",
  tau = Math.PI * 2;
const pad = (n, width = 2) => String(n).padStart(width, "0");
const positive = (n) => Number.isSafeInteger(n) && n > 0;
const clean = (value) =>
  String(value ?? "")
    .slice(0, 256)
    .replace(/[\p{Cc}\p{Bidi_Control}]/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();

export function canPrint(viewer) {
  const frame = viewer.frames?.[viewer.cursor],
    board = frame?.board;
  const cols = board?.[0]?.length;
  return !!(
    viewer.job &&
    Array.isArray(board) &&
    !frame?.hex &&
    cols &&
    cols <= 19 &&
    board.length <= 19 &&
    board.every(
      (row) =>
        Array.isArray(row) &&
        row.length === cols &&
        row.every((n) => Number.isInteger(n) && n >= -1 && n <= 3),
    ) &&
    (frame.board_layout !== "rings" || ringBoard(frame))
  );
}

function origin(job, key) {
  const n = Number(key?.slice(1));
  if (!positive(n)) return "Replay";
  if (key.startsWith("g")) return "Evaluation  /  Game " + pad(n, 3);
  const sample = job.samples?.[n - 1];
  if (sample?.stage === "Evaluation" && positive(sample.game))
    return "Evaluation  /  Game " + pad(sample.game, 3);
  return (sample?.stage === "Training" ? "Training  /  " : "") + "Replay " + pad(n, 3);
}

// Always show the played action, even if it fell outside the five supplied by
// the replay. Every visit belongs to one label. Rounding happens only in text.
export function printChoices(frame, prior, game) {
  if (!positive(frame?.total_visits) || !Number.isInteger(frame.action_id) || frame.action_id < 0)
    return [];
  const ranked = rankedVisits(frame);
  const played = ranked.find((row) => row.played);
  if (
    !played ||
    played.visits !== frame.visits ||
    !ranked.every((row) => positive(row.visits)) ||
    ranked.reduce((sum, c) => sum + c.visits, 0) > frame.total_visits
  )
    return [];
  const shown = ranked.filter((c) => !c.played).slice(0, 2);
  shown.unshift(played);
  const rows = shown.map((row) => ({
    label: actionName(game, prior, row.id),
    visits: row.visits,
    played: row.played,
  }));
  const remaining = frame.total_visits - shown.reduce((sum, row) => sum + row.visits, 0);
  if (remaining > 0) rows.push({ label: "Other", visits: remaining, played: false });
  return rows;
}

function disc(a, x, y, r, color) {
  a.beginPath();
  a.arc(x, y, r, 0, tau);
  a.fillStyle = color;
  a.fill();
}

function rim(a, x, y, r, color, width, end = tau) {
  a.beginPath();
  a.arc(x, y, r, -tau / 4, end - tau / 4);
  a.lineWidth = width;
  a.strokeStyle = color;
  a.stroke();
}

function stone(a, n, colors, mark, win, king) {
  const color = n === 2 ? "#89857b" : colors[n === 1 ? 0 : 1];
  const opposite =
    (n === 1 && colors !== palettes.ink) || (n === -1 && colors === palettes.milk) ? paper : ink;
  disc(a, 0, 0.043, 0.423, "#140e0973");
  disc(a, 0, 0.015, 0.409, color);
  disc(a, 0, 0.015, 0.409, "#170d052e");
  disc(a, 0, -0.015, 0.405, color);
  const light = a.createLinearGradient(-0.06, -0.419, 0.06, 0.387);
  light.addColorStop(0, "#fffdf536");
  light.addColorStop(0.58, "#fffdf500");
  light.addColorStop(1, "#120e0a13");
  disc(a, 0, -0.015, 0.405, light);
  rim(a, 0, -0.015, 0.385, "#fffdf52d", 0.012);
  rim(a, 0, -0.015, 0.341, "#10090028", 0.01);
  if (king) rim(a, 0, -0.015, 0.236, "#b7893d", 0.05);
  if (mark) disc(a, 0, -0.015, 0.082, opposite);
  if (win) rim(a, 0, -0.015, 0.265, opposite, 0.041);
}

function grid(a, game, rows, cols, w, h, paint) {
  const go = game === "go9x9",
    cell = game === "othello";
  a.fillStyle = paint;
  a.font = "660 .17px Archivo, sans-serif";
  a.textAlign = "center";
  a.textBaseline = "middle";
  const x = (cols - 1) / 2,
    y = (rows - 1) / 2;
  for (let col = 0; col < cols; col++)
    a.fillText(go ? "ABCDEFGHJ"[col] : String.fromCharCode(65 + col), col - x, -h / 2 + 0.24);
  for (let row = 0; row < rows; row++)
    a.fillText(String(cell || game === "tictactoe" ? row + 1 : rows - row), -w / 2 + 0.24, row - y);
  for (const i of [-1, 1])
    for (const j of [-1, 1]) rim(a, i * (w / 2 - 0.24), j * (h / 2 - 0.24), 0.038, paint, 0.011);
  if (!go && !cell) return;
  const x0 = x + (cell ? 0.5 : 0),
    y0 = y + (cell ? 0.5 : 0);
  for (let i = -x0; i <= x0; i++) a.fillRect(i - 0.008, -y0, 0.016, 2 * y0);
  for (let i = -y0; i <= y0; i++) a.fillRect(-x0, i - 0.008, 2 * x0, 0.016);
  if (go)
    for (const [i, j] of [
      [-2, -2],
      [-2, 2],
      [0, 0],
      [2, -2],
      [2, 2],
    ])
      disc(a, i, j, 0.077, paint);
}

function tray(a, { game, frame, prior, colors, finish }, phase, size) {
  const motion = transition(prior, frame, game);
  const travel = slideProgress(phase);
  const rows = frame.board.length,
    cols = frame.board[0].length;
  const dial = ringBoard(frame),
    blue = dial && finish === "ink";
  const w = dial ? dial.edge * 2 : cols + 0.98,
    h = dial ? w : rows + 0.98;
  const unit = size || Math.min(1396 / w, 1110 / h);
  const face = blue ? "#20394b" : colors[3],
    recess = blue ? "#102234" : colors[4];
  const dark = finish === "ink" || finish === "leaf";
  const win =
    phase < 1
      ? new Set()
      : winningPattern(game, frame) ||
        new Set(["connect4", "tictactoe"].includes(game) ? frame.winning : []);
  a.save();
  if (!size) a.translate(800, 961);
  if ((game === "canopy" || game === "gobblet") && frame.stacks) {
    const edge = game === "gobblet" && !size ? 1030 : unit * w;
    a.translate(-edge / 2, -edge / 2);
    a.scale(edge / 1000, edge / 1000);
    if (game === "gobblet") paintGobblet(a, frame, prior, phase, colors);
    else paintCanopy(a, frame, prior, phase);
    a.restore();
    return { rows, cols, dial, unit, w, h };
  }
  a.scale(unit, unit);
  const edge = new Path2D();
  if (dial) edge.arc(0, 0, dial.edge, 0, tau);
  else edge.roundRect(-w / 2, -h / 2, w, h, 0.32);
  a.save();
  a.shadowColor = "#29231751";
  a.shadowBlur = (42 * a.canvas.width) / 1600;
  a.shadowOffsetY = (35 * a.canvas.width) / 1600;
  a.translate(0, 0.085);
  a.fillStyle = recess;
  a.fill(edge);
  a.restore();
  a.fillStyle = face;
  a.fill(edge);
  a.strokeStyle = "#fff7d737";
  a.lineWidth = 0.014;
  a.stroke(edge);
  if (dial) ringArtwork(a, dial, dark ? "#efd19a" : "#614518", dark ? "#947853" : "#ecd098");
  else grid(a, game, rows, cols, w, h, dark ? "#f8f6dfc9" : "#312313ce");
  // A socket moves around the spindle with its occupant. Use the
  // recorded signed rotation so the last spoke wraps smoothly to zero.
  const remaining = phase >= 1 ? 0 : (1 + Math.cos(Math.PI * Math.max(0, (phase - 0.25) / 0.75))) / 2;
  if (dial) {
    const marks = dialMarks(frame, dial, win);
    if (marks.hand !== null && remaining) marks.hand -= remaining * frame.rotation.steps;
    paintMarks(a, dial, dark, marks);
  }
  frame.board.forEach((row, y) =>
    row.forEach((n, x) => {
      if (n === 3) return;
      const pos = dial?.at(y, x - ringSteps(frame, y) * remaining);
      a.save();
      a.translate(pos ? pos.x : x - (cols - 1) / 2, pos ? -pos.y : y - (rows - 1) / 2);
      if (game === "checkers") {
        if ((x + y) % 2) {
          a.fillStyle = recess;
          a.fillRect(-0.5, -0.5, 1, 1);
        }
      } else if (!["go9x9", "othello"].includes(game)) {
        disc(a, 0, 0.012, 0.444, "#fff7dd3e");
        disc(a, 0, 0, 0.444, recess);
        const wall = a.createRadialGradient(0.035, 0.062, 0.27, 0.03, 0.067, 0.494);
        wall.addColorStop(0, "#00000000");
        wall.addColorStop(0.44, "#140e0711");
        wall.addColorStop(0.95, "#0c090645");
        disc(a, 0, 0, 0.444, wall);
        rim(a, 0, 0, 0.429, "#1d160a21", 0.028);
      }
      const idx = y * cols + x;
      const mark = motion.mark.has(idx) && (game !== "othello" || !prior.board[y][x]);
      if (phase < 1 && motion.drop === idx && mark) {
        // Accelerate along the column and rebound just above the landing.
        const drop = Math.min(1, phase / 0.82);
        const rebound = Math.max(0, (phase - 0.82) / 0.18);
        a.translate(0, -(y + 0.86) * (1 - drop * drop) - 0.42 * rebound * (1 - rebound));
      }
      if (Math.abs(n) === 1 && (frame.stacks || frame.piece_types))
        paintPiece(a, frame, idx, ...playerColors(frame, colors).slice(0, 2), win.has(idx));
      else if (n && !(phase < 1 && motion.slides.has(idx)))
        stone(a, stoneColor(frame, n), colors, mark, win.has(idx), frame.kings?.includes(idx));
      else if (win.has(idx)) rim(a, 0, 0, 0.28, dark ? paper : ink, 0.05);
      a.restore();
    }),
  );
  // Draw moving counters above every well, including when moving left or up.
  if (phase < 1) {
    const moving = (start, dx, dy, leaving) => {
      const row = Math.floor(start / cols), col = start % cols;
      a.save();
      a.translate(col - (cols - 1) / 2 + dx * travel, row - (rows - 1) / 2 + dy * travel);
      if (leaving) a.globalAlpha *= 1 - travel * travel;
      stone(a, stoneColor(prior, prior.board[row][col]), colors, false, false, false);
      a.restore();
    };
    for (const { start, dx, dy } of motion.slides.values()) moving(start, dx, dy, false);
    for (const [start, { dx, dy }] of motion.exits) moving(start, dx, dy, true);
  }
  a.restore();
  return { rows, cols, dial, unit, w, h };
}

// Draw the same tray without the surrounding report, fitted to a preview canvas.
export function paintTray(canvas, game, frame, prior, phase = 1) {
  const finish = defaultFinish(game, frame);
  const dial = ringBoard(frame);
  const width = dial ? dial.edge * 2 : frame.board[0].length + 0.98;
  const height = dial ? width : frame.board.length + 0.98;
  const size = Math.min(canvas.width / width, canvas.height / height) * 0.96;
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.resetTransform();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.translate(canvas.width / 2, canvas.height / 2);
  tray(ctx, { game, frame, prior, colors: palettes[finish], finish }, phase, size);
  ctx.restore();
}

// Use the same board, gravity and ring rotation as the replay export. Crop
// the print to the tray and return its projection for two tappable choices.
export function paintLesson(canvas, print, phase = 1) {
  const size = print.frame.board_layout === "rings" ? 1220 : 1396;
  const scale = canvas.width / size;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.scale(scale, scale);
  ctx.translate(size / 2 - 800, size / 2 - 961);
  const { rows, cols, dial, unit } = tray(ctx, print, phase);
  ctx.restore();
  return ({ row, col }) => {
    const point = dial?.at(row, col);
    return {
      x: 0.5 + ((point ? point.x : col - (cols - 1) / 2) * unit) / size,
      y: 0.5 + ((point ? -point.y : row - (rows - 1) / 2) * unit) / size,
      diameter: (unit * 0.84) / size,
    };
  };
}

function type(
  a,
  value,
  x,
  y,
  size,
  width,
  { align = "left", weight = 650, color = ink, letter = 0, font = "Archivo" } = {},
) {
  const text = clean(value);
  a.save();
  a.textAlign = align;
  a.textBaseline = "alphabetic";
  a.fillStyle = color;
  let str = text;
  for (let px = size; ; px -= 2) {
    a.font = `${weight} ${px}px ${font},sans-serif`;
    a.letterSpacing = `${px * letter}px`;
    if (a.measureText(text).width <= width) break;
    if (px <= Math.min(size, 48)) {
      const glyphs = Array.from(text);
      while (glyphs.length && a.measureText(glyphs.join("") + "…").width > width) glyphs.pop();
      str = glyphs.join("") + "…";
      break;
    }
  }
  // Clip overhanging glyphs, including pathological combining marks from a custom title.
  a.beginPath();
  const left = x - (align === "right" ? width : align === "center" ? width / 2 : 0);
  a.rect(left - 5, y - size, width + 10, size * 1.36);
  a.clip();
  a.fillText(str, x, y, width);
  const span = a.measureText(str).width;
  a.restore();
  return span;
}

function plate(a, print, phase = 1) {
  const { title, source, cursor, move, outcome, frame, choices, colors } = print;
  a.fillStyle = paper;
  a.fillRect(0, 0, 1600, 2000);
  a.save();
  a.translate(86, 78);
  a.scale(1.6, 1.6);
  a.fillStyle = ink;
  a.fill(
    new Path2D("M22 1H12a10 10 0 0 0 0 20h15a3 3 0 0 1 0 6h-6v8h8a11 11 0 0 0 0-22H13a2 2 0 0 1 0-4h9z"),
  );
  disc(a, 32.5, 5.6, 5.1, red);
  disc(a, 9, 30.6, 5.1, red);
  a.restore();
  type(a, "Selfplay Studio", 173, 124, 48, 500, { weight: 720, letter: -0.036 });
  type(a, source, 1514, 120, 33, 800, { align: "right", font: "Plex", weight: 500 });
  a.fillStyle = ink;
  a.fillRect(86, 175, 1428, 3);
  const numberWidth = type(a, pad(cursor), 1513, 330, 154, 268, {
    align: "right",
    color: red,
    weight: 730,
    letter: -0.05,
  });
  type(a, "Move", 1485 - numberWidth, 324, 44, 124, { align: "right", weight: 625, letter: -0.03 });
  type(a, title, 80, 330, 159, 1230 - numberWidth, { weight: 770, letter: -0.043 });
  tray(a, print, phase);
  if (print.game === "gobblet" && frame.stacks) printReserves(a, frame, colors);
  a.fillStyle = ink;
  a.fillRect(86, 1602, 1428, 3);
  const player = frame.player;
  if (player === 0 || player === 1) {
    disc(a, 111, 1680, 24, playerColors(frame, colors)[player]);
    rim(a, 111, 1680, 24, "#302b2136", 2);
    type(a, "Player " + (player + 1) + " played", 156, 1692, 38, 472, {
      font: "Onest",
      weight: 510,
      letter: -0.015,
    });
  }
  type(a, move, 80, 1820, 110, 534, { weight: 763, letter: -0.042 });
  if (outcome && phase === 1) type(a, outcome, 86, 1902, 42, 548, { weight: 535, letter: -0.025 });
  if (choices.length) {
    const total = frame.total_visits;
    const start = 1514 - 207 * choices.length,
      compact = choices.length < 3;
    type(
      a,
      `Search  /  ${total.toLocaleString("en")} ${total === 1 ? "visit" : "visits"}`,
      compact ? 1514 : start,
      1690,
      34,
      816,
      { align: compact ? "right" : "left", font: "Plex", weight: 500 },
    );
    choices.forEach(({ label, visits, played }, i) => {
      const x = start + 100 + i * 207;
      rim(a, x, 1792, 68, "#ddd9ca", 13);
      rim(a, x, 1792, 68, played ? red : ink, 13, (tau * visits) / total);
      type(a, visitPercent(visits, total), x, 1806, 40, 107, { align: "center", letter: -0.045 });
      type(a, label, x, 1918, 35, 194, {
        align: "center",
        weight: played ? 725 : 530,
        color: played ? "#b83209" : ink,
        letter: -0.026,
      });
    });
  } else {
    for (let i = 0; i < 2; i++) {
      const x = 915 + 340 * i;
      disc(a, x, 1794, 45, playerColors(frame, colors)[i]);
      rim(a, x, 1794, 45, "#302b2136", 3);
      type(a, "Player " + (i + 1), x + 76, 1811, 48, 199, { letter: -0.045 });
    }
  }
}

// Take the snapshot synchronously. An in-progress replay can advance, or the
// viewer can switch runs, while the browser is loading the bundled fonts.
export function printSnapshot(viewer) {
  if (!canPrint(viewer)) throw new Error("Open a grid or ring board to save a print.");
  const { job, frames, cursor, finish } = viewer,
    { game } = job;
  const frame = frames[cursor],
    prior = frames[cursor - 1];
  const outcome = !("outcome" in frame)
    ? null
    : frame.outcome == null
      ? "Move limit"
      : frame.outcome === 0
        ? "Draw"
        : `Player ${frame.outcome > 0 ? 1 : 2} wins`;
  return {
    title: clean(job.title) || "Game",
    source: origin(job, viewer.last),
    cursor,
    game,
    frame,
    prior,
    outcome,
    move: clean(caption(frame, prior, game)),
    choices: printChoices(frame, prior, game),
    finish,
    colors: palettes[finish] || palettes.clay,
  };
}

export async function createPrint(viewer) {
  const print = printSnapshot(viewer);
  if (document.fonts)
    await Promise.all(
      ["780 160px Archivo", "510 38px Onest", "500 34px Plex"].map((font) =>
        document.fonts.load(font).catch(() => []),
      ),
    );
  const canvas = document.createElement("canvas");
  canvas.width = 1600;
  canvas.height = 2000;
  canvas.setAttribute("role", "img");
  const { title, source, cursor, move, outcome, choices, frame } = print;
  const who = frame.player === 0 || frame.player === 1 ? "Player " + (frame.player + 1) + " played " : "";
  const visits = choices.length
    ? "Search visits. " + choices.map((c) => c.label + " " + c.visits).join(", ")
    : null;
  canvas.setAttribute(
    "aria-label",
    [title, clean(source), "Move " + cursor, who + move, outcome, visits].filter(Boolean).join(". "),
  );
  plate(canvas.getContext("2d", { alpha: false }), print);
  return canvas;
}

// A bounded clip prevents very long games from exhausting mobile memory.
// The first board is the position immediately before the named move range.
export function clipRange(size, cursor) {
  if (size < 2) return null;
  const first = Math.max(1, Math.min(cursor - 21, size - 42));
  return { first, last: Math.min(size - 1, first + 41) };
}

function makeClip(viewer, range) {
  const film = [];
  const add = (print, phase, delay) => film.push({ print, phase, delay });
  add(printSnapshot({ ...viewer, cursor: range.first - 1 }), 1, 65);
  for (let i = range.first; i <= range.last; i++) {
    const print = printSnapshot({ ...viewer, cursor: i });
    const { game, frame } = print;
    const ring = ringBoard(frame) && frame.rotation && ringSteps(frame, frame.rotation.ring);
    const motion = transition(print.prior, frame, game);
    if (game === "canopy" || game === "gobblet" || motion.drop != null || ring || motion.slides.size || motion.exits.size) {
      const frames = ring ? [0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.93] : [0.04, 0.24, 0.44, 0.64, 0.82, 0.91];
      for (const phase of frames) add(print, phase, 4);
    }
    const interest = i === viewer.cursor || !!pendingSearch(frame);
    const hold = game === "connect4" || ring ? 18 : 42;
    add(print, 1, i === range.last ? 160 : interest ? hold + 32 : hold);
  }
  return film;
}

const clipWidth = 640,
  clipHeight = 800;
function drawing(canvas) {
  canvas.width = clipWidth;
  canvas.height = clipHeight;
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  ctx.scale(clipWidth / 1600, clipHeight / 2000);
  return {
    paint({ print, phase }) {
      ctx.save();
      plate(ctx, print, phase);
      ctx.restore();
    },
    pixels: () => ctx.getImageData(0, 0, clipWidth, clipHeight).data,
  };
}

async function encode(film, active, progress) {
  const scratch = drawing(node("canvas"));
  const colors = new ReplayColors();
  const yieldToBrowser = () => new Promise((resolve) => setTimeout(resolve, 0));
  for (const index of new Set([0, Math.floor(film.length * 0.5), film.length - 1])) {
    if (!active()) return;
    scratch.paint(film[index]);
    colors.sample(scratch.pixels());
    await yieldToBrowser();
  }
  const gif = new ReplayGIF(clipWidth, clipHeight, colors);
  let start = performance.now();
  for (const [i, frame] of film.entries()) {
    if (!active()) return;
    scratch.paint(frame);
    gif.append(scratch.pixels(), frame.delay);
    if (performance.now() - start > 36) {
      progress(Math.floor((100 * (i + 1)) / film.length));
      await yieldToBrowser();
      start = performance.now();
    }
  }
  return gif.finish();
}

function downloadImage(blob, name) {
  const a = node("a");
  a.download = name;
  a.href = URL.createObjectURL(blob);
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}

// A clip is only rendered after an explicit request. The preview shares
// the encoder's timeline and can be paused without losing the download.
function clipControls(viewer, proof, holder, still, active, name) {
  const range = clipRange(viewer.frames.length, viewer.cursor);
  if (!range) return;
  for (let i = range.first - 1; i <= range.last; i++) if (!canPrint({ ...viewer, cursor: i })) return;
  const source = {
    job: viewer.job,
    frames: viewer.frames,
    cursor: viewer.cursor,
    last: viewer.last,
    finish: viewer.finish,
  };
  const segment = range.first + "–" + range.last;
  const menu = node("div", "printModes"),
    photo = node("button", "", "Still"),
    loop = node("button", "", "Replay GIF"),
    tools = node("div", "printActions"),
    status = node("p"),
    play = node("button", "link", "Pause"),
    save = node("button", "primary", "Save GIF");
  loop.prepend(icon("play"));
  loop.id = "showGif";
  photo.id = "showStill";
  save.id = "saveGif";
  save.prepend(icon("export"));
  play.id = "playGif";
  play.hidden = true;
  save.disabled = true;
  for (const b of [play, save, photo, loop]) b.type = "button";
  menu.setAttribute("role", "group");
  menu.setAttribute("aria-label", "Print format");
  photo.setAttribute("aria-pressed", "true");
  loop.setAttribute("aria-pressed", "false");
  menu.append(photo, loop);
  tools.hidden = true;
  tools.append(status, play, save);
  status.setAttribute("role", "status");
  proof.prepend(menu);
  proof.append(tools);
  let version = 0,
    film,
    blob,
    replay,
    timer,
    display,
    position = 0;
  const stop = () => {
    clearTimeout(timer);
    timer = null;
    play.textContent = "Play";
  };
  const show = () => {
    if (!active() || tools.hidden) return stop();
    play.textContent = "Pause";
    const cell = film[position];
    if (!document.hidden) {
      display.paint(cell);
      position = (position + 1) % film.length;
    }
    timer = setTimeout(show, document.hidden ? 500 : 10 * cell.delay);
  };
  play.onclick = () => (timer ? stop() : show());
  const mode = (motion) => {
    photo.setAttribute("aria-pressed", String(!motion));
    loop.setAttribute("aria-pressed", String(motion));
    tools.hidden = !motion;
    still.hidden = motion;
    if (replay) replay.hidden = !motion;
    const poster = holder.querySelector("canvas:not(.clipFrame)");
    if (poster) poster.hidden = motion && !!replay;
  };
  photo.onclick = () => {
    version++;
    stop();
    mode(false);
  };
  loop.onclick = async () => {
    if (!tools.hidden) return;
    const token = ++version;
    const valid = () => active() && token === version;
    mode(true);
    try {
      if (!blob) {
        save.disabled = true;
        status.textContent = "Preparing moves " + segment + "…";
        // Freeze the visible replay and its finish even if live training
        // delivers another game before the animation is ready.
        if (document.fonts) await document.fonts.ready;
        if (!valid()) return;
        film = makeClip(source, range);
        const result = await encode(
          film,
          valid,
          (p) => (status.textContent = "Rendering GIF · " + p + "%"),
        );
        if (!valid() || !result) return;
        blob = result;
        replay = node("canvas", "clipFrame");
        replay.setAttribute("role", "img");
        replay.setAttribute(
          "aria-label",
          film[0].print.title + " · Moves " + segment + " · Animated replay with search shares",
        );
        display = drawing(replay);
        holder.append(replay);
        const duration = film.reduce((sum, c) => sum + c.delay, 0) / 100;
        status.textContent =
          "Moves " +
          segment +
          " · " +
          duration.toFixed(1) +
          " s · " +
          (blob.size < 1000000
            ? Math.ceil(blob.size / 1000) + " KB"
            : (blob.size / 1000000).toFixed(1) + " MB");
        play.hidden = false;
        save.disabled = false;
        save.onclick = () =>
          downloadImage(blob, name + "moves-" + pad(range.first) + "-" + pad(range.last) + ".gif");
      }
      mode(true);
      position = 0;
      show();
    } catch {
      if (valid()) status.textContent = "Couldn’t render the GIF. Choose Still to save a PNG.";
    }
  };
  $("info").addEventListener(
    "close",
    () => {
      version++;
      stop();
    },
    { once: true },
  );
}

// Use an explicit preview and save button. The print never includes a URL,
// run ID, user account, prompt, or implementation.
export function openPrint(viewer, info) {
  if (!canPrint(viewer)) return;
  viewer.pause();
  const key = viewer.last;
  const { cursor } = viewer;
  const safe = clean(viewer.job.title)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .slice(0, 48)
    .replace(/^-|-$/g, "");
  const which = /^[sg]\d+$/.test(key)
    ? (key[0] === "g" ? "game-" : "replay-") + pad(Number(key.slice(1)), 3) + "-"
    : "";
  const name = `${safe || "studio"}-${which}move-${pad(cursor)}.png`;
  const proof = node("div", "printProof"),
    controls = node("div", "printActions");
  const status = node("p", "", "Preparing the print…");
  status.setAttribute("role", "status");
  const save = node("button", "primary", "Save PNG");
  save.type = "button";
  save.disabled = true;
  save.id = "savePrint";
  save.prepend(icon("export"));
  const clipboard = node("button", "link", "Copy image");
  clipboard.type = "button";
  clipboard.hidden = !window.ClipboardItem || !navigator.clipboard?.write;
  clipboard.disabled = true;
  const holder = node("div", "printPaper");
  controls.append(status, clipboard, save);
  proof.append(holder, controls);
  info("Replay print", proof);
  const current = () => proof.isConnected && $("info").open;
  clipControls(viewer, proof, holder, controls, current, `${safe || "studio"}-${which}`);
  // The dialog can be closed or replaced before encoding finishes.
  createPrint(viewer)
    .then((canvas) => {
      if (!current()) return;
      canvas.hidden = !!holder.querySelector(".clipFrame:not([hidden])");
      holder.prepend(canvas);
      return new Promise((resolve, reject) =>
        canvas.toBlob((data) => (data ? resolve(data) : reject(new Error("No image data"))), "image/png"),
      );
    })
    .then((data) => {
      if (!data || !current()) return;
      save.disabled = clipboard.disabled = false;
      status.textContent = "1,600 × 2,000 px";
      save.onclick = () => downloadImage(data, name);
      clipboard.onclick = async () => {
        try {
          await navigator.clipboard.write([new ClipboardItem({ "image/png": data })]);
          clipboard.textContent = "Copied";
        } catch {
          status.textContent = "Copy unavailable. Use Save PNG.";
        }
      };
    })
    .catch(() => {
      status.textContent = "Couldn’t render the print. Try opening the report in another browser.";
    });
}

export function printOption(viewer, info, current) {
  if (viewer.job?.id !== current.id || viewer.loading || !canPrint(viewer)) return [];
  // A live training tape may switch while the file menu is open.
  const snapshot = {
    job: viewer.job,
    frames: viewer.frames,
    last: viewer.last,
    cursor: viewer.cursor,
    finish: viewer.finish,
    pause: () => viewer.pause(),
  };
  const b = node("button", "download");
  b.type = "button";
  b.id = "printPosition";
  const label = node("span", "", "Replay print");
  label.append(
    node(
      "small",
      "",
      `Move ${pad(snapshot.cursor)} · PNG${snapshot.frames.length > 1 ? " or replay GIF" : ""}`,
    ),
  );
  b.append(label, icon("arrow"));
  b.onclick = () => openPrint(snapshot, info);
  return [b];
}
