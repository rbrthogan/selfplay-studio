// The playtest, table, flat board and prints all consume the same public frames.
import { shiftedColumn } from "./studio-rings.js";
import { plumage } from "./studio-canopy.js";

export const palettes = {
  clay: ["#282623", "#fff9e8", "Vermilion", "#f9481e", "#c83212"],
  milk: ["#282623", "#f64a1b", "Chalk", "#f0edde", "#b8b3a7"],
  ink: ["#f84918", "#fff6de", "Graphite", "#373835", "#181816"],
  leaf: ["#191b18", "#faf3df", "Forest", "#37705a", "#102a19"],
  gold: ["#191915", "#fff4df", "Maple", "#e6ae4b", "#674316"],
};

// A complete ordered set of public column labels also describes the layout
// in older recordings. A matching number of actions alone never does.
export function columnBoard(game, frame) {
  if (game === "connect4") return true;
  if (frame?.action_layout) return frame.action_layout === "columns";
  const labels = frame?.action_labels;
  const row = frame?.board?.[0];
  if (!row?.length || frame.board_layout || !labels || Object.keys(labels).length !== row.length) return false;
  return row.every((_, x) => labels[x] === "Column " + (x + 1)) ||
    row.every((_, x) => labels[x] === "Column " + String.fromCharCode(65 + x));
}

// Special labels are per-position, but the layout belongs to the whole game.
// Keep it even when some columns become illegal or no moves remain.
export function withLayout(frame, first) {
  if (frame.action_layout || !columnBoard(null, first)) return frame;
  return { ...frame, action_layout: "columns" };
}

export function columnTarget(game, frame, col) {
  const board = frame.board;
  if (!Number.isInteger(col) || col < 0 || col >= board[0].length) return null;
  let row = 0;
  while (row < board.length && board[row][col] === 0) row++;
  if (row) return { row: row - 1, col };
  // Only a legal full-column action can put a stone in the entry slot.
  return game !== "connect4" && board.every((r) => Math.abs(r[col]) === 1) ? { row: 0, col } : null;
}

export function defaultFinish(game, frame) {
  if (frame?.black_player != null) return "gold";
  if (columnBoard(game, frame)) return "clay";
  return { designed: "ink", go9x9: "gold", othello: "leaf", gobblet: "leaf", checkers: "milk" }[game] || "clay";
}

// The game and its statistics use player IDs. Only the presentation trades colors.
export const stoneColor = (frame, n) => frame?.black_player === 1 && Math.abs(n) === 1 ? -n : n;
export const playerColors = (frame, colors) =>
  frame?.stacks?.length === 9 && !frame.stack_levels ? [...plumage, ...colors.slice(2)] :
  frame?.black_player === 1 ? [colors[1], colors[0], ...colors.slice(2)] : colors;

const rays = [[1, 0], [-1, 0], [0, 1], [0, -1]];

// Legacy grids can imply a one-space push in each occupied direction.
// The candidate must reproduce the complete next board, including equal-color chains.
function pushes(board, id, cols) {
  const moves = [];
  for (const [dx, dy] of rays) {
    let x = id % cols + dx, y = Math.floor(id / cols) + dy;
    while (Math.abs(board[y]?.[x]) === 1) {
      const start = y * cols + x;
      x += dx;
      y += dy;
      moves.push([start, board[y]?.[x] == null ? null : y * cols + x, dx, dy]);
    }
  }
  return moves;
}

function transfers(previous, frame, placed, column) {
  const cols = frame.board[0].length;
  const rows = frame.board.length;
  const explicit = frame.stone_moves != null;
  if (!explicit && placed == null) return;
  let pairs = frame.stone_moves;
  if (!explicit) {
    if (!column) pairs = pushes(previous.board, placed, cols);
    else if (previous.board[Math.floor(placed / cols)][placed % cols] === 0) pairs = [];
    else pairs = previous.board.map((_, y) => {
      const start = y * cols + placed;
      return [start, y + 1 < rows ? start + cols : null, 0, 1];
    });
  }
  if (!Array.isArray(pairs) || pairs.length > rows * cols) return;
  const before = previous.board.flat();
  const after = frame.board.flat();
  const expected = before.slice();
  const slides = new Map(), exits = new Map();
  const valid = (i) => Number.isInteger(i) && i >= 0 && i < before.length;
  for (const pair of pairs) {
    if (!Array.isArray(pair)) return;
    const [start, end] = pair;
    if (!valid(start) || Math.abs(expected[start]) !== 1) return;
    expected[start] = 0;
    const x = start % cols, y = Math.floor(start / cols);
    if (end === null) {
      let edge = pair.slice(2);
      if (explicit) {
        const outward = ([dx, dy]) => previous.board[y + dy]?.[x + dx] == null;
        const direction = column ? [0, 1] :
          [Math.sign(x - placed % cols), Math.sign(y - Math.floor(placed / cols))];
        edge = direction.every(Number.isFinite) && outward(direction) ? direction : rays.find(outward);
      }
      if (!edge) return;
      exits.set(start, { dx: edge[0], dy: edge[1], stone: before[start] });
    } else {
      if (!valid(end) || end === start || slides.has(end)) return;
      slides.set(end, { start, dx: end % cols - x, dy: Math.floor(end / cols) - y });
    }
  }
  for (const [end, { start }] of slides) {
    if (expected[end] !== 0) return;
    expected[end] = before[start];
  }
  if (placed != null && !slides.has(placed)) {
    if (expected[placed] !== 0) return;
    expected[placed] = after[placed];
  }
  if (expected.some((n, i) => n !== after[i])) return;
  return { slides, exits, pushed: !explicit && pairs.length > 0 };
}

// Replay frames name the mover. A playtest supplies the same fields from the
// preceding position. Never infer a coordinate from an opaque action number.
export function transition(previous, frame, game) {
  const changed = new Set();
  const mark = new Set();
  const result = { changed, mark, slides: new Map(), exits: new Map() };
  const board = frame.board, old = previous?.board;
  const cols = board?.[0]?.length;
  if (!cols || !old || old.length !== board.length) return result;
  const id = frame.action_id;
  if (game === "gobblet" && frame.stacks && Number.isInteger(id)) {
    const source = Math.floor(id / 16) - 4;
    if (source >= 0) changed.add(source);
    changed.add(id % 16);
    mark.add(id % 16);
    return result;
  }
  const grid = !frame.hex && !frame.board_layout && !frame.stacks && !frame.piece_types;
  const swapped = previous.black_player != null && frame.black_player != null &&
    previous.black_player !== frame.black_player;
  let placed;
  if (grid && !swapped && board.every((r, y) => r.length === cols && old[y]?.length === cols)) {
    const column = columnBoard(game, previous);
    const entry = column ? columnTarget(game, previous, id) : null;
    const target = entry ? entry.row * cols + id : previous.action_layout === "cells" ? id : null;
    if (Number.isInteger(target) && target >= 0 && (frame.player === 0 || frame.player === 1)) {
      const y = Math.floor(target / cols), x = target % cols;
      if ((column || old[y]?.[x] === 0) && board[y]?.[x] === (frame.player ? -1 : 1)) placed = target;
    }
    const moves = transfers(previous, frame, placed, column);
    if (moves) {
      Object.assign(result, moves);
      if (column && placed != null) {
        result.drop = placed;
        result.distance = entry.row + 1;
      }
    } else if (column) placed = undefined;
  }
  board.forEach((row, y) => row.forEach((n, x) => {
    if (Math.abs(n) !== 1) return;
    const i = y * cols + x;
    const prior = old[y]?.[shiftedColumn(frame, y, x, -1)];
    if (result.slides.has(i)) changed.add(i);
    else if (i === result.drop || stoneColor(previous, prior) !== stoneColor(frame, n)) {
      changed.add(i);
      if (placed == null || i === placed) mark.add(i);
    }
  }));
  return result;
}

export const slideDuration = 345;
export function slideProgress(t) {
  const u = Math.max(0, Math.min(1, (t * slideDuration - 55) / (slideDuration - 55)));
  return u * u * (3 - 2 * u);
}

// The two CSS grids use different stone diameters. Travel in cell units.
export function animateStone(cell, token, motion, id, diameter, stretch = 1) {
  const slide = motion.slides.get(id);
  const exit = motion.exits.get(id);
  if (motion.drop === id) {
    token.classList.add("stoneDrop");
    token.style.setProperty("--stretch", stretch);
    token.style.setProperty("--fall", `-${100 * motion.distance / diameter}%`);
  }
  if (slide) {
    token.classList.add("stoneSlide");
    token.style.setProperty("--stretch", stretch);
    token.style.setProperty("--shift", `translate(${-100 * slide.dx / diameter}%, ${-100 * slide.dy / diameter}%)`);
  }
  if (exit && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const ghost = document.createElement("i");
    ghost.className = "stoneExit";
    ghost.setAttribute("aria-hidden", "true");
    ghost.style.setProperty("--stretch", stretch);
    ghost.style.setProperty("--shift", `translate(${88 * exit.dx}%, ${88 * exit.dy}%)`);
    ghost.style.backgroundColor = exit.stone === 1 ? "var(--p1)" : "var(--p2)";
    ghost.onanimationend = () => ghost.remove();
    cell.append(ghost);
  }
}
