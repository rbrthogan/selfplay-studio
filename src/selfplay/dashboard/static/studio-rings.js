// Concentric boards keep the same rectangular observation and action IDs.
// Geometry is measured in units of one socket, with +y pointing up.
const tau = 2 * Math.PI;
const wrap = (index, cols) => ((index % cols) + cols) % cols;

// A 12-spoke board reads as a clock, starting at the socket on top.
export const ringName = (rows, row) =>
  rows === 3 ? ["Outer", "Middle", "Inner"][row] : "Ring " + (row + 1);

export function ringBoard(frame) {
  if (frame?.board_layout !== "rings") return null;
  const rows = frame.board?.length;
  const cols = frame.board?.[0]?.length;
  if (!(
    rows >= 1 &&
    rows <= 5 &&
    cols >= 4 &&
    cols <= 16 &&
    frame.board.every((row) => row.length === cols)
  ))
    return null;
  const pitch = 1.105,
    inner = Math.max(1.63, 0.535 / Math.sin(Math.PI / cols));
  const radius = (row) => inner + (rows - 1 - row) * pitch;
  const edge = radius(0) + 1.065;
  const angle = tau / cols;
  return {
    rows,
    cols,
    radius,
    angle,
    edge,
    pitch,
    at(row, col) {
      const r = radius(row);
      return { x: Math.sin(col * angle) * r, y: Math.cos(col * angle) * r };
    },
    cell(x, y) {
      const row = Math.round((radius(0) - Math.hypot(x, y)) / pitch) || 0;
      if (row < 0 || row >= rows) return null;
      const col = wrap(Math.round(Math.atan2(x, y) / angle), cols);
      const center = this.at(row, col);
      return Math.hypot(center.x - x, center.y - y) <= 0.44 ? { row, col } : null;
    },
  };
}

export function ringSteps(frame, row) {
  const turn = frame?.rotation;
  return frame?.board_layout === "rings" &&
    turn?.ring === row &&
    Number.isInteger(turn.steps) &&
    Math.abs(turn.steps) < frame.board[0].length
    ? turn.steps
    : 0;
}

// A move refers to a socket before it turns. Follow that socket even when
// its occupant or a neighbouring stone crosses the A / last spoke boundary.
export function shiftedColumn(frame, row, col, direction = 1) {
  const steps = ringSteps(frame, row);
  return steps ? wrap(col + direction * steps, frame.board[0].length) : col;
}

export function ringArtwork(a, layout, ink, light) {
  const { edge, rows, cols, radius, angle } = layout;
  a.save();
  a.strokeStyle = ink;
  a.fillStyle = ink;
  a.textAlign = "center";
  a.textBaseline = "middle";
  const round = (r, w) => {
    a.beginPath();
    a.arc(0, 0, r, 0, tau);
    a.lineWidth = w;
    a.stroke();
  };
  round(edge - 0.135, 0.018);
  round(edge - 0.425, 0.012);
  const mark = (theta, r, length, width) => {
    a.save();
    a.rotate(theta);
    a.fillRect(-width / 2, -r, width, length);
    a.restore();
  };
  const n = cols * 10;
  for (let i = 0; i < n; ++i) {
    const spoke = i % 10 === 0;
    if (!spoke) mark((i * tau) / n, edge - 0.16, i % 5 === 0 ? 0.175 : 0.079, i % 5 === 0 ? 0.025 : 0.014);
    else {
      const theta = (i * tau) / n;
      // Measure the type above one CSS pixel. Some canvas implementations
      // round the glyph advances to zero in the board's small coordinate space.
      const size = 100;
      a.save();
      a.scale(1 / size, 1 / size);
      a.font = "600 19.6px Archivo, sans-serif";
      a.direction = "ltr";
      a.fillText(
        cols === 12 ? String(i / 10 || 12) : String.fromCharCode(65 + i / 10),
        Math.sin(theta) * (edge - 0.28) * size,
        (-Math.cos(theta) * (edge - 0.28) + 0.006) * size,
      );
      a.restore();
    }
  }
  for (let j = 0; j < rows; ++j) {
    const r = radius(j);
    round(r + 0.49, 0.014);
    if (j === rows - 1) round(r - 0.49, 0.012);
    // Fine spoke references flank the recesses on each rim.
    for (let i = 0; i < cols; ++i) {
      mark(i * angle, r + 0.523, 0.066, 0.03);
      if (j === rows - 1) mark(i * angle, r - 0.472, 0.068, 0.026);
    }
  }
  const hub = radius(rows - 1) - 0.62;
  round(hub, 0.022);
  round(hub * 0.88, 0.013);
  for (let i = 0; i < cols * 2; ++i) mark((i * angle) / 2, hub * 0.99, hub * (i % 2 ? 0.052 : 0.12), 0.026);
  // A two-tone compass rose marks the stationary centre of the spindle.
  for (let i = 0; i < 16; ++i) {
    const len = hub * (i % 4 === 0 ? 0.83 : i % 2 === 0 ? 0.67 : 0.47);
    a.save();
    a.rotate((i * tau) / 16);
    for (const dir of [-1, 1]) {
      a.beginPath();
      a.moveTo(0, 0);
      a.lineTo(dir * hub * 0.074, -hub * 0.232);
      a.lineTo(0, -len);
      a.closePath();
      a.fillStyle = dir === 1 ? ink : light;
      a.fill();
    }
    a.restore();
  }
  a.restore();
}

// Shared by the flat fallback, the replay preview and the 3D case's engraved dial.
export function drawDial(canvas, layout, ink, light, marks, dark) {
  const ctx = canvas.getContext("2d");
  const unit = canvas.width / (layout.edge * 2);
  ctx.save();
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.scale(unit, unit);
  ringArtwork(ctx, layout, ink, light);
  if (marks) paintMarks(ctx, layout, dark, marks);
  ctx.restore();
}

// A dial hand tracks the socket that was played. A win is a separate
// indication because a turn can complete somebody else's spoke elsewhere.
export function dialMarks(frame, dial, pattern) {
  const wins = [];
  const { rows, cols } = dial;
  if (pattern && rows >= 2 && (frame.outcome === 1 || frame.outcome === -1)) {
    for (let col = 0; col < cols; col++) {
      if (frame.board.every((r, i) => pattern.has(i * cols + col) && r[col] === frame.outcome))
        wins.push(col);
    }
  }
  const action = frame.action_id;
  if (frame.action_layout !== "cells" || !Number.isInteger(action) || action < 0 || action >= rows * cols)
    return { hand: null, wins };
  const row = Math.floor(action / cols);
  const hand = ringSteps(frame, row) ? shiftedColumn(frame, row, action % cols) : null;
  return { hand, wins };
}

// Shared enamel and brass artwork, in socket units. In 3D these sit
// between the rotating trays and the tops of the counters.
export function pointerArt(ctx, dial, dark, won) {
  const hub = dial.radius(dial.rows - 1) - 0.62;
  const length = won ? dial.edge - 0.28 : hub + 0.17;
  const brass = dark ? "#ffdb85" : "#634219";
  const border = dark ? "#15232f" : "#fff2c9";
  const x = hub * 0.27;
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.lineWidth = 0.043;
  ctx.strokeStyle = border;
  ctx.fillStyle = won ? brass : "#ff5525";
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(hub * 0.8, -0.101);
  ctx.lineTo(hub * 0.79, -0.172);
  ctx.lineTo(hub + 0.17, 0);
  ctx.lineTo(hub * 0.79, 0.172);
  ctx.lineTo(hub * 0.8, 0.101);
  ctx.closePath();
  ctx.stroke();
  ctx.fill();
  if (won) {
    ctx.beginPath();
    ctx.moveTo(hub + 0.075, 0);
    ctx.lineTo(length - 0.2, 0);
    ctx.lineWidth = 0.142;
    ctx.stroke();
    ctx.strokeStyle = brass;
    ctx.lineWidth = 0.089;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(length, 0, 0.197, 0, tau);
    ctx.lineWidth = 0.049;
    ctx.stroke();
  }
  ctx.restore();
}

export function paintMarks(ctx, dial, dark, marks) {
  const { hand, wins } = marks;
  for (const col of wins.length ? wins : hand === null ? [] : [hand]) {
    ctx.save();
    ctx.rotate(col * dial.angle - Math.PI / 2);
    pointerArt(ctx, dial, dark, wins.length > 0);
    ctx.restore();
  }
}
