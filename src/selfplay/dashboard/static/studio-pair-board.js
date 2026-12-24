import { paintPiece } from "./studio-pieces.js";
import { paintTray } from "./studio-print.js";
import { winningPattern } from "./studio-delight.js";
import { dialMarks, paintMarks, ringArtwork, ringBoard, ringSteps, shiftedColumn } from "./studio-rings.js";

const colors = ["#fa4e1b", "#fff3d8", "", "#20394b", "#0c1d2b"];
const clamp = (t) => Math.min(1, Math.max(0, t));
function disc(ctx, radius, color, y = 0) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(0, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function enamel(ctx, r, light, dark) {
  const finish = ctx.createRadialGradient(-r * 0.42, -r * 0.56, 0, 0, 0, r);
  finish.addColorStop(0, light);
  finish.addColorStop(1, dark);
  return finish;
}

function counter(ctx, n, last) {
  if (n === 2) {
    disc(ctx, 0.32, "#88959c");
    ctx.fillStyle = "#182d3e";
    ctx.fillRect(-0.2, -0.045, 0.4, 0.09);
    return;
  }
  if (n !== 1 && n !== -1) return;
  const red = n === 1;
  disc(ctx, 0.393, red ? "#972c0f" : "#b79b70", 0.041);
  disc(ctx, 0.39, red ? "#ff9461" : "#fffbed", -0.023);
  disc(ctx, 0.366, red ? enamel(ctx, 0.4, "#ff7842", "#e7350c") : enamel(ctx, 0.4, "#fffdf3", "#f0d7a6"), -0.014);
  if (last) disc(ctx, 0.092, red ? colors[1] : "#c53810", -0.018);
}

function dialFace(ctx, dial, unit) {
  const r = dial.edge;
  ctx.save();
  ctx.shadowColor = "#14191766";
  ctx.shadowBlur = unit * 0.18;
  ctx.shadowOffsetY = unit * 0.12;
  disc(ctx, r, "#0b1720", 0.065);
  ctx.restore();
  disc(ctx, r, enamel(ctx, r, "#e1c591", "#9d7347"));
  disc(ctx, r - 0.058, enamel(ctx, r, "#324d62", "#13293b"));
  ringArtwork(ctx, dial, "#e7c789", "#957249");
  disc(ctx, 0.17, "#102031");
  disc(ctx, 0.133, enamel(ctx, 0.14, "#fff1bd", "#af7941"), -0.015);
}

function rings(ctx, dial, frame, previous, t) {
  const { width, height } = ctx.canvas;
  const unit = Math.min(width, height) / (2 * dial.edge + 0.63);
  ctx.translate(width / 2, height / 2 - 0.05 * unit);
  ctx.scale(unit, unit);
  dialFace(ctx, dial, unit);

  // The chosen socket turns with the ring. A winning spoke may be elsewhere.
  const placed = clamp(t / 0.23);
  const spin = clamp((t - 0.17) / 0.65);
  const remaining = 1 - spin * spin * (3 - 2 * spin);
  const light = clamp((t - 0.82) / 0.18);
  const pattern = !frame.limit && light ? winningPattern("designed", frame) : null;
  const id = frame.action_id ?? (/^\d+$/.test(frame.action) ? Number(frame.action) : null);
  const marks = dialMarks({ ...frame, action_id: id }, dial, pattern);
  if (marks.hand !== null) marks.hand -= frame.rotation.steps * remaining;
  ctx.save();
  if (marks.wins.length) {
    ctx.globalAlpha = light;
    ctx.shadowColor = "#ffb72b";
    ctx.shadowBlur = unit * 0.32;
  }
  paintMarks(ctx, dial, true, marks);
  ctx.restore();

  frame.board.forEach((row, r) => row.forEach((n, c) => {
    const from = shiftedColumn(frame, r, c, -1);
    const old = previous?.board?.[r]?.[from] ?? n;
    const last = frame.action_layout === "cells" && r * dial.cols + from === id;
    const p = dial.at(r, c - ringSteps(frame, r) * remaining);
    if (n === 3 && (old === 3 || placed === 1)) return;
    ctx.save();
    ctx.translate(p.x, -p.y);
    disc(ctx, 0.452, "#587080", 0.032);
    disc(ctx, 0.454, colors[4]);
    if (pattern?.has(r * dial.cols + c)) {
      ctx.save();
      ctx.globalAlpha = light;
      ctx.shadowColor = "#ffae25";
      ctx.shadowBlur = unit * 0.32;
      disc(ctx, 0.49, "#ffdf80");
      ctx.restore();
      disc(ctx, 0.418, "#604322");
    }
    if (old !== n && placed < 1) {
      counter(ctx, old, false);
      ctx.globalAlpha = placed;
      ctx.translate(0, -0.21 * (1 - placed) ** 2);
    }
    if (Math.abs(n) === 1 && (frame.stacks || frame.piece_types))
      paintPiece(ctx, frame, r * dial.cols + c, colors[0], colors[1]);
    else counter(ctx, n, last);
    ctx.restore();
  }));
}

export function paintPairBoard(canvas, frame, previous, progress = 1) {
  const ctx = canvas.getContext("2d");
  const t = previous?.board && Number.isFinite(progress) ? clamp(progress) : 1;
  if (!t) return paintPairBoard(canvas, previous);
  ctx.save();
  ctx.resetTransform();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (frame?.board?.[0]?.length && canvas.width && canvas.height) {
    const dial = ringBoard(frame);
    if (dial) rings(ctx, dial, frame, previous, t);
    // Comparison positions record the player to act, unlike replay frames.
    else paintTray(canvas, "designed", { ...frame, player: previous?.player }, previous, t);
  }
  ctx.restore();
}
