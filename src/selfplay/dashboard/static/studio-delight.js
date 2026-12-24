import { paintPiece } from "./studio-pieces.js";
import { playerColors, stoneColor, transition } from "./studio-position.js";
import { ringBoard, shiftedColumn } from "./studio-rings.js";
import { paintGobblet } from "./studio-gobblet.js";
import { paintCanopy } from "./studio-canopy.js";

// A piece and its point on the value trace are two views of the same move.
// Derive everything from recorded positions. Never guess a move from its action ID.
export function changedAt(frames, index, row, col) {
  const piece = stoneColor(frames[index], frames[index]?.board?.[row]?.[col]);
  if (piece !== 1 && piece !== -1) return null;
  while (index > 0) {
    const frame = frames[index];
    const width = frame.board[0].length;
    const slide = transition(frames[index - 1], frame).slides.get(row * width + col);
    if (slide) {
      row = Math.floor(slide.start / width);
      col = slide.start % width;
    } else col = shiftedColumn(frame, row, col, -1);
    const before = frames[index - 1]?.board?.[row]?.[col];
    if (before == null) return null;
    if (frame.stacks && frame.stacks[row * width + col]?.at(-1) !== frames[index - 1].stacks?.[row * width + col]?.at(-1)) break;
    if (stoneColor(frames[index - 1], before) !== piece) break;
    const cols = frames[index].board[0].length;
    const id = row * cols + col;
    if (frames[index].stacks?.[id]?.at(-1) !== frames[index - 1].stacks?.[id]?.at(-1) ||
        frames[index].piece_types?.[id] !== frames[index - 1].piece_types?.[id]) break;
    index--;
  }
  return index;
}

// The report records whole-turn stakes, even for games with multiple decisions
// in a turn. Jump to the first move in that turn. A flat trace has no peak.
export function peakMove(frames) {
  let index = 0,
    low = Infinity,
    high = 0;
  for (let i = 1; i < frames.length; ++i) {
    const value = frames[i].turn_stakes;
    if (!Number.isFinite(value)) return 0;
    low = Math.min(low, value);
    if (value > high) {
      index = i;
      high = value;
    }
  }
  // Don't call out a peak if it is indistinguishable at the displayed precision.
  const peak = high.toFixed(4);
  return peak !== low.toFixed(4) && peak !== "0.0000" ? index : 0;
}

// These are cell coordinates supplied by the rules, never action IDs. A
// pattern may contain either player's stones and need not form a straight line.
export function winningPattern(game, frame) {
  if (game !== "designed" || (frame.outcome !== 1 && frame.outcome !== -1)) return null;
  const cells = frame.winning;
  const cols = frame.board?.[0]?.length;
  if (!cols || !Array.isArray(cells) || !cells.length || cells.length > frame.board.length * cols)
    return null;
  const pattern = new Set();
  for (const id of cells) {
    if (!Number.isInteger(id) || id < 0 || id >= frame.board.length * cols || pattern.has(id)) return null;
    if (frame.board[Math.floor(id / cols)][id % cols] === 3) return null;
    pattern.add(id);
  }
  return pattern;
}

// A small print of the position, redrawn only when a different turn is inspected.
// The thumbnail never asks WebGL to render a second scene.
export function printPosition(canvas, frame, previous, game, colors, scale = 1) {
  const board = frame.board;
  canvas.hidden = !board?.[0]?.length || !!frame.hex;
  if (canvas.hidden) return;
  const [first, second, , tray, recess] = playerColors(frame, colors);
  const motion = transition(previous, frame);
  const pattern = winningPattern(game, frame);
  const rows = board.length,
    cols = board[0].length;
  const dial = ringBoard(frame);
  const w = dial ? dial.edge * 2 : cols + 0.52,
    h = dial ? w : rows + 0.52;
  const size = scale * Math.min(156 / w, 136 / h);
  canvas.width = Math.ceil(w * size);
  canvas.height = Math.ceil(h * size);
  const ctx = canvas.getContext("2d");
  if (game === "gobblet" && frame.stacks) {
    ctx.scale(canvas.width / 1000, canvas.height / 1000);
    paintGobblet(ctx, frame, previous, 1, colors);
    return;
  }
  if (game === "canopy" && frame.stacks) {
    ctx.scale(canvas.width / 1000, canvas.height / 1000);
    paintCanopy(ctx, frame);
    return;
  }
  ctx.scale(size, size);
  ctx.fillStyle = tray;
  ctx.beginPath();
  ctx.roundRect(0, 0, w, h, dial ? w / 2 : 0.35);
  ctx.fill();
  ctx.translate(dial ? w / 2 : 0.76, dial ? h / 2 : 0.76);
  if (dial) {
    ctx.strokeStyle = "#ddc089";
    ctx.lineWidth = 0.04;
    for (let i = 0; i < rows; i++) {
      ctx.beginPath();
      ctx.arc(0, 0, dial.radius(i), 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  const go = game === "go9x9";
  const grid = go || game === "othello";
  if (grid) {
    ctx.strokeStyle = recess;
    ctx.lineWidth = 0.055;
    const edge = go ? 0 : 0.5;
    ctx.beginPath();
    for (let i = -edge; i <= cols - 1 + edge; i++) {
      ctx.moveTo(i, -edge);
      ctx.lineTo(i, rows - 1 + edge);
    }
    for (let j = -edge; j <= rows - 1 + edge; j++) {
      ctx.moveTo(-edge, j);
      ctx.lineTo(cols - 1 + edge, j);
    }
    ctx.stroke();
  }
  for (let y = 0; y < rows; y++)
    for (let x = 0; x < cols; x++) {
      const n = board[y][x];
      const p = dial?.at(y, x);
      const u = p?.x ?? x,
        v = p ? -p.y : y;
      if (game === "checkers" && (x + y) % 2) {
        ctx.fillStyle = recess;
        ctx.fillRect(x - 0.5, y - 0.5, 1, 1);
      }
      if (!n && (grid || game === "checkers")) continue;
      if (Math.abs(n) === 1 && (frame.stacks || frame.piece_types)) {
        ctx.save();
        ctx.translate(u, v);
        paintPiece(ctx, frame, y * cols + x, first, second, pattern?.has(y * cols + x));
        ctx.restore();
        continue;
      }
      ctx.beginPath();
      ctx.fillStyle = n === 1 ? first : n === -1 ? second : n === 2 ? "#919082" : recess;
      ctx.arc(u, v, 0.41, 0, Math.PI * 2);
      ctx.fill();
      if (frame.kings?.includes(y * cols + x) || pattern?.has(y * cols + x)) {
        ctx.beginPath();
        ctx.strokeStyle = n === 1 ? second : first;
        ctx.lineWidth = 0.065;
        ctx.arc(u, v, 0.28, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (motion.mark.has(y * cols + x)) {
        ctx.beginPath();
        ctx.fillStyle = n === 1 ? second : first;
        ctx.arc(u, v, 0.155, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  // The search inspector uses the very same projection to mark a choice on
  // the pre-move diagram. Include the sub-pixel rounding of the canvas edges.
  return ({ row, col }) => {
    const p = dial?.at(row, col);
    return {
      x: ((p ? w / 2 + p.x : 0.76 + col) * size) / canvas.width,
      y: ((p ? h / 2 - p.y : 0.76 + row) * size) / canvas.height,
      diameter: (0.82 * size) / canvas.width,
    };
  };
}

export class ReplayPreview {
  constructor(viewer, { $, node, caption, fromPlayerOne, signed, palettes }) {
    this.viewer = viewer;
    this.move = caption;
    this.colors = palettes;
    this.value = fromPlayerOne;
    this.signed = signed;
    this.area = $("area");
    this.areaTitle = this.area.title;
    this.labels = [$("moveText"), $("rootValue").parentElement];
    this.hint = $("peek");
    this.hint.setAttribute("aria-hidden", "true");
    this.needle = node("div", "previewNeedle");
    this.needle.setAttribute("aria-hidden", "true");
    this.stamp = node("div", "moveStamp");
    this.stamp.setAttribute("aria-hidden", "true");
    $("viewer").append(this.stamp);
    $("wave").append(this.needle);
    this.peak = $("peak");
    this.mark = $("peakMark");
    this.peak.onclick = () => viewer.jump(this.peakIndex);
    this.peak.onpointerenter = (event) => {
      if (event.pointerType !== "touch" && viewer.paused) this.show(this.peakIndex);
    };
    this.peak.onpointerleave = this.peak.onblur = () => this.hide();
    this.peak.onfocus = () => {
      if (this.peak.matches(":focus-visible") && viewer.paused) this.show(this.peakIndex);
    };
    this.seek = $("seek");
    this.print = node("canvas");
    this.turn = node("small");
    this.action = node("b");
    this.score = node("small");
    const info = node("span", "previewLabel");
    info.append(this.turn, this.action, this.score);
    this.hint.replaceChildren(this.print, info);
    this.hide();

    this.seek.onpointermove = (e) => {
      if (e.buttons || e.pointerType === "touch") return;
      const r = this.hint.parentElement.getBoundingClientRect();
      const p = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      this.show(Math.round(p * (viewer.frames.length - 1)));
    };
    this.seek.onpointerleave = this.seek.onpointerdown = () => this.hide();

    this.area.addEventListener("pointermove", (e) => {
      if (e.buttons || !viewer.paused || e.pointerType === "touch") return;
      const hit = viewer.badges.at(e);
      if (hit) {
        if (this.last !== null) this.hide();
        viewer.badges.show(hit);
        return;
      }
      viewer.badges.hide();
      const token = this.piece(e);
      if (token) this.show(token.index, token);
      else this.hide();
    });
    this.area.addEventListener("pointerleave", () => this.hide());
    this.area.addEventListener("pointerdown", (e) => {
      this.hide();
      if (e.button !== 0 || !e.isPrimary) return;
      this.tap = this.press = null;
      const token = viewer.badges.at(e) || this.piece(e);
      if (token) this.press = { ...token, x: e.clientX, y: e.clientY, id: e.pointerId, key: viewer.last };
    });
    this.area.addEventListener("pointerup", (e) => {
      const down = this.press;
      this.press = null;
      if (!down || down.id !== e.pointerId || down.key !== viewer.last) return;
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5 || viewer.table?.down?.moved) return;
      if (down.badge) {
        if (viewer.badges.at(e)?.badge === down.badge) viewer.inspectVisible(+down.badge.dataset.choice);
        return;
      }
      const token = this.piece(e);
      if (!token || token.index !== down.index || token.col !== down.col || token.row !== down.row) return;
      this.tap = { key: viewer.last, cursor: viewer.cursor, paused: viewer.paused, follow: viewer.follow };
      viewer.jump(token.index);
    });
    // Clicks stay immediate. If they resolve to a camera-reset double-click,
    // put the replay back where it was before the first tap.
    this.area.addEventListener("click", (e) => {
      if (e.detail === 1) this.firstTap = this.tap;
    });
    this.area.addEventListener("dblclick", () => {
      const first = this.firstTap;
      if (!first || first.key !== viewer.last || !viewer.table || viewer.table.canvas.hidden) return;
      viewer.follow = first.follow;
      viewer.jump(first.cursor, true);
      if (!first.paused) viewer.toggle();
    });
    for (const ev of ["pointercancel", "lostpointercapture"])
      this.area.addEventListener(ev, () => {
        this.press = null;
      });
    window.addEventListener("resize", () => this.hide());
    document.addEventListener("keydown", () => this.hide());
  }

  markPeak() {
    const { frames } = this.viewer;
    this.peakIndex = peakMove(frames);
    this.mark.hidden = this.peak.hidden = !this.peakIndex;
    if (!this.peakIndex) return;
    this.mark.style.left = (this.peakIndex * 100) / (frames.length - 1) + "%";
    const stakes = frames[this.peakIndex].turn_stakes.toFixed(4);
    this.peak.setAttribute("aria-label", `Go to move ${this.peakIndex} · Peak stakes ${stakes}`);
  }

  piece(e) {
    const v = this.viewer;
    if (!v.frames.length) return null;
    let spot;
    if (!v.fallback && v.table && !v.table.canvas.hidden) {
      spot = v.table.pieceAt(e.clientX, e.clientY);
    } else {
      const cell = e.target.closest(".cell");
      if (!cell) return null;
      const bounds = cell.getBoundingClientRect();
      const full = this.stamp.parentElement.getBoundingClientRect();
      spot = {
        row: +cell.dataset.row,
        col: +cell.dataset.col,
        diameter: Math.min(bounds.width, bounds.height) * 0.72,
        x: bounds.x - full.x + bounds.width / 2,
        y: bounds.y - full.y + bounds.height / 2,
      };
    }
    if (!spot) return null;
    const index = changedAt(v.frames, v.cursor, spot.row, spot.col);
    return index === null ? null : { ...spot, index };
  }

  show(index, spot = null) {
    const v = this.viewer,
      frame = v.frames[index];
    if (!frame) return this.hide();
    if (this.last === index && this.row === spot?.row && this.col === spot?.col) return;
    this.last = index;
    this.row = spot?.row;
    this.col = spot?.col;
    const value = this.value(frame);
    const action = this.move(frame, v.frames[index - 1], v.job.game);
    const peak = index === this.peakIndex && index > 0;
    this.turn.textContent = spot ? "Go to move " + index : "Move " + index;
    if (peak) this.turn.textContent += " · Peak stakes " + frame.turn_stakes.toFixed(4);
    this.action.textContent = index ? "P" + (frame.player + 1) + " · " + action : "Opening";
    this.score.textContent = index ? "P1 value " + this.signed(value) : "";
    printPosition(
      this.print,
      frame,
      v.frames[index - 1],
      v.job.game,
      this.colors[v.finish] || this.colors.clay,
    );
    const p = index / Math.max(1, v.frames.length - 1);
    this.needle.hidden = this.hint.hidden = false;
    const half = this.hint.offsetWidth / 2;
    const { left, width } = this.hint.parentElement.getBoundingClientRect();
    const x = Math.max(half, Math.min(width - half, p * width));
    // Suppress a clipped fragment of the current readout behind the preview.
    const overlap = this.labels.map((el) => {
      const r = el.getBoundingClientRect();
      return r.left < left + x + half + 6 && r.right > left + x - half - 6;
    });
    this.labels.forEach((el, i) => el.classList.toggle("underPreview", overlap[i]));
    this.hint.style.left = x + "px";
    this.needle.style.left = p * 100 + "%";
    this.needle.style.setProperty("--value", ((30 - 26 * value) * 100) / 60 + "%");
    if (!spot) return;
    this.area.removeAttribute("title");
    this.area.dataset.piece = "";
    this.stamp.hidden = false;
    this.stamp.textContent = index;
    this.stamp.dataset.digits = String(index).length;
    this.stamp.style.setProperty(
      "--diameter",
      Math.min(64, Math.max(index > 99 ? 25 : 20, spot.diameter)) + "px",
    );
    this.stamp.style.transform = `translate(${spot.x}px,${spot.y}px) translate(-50%,-50%)`;
  }

  hide() {
    this.viewer.badges.hide();
    if (this.last === null) return;
    this.last = null;
    for (const label of this.labels) label.classList.remove("underPreview");
    this.hint.hidden = this.stamp.hidden = this.needle.hidden = true;
    if (this.area.hasAttribute("data-piece")) {
      delete this.area.dataset.piece;
      this.area.title = this.areaTitle;
    }
  }
}

// Quote only the relevant phrase in a multi-rule line. Merge overlapping spans
// without repeating the author's words, and trim long gaps between citations.
function passages(source, quotes = []) {
  const spans = [];
  for (const quote of quotes) {
    const start = source.indexOf(quote);
    if (start >= 0) spans.push([start, start + quote.length]);
  }
  const parts = [];
  let at = 0;
  for (const [start, end] of spans.sort((a, b) => a[0] - b[0])) {
    if (end <= at) continue;
    const gap = source.slice(at, start);
    if (gap)
      parts.push({ text: gap.length > 180 ? (at ? gap.slice(0, 60) : "") + "…" + gap.slice(-60) : gap });
    parts.push({ marked: true, text: source.slice(Math.max(start, at), end) });
    at = end;
  }
  const tail = source.slice(at);
  const limit = at ? 120 : 220;
  if (tail) parts.push({ text: tail.length > limit ? tail.slice(0, limit) + "…" : tail });
  return parts;
}

// Keep the submitted wording and original line numbers. Citations select lines,
// never supply text. Cut the implementation off even if its fence is incomplete.
export function designExcerpt(markdown, questions = []) {
  const prose = markdown.replace(/^\uFEFF/, "").split(/(?:`{3,}|~{3,})[ \t]*selfplay-js\b/i, 1)[0];
  const lines = prose.split(/\r\n|[\n\r\v\f\x1c-\x1e\u0085\u2028\u2029]/);
  const cited = new Map();
  for (const q of questions) {
    for (const { line, text } of q.evidence ?? []) {
      if (!text || !lines[line - 1]?.includes(text)) continue;
      if (!cited.has(line)) cited.set(line, []);
      cited.get(line).push(text);
    }
  }
  let title = "",
    fence = "";
  const rows = [];
  for (let i = 0; i < lines.length; i++) {
    const line = i + 1;
    const source = lines[i].trim();
    const marker = source.match(/^(?:`{3,}|~{3,})/)?.[0];
    if (marker) {
      if (!fence) fence = marker;
      else if (marker.startsWith(fence)) fence = "";
      continue;
    }
    if (fence || !source || source.startsWith("<!--")) continue;
    const quotes = cited.get(line);
    if (!title && !quotes && /^#[ \t]+/.test(source)) {
      title = source.slice(1).trim().slice(0, 80);
      continue;
    }
    rows.push({ line, marked: !!quotes, source });
  }
  // Start close to the issue and retain both sides of a distant contradiction.
  const first = Math.max(
    0,
    rows.findIndex((r) => r.marked),
  );
  const start = Math.max(0, Math.min(first - 1, rows.length - 7));
  const excerpt = rows.filter((r, i) => r.marked || (i >= start && i < start + 7));
  return {
    title,
    rows: excerpt.map(({ line, source }) => ({ line, parts: passages(source, cited.get(line)) })),
  };
}

export class DesignSheet {
  constructor({ $, node, icon }) {
    this.$ = $;
    this.node = node;
    this.icon = icon;
    this.desktop = matchMedia("(min-width: 861px)");
    this.desktop.addEventListener("change", () => this.sync(this.job));
  }

  sync(job) {
    const review = job?.status === "needs_input" && job.review?.questions?.length;
    const writing =
      job?.status === "running" && job.stage === "Implementation" && job.requests > 0 && !job.stopping;
    if (!(review || writing) || job.method !== "chatgpt" || job.sample) job = null;
    if (this.job?.id !== job?.id) {
      this.sheet?.remove();
      this.sheet = this.request = this.status = null;
    }
    this.job = job;
    if (!job || !this.desktop.matches || this.status === job.status) return;
    this.status = job.status;
    // A run can go from implementation to a question while the file is in
    // flight. Ignore stale replies and retain a failed attempt across polls.
    const request = (this.request ??= fetch(`/api/studio/${encodeURIComponent(job.id)}/design.md`, {
      cache: "no-store",
    })
      .then((response) => (response.ok ? response.text() : null))
      .catch(() => null));
    request.then((text) => {
      if (!text || request !== this.request || job.status !== this.status) return;
      this.render(text, review ? job.review.questions : []);
    });
  }

  render(markdown, questions) {
    const { $, node, icon } = this;
    const { title, rows } = designExcerpt(markdown, questions);
    if (!rows.length && !title) return;
    const sheet = node("article", "designSheet");
    sheet.setAttribute("aria-label", "Design excerpt");
    const page = node("div", "draftPage");
    const head = node("div", "draftFile");
    head.append(icon("file"), "design.md", node("span", "", "Excerpt"));
    page.append(head);
    if (title) page.append(node("h2", "", title));
    const lines = node("div", "draftLines");
    for (const { line, parts } of rows) {
      const row = node("p");
      const source = node("span");
      source.dir = "auto";
      for (const part of parts) source.append(part.marked ? node("mark", "", part.text) : part.text);
      const label = node("small", "", `L${line}`);
      row.append(label, source);
      lines.append(row);
    }
    page.append(lines);
    if (questions.length) {
      const n = questions.length;
      const button = node("button", "draftTab", n === 1 ? "Review question" : `Review ${n} questions`);
      button.type = "button";
      button.setAttribute("aria-haspopup", "dialog");
      button.append(icon("arrow"));
      button.onclick = () => $("reviewRun").click();
      page.append(button);
    } else {
      page.append(node("span", "draftStatus", "Submitted design"));
    }
    sheet.append(page);
    this.sheet?.remove();
    this.sheet = sheet;
    $("stage").append(sheet);
  }
}
