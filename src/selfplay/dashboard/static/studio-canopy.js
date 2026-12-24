// One drawing for the playtest, replay, print and GIF. Artwork is cached at
// board resolution. Only the moving owl needs a new transform during a flight.
export const flocks = ["Ember", "Tide"];
export const plumage = ["#ce451b", "#2168a0"];
const sizes = ["Small", "Medium", "Large"];
const cells = ["A3", "B3", "C3", "A2", "B2", "C2", "A1", "B1", "C1"];
const diameter = [0, 144, 192, 242];
const tau = Math.PI * 2;
const x = (id) => 212 + (id % 3) * 288;
const y = (id) => 212 + Math.floor(id / 3) * 288;
const side = (piece) => Number(piece < 0);
const pieceName = (piece) => sizes[Math.abs(piece) - 1] + " " + flocks[side(piece)];
export function canopyMove(id) {
  const src = Math.floor(id / 9);
  return (src < 3 ? sizes[src][0] : cells[src - 3]) + " → " + cells[id % 9];
}

function canvas(width, height = width) {
  const el = document.createElement("canvas");
  el.width = width;
  el.height = height;
  el.setAttribute("aria-hidden", "true");
  return el;
}

function wash(a, start, end, ...colors) {
  const gradient = a.createLinearGradient(0, start, 0, end);
  colors.forEach((c, i) => gradient.addColorStop(i / (colors.length - 1), c));
  return gradient;
}

function oval(a, cx, cy, rx, ry, fill, stroke, weight = 1, angle = 0) {
  a.beginPath();
  a.ellipse(cx, cy, rx, ry, angle, 0, tau);
  if (fill) {
    a.fillStyle = fill;
    a.fill();
  }
  if (stroke) {
    a.strokeStyle = stroke;
    a.lineWidth = weight;
    a.stroke();
  }
}

function path(a, d, fill, line, width = 1) {
  const shape = new Path2D(d);
  if (fill) {
    a.fillStyle = fill;
    a.fill(shape);
  }
  if (line) {
    a.strokeStyle = line;
    a.lineWidth = width;
    a.stroke(shape);
  }
}

// A turned wood body and two different masks. Ember has ear tufts, Tide a round crown.
function carve(player) {
  const img = canvas(320);
  const a = img.getContext("2d");
  a.scale(3.2, 3.2);
  a.lineJoin = a.lineCap = "round";
  const dark = player ? "#12334c" : "#722d20";
  const mid = player ? "#276fa3" : "#d74919";
  const light = player ? "#67bddd" : "#ff9350";
  const breast = player ? "#92d8d2" : "#ffc273";
  const outline = player
    ? "M50 4 C82 4 95 26 94 58 Q97 94 50 95 Q3 94 6 58 C5 26 18 4 50 4"
    : "M10 34 Q5 22 9 5 Q23 8 30 14 Q50 8 70 14 Q77 8 91 5 Q95 22 90 34 C105 74 87 95 50 95 C13 95 -5 74 10 34";
  path(a, outline, wash(a, 6, 95, light, mid, mid, dark), dark, 2.2);
  a.save();
  a.clip(new Path2D(outline));
  oval(a, 50, 90, 29, 34, wash(a, 56, 95, breast, light));
  for (const sign of [-1, 1]) {
    a.save();
    a.translate(50, 0);
    a.scale(sign, 1);
    path(a, "M31 49 Q50 50 42 79 L27 85 Q19 75 31 49", wash(a, 53, 87, mid, dark));
    path(a, "M31 62 Q30 68 32 71 M36 60 Q35 65 37 68", null, light, 1.5);
    a.restore();
  }
  for (const [cy, count] of [[68, 3], [76, 2], [84, 3]]) {
    for (let i = 0; i < count; i++) {
      const px = 50 + 11 * (i - (count - 1) / 2);
      path(a, 'M' + (px - 3) + ' ' + cy + ' q3 5 6 0', null, mid, 2.5);
    }
  }
  path(a, "M6 22 Q16 5 50 4 Q80 5 94 22", null, "#fff6cb66", 5);
  a.restore();
  for (const sign of [-1, 1]) {
    const cx = 50 + sign * 18;
    oval(a, cx, 40, 22, 21, dark);
    oval(a, cx, 38.3, 21, 20, wash(a, 18, 60, "#fff8d8", "#ffe4af"));
    oval(a, cx, 39, 13.2, 13.2, "#f5ab37", "#ae611e", 0.9);
    oval(a, cx - 0.4, 38.6, 10.2, 10.8, "#192531");
    oval(a, cx - 3.2, 34.6, 3.5, 3.5, "#fffff2");
    oval(a, cx + 4, 42, 1.2, 1.2, "#fff8d1");
    oval(a, 50 + sign * 16, 92, 8, 4.4, "#ffb136", dark, 1.3);
    oval(a, 50 + sign * 30, 52, 4.5, 2.2, "#e07d53a8");
  }
  path(a, "M43 48 Q50 41 57 48 L50 59 Z", "#ffb339", dark, 1.5);
  path(a, "M46 48 L50 46 L50 54 Z", "#ffe69c");
  path(a, "M44 16 L50 21 L56 16", null, breast, 2.6);
  return img;
}

let owls, tray;
function bird(a, piece, cx, cy, width) {
  owls ??= [carve(0), carve(1)];
  a.drawImage(owls[side(piece)], cx - width / 2, cy - width / 2, width, width);
}

// Brass details are fixed to the tray, including a sunburst for the small center nest.
function woodwork() {
  const img = canvas(1200);
  const a = img.getContext("2d");
  a.scale(1.2, 1.2);
  const gold = "#e9c587";
  function edge(inset, fill, stroke, weight = 2, dy = 0) {
    a.beginPath();
    a.roundRect(inset, inset + dy, 1000 - 2 * inset, 988 - 2 * inset, 89 - inset / 2);
    if (fill) {
      a.fillStyle = fill;
      a.fill();
    }
    if (stroke) {
      a.strokeStyle = stroke;
      a.lineWidth = weight;
      a.stroke();
    }
  }
  edge(8, "#102e2a", "#10231b", 3, 11);
  edge(6, wash(a, 0, 990, "#427567", "#28594f", "#183c37"), "#112f29", 4);
  edge(12, null, "#faf5d43d", 3);
  edge(27, null, gold, 3);
  edge(36, null, "#cfb070a6", 1.6);
  a.save();
  a.clip();
  // Repeatable grain stays still while the position changes.
  for (let i = 0; i < 215; i++) {
    const dy = i * 4.8 + 4 * Math.sin(i * 83);
    a.beginPath();
    a.moveTo(20, dy);
    a.bezierCurveTo(320, dy + 66 * Math.cos(i * 0.05), 710, dy - 31, 980, dy + 3);
    a.strokeStyle = i % 2 ? "#f5d8940e" : "#08232017";
    a.lineWidth = i % 5 === 1 ? 3 : 1.5;
    a.stroke();
  }
  a.restore();
  for (let i = 0; i < 4; i++) {
    a.save();
    a.translate(500, 494);
    a.rotate(i * tau / 4);
    a.translate(-500, -494);
    for (const px of [356, 644]) {
      a.save();
      a.translate(px, 96);
      path(a, "M0 114 Q-4 60 0 -29", null, "#ceae71", 3);
      for (let j = 0; j < 5; j++) {
        const d = j % 2 ? -1 : 1;
        oval(a, d * 14, j * 24 - 17, 7, 18, j % 2 ? "#9dae78" : gold, null, 0, -d * 0.72);
      }
      oval(a, 0, -37, 6, 6, gold);
      a.restore();
    }
    path(a, "M87 49 Q90 81 121 85 Q89 89 87 121 Q83 89 51 85 Q84 81 87 49", gold);
    oval(a, 87, 85, 6, 6, "#234f46");
    a.restore();
  }
  a.fillStyle = gold;
  a.textAlign = "center";
  a.font = "600 31px Georgia, serif";
  for (let k = 0; k < 3; k++) {
    a.fillText("ABC"[k], x(k), 70);
    a.fillText("321"[k], 58, y(3 * k) + 10);
  }
  for (const cx of [356, 644]) for (const cy of [356, 644]) {
    for (let j = 0; j < 8; j++) {
      const t = j * tau / 8;
      oval(a, cx - 29 * Math.sin(t), cy + 29 * Math.cos(t), 6, 17, j % 2 ? gold : "#94a972", null, 0, t);
    }
    oval(a, cx, cy, 7, 7, gold);
  }
  for (let id = 0; id < 9; id++) {
    const cx = x(id), cy = y(id), sun = id === 4;
    const r = sun ? 113 : 126;
    oval(a, cx, cy + 4, r + 4, r + 4, "#71907b");
    oval(a, cx, cy, r + 4, r + 4, "#102f29", sun ? "#ffda84" : "#d6b273", sun ? 6 : 3);
    oval(a, cx, cy + 4, r - 5, r - 6, wash(a, cy-r, cy+r, "#102e29", "#1a443d", "#245046"));
    oval(a, cx, cy + 4, r - 15, r - 16, null, "#c2cf9d45", 2);
    if (sun) {
      for (let j = 0; j < 24; j++) {
        const t = j * tau / 24;
        oval(a, cx + 131 * Math.cos(t), cy + 131 * Math.sin(t), 7, 2, gold, null, 0, t);
      }
      oval(a, cx, cy, 23, 23, "#e8bb64");
      for (let j = 0; j < 12; j++) {
        const t = j * tau / 12;
        oval(a, cx + 42 * Math.cos(t), cy + 42 * Math.sin(t), j % 2 ? 10 : 15, 3, gold, null, 0, t);
      }
    } else {
      oval(a, cx, cy, 10, 10, "#9dad75");
      oval(a, cx, cy, 18, 18, null, "#afbd876e", 2);
    }
  }
  return img;
}

function perched(a, id, stack, scale = 1) {
  if (!stack.length) return;
  const piece = stack.at(-1), width = diameter[Math.abs(piece)] * scale;
  const cx = x(id), cy = y(id) - (stack.length > 1 ? 12 : 1);
  oval(a, cx, cy + width * 0.41, width * 0.4, width * 0.11, "#0b151980");
  bird(a, piece, cx, cy, width);
  // A medallion for each lower layer. Size and flock remain public at all times.
  for (let j = 0; j < stack.length - 1; j++) {
    const px = cx + (j - (stack.length - 2) / 2) * 55;
    oval(a, px, y(id) + 99, 25, 25, plumage[side(stack[j])], "#fff1bd", 4);
    a.font = "bold 32px sans-serif";
    a.textAlign = "center";
    a.fillStyle = "#fff8d8";
    a.fillText(sizes[Math.abs(stack[j]) - 1][0], px, y(id) + 110);
  }
}

// Coordinates span 0..1000 in both axes. The live canvas extends over the
// reserve shelves. A print can instead fit the same view to a square.
export function paintCanopy(a, frame, prior, phase = 1, shelves = false) {
  tray ??= woodwork();
  a.drawImage(tray, 0, 0, 1000, 1000);
  const dest = frame.action_id % 9;
  const source = Math.floor(frame.action_id / 9);
  const t = Math.min(1, phase / 0.8);
  const flight = prior?.stacks && t < 1 && frame.stacks[dest]?.length;
  const win = frame.winning || [];
  if (win.length && t === 1) {
    const start = win[0], end = win.at(-1);
    a.save();
    a.strokeStyle = "#ffda77";
    a.lineWidth = 13;
    a.globalAlpha = 0.9;
    a.beginPath();
    a.moveTo(x(start), y(start));
    a.lineTo(x(end), y(end));
    a.stroke();
    a.restore();
  }
  frame.stacks.forEach((stack, id) => {
    const cx = x(id), cy = y(id);
    if (win.includes(id) && t === 1) {
      oval(a, cx, cy, 131, 131, "#726634", "#ffe394", 9);
    } else if (id === dest && t === 1) {
      oval(a, cx, cy, 132, 132, null, "#fff3c1", 6);
    }
    if (flight && id === dest) {
      perched(a, id, prior.stacks[id], 1 - 0.38 * t ** 4);
    } else {
      const lifted = flight && id === source - 3;
      perched(a, id, stack, lifted ? 0.65 + 0.35 * Math.min(1, t * 2) : 1);
    }
  });
  if (!flight) return;
  const stack = frame.stacks[dest];
  const piece = stack.at(-1);
  const width = diameter[Math.abs(piece)];
  const reserve = source < 3;
  const sx = reserve ? 375 + 250 * source : x(source - 3);
  const sy = reserve ? (piece > 0 ? 1 : -1) * (shelves ? 610 : 467) + 500 : y(source - 3);
  const lift = 4 * t * (1 - t), travel = t * t * (3 - 2 * t);
  const cx = sx + (x(dest) - sx) * travel;
  const cy = sy + (y(dest) - sy) * travel;
  oval(a, cx, cy + width * 0.4, 0.39 * width, 18, "#0b161a45");
  a.save();
  a.translate(cx, cy - lift * 94 - (stack.length > 1 ? 12 : 1));
  a.rotate(0.13 * lift * Math.sign(x(dest) - sx));
  bird(a, piece, 0, 0, width * (1 + lift * 0.15 - (reserve ? 0.44 * (1 - t) ** 3 : 0)));
  a.restore();
}

export function remaining(stacks, player, size) {
  const piece = (player ? -1 : 1) * (size + 1);
  return 2 - stacks.filter((s) => s.includes(piece)).length;
}

// Stacks are stored bottom first. Read the next piece to surface first.
export function coveredOwls(stacks) {
  return stacks.flatMap((stack, index) => stack.slice(0, -1).reverse().map((piece) => ({
    cell: cells[index], name: pieceName(piece), color: plumage[side(piece)],
  })));
}

export function canopyKey(stacks) {
  const key = element("details", "canopyKey");
  key.open = matchMedia("(min-width: 681px)").matches;
  const covered = coveredOwls(stacks);
  key.append(element("summary", "", covered.length ? "Covered owls · " + covered.length : "How covering works"));
  for (const { cell, name, color } of covered) {
    const line = element("span", "", name);
    const label = element("b", "", cell);
    label.style.backgroundColor = color;
    line.prepend(label);
    key.append(line);
  }
  key.append(element("p", "", "Only the top owl moves. If you uncover a line for your opponent, they win, even if you also make a line."));
  return key;
}

function element(tag, name, label) {
  const el = document.createElement(tag);
  el.className = name;
  if (label != null) el.textContent = label;
  if (tag === "button") el.type = "button";
  return el;
}

// Multiple legal moves can end on one nest. Select a source first so a
// destination always invokes exactly one of the IDs supplied by the engine.
export function canopyTable(holder, frame, { prior, animate, undo, stretch = 1, player, legal, play } = {}) {
  const live = Boolean(play);
  const shell = element("div", "canopyTable");
  const surface = canvas(1000, 1440);
  const ctx = surface.getContext("2d");
  ctx.translate(0, 220);
  const sources = new Set(legal?.map((id) => Math.floor(id / 9)));
  const controls = [];
  let selected = null;
  const report = element("span", "visuallyHidden");
  report.setAttribute("role", "status");
  const shelf = (p) => {
    const row = element("div", "canopyShelf");
    row.dataset.flock = p;
    const active = player === p && legal?.length;
    row.classList.toggle("active", Boolean(active));
    const name = element("span", "canopyName", flocks[p]);
    name.prepend(element("small", "", "P" + (p + 1)));
    row.append(name);
    sizes.forEach((size, k) => {
      const count = remaining(frame.stacks, p, k);
      const available = active && sources.has(k);
      const item = element(available ? "button" : "span", "canopyReserve");
      item.dataset.size = k;
      const label = flocks[p] + " · " + size + " · " + count + " left";
      item.setAttribute("aria-label", label);
      item.title = label;
      if (!available) item.setAttribute("role", "img");
      if (!count) item.classList.add("spent");
      const portrait = canvas(160);
      bird(portrait.getContext("2d"), p ? -1 : 1, 80, 80, 104 + k * 28);
      const quantity = element("span", "canopyQty", "×" + count);
      quantity.prepend(element("small", "", size[0]));
      item.append(portrait, quantity);
      if (available) {
        controls.push(item);
        item.onclick = (event) => select(k, event.detail === 0);
      }
      row.append(item);
    });
    return row;
  };
  const grid = element("div", "canopyGrid");
  const nests = frame.stacks.map((stack, id) => {
    const nest = element(live ? "button" : "span", "canopyNest");
    const top = stack.length ? pieceName(stack.at(-1)) : "empty";
    const under = stack.slice(0, -1).reverse().map(pieceName);
    const label = cells[id] + " · " + top + (under.length ? " over " + under.join(" over ") : "");
    nest.dataset.label = label + (id === 4 ? " · Small or medium only" : "");
    nest.dataset.cell = id;
    if (!live) nest.setAttribute("role", "img");
    nest.title = nest.dataset.label;
    nest.setAttribute("aria-label", nest.title);
    grid.append(nest);
    return nest;
  });
  shell.append(shelf(1), grid, shelf(0), surface, report);
  holder.replaceChildren(shell);

  function select(src, keyboard = false) {
    selected = selected === src ? null : src;
    for (const item of controls)
      item.setAttribute("aria-pressed", String(selected === Number(item.dataset.size)));
    let count = 0;
    for (const [i, nest] of nests.entries()) {
      const id = selected == null ? null : selected * 9 + i;
      const target = legal.includes(id);
      const origin = sources.has(3 + i);
      const chosen = selected === 3 + i;
      nest.disabled = !origin && !target;
      nest.classList.toggle("chosen", chosen);
      nest.classList.toggle("land", target);
      nest.classList.toggle("vacant", !frame.stacks[i].length);
      nest.setAttribute("aria-label", nest.dataset.label +
        (target ? " · Land here" : chosen ? " · Selected" : origin ? " · Move owl" : ""));
      nest.onclick = target ? () => play(id) : (event) => select(3 + i, event.detail === 0);
      if (target) count++;
    }
    report.textContent = !legal.length ? "" : selected == null ? "Choose an owl." :
      (selected < 3 ? sizes[selected] : cells[selected - 3]) + " selected. " + count + " legal nests.";
    if (keyboard && selected !== null) grid.querySelector(".land")?.focus();
  }
  if (live) {
    holder.setAttribute("aria-label", "Select an owl, then a highlighted nest. Escape cancels a selection.");
    select(null);
    const first = shell.querySelector("button:enabled");
    if (first) first.tabIndex = 0;
    shell.onkeydown = (event) => {
      if (event.key === "Escape" && selected !== null) {
        event.preventDefault();
        event.stopPropagation();
        const from = selected < 3 ? controls.find((b) => Number(b.dataset.size) === selected) : nests[selected - 3];
        select(null);
        from?.focus();
        return;
      }
      const step = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: -3, ArrowDown: 3 }[event.key];
      if (!step) return;
      event.preventDefault();
      const items = [...shell.querySelectorAll("button:enabled")];
      const index = items.indexOf(event.target);
      const delta = Math.abs(step) < items.length ? step : Math.sign(step);
      items[(index + delta + items.length) % items.length]?.focus();
    };
  }
  const moving = (animate || undo) && prior?.stacks && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const start = performance.now();
  function draw(now) {
    const phase = moving ? Math.min(1, Math.max(0, now - start) / ((undo ? 300 : 410) * stretch)) : 1;
    ctx.clearRect(0, -220, 1000, 1440);
    if (undo && phase < 1) paintCanopy(ctx, prior, frame, (1 - phase) * 0.8, true);
    else paintCanopy(ctx, frame, prior, phase, true);
    if (phase < 1 && surface.isConnected) requestAnimationFrame(draw);
  }
  draw(start);
}
