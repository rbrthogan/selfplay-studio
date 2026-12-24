// Coordinates are in grid spacings. Search uses one action per equivalent
// reserve size, while the player sees three physical stacks on each side.
const names = ["Small", "Medium", "Large", "XL"];
const sizes = ["S", "M", "L", "XL"];
const sides = ["Black", "White"];
const forest = ["#191b18", "#faf3df", "Forest", "#37705a", "#102a19"];
const cell = (i) => "ABCD"[i % 4] + (4 - Math.floor(i / 4));
const coord = (i) => [i % 4, Math.floor(i / 4)];
const topName = (n) => sides[+(n < 0)] + " · " + names[Math.abs(n) - 1];
const tau = Math.PI * 2;
const unit = 210;
export const gobbletDuration = 440;
export const radius = (size) => 0.13 + 0.075 * size;
export const height = (size) => 0.07 + 0.09 * size;

export function gobbletMove(id) {
  const src = Math.floor(id / 16);
  return (src < 4 ? sizes[src] : cell(src - 4)) + " → " + cell(id % 16);
}

export function reserves(stacks, player) {
  const rack = [4, 4, 4];
  const counts = [0, 0, 0, 0, 0];
  for (const stack of stacks)
    for (const n of stack)
      if (+(n < 0) === player) counts[Math.abs(n)]++;
  for (let size = 4; size > 0; --size)
    for (let i = 0; i < counts[size]; ++i) rack[i]--;
  return rack;
}

function ease(t) {
  const u = Math.min(1, Math.max(0, t));
  return u * u * (3 - 2 * u);
}

// The destination's old top stays in place. The lifted cup reveals whatever
// was underneath immediately, then clears both stacks before moving sideways.
// Both the 3D table and the canvas playtest/exports sample this trajectory.
export function gobblets(frame, prior, t, rackStart) {
  const dest = Number.isInteger(frame.action_id) ? frame.action_id % 16 : -1;
  const from = Math.floor(frame.action_id / 16) - 4;
  const piece = frame.stacks[dest]?.at(-1);
  const moving = piece && t < 1 && prior?.stacks;
  const pieces = [];
  for (const [i, stack] of frame.stacks.entries()) {
    const n = (moving && i === dest ? prior.stacks[i] : stack).at(-1);
    if (!n) continue;
    const [x, y] = coord(i);
    pieces.push({ n, x, y, z: 0, lean: 0, index: i });
  }
  if (moving) {
    const [dx, dy] = coord(dest);
    const reserve = from < 0;
    const [sx, sy] = reserve ? rackStart || [dx, dy - 0.38] : coord(from);
    const lift = reserve && !rackStart ? 1 : 1 - (1 - Math.min(1, t / 0.29)) ** 2;
    const zoom = reserve && rackStart ? 0.42 + 0.58 * ease(t / 0.42) : 1;
    const travel = ease((t - (reserve ? 0 : 0.15)) / (reserve ? 0.65 : 0.5));
    const fall = Math.max(0, Math.min(1, (t - 0.62) / 0.24));
    const settle = Math.max(0, (t - 0.86) / 0.14);
    const z = lift * (0.66 + 0.13 * Math.sin(Math.PI * travel)) * (1 - fall * fall)
      + 0.034 * Math.sin(Math.PI * settle);
    const lean = 0.32 * Math.sin(Math.PI * travel);
    pieces.push({ n: piece, x: sx + (dx - sx) * travel, y: sy + (dy - sy) * travel, z, lean, zoom, index: dest });
  }
  return pieces;
}

function disc(a, x, y, r, color) {
  a.fillStyle = color;
  a.beginPath();
  a.arc(x, y, r, 0, tau);
  a.fill();
}

function gradient(a, x, y, u, v, colors) {
  const g = a.createLinearGradient(x, y, u, v);
  colors.forEach((c, i) => g.addColorStop(i / (colors.length - 1), c));
  return g;
}

function cup(a, { n, x, y, z, lean, zoom = 1 }, colors) {
  const size = Math.abs(n), r = radius(size), face = colors[+(n < 0)];
  const bright = /^#(fff|faf|fef)/i.test(face);
  a.save();
  a.translate(x, y);
  a.scale(zoom, zoom);
  const shadow = a.createRadialGradient(0, 0, r * 0.63, 0, 0, r * (1.29 + z * 0.72));
  shadow.addColorStop(0, "rgba(10,12,8," + (0.55 - 0.45 * z) + ")");
  shadow.addColorStop(1, "rgba(10,12,8,0)");
  disc(a, 0.025 + z * 0.07, 0.043 + z * 0.13, r * 2, shadow);
  a.translate(0, -z * 0.57);
  const scale = 1 + z * 0.15;
  a.scale(scale, scale * Math.cos(0.26 + lean));
  const depth = height(size) * (0.25 + lean);
  const side = gradient(a, -r, 0, r, 0, ["#14120d66", "#ffffff26", "#33261133", "#0c0a08a6"]);
  for (const tone of [face, side]) {
    disc(a, 0, 0.018, r, tone);
    a.fillRect(-r, -depth, 2 * r, depth + 0.018);
  }
  a.translate(0, -depth);
  disc(a, 0, 0, r, face);
  disc(a, 0, 0, r, gradient(a, -r, -r, r, r, ["#ffffffcc", "#ffffff1c", "#00000055"]));
  disc(a, 0, 0, r - 0.015, face);
  disc(a, 0, 0, r - 0.015, gradient(a, -r, -r, r, r, ["#ffffff42", "#ffffff06", "#00000021"]));
  a.lineWidth = 0.012;
  a.strokeStyle = bright ? "#826d453d" : "#ffffff21";
  a.beginPath();
  a.arc(0, 0, r - 0.059, 0, tau);
  a.stroke();
  for (let i = 0; i < size; i++)
    disc(a, (i - (size - 1) / 2) * 0.103, 0, 0.028, bright ? "#776c56" : "#f4edd4c9");
  a.restore();
}

function board(a, colors) {
  const dark = ["Forest", "Graphite"].includes(colors[2]);
  const ink = dark ? "#f8f2d6c9" : "#181710a8";
  const fill = (offset, color) => {
    a.beginPath();
    a.roundRect(0, offset, 1000, 980, 72);
    a.fillStyle = color;
    a.fill();
  };
  fill(20, colors[4]);
  fill(0, colors[3]);
  fill(0, gradient(a, 0, 0, 880, 980, ["#ffffff1c", "#ffffff00", "#0000002a"]));
  a.strokeStyle = "#fffbe530";
  a.lineWidth = 5;
  a.stroke();
  a.lineWidth = 3;
  a.strokeStyle = dark ? "#0e1e18ac" : "#20180869";
  a.beginPath();
  for (let i = 0; i <= 4; ++i) {
    a.moveTo(80 + unit * i, 70);
    a.lineTo(80 + unit * i, 910);
    a.moveTo(80, 70 + unit * i);
    a.lineTo(920, 70 + unit * i);
  }
  a.stroke();
  a.fillStyle = ink;
  a.font = "600 29px Onest, sans-serif";
  a.textAlign = "center";
  a.textBaseline = "middle";
  for (let k = 0; k < 4; ++k) {
    a.fillText("ABCD"[k], 185 + k * unit, 38);
    a.fillText(4 - k, 43, 175 + k * unit);
  }
  for (const x of [44, 956])
    for (const y of [37, 943]) {
      disc(a, x, y, 9, "#00000047");
      disc(a, x, y + 2, 5, "#f7eac973");
    }
}

export function paintGobblet(a, frame, prior, t = 1, colors = forest, rackStart) {
  a.save();
  board(a, colors);
  a.translate(185, 175);
  a.scale(unit, unit);
  for (const p of gobblets(frame, prior, t, rackStart)) cup(a, p, colors);
  if (t >= 1) {
    const last = frame.action_id % 16;
    const won = frame.winning?.length === 4;
    for (const i of won ? frame.winning : Number.isInteger(last) ? [last] : []) {
      const [x, y] = coord(i);
      const n = frame.stacks[i]?.at(-1);
      if (!n) continue;
      a.strokeStyle = won ? "#ffb449" : "#fc6436";
      a.lineWidth = won ? 0.046 : 0.03;
      a.beginPath();
      a.arc(x, y - 0.25 * height(Math.abs(n)), radius(Math.abs(n)) - 0.055, 0, tau);
      a.stroke();
    }
  }
  a.restore();
}

function element(tag, cls, label) {
  const el = document.createElement(tag);
  el.className = cls;
  if (label != null) el.textContent = label;
  if (tag === "button") el.type = "button";
  return el;
}

function canvas(width, height) {
  const el = element("canvas", "");
  el.width = width;
  el.height = height;
  el.setAttribute("aria-hidden", "true");
  return el;
}

// Show the nested sizes in a fan, largest in front. Each group is one
// playable stack. Pieces under a cup on the board stay concealed.
function fan(a, side, size, colors) {
  const offset = [0, 0, .30, .67, 1.12];
  const center = 1.14 + offset[size] / 2;
  for (let k = 1; k <= size; ++k)
    cup(a, { n: side ? -k : k, x: center - offset[k], y: .68, z: 0, lean: 0 }, colors);
}

function stock(size, side, i, colors, active) {
  const item = element(active ? "button" : "span", "gobStock");
  item.dataset.size = size;
  item.dataset.slot = i;
  const piece = size * (side ? -1 : 1);
  const under = sizes.slice(0, Math.max(0, size - 1)).reverse();
  const label = (size ? (colors[2] === "Forest" ? topName(piece) : "P" + (side + 1) + " · " + names[size - 1]) : "Empty") + " · Stack " + (i + 1)
    + (under.length ? " · " + under.join(", ") + " inside" : "");
  item.setAttribute("aria-label", label);
  item.title = label;
  if (!active) item.setAttribute("role", "img");
  if (size) {
    const token = canvas(342, 192);
    const ctx = token.getContext("2d");
    ctx.scale(150, 150);
    fan(ctx, side, size, colors);
    item.append(token, element("span", "", sizes[size - 1]));
  } else item.append(element("span", "gobEmpty", "—"));
  return item;
}

function sideName(name, pieces) {
  const title = element("span", "gobSide", name);
  title.append(element("small", "", pieces.reduce((sum, n) => sum + n, 0) + " left"));
  return title;
}

export function replayReserves(stage, frame, colors) {
  const old = stage.querySelector(".gobReserves");
  if (!frame) {
    old?.remove();
    return;
  }
  const both = [0, 1].map((side) => reserves(frame.stacks, side));
  const key = both.flat().join("") + colors[2];
  if (old?.dataset.key === key) return;
  const racks = element("div", "gobReserves");
  racks.dataset.key = key;
  both.forEach((pieces, side) => {
    const rack = element("div", "gobReserve");
    rack.dataset.side = side;
    const name = colors[2] === "Forest" ? sides[side] : "P" + (side + 1);
    rack.append(sideName(name, pieces));
    pieces.forEach((size, i) => rack.append(stock(size, side, i, colors, false)));
    racks.append(rack);
  });
  if (old) old.replaceWith(racks);
  else stage.append(racks);
}

export function printReserves(a, frame, colors) {
  for (const side of [0, 1]) {
    const pieces = reserves(frame.stacks, side);
    a.save();
    a.translate(side ? 1429 : 171, 739);
    a.fillStyle = "#292924";
    a.textAlign = "center";
    a.font = "600 34px Onest, sans-serif";
    a.fillText("P" + (side + 1), 0, 0);
    a.font = "30px Plex, monospace";
    a.fillText(pieces.reduce((sum, n) => sum + n, 0) + " left", 0, 47);
    a.scale(75, 75);
    for (const size of pieces) {
      a.translate(0, 1.54);
      a.save();
      a.translate(-1.14, -.6);
      fan(a, side, size, colors);
      a.restore();
    }
    a.restore();
  }
}

// Keep equivalent stacks in their physical slots across moves and undo.
function rackOrder(holder, stacks, side) {
  const sizes = reserves(stacks, side);
  const old = [...holder.querySelectorAll('.gobRack[data-side="' + side + '"] .gobStock')];
  if (!old.length) return sizes;
  const ordered = old.map((el) => {
    const i = sizes.indexOf(Number(el.dataset.size));
    if (i < 0 || el.getAttribute("aria-pressed") === "true") return null;
    return sizes.splice(i, 1)[0];
  });
  return ordered.map((n) => n ?? sizes.shift());
}

export function gobbletTable(holder, frame, { prior, animate, undo, stretch = 1, player, legal, play, colors = forest } = {}) {
  const live = Boolean(play);
  const racksVisible = live || holder.classList.contains("gobbletClassic");
  const shell = element("div", "gobTable");
  const surface = canvas(1000, racksVisible ? 1400 : 1000);
  const a = surface.getContext("2d");
  if (racksVisible) a.translate(0, 200);
  const controls = [];
  const sources = new Set(legal?.map((id) => Math.floor(id / 16)));
  const report = element("span", "visuallyHidden");
  report.setAttribute("role", "status");
  const oldSlot = holder.querySelector('.gobStock[aria-pressed="true"]');
  let chosen = null;
  const rack = (side) => {
    const row = element("div", "gobRack");
    row.dataset.side = side;
    const active = live && player === side && legal.length > 0;
    row.classList.toggle("active", active);
    const pieces = rackOrder(holder, frame.stacks, side);
    row.append(sideName(sides[side], pieces));
    pieces.forEach((size, i) => {
      const available = active && sources.has(size - 1);
      const item = stock(size, side, i, colors, available);
      if (available) {
        controls.push(item);
        item.onclick = (event) => select(item, size - 1, event.detail === 0);
      }
      row.append(item);
    });
    return row;
  };
  const grid = element("div", "gobGrid");
  const squares = frame.stacks.map((stack, i) => {
    const slot = element(live ? "button" : "span", "gobSquare");
    slot.dataset.label = cell(i) + " · " + (stack.length ? topName(stack.at(-1)) : "empty");
    slot.dataset.cell = i;
    slot.title = slot.dataset.label;
    slot.setAttribute("aria-label", slot.title);
    if (!live) slot.setAttribute("role", "img");
    grid.append(slot);
    return slot;
  });
  if (racksVisible) shell.append(rack(1), grid, rack(0), report);
  else shell.append(grid);
  shell.append(surface);
  holder.replaceChildren(shell);

  function select(button, source, keyboard) {
    chosen = chosen === button ? null : button;
    for (const item of controls) item.setAttribute("aria-pressed", String(chosen === item));
    let count = 0;
    squares.forEach((slot, i) => {
      const id = source * 16 + i;
      const land = !!chosen && legal.includes(id);
      const origin = sources.has(i + 4);
      slot.disabled = !land && !origin;
      slot.classList.toggle("chosen", chosen === slot);
      slot.classList.toggle("target", land);
      slot.classList.toggle("cover", land && frame.stacks[i].length > 0);
      slot.setAttribute("aria-label", slot.dataset.label + (land ? " · Play here" : origin ? " · Move" : ""));
      slot.onclick = land ? () => play(id) : (event) => select(slot, i + 4, event.detail === 0);
      if (land) count++;
    });
    report.textContent = chosen ? chosen.title + " selected. " + count + " legal squares." : "";
    if (keyboard && chosen) grid.querySelector(".target")?.focus();
  }
  if (live) {
    holder.setAttribute("aria-label", "Choose a piece and a highlighted square. Escape cancels a selection.");
    select(null);
    const first = shell.querySelector("button:enabled");
    if (first) first.tabIndex = 0;
    shell.onkeydown = (event) => {
      if (event.key === "Escape" && chosen) {
        event.preventDefault();
        event.stopPropagation();
        const from = chosen;
        select(null);
        from.focus();
        return;
      }
      const step = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: -4, ArrowDown: 4 }[event.key];
      if (!step) return;
      event.preventDefault();
      const items = [...shell.querySelectorAll("button:enabled")];
      const index = items.indexOf(event.target);
      const delta = Math.abs(step) < items.length ? step : Math.sign(step);
      items[(index + delta + items.length) % items.length]?.focus();
    };
  }
  const motion = (animate || undo) && prior?.stacks && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const start = performance.now();
  const slot = undo && prior?.action_id < 64
    ? shell.querySelector('.gobRack.active [data-size="' + (1 + Math.floor(prior.action_id / 16)) + '"]')
    : oldSlot;
  const rackStart = slot && (animate || undo) ? [
    (346 + 250 * Number(slot.dataset.slot) - 185) / unit,
    ((slot.closest(".gobRack").dataset.side === "0" ? 1100 : -100) - 175) / unit,
  ] : null;
  function paint(now) {
    const t = motion ? Math.min(1, Math.max(0, now - start) / ((undo ? 315 : gobbletDuration) * stretch)) : 1;
    a.clearRect(0, -200, 1000, 1400);
    if (undo && t < 1) paintGobblet(a, prior, frame, 1 - t, colors, rackStart);
    else paintGobblet(a, frame, prior, t, colors, rackStart);
    if (t < 1 && surface.isConnected) requestAnimationFrame(paint);
  }
  paint(start);
}
