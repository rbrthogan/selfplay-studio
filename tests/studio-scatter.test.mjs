import test from "node:test";
import assert from "node:assert/strict";
import { bindAnalysis } from "../src/selfplay/dashboard/static/studio-report.js";

// Run the real hit testing and input handlers. Record where the canvas drew each point.
function plot(rows) {
  const circles = [],
    labels = [];
  const noop = () => {};
  const ctx = {
    scale: noop,
    beginPath: noop,
    moveTo: noop,
    lineTo: noop,
    setLineDash: noop,
    fill: noop,
    stroke: noop,
    measureText: (s) => ({ width: s.length * 6 }),
    fillText: (s) => labels.push(s),
    arc: (clientX, clientY, r) => circles.push({ clientX, clientY, r }),
  };
  const make = () => ({
    children: [],
    append(...items) {
      this.children.push(...items);
    },
    setAttribute(k, v) {
      this[k] = String(v);
    },
    removeAttribute(k) {
      delete this[k];
    },
    style: {},
    clientWidth: 320,
    clientHeight: 140,
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    matches: () => false,
  });
  const scatter = Object.assign(make(), {
    previousElementSibling: { firstElementChild: make() },
    nextElementSibling: make(),
  });
  const dom = {
    scatter,
    highlights: make(),
    distribution: make(),
    firstMoves: make(),
    ladder: make(),
    hoverGame: make(),
  };
  globalThis.document = {
    createElement: make,
    getElementById: (key) => dom[key],
    fonts: { ready: { then: noop } },
  };
  globalThis.ResizeObserver = class {
    observe() {}
  };
  globalThis.devicePixelRatio = 1;
  globalThis.matchMedia = () => ({ matches: false });
  const viewer = {
    select(id) {
      this.last = id;
      this.onSelect(+id.slice(1));
    },
  };
  bindAnalysis(viewer);
  viewer.onPlot(rows, { Mean_Effective_Decision_Volume: 0, Mean_Tension: 0 });
  const [canvas] = scatter.children;
  const [note] = dom.distribution.children;
  const key = (k) => canvas.onkeydown({ key: k, preventDefault: noop, stopPropagation: noop });
  return { viewer, circles, labels, canvas, note, key, dom };
}

const game = (game, volume, tension, available = true) => ({ game, volume, tension, turns: 20, available });

test("only exact overlaps cycle, preserving selected and adjacent game identities", () => {
  const { viewer, canvas, note, key, circles, dom } = plot([
    game(1, 0, 0),
    game(2, 1, 0.2),
    game(3, -0, 0),
    game(4, 0, 0.00001),
  ]);
  assert.equal(note.children[0].textContent, "2 games at (0, 0)");
  const target = circles[0];
  canvas.onclick(target);
  assert.equal(viewer.last, "g1");
  canvas.onclick(target);
  assert.equal(viewer.last, "g3");
  canvas.onpointermove(target);
  assert.match(dom.hoverGame.textContent, /Game 03/);
  assert.match(canvas["aria-valuetext"], /2 of 2 games/);
  key("Enter");
  assert.equal(viewer.last, "g1");
  key("ArrowRight");
  assert.equal(viewer.last, "g2");
  key("End");
  assert.equal(viewer.last, "g4");
  assert.doesNotMatch(canvas["aria-valuetext"], /games here/);
  viewer.onPlot([], null);
  assert.equal(dom.distribution.hidden, true);
});

test("negative, all-negative and zero tensions keep every mark inside the canvas", () => {
  for (const ys of [
    [-0.136, 0.952],
    [-1, -0.0002],
    [0, 0],
  ]) {
    const { canvas, circles, labels, note, viewer } = plot(ys.map((y, i) => game(i + 1, i, y)));
    assert.ok(note.hidden);
    for (const { clientX: x, clientY: y, r } of circles) {
      assert.ok(x >= r && x + r <= canvas.clientWidth);
      assert.ok(y >= r && y + r <= canvas.clientHeight);
    }
    assert.ok(labels.includes("0"));
    if (ys[0] < 0) assert.ok(labels.some((label) => label.startsWith("−")));
    canvas.onclick(circles[0]);
    assert.equal(viewer.last, "g1");
    assert.equal(circles.at(-1).clientY, circles[0].clientY);
  }
});

test("unavailable games add to density but are skipped for replay", () => {
  const { viewer, canvas, circles, key } = plot([game(1, 0, 0, false), game(2, 0, 0), game(3, 0, 0)]);
  canvas.onclick(circles[0]);
  assert.equal(viewer.last, "g2");
  assert.match(canvas["aria-valuetext"], /3 games · 2 playable/);
  key("Enter");
  assert.equal(viewer.last, "g3");
  key("Enter");
  assert.equal(viewer.last, "g2");
  viewer.onPlot([game(1, 0, 0, false)], { Mean_Effective_Decision_Volume: 0, Mean_Tension: 0 });
  assert.equal(canvas.role, "img");
  assert.equal(canvas.tabIndex, -1);
  assert.equal(canvas["aria-valuetext"], undefined);
});
