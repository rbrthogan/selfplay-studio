import assert from "node:assert/strict";
import test from "node:test";

import {
  changedAt,
  designExcerpt,
  DesignSheet,
  peakMove,
  winningPattern,
} from "../src/selfplay/dashboard/static/studio-delight.js";
import { Table, TableProjection } from "../src/selfplay/dashboard/static/studio-table.js";
import { Matrix4, Vector3 } from "../src/selfplay/dashboard/static/studio-three.js";

const history = (...changes) => changes.map((n) => ({ board: [[n]] }));

test("peak stakes points to the first decision of the highest-stakes turn", () => {
  const turns = (...values) => [{}, ...values.map((turn_stakes) => ({ turn_stakes }))];
  assert.equal(peakMove(turns(0.1, 0.2, 0.2, 0.12)), 2);
  assert.equal(peakMove(turns(0.4, 0.31)), 1);
  assert.equal(peakMove(turns(-0.2, 0.5, 0.78)), 3);
  assert.equal(peakMove(turns(0, 0, 0)), 0);
  assert.equal(peakMove(turns(0.15, 0.15000001)), 0);
  assert.equal(peakMove(turns(0.12, undefined, 0.55)), 0);
  assert.equal(peakMove(turns(-0.2, -0.02)), 0);
  assert.equal(peakMove([]), 0);
});

test("the move stamp uses only the visible piece's uninterrupted history", () => {
  const ordinary = history(0, 0, -1, -1, -1);
  assert.equal(changedAt(ordinary, 4, 0, 0), 2);
  assert.equal(changedAt(ordinary, 1, 0, 0), null);
  // A stone removed by capture then replaced by the same colour.
  assert.equal(changedAt(history(0, 1, 0, 1, 1), 4, 0, 0), 3);
  // A disc present at setup, flipped twice and subsequently left in place.
  const reversible = history(1, 1, -1, 1, 1);
  assert.equal(changedAt(reversible, 1, 0, 0), 0);
  assert.equal(changedAt(reversible, 4, 0, 0), 3);
});

test("missing history, empty cells and non-player pieces never invent a move", () => {
  for (const n of [undefined, 0, 2, 3]) assert.equal(changedAt(history(n), 0, 0, 0), null);
  assert.equal(changedAt([{}, ...history(1, 1)], 2, 0, 0), null);
  assert.equal(changedAt(history(1), 0, -1, 0), null);
});

test("the far edge recedes with tilt and returns to a square overhead", () => {
  const projection = new TableProjection();
  const canvas = { x: 10, y: 30, width: 1158, height: 882 };
  const area = { x: 105, y: 104, width: 968, height: 558 };
  const widthAt = (y) => projection.project(4, y, 0).x - projection.project(-4, y, 0).x;
  for (const tilt of [0.541, 1.065, 0]) {
    projection.fit({ w: 8.77, h: 8.77, view: { angle: 0, tilt } }, canvas, area);
    const ratio = widthAt(4) / widthAt(-4);
    if (tilt) {
      assert.ok(ratio > 0.75 && ratio < 0.95);
      assert.ok(projection.project(0, 4, 0).spacing < projection.project(0, -4, 0).spacing);
    } else {
      assert.equal(ratio, 1);
      const height = projection.project(0, -4, 0).y - projection.project(0, 4, 0).y;
      assert.ok(Math.abs(widthAt(4) - height) < 1e-8);
    }
  }
});

test("rotated trays fit an offset replay area in portrait and landscape", () => {
  const projection = new TableProjection();
  for (const [width, height] of [[320, 480], [960, 450]]) {
    const canvas = { x: 17, y: 75, width: width + 60, height: height + 290 };
    const area = { x: 45, y: 141, width, height };
    for (const angle of [0, -0.14, 0.78, 1.57]) {
      projection.fit({ w: 9, h: 6, view: { angle, tilt: 1.065 } }, canvas, area);
      for (const x of [-4.5, 4.5])
        for (const y of [-3, 3])
          for (const z of [-0.46, 0]) {
            const point = projection.project(x, y, z);
            const dx = point.x + canvas.x - area.x;
            const dy = point.y + canvas.y - area.y;
            assert.ok(dx >= -1e-8 && dx <= width + 1e-8);
            assert.ok(dy >= -1e-8 && dy <= height + 1e-8);
          }
    }
  }
});

test("hit testing follows the actual top of counters in rotated and overhead views", () => {
  const left = 24,
    top = 128;
  const canvas = { x: left, y: top, width: 840, height: 778 };
  const area = { x: 64, y: 192, width: 760, height: 490 };
  const projection = new TableProjection();
  for (const [kind, z] of [
    ["holes", 0.168],
    ["grid", 0.336],
    ["go", 0.374],
  ]) {
    for (const [angle, tilt] of [
      [0, 0],
      [-0.1396, 0.541],
      [1.38, 1.05],
      [-8.3, 0.982],
    ]) {
      const camera = projection.fit({ w: 3.77, h: 3.77, kind, view: { angle, tilt } }, canvas, area);
      const table = {
        position: Table.prototype.position,
        board: [
          [0, 0, 0],
          [1, 0, 2],
          [0, 0, -1],
        ],
        rows: 3,
        cols: 3,
        landing: null,
        projection,
        kind,
        canvas: { getBoundingClientRect: () => ({ x: left, y: top }) },
      };
      // Use the rendered coordinates of the bottom-right counter, independent of the picker.
      const p = new Vector3(1, -1, z).applyMatrix4(new Matrix4().makeRotationZ(angle)).project(camera);
      const x = (1 + p.x) * canvas.width / 2;
      const y = (1 - p.y) * canvas.height / 2;
      const hit = Table.prototype.pieceAt.call(table, x + left + 1, y + top + 1);
      assert.equal(hit.row, 2);
      assert.equal(hit.col, 2);
      assert.ok(Math.abs(hit.x - x) < 1e-8 && Math.abs(hit.y - y) < 1e-8);
      const empty = projection.project(0, 0, z);
      assert.equal(Table.prototype.pieceAt.call(table, empty.x + left, empty.y + top), null);
      // A token in transit cannot point to a move before it lands.
      table.landing = 1;
      table.changed = new Set([8]);
      assert.equal(Table.prototype.pieceAt.call(table, x + left, y + top), null);
    }
  }
});

test("the paper only marks cited text actually present on the indicated line", () => {
  const draft = "\ufeff# Lanterns\r\n\r\nBlue opens. No passes. Red opens.\r\nA full board draws.";
  const evidence = [
    { line: 3, text: "Red opens." },
    { line: 3, text: "Blue opens." },
    { line: 3, text: "Blue" },
    { line: 4, text: "Red opens." },
    { line: 11, text: "Invented" },
  ];
  const { title, rows } = designExcerpt(draft, [{ evidence }]);
  assert.equal(title, "Lanterns");
  assert.deepEqual(
    rows.map((r) => r.line),
    [3, 4],
  );
  const marked = rows.flatMap((r) => r.parts.filter((p) => p.marked).map((p) => p.text));
  assert.deepEqual(marked, ["Blue opens.", "Red opens."]);
  assert.equal(rows[0].parts.map((p) => p.text).join(""), "Blue opens. No passes. Red opens.");
});

test("distant contradictory lines stay visible and ordinary fenced examples stay off the paper", () => {
  const draft = [
    "# Lanterns",
    "~~~text",
    "Hidden example",
    "~~~",
    ...Array.from({ length: 60 }, (_, i) => "Line " + (i + 5)),
    "```selfplay-js",
    "const secret = 123",
  ];
  const evidence = [3, 32, 63, 66].map((line) => ({ line, text: draft[line - 1] }));
  const { rows } = designExcerpt(draft.join("\n"), [{ evidence }]);
  assert.deepEqual(
    rows.map((r) => r.line),
    [31, 32, 33, 34, 35, 36, 37, 63],
  );
  const all = designExcerpt(draft.join("\n"));
  assert.equal(all.rows[0].line, 5);
  assert.equal(designExcerpt("~~~ selfplay-js\nsecret").rows.length, 0);
});

test("a draft stays private until a written rule needs action or implementation", async (t) => {
  const desktop = { matches: false, addEventListener() {} };
  const old = globalThis.matchMedia;
  globalThis.matchMedia = () => desktop;
  t.after(() => (old ? (globalThis.matchMedia = old) : delete globalThis.matchMedia));
  let reply;
  const fetch = t.mock.method(globalThis, "fetch", () => new Promise((resolve) => (reply = resolve)));
  const sheet = new DesignSheet({});
  const render = t.mock.method(sheet, "render", () => {});
  const job = {
    id: "a1",
    status: "running",
    method: "chatgpt",
    stage: "Implementation",
    requests: 1,
    sample: 0,
  };
  sheet.sync(job);
  desktop.matches = true;
  sheet.sync({ ...job, method: "embedded" });
  sheet.sync({ ...job, requests: 0 });
  sheet.sync({ ...job, stage: "Training" });
  assert.equal(fetch.mock.callCount(), 0);
  sheet.sync(job);
  const review = { questions: [{ evidence: [] }] };
  const waiting = { ...job, status: "needs_input", review };
  sheet.sync(waiting);
  sheet.sync(waiting);
  reply({ ok: true, text: () => "Original rules" });
  await sheet.request;
  assert.equal(fetch.mock.callCount(), 1);
  assert.equal(render.mock.callCount(), 1);
  assert.deepEqual(render.mock.calls[0].arguments, ["Original rules", review.questions]);
  sheet.sync({ ...job, id: "b2" });
  const slow = sheet.request;
  sheet.sync({ ...job, status: "stopped" });
  reply({ ok: true, text: () => "Earlier draft" });
  await slow;
  assert.equal(render.mock.callCount(), 1);
});

test("only terminal custom wins can supply replay rings", () => {
  const frame = { board: [[1, -1, 3]], outcome: -1, winning: [1, 0] };
  assert.deepEqual([...winningPattern("designed", frame)], [1, 0]);
  assert.equal(winningPattern("connect4", frame), null);
  for (const outcome of [0, null, undefined])
    assert.equal(winningPattern("designed", { ...frame, outcome }), null);
  for (const winning of [[], [0, 0], ["1"], [true], [2], [3], [-1], {}])
    assert.equal(winningPattern("designed", { ...frame, winning }), null);
});

test("a checkerboard win rings each corner, keeps the final dot and draws no line", () => {
  const instances = () => ({
    instanceMatrix: {},
    positions: [],
    setMatrixAt(i, matrix) {
      this.positions[i] = matrix.elements.slice(12, 14);
    },
  });
  const table = Object.assign(Object.create(Table.prototype), {
    key: "3.2.holes.ink.designed",
    rows: 2,
    cols: 3,
    game: "designed",
    kind: "holes",
    transform: new Matrix4(),
    trace: { visible: true },
    instances: {
      1: instances(),
      "-1": instances(),
      ring: instances(),
      mark: instances(),
      shadow: instances(),
    },
    invalidate() {},
  });
  const prior = {
    board: [
      [1, -1, 0],
      [-1, 0, 0],
    ],
  };
  const win = {
    board: [
      [1, -1, 0],
      [-1, 1, 0],
    ],
    outcome: 1,
    winning: [0, 1, 3, 4],
  };
  table.set(win, prior, "designed");
  assert.equal(table.trace.visible, false);
  assert.deepEqual(table.instances.ring.positions, [
    [-1, 0.5],
    [0, 0.5],
    [-1, -0.5],
    [0, -0.5],
  ]);
  assert.deepEqual(table.instances.mark.positions, [[0, -0.5]]);
  table.place(0.9, 0);
  assert.equal(table.instances.ring.count, 0);
  table.place(1, 1);
  assert.equal(table.instances.ring.count, 4);
  table.set(prior, null, "designed");
  assert.equal(table.instances.ring.count, 0);
});
