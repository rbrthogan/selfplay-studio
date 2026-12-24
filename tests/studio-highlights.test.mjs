import test from "node:test";
import assert from "node:assert/strict";
import {
  highlights,
  lastDefense,
  showHighlights,
} from "../src/selfplay/dashboard/static/studio-highlights.js";

const event = (frames, kind) =>
  highlights(frames)
    .flatMap((m) => m.events)
    .find((e) => e.kind === kind);
const value = (player, value) => ({ player, value });
const visit = (total_visits, visits, first, second, action_id = 0) => ({
  action_id,
  visits,
  total_visits,
  candidates: [
    { id: 0, visits: first },
    { id: 1, visits: second },
  ],
});

test("swings compare consecutive pre-move values in P1's perspective", () => {
  const frames = [{}, value(0, 0.9), value(1, -0.8), value(1, -0.4), { ...value(0, 0.59), outcome: -1 }];
  const swing = event(frames, "swing");
  assert.deepEqual([swing.index, swing.before, swing.after], [3, 0.8, 0.4]);
  assert.equal(event([{}, value(0, 0.5), value(1, -0.5)], "swing"), undefined);
  assert.equal(event([{}, value(0, 0.5), value(1, -0.500001)], "swing"), undefined);
  assert.equal(event([{}, value(0, 0.95), {}, value(0, -0.95)], "swing"), undefined);
});

test("visit gaps and underdogs use all visits, including the unlisted tail", () => {
  const listed = visit(100, 9, 47, 38, 5);
  const hidden = {
    ...visit(1000, 30, 310, 290, 9),
    candidates: [310, 290, 180, 120, 70].map((visits, id) => ({ id, visits })),
  };
  const frames = [{}, listed, hidden, visit(100, 95, 95, 5)];
  const close = event(frames, "close"),
    choice = event(frames, "choice");
  assert.deepEqual([close.index, close.gap], [2, 0.02]);
  assert.deepEqual([choice.index, choice.share, choice.played], [2, 0.03, 30]);
  assert.deepEqual(
    highlights(frames).map((m) => m.index),
    [2, 3],
  );
});

test("equal leaders never count as a less visited move and ties select the first", () => {
  const even = visit(10, 4, 4, 4, 1);
  const frames = [{}, even, even];
  assert.equal(event(frames, "choice"), undefined);
  assert.equal(event(frames, "close").index, 1);
  assert.equal(event(frames, "close").gap, 0);
  assert.equal(event([{}, visit(100, 100, 100, 0)], "close"), undefined);
  assert.equal(event([{}, visit(0, 0, 0, 0)], "choice"), undefined);
});

test("overlapping events remain one jump and outcomes only come from the final frame", () => {
  assert.deepEqual(highlights([]), []);
  assert.deepEqual(highlights([{}]), []);
  const frames = [{}, value(0, 0.3), { ...value(1, 0.7), ...visit(100, 2, 49, 49, 4), outcome: null }];
  const rows = highlights(frames);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].index, 2);
  assert.deepEqual(
    rows[0].events.map((e) => e.kind),
    ["close", "choice", "swing", "end"],
  );
  assert.equal(event(frames, "end").outcome, null);
  assert.equal(event([{}, value(0, 0.3)], "end").outcome, undefined);
});

test("live highlights restore follow on dismissal, pin selected moves and guard a stale replay", (t) => {
  class Element {
    constructor() {
      this.children = [];
      this.style = {};
      this.dataset = {};
    }
    append(...items) {
      this.children.push(...items);
    }
    setAttribute() {}
    querySelector() {
      return null;
    }
    addEventListener(name, fn) {
      this[name + "Handler"] = fn;
    }
    close() {
      this.closeHandler?.();
      this.closeHandler = null;
    }
  }
  const dialog = new Element();
  const old = globalThis.document;
  globalThis.document = {
    createElement: () => new Element(),
    createElementNS: () => new Element(),
    getElementById: () => dialog,
  };
  t.after(() => {
    if (old) globalThis.document = old;
    else delete globalThis.document;
  });
  const viewer = {
    job: { id: "run", status: "running" },
    last: "s1",
    follow: true,
    followState() {},
    preview: { colors: { clay: [] }, move: () => "Pass" },
    cursor: 0,
    frames: [{}, { player: 0, outcome: null }],
    jump(i) {
      this.cursor = i;
    },
  };
  let sheet, title;
  const info = (heading, content) => {
    title = heading;
    sheet = content;
  };
  const open = () => {
    showHighlights(viewer, info);
    return sheet.children[0];
  };
  const endText = () => open().children[1].children[1].textContent;
  for (const [outcome, label] of [
    [null, "Move limit reached"],
    [0, "Draw"],
    [-1, "Player 2 wins"],
    [1, "Player 1 wins"],
    [undefined, "Last recorded move"],
  ]) {
    viewer.frames[1].outcome = outcome;
    assert.equal(endText(), label);
    assert.equal(viewer.follow, false);
    dialog.close();
    assert.equal(viewer.follow, true);
  }
  open().onclick();
  assert.equal(viewer.cursor, 1);
  assert.equal(viewer.follow, false);
  const stale = open();
  viewer.last = "s2";
  viewer.cursor = 0;
  stale.onclick();
  assert.equal(title, "Replay changed");
  assert.equal(viewer.cursor, 0);
});

test("offer a defense only at the opponent's choice immediately before the recorded win", () => {
  const d = {
    player: 1,
    action_id: 0,
    distribution: [
      [0, 3, 0],
      [1, 0, null],
    ],
  };
  const f = { player: 0, action_id: 8, outcome: 1 };
  const ending = [{}, { player: 0 }, d, f];
  assert.deepEqual(lastDefense(ending), { move: 1, player: 1, played: 0, reply: 8, choices: 2 });
  assert.equal(lastDefense([{}, { ...d, player: 0 }, { ...f, player: 1, outcome: -1 }]).player, 0);
  for (const stop of [null, 0, -1, undefined]) {
    assert.equal(lastDefense([{}, d, { ...f, outcome: stop }]), null);
  }
  for (const change of [
    { player: 0 },
    { action_id: 3 },
    { distribution: null },
    { distribution: [[0, 1, 1]] },
    { distribution: new Array(65).fill([0, 1, 1]) },
  ]) {
    assert.equal(lastDefense([{}, { ...d, ...change }, f]), null);
  }
  assert.equal(lastDefense([{}, f]), null);
});
