import test from "node:test";
import assert from "node:assert/strict";
import { replayLink } from "../src/selfplay/dashboard/static/studio-board.js";
import { lineTree, lineSearch } from "../src/selfplay/dashboard/static/studio-lines.js";

const actions = (...ids) => ids.map((id) => [id, "place", 0]);

test("links locate one exact move in one recorded game", () => {
  const id = "c".repeat(32);
  assert.deepEqual(replayLink("#" + id + "/game/450/move/8"), { id, game: 450, move: 8 });
  assert.deepEqual(replayLink("#game/1/move/0"), { id: undefined, game: 1, move: 0 });
  assert.deepEqual(replayLink("#demo/game/2/move/2"), { id: "demo", game: 2, move: 2 });
  for (const fragment of [
    "#other/game/1/move/3",
    "#game/1/move/3.5",
    "#game/1/move/-1",
    "#game/0/move/2",
    "#game/2/move/1/other",
  ])
    assert.equal(replayLink(fragment), null);
});

test("shared openings count all games and separate actions that have identical labels", () => {
  const a = actions(3, 4, 0),
    b = actions(3, 0, 1),
    c = actions(3, 4, 2);
  const { root, counts, distinct, paths, span } = lineTree([a, a, b, c], 1);
  assert.deepEqual(counts, [1, 1, 2, 3]);
  assert.equal(distinct, 3);
  assert.equal(span, 3);
  assert.deepEqual(root.games, [0, 1, 2, 3]);
  assert.equal(paths[0][3], paths[1][3]);
  assert.equal(paths[2][2].mid, 1 / 8);
  assert.deepEqual(paths[0][2].games, [0, 1, 3]);
  assert.equal(paths[0][3].finished, 2);
  assert.equal(lineTree([a, a, b, c], 1).mostCommon, 2);
  // A complete sequence and one with an extra move are different observations.
  assert.equal(lineTree([a, a, a.slice(0, 2), a.slice(0, 2), a], 1).mostCommon, 3);
});

test("finished games remain in the count while others continue", () => {
  const { counts, span, distinct } = lineTree(
    [actions(0), actions(0), actions(1, 2, 3), actions(2, 1), actions(1, 2, 4)],
    20,
  );
  assert.deepEqual(counts, [1, 3, 3, 4]);
  assert.equal(span, 3);
  assert.equal(distinct, 4);
});

test("sampling does not require the games to split", () => {
  const { counts, span } = lineTree([actions(1, 2, 3), actions(1, 2, 3)], 2);
  assert.deepEqual(counts, [1, 1, 1, 1]);
  assert.equal(span, 2);
  assert.throws(() => lineTree([[[null, "D", 1]]], 1), /Missing action/);
});

test("Game 22's eighth search is distinct from the three sampled choices on that line", () => {
  const opening = [3, 4, 1, 4, 4, 5, 5];
  const { paths } = lineTree(
    [5, 1, 4].map((move) => actions(...opening, move)),
    18,
  );
  const frames = [
    {},
    ...opening.map((action_id) => ({ action_id })),
    {
      action_id: 5,
      total_visits: 255,
      visits: 44,
      candidates: [
        [2, 67],
        [4, 46],
        [1, 45],
        [5, 44],
        [0, 21],
      ].map(([id, visits]) => ({ id, visits })),
    },
  ];
  const search = lineSearch(paths[0], frames, 7);
  assert.equal(search.total, 255);
  assert.equal(search.counts.get(2), 67);
  assert.equal(search.counts.get(5), 44);
  assert.equal(search.unplayed.id, 2);
  assert.equal(paths[0][7].games.length, 3);
  assert.equal(paths[0][7].children.get(5).games.length, 1);
  assert.equal(lineSearch(paths[1], frames, 7), null);
  frames[1].action_id = 4;
  assert.equal(lineSearch(paths[0], frames, 7), null);
});

test("same IDs can have different labels, visits, legal choices and players", () => {
  const { paths } = lineTree([[[7, "North", 0]], [[7, "East", 1]], [[2, "West", 0]]], 1);
  assert.equal(paths[0][1].varies, true);
  const frame = {
    action_id: 7,
    total_visits: 13,
    visits: 1,
    candidates: [3, 3, 2, 2, 2].map((visits, i) => ({ id: i + 10, visits })),
  };
  const search = lineSearch(paths[1], [{}, frame], 0);
  assert.equal(search.unplayed, null); // The two unplayed leaders tied.
  assert.equal(search.counts.get(7), 1); // Sampled outside the first five.
  assert.equal(search.counts.has(2), false); // No inference from a different game.
  assert.equal(lineSearch(paths[0], [{}, { ...frame, total_visits: 12 }], 0), null);
  assert.equal(lineSearch(paths[0], [{}, { ...frame, total_visits: 0 }], 0), null);
  assert.equal(lineSearch(paths[0], undefined, 0), null);
});

test("a branch compares moves with the full recorded choice list, including unseen replies", () => {
  const { paths } = lineTree([actions(5), actions(5), actions(6)], 1);
  const distribution = [5, 4, 3, 2, 2, 1, 0].map((n, i) => [i, n, n ? i / 10 : null]);
  const f = {
    action_id: 5,
    visits: 1,
    total_visits: 17,
    distribution,
    candidates: distribution.slice(0, 5).map(([id, visits, value]) => ({ id, visits, value })),
  };
  const all = lineSearch(paths[0], [{}, f], 0);
  assert.equal(all.counts.get(6), 0);
  assert.equal(all.counts.get(5), 1);
  assert.equal(all.legal, 7);
  assert.equal(all.unplayed.id, 0);
  delete f.distribution;
  assert.equal(lineSearch(paths[0], [{}, f], 0).counts.get(6), undefined);
});
