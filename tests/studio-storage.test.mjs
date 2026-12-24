import assert from "node:assert/strict";
import test from "node:test";
import { bindStorageGuide, storageHint } from "../src/selfplay/dashboard/static/studio-tiers.js";

const report = {
  free_mib: 1700,
  guard_mib: 512,
  estimates: {
    extended: {
      Large: { tier: "Medium", bytes: 2394 * 2 ** 20 },
      Small: { tier: "Micro", bytes: 149 * 2 ** 20 },
    },
    curriculum: { XLarge: { tier: "XLarge", bytes: 9576 * 2 ** 20 } },
  },
};

test("unknown ladder uses a labeled example and distinguishes low space from missing data", () => {
  const hint = storageHint(report, "extended");
  assert.equal(hint.warning, true);
  assert.match(hint.text, /With a Large cap, Medium.*2.34 GiB/);
  assert.match(hint.detail, /512 MiB/);
  assert.equal(storageHint(report, "extended", "Small").warning, false);
  assert.match(storageHint(report, "curriculum").text, /XLarge.*9\.35 GiB/);
  assert.equal(storageHint({ ...report, free_mib: 2905 }, "extended").warning, true);
  assert.equal(storageHint({ ...report, free_mib: 2906 }, "extended").warning, false);
  assert.equal(storageHint(report, "preview"), null);
  assert.match(storageHint({ ...report, free_mib: 0 }, "preview").text, /Under 1 MiB/);
  assert.equal(storageHint({ ...report, free_mib: null }, "extended").warning, false);
  assert.match(storageHint(null, "extended").text, /unavailable/);
});

test("disk advice tracks draft and unapplied settings separately and ignores stale requests", async () => {
  const items = {
    settingsPlan: { value: "extended" },
    maxTier: { value: "", addEventListener(event, callback) { this.change = callback; } },
    diskGuide: {},
    diskDetail: {},
    diskNote: {},
  };
  const pending = [];
  const request = () => new Promise((resolve, reject) => pending.push({ resolve, reject }));
  const plan = { profile: "preview" };
  const guide = bindStorageGuide((id) => items[id], request, () => plan);
  const old = guide.refresh();
  const next = guide.refresh();
  pending[1].resolve(report);
  await next;
  pending[0].resolve({ ...report, free_mib: 90000 });
  await old;
  assert.equal(items.diskGuide.className, "notice");
  assert.match(items.diskDetail.textContent, /above Large/);
  assert.equal(items.diskNote.hidden, true);
  items.maxTier.value = "Small";
  items.maxTier.change();
  assert.equal(items.diskGuide.className, "hint");
  assert.doesNotMatch(items.diskDetail.textContent, /above Large/);
  plan.profile = "extended";
  guide.draw();
  assert.equal(items.diskNote.hidden, false);
  const failed = guide.refresh();
  pending[2].reject(new Error("private path"));
  await failed;
  assert.equal(items.diskNote.hidden, true);
  assert.match(items.diskGuide.textContent, /unavailable/);
  assert.doesNotMatch(items.diskGuide.textContent, /private path/);
});
