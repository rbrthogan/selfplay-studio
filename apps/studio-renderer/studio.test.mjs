// Real browser, loopback API and CPU worker. Never use a developer's existing
// server, run library, browser profile or connected account in this smoke test.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { test } from "node:test";
import { pathToFileURL } from "node:url";
import { chromium } from "playwright";

const design = (name) => readFile(new URL("../../examples/" + name + ".md", import.meta.url), "utf8");

async function listen(t) {
  const dir = await mkdtemp(join(tmpdir(), "studio-browser-"));
  const child = spawn(
    process.env.SELFPLAY_PYTHON || "python",
    [
      "-m",
      "uvicorn",
      "selfplay.studio.api:create_studio_app",
      "--factory",
      "--host",
      "127.0.0.1",
      "--port",
      "0",
      "--no-access-log",
      "--no-proxy-headers",
      "--no-use-colors",
    ],
    {
      cwd: dir,
      env: {
        ...process.env,
        HOME: dir,
        USERPROFILE: dir,
        MPLCONFIGDIR: join(dir, "mpl"),
        OMP_NUM_THREADS: "1",
        SELFPLAY_WARM_PREVIEWS: "0",
        OPENBLAS_NUM_THREADS: "1",
        MKL_NUM_THREADS: "1",
      },
      stdio: ["ignore", "inherit", "pipe"],
    },
  );
  const closed = once(child, "close");
  closed.catch(() => {}); // On spawn failure, the startup listener reports the error.
  t.after(async () => {
    try {
      if (child.pid && child.exitCode === null && child.signalCode === null) child.kill();
      await closed.catch(() => {});
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
  const errors = [];
  return new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error("Local Studio did not start\n" + errors.join("\n"))),
      45000,
    );
    timer.unref();
    child.once("error", reject);
    child.once("close", () => {
      clearTimeout(timer);
      reject(new Error("Studio exited before startup\n" + errors.join("\n")));
    });
    createInterface({ input: child.stderr }).on("line", (line) => {
      errors.push(line);
      const ready = line.match(/Uvicorn running on (http:\/\/127\.0\.0\.1:\d+)/);
      if (ready) {
        clearTimeout(timer);
        resolve({ address: ready[1], dir });
      }
    });
  });
}

async function drop(page, text) {
  await page.evaluate((markdown) => {
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(new File([markdown], "design.md", { type: "text/markdown" }));
    for (const type of ["dragenter", "dragover", "drop"]) {
      document.body.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer }));
    }
  }, text);
}

async function checkRuleReplay(page, original, changed, dir) {
  const box = page.locator(".ruleReplay");
  const source = box.getByLabel("Recorded moves from");
  const results = box.locator("figure strong");
  const seek = box.getByLabel("Shared replay move");
  const play = box.getByRole("button", { name: "Play on" });
  const lines = [];
  const count = (req) => {
    if (req.method() === "POST") lines.push(new URL(req.url()).pathname);
  };
  page.on("request", count);
  const loaded = () =>
    page.waitForResponse((r) => /\/games\/\d+\/compare\//.test(r.url()) && r.request().method() === "POST");
  assert.match(await box.locator(".ruleCue").innerText(), /Orrery · Game 1 · Move 3/);
  const first = loaded();
  await box.locator("summary").click();
  assert.ok((await first).ok());
  await seek.waitFor();
  // Reloading after training kept the move from which the user chose Edit and compare.
  assert.equal(await source.inputValue(), original.id);
  assert.equal(await seek.inputValue(), "3");
  assert.equal(await box.locator("canvas").count(), 2);
  assert.deepEqual(await box.locator("figcaption").allTextContents(), [original.title, changed.title]);
  const [saved] = await Promise.all([
    page.waitForEvent("download", { timeout: 30000 }),
    page.getByText("Save comparison", { exact: true }).click(),
  ]);
  const path = join(dir, "rule comparison.html");
  await saved.saveAs(path);
  const offline = await page
    .context()
    .browser()
    .newPage({ reducedMotion: "reduce", viewport: { width: 320, height: 680 } });
  const failures = [];
  offline.on("pageerror", (e) => failures.push(e.message));
  offline.on("request", (r) => {
    if (!/^(?:file|blob|data):/.test(r.url())) failures.push(r.url().slice(0, 100));
  });
  await offline.context().setOffline(true);
  await offline.goto(pathToFileURL(path).href);
  const both = offline.locator(".savedRuleReplay");
  const scrub = both.getByLabel("Shared replay move");
  await scrub.waitFor({ timeout: 10000 });
  assert.equal(await scrub.inputValue(), "3");
  assert.deepEqual(await both.locator("figure strong").allTextContents(), await results.allTextContents());
  assert.equal(await both.locator(".ruleBar,.ruleEnd button").count(), 0);
  assert.match(await both.locator(".ruleCue").innerText(), /Orrery · Game 1 · Move 3/);
  await scrub.press("Home");
  assert.deepEqual(await both.locator("figure strong").allTextContents(), [
    "36 legal moves",
    "36 legal moves",
  ]);
  await scrub.press("ArrowRight");
  assert.match(await both.locator(".ruleCue").innerText(), /Move 1$/);
  await scrub.press("End");
  assert.equal(await scrub.inputValue(), await seek.getAttribute("max"));
  assert.deepEqual(failures, []);
  await offline.close();
  // Use the recorded legal counts. A simultaneous double spoke may
  // finish under both rules, depending on platform and sampled moves.
  const final = Number(await seek.getAttribute("max"));
  assert.ok(final >= 5 && final <= 36);
  await seek.press("Home");
  assert.deepEqual(await results.allTextContents(), ["36 legal moves", "36 legal moves"]);
  await seek.press("ArrowRight");
  assert.deepEqual(await results.allTextContents(), ["35 legal moves", "35 legal moves"]);
  await seek.press("End");
  assert.equal(Number(await seek.inputValue()), final);
  assert.ok(await box.locator(".ruleReading").innerText());
  if ((await results.last().innerText()).includes("legal move")) {
    const saved = page.waitForResponse((r) => r.url().endsWith("/" + changed.id + "/try"));
    await play.click();
    const response = await saved;
    assert.ok(response.ok());
    const live = await response.json();
    assert.equal(live.moves.length, final);
    assert.equal(live.legal.length, 36 - final);
    assert.equal(live.outcome, null);
    await page.locator("#tryBoard [data-action]").first().waitFor();
    assert.equal(await page.locator("#tryReturn").innerText(), "Back to comparison");
    await page.locator("#tryReturn").click();
    assert.equal(Number(await seek.inputValue()), final);
  } else assert.ok(await play.isHidden());
  const reverse = loaded();
  await source.selectOption(changed.id);
  assert.ok((await reverse).ok());
  await box.locator("figcaption").first().filter({ hasText: changed.title }).waitFor();
  await box.locator("summary").click();
  page.off("request", count);
  assert.equal(lines.filter((p) => p.endsWith("/report.html")).length, 1);
  assert.ok(
    lines.length >= 3 &&
      lines.every((p) => p.includes("/compare/") || p.endsWith("/try") || p.endsWith("/report.html")),
  );
}

test("Studio recovers from a missing module and browses each model's checks", { timeout: 30000 }, async (t) => {
  const { address } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  page.setDefaultTimeout(6000);
  const module = "**/static/studio-checks.js";
  await page.route(module, (r) => r.abort());
  await page.goto(address + "/#demo");
  const retry = page.getByRole("button", { name: "Reload Studio" });
  await retry.waitFor();
  await page.unroute(module);
  await page.route("**/static/studio-example.json", async (r) => {
    const data = await (await r.fetch()).json();
    Object.assign(data, {
      profile: "curriculum", curriculum: true, tier: "Medium", tiers: ["Small", "Medium"],
      status: "running", stage: "Training", position_checks: true, check_schedule: "games_and_decisions",
      check_window: {
        start: 0, games: 960, decisions: 30000, positions: 32000, progress: 0.5,
        game_target: 1920, decision_target: 60000, decision_cap: 62,
      },
      stages: [{tier: "Small", status: "completed"}, {tier: "Medium", status: "running"}],
      training_steps: 80, losses: [2.4, 2.2, 1.8], loss_steps: [10, 40, 80],
      loss_curve: Array.from({length: 10}, (_, i) => [8 * i + 1, 8 * i + 8, 2 - i / 10, 1, 3]),
      loss_elapsed: [0, 10, 20, 30, 40, 50, 80, 110, 125, 150],
      scales: [
        {tier: "Small", after_step: 0, channels: 64, blocks: 4},
        {tier: "Medium", after_step: 40, channels: 128, blocks: 8},
      ],
      recipe: {
        lag_games: 16, plateau_confirmations_required: 3, plateau_expected_score_threshold: 0.6,
        post_transfer_warmup_checks: 3,
      },
      checks: [
        {tier: "Small", short: 0, long: 1, iteration: 2, step: 16, short_iteration: 1, long_iteration: 0,
          short_step: 8, long_step: 0},
        {tier: "Small", short: 0.5, long: 0.6, iteration: 4, long_games: 1610, long_decisions: 32000,
          reason: "lag_plateau", consecutive_plateau_checks: 1,
          step: 40, short_iteration: 2, long_iteration: 0, short_step: 16, long_step: 0},
        {tier: "Medium", short: 0.4, long: 0.5, iteration: 10, reason: "transfer_warmup",
          step: 72, short_iteration: 5, long_iteration: 0, short_step: 52, short_elapsed: 65, long_step: 40},
      ],
    });
    await r.fulfill({ json: data });
  });
  await retry.click();
  await page.locator("#trainingTab").click();
  const panel = page.locator("#checkHistory");
  await panel.getByText("Warm-up · 1 of 3 checks").waitFor();
  assert.match(await panel.innerText(), /check 4 is the first that can count toward a plateau/);
  assert.match(await panel.innerText(), /50% to next check · about 960 games left/);
  await panel.getByRole("button", { name: "How checkpoint scores and promotions work" }).click();
  assert.match(await page.locator("#info").innerText(), /up to 62 decisions per game/);
  await page.keyboard.press("Escape");
  await panel.locator("select").selectOption("Small");
  const plot = await panel.locator(".checkPlot svg").boundingBox();
  assert.ok(plot.height > 80 && plot.width <= 390);
  assert.equal(await panel.locator("text.cutoff").textContent(), "60%");
  assert.equal(await panel.locator(".checkPlot .plateauBand").count(), 1);
  assert.equal(await panel.locator(".checkPlot .short.below").count(), 2);
  assert.equal(await panel.locator(".checkPlot .long.below").count(), 1);
  assert.equal(await panel.locator(".checkScores strong.below").count(), 2);
  assert.match(await panel.locator(".checkPlot svg").getAttribute("aria-label"), /plateau.*2$/);
  await panel.getByRole("button", {name: "Previous check"}).click();
  assert.match(await panel.innerText(), /Check 1 of 2/);
  assert.equal(await panel.locator(".short strong").innerText(), "0%");
  assert.equal(await panel.locator(".checkScores strong.below").count(), 1);
  await panel.getByRole("button", {name: "Next check"}).click();
  assert.match(await panel.innerText(), /Check 2 of 2/);
  assert.equal(await panel.locator(".long strong").innerText(), "60%");
  assert.match(await panel.innerText(), /1,610 games back/);
  assert.doesNotMatch(await panel.innerText(), /Warm-up/);
  const pins = page.locator("#lossPins span");
  assert.deepEqual(await pins.allTextContents(), ["Start", "Check 1", "Check 2"]);
  assert.match(await panel.innerText(), /vs Check 1/);
  await panel.locator("summary").click();
  assert.match(await panel.innerText(), /32,000/);
  await panel.getByRole("button", { name: "Previous check" }).click();
  assert.deepEqual(await pins.allTextContents(), ["Start", "Step 8", "Check 1"]);
  await panel.locator("select").selectOption("Medium");
  assert.ok(await panel.locator(".checkPlot").isHidden());
  assert.deepEqual(await pins.allTextContents(), ["Start", "Step 52", "Check 1"]);
  const marker = page.locator("#lossPins i.short");
  const x = await marker.evaluate((el) => el.style.left);
  await page.locator("#lossSteps").click();
  assert.notEqual(await marker.evaluate((el) => el.style.left), x);
  const range = page.getByRole("checkbox", { name: "Show loss range" });
  const coordinates = await range.boundingBox();
  await page.locator("#lossProbe").press("ArrowLeft");
  assert.equal(await page.locator("#lossSpread").innerText(), "Range");
  assert.match(await page.locator("#lossReading").innerText(), /Low 1.000[\s\S]*High 3.000/);
  assert.equal(await range.isChecked(), false);
  assert.equal((await range.boundingBox()).x, coordinates.x);
  await range.check();
  assert.equal(await page.locator("#lossInterval").innerText(), "Mean loss");
  assert.deepEqual(await pins.allTextContents(), ["Start", "Step 52", "Check 1"]);
});

test("undoing a comparison restores the design and the exact experiment", { timeout: 60000 }, async (t) => {
  const { address, dir } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion: "reduce" });
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const demo = await (await page.request.get(address + "/static/studio-example.json")).json();
  const [a, b] = ["d".repeat(32), "e".repeat(32)];
  const game = await design("orrery-offline");
  for (const id of [a, b]) {
    const path = join(dir, "runs", ".studio", id);
    await mkdir(path, { recursive: true });
    const metrics = {
      ...demo.metrics,
      id,
      Mean_Tension: id === a ? 0 : 0.5,
      Mean_Effective_Decision_Volume: 42,
    };
    const data = {
      ...demo,
      id,
      metrics,
      created: id === a ? 100 : 200,
      seed: id === a ? 7 : 41,
      title: id === a ? "Original" : "Revision",
      game: "designed",
      method: "embedded",
      profile: "preview",
      device: "cpu",
      search_device: "cpu",
      losses: [],
      evaluated: 0,
      sample: 0,
      evaluations: [],
      replays: [],
      points: [],
    };
    await writeFile(join(path, "status.json"), JSON.stringify(data));
    await writeFile(join(path, "summary.json"), JSON.stringify(metrics));
    await writeFile(join(path, "design.md"), id === a ? game : await design("orrery-ii-offline"));
  }
  // Capture the real submission without starting training or invoking any account.
  await page.route(address + "/api/studio", (route) =>
    route.fulfill({ status: 409, json: { detail: "No training in this test." } }),
  );
  await page.goto(address + "/#" + a);
  await page.locator("#changeDesign").click();
  await page.locator("#composeCompute").click();
  const reference = page.locator("#reference");
  assert.match(await reference.locator("option").first().innerText(), /Go 9×9 XL/);
  assert.deepEqual(await reference.locator("option").evaluateAll((xs) => xs.map((x) => x.value)), ["", b]);
  await reference.selectOption(b);
  await page.locator("#settingsPlan").selectOption("extended");
  await page.locator("#minutes").fill("15");
  await page.locator("#maxTier").selectOption("Large");
  await page.locator("#evalGames").fill("137");
  await page.locator("#runSeed").fill("0");
  await page.getByRole("button", { name: "Apply settings" }).click();
  await page.keyboard.press("Escape");
  await page.goto(address + "/#" + b);
  await page.locator("#title").filter({ hasText: "Revision" }).waitFor();
  await page.locator("#changeDesign").click();
  await page.locator("#planInfo").filter({ hasText: "Seed 41" }).waitFor();
  await page.locator("#restoreDraft").click();
  assert.equal(await page.locator("#markdown").inputValue(), game);
  assert.equal(await page.locator("#compareTitle").textContent(), "Original");
  await page.locator("#start:enabled").filter({ hasText: "Start training" }).waitFor();
  const submitted = page.waitForRequest(
    (r) => r.method() === "POST" && r.url() === address + "/api/studio",
  );
  await page.locator("#start").click();
  const body = (await submitted).postDataJSON();
  for (const [key, value] of Object.entries({
    markdown: game,
    compare_with: a,
    seed: 0,
    reference_id: b,
    evaluation_games: 137,
    max_minutes: 15,
    profile: "extended",
    max_tier: "Large",
    device: "cpu",
  }))
    assert.equal(body[key], value, key);
  assert.deepEqual(errors, []);
});

test("Studio in a fresh local installation", { timeout: 200000 }, async (t) => {
  const { address, dir } = await listen(t);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1360, height: 800 }, reducedMotion: "reduce" });
    page.setDefaultTimeout(10000);
    const errors = [];
    const submissions = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.route("**/*", (route) => {
      const request = route.request();
      const { origin, pathname } = new URL(request.url());
      if (origin !== address) {
        errors.push("Unexpected external request to " + origin);
        return route.abort();
      }
      if (request.method() === "POST" && pathname === "/api/studio")
        submissions.push(request.postDataJSON());
      return route.continue();
    });

    await page.goto(address);
    await page.locator("#peak").waitFor();
    const lesson = async (target, correct, other) => {
      const cursor = await target.locator("#seek").inputValue();
      await target.locator("#howToPlay").click();
      const moves = target.locator(".lessonAnswer");
      assert.equal(await moves.count(), 2);
      await moves.filter({ hasText: other }).click();
      await target.locator('.lessonResult[data-win="false"]').waitFor();
      await moves.filter({ hasText: correct }).press("Enter");
      await target.locator('.lessonResult[data-win="true"]').waitFor();
      assert.equal(await target.locator(".lessonTarget:visible").count(), 0);
      await target.locator(".lessonReset").click();
      assert.equal(await target.locator(".lessonTarget:visible").count(), 2);
      await target.keyboard.press("Escape");
      assert.equal(await target.locator("#seek").inputValue(), cursor);
    };
    await lesson(page, "F", "B");
    await page.locator("#compareGames").click();
    await page.locator(".compareRow.isCurrent").waitFor();
    assert.equal(await page.locator(".compareRows .compareRow").count(), 6);
    assert.equal(
      await page.locator(".compareRow.isCurrent b").innerText(),
      await page.locator("#index").innerText(),
    );
    assert.equal(await page.locator(".compareRow[data-id=chess]").count(), 0);
    assert.equal(await page.locator(".gameCompare").getByText(/chess/i).count(), 0);
    await page.locator('[data-measure="tension"]').press("Enter");
    assert.equal(await page.locator(".compareRow[data-id=go9x9] b").innerText(), "2.633");
    await page.keyboard.press("Escape");
    await page.locator("#searchView").press("Enter");
    assert.equal(await page.locator("#searchView").getAttribute("aria-pressed"), "true");
    await page.locator("#peak").focus();
    await page.keyboard.press("Enter");
    // The sample's first search recorded 10 and 6 visits out of 23. Let
    // someone inspect the competition without identifying the eventual pick.
    await page.locator("#speed").selectOption("auto");
    await page.locator("#first").click();
    await page.locator("#play").click();
    await page.locator("#viewer[data-considering]").waitFor();
    await page.locator("#play").click();
    assert.equal(await page.locator("#seek").inputValue(), "0");
    assert.equal(await page.locator("#visits").innerText(), "23 visits");
    assert.equal(await page.locator("#viewer .visitBadge.played").count(), 0);
    assert.doesNotMatch(await page.locator("#searchView").getAttribute("aria-description"), /played/i);
    await page.locator("#next").click();
    assert.equal(await page.locator("#viewer[data-considering]").count(), 0);
    assert.equal(await page.locator("#seek").inputValue(), "1");
    assert.equal(await page.locator("#viewer .visitBadge.played b").innerText(), "26%");
    await page.locator("#speed").selectOption("1");
    await page.locator("#peak").press("Enter");
    const move = await page.locator("#seek").inputValue();
    assert.match(await page.locator("#peak").getAttribute("aria-label"), new RegExp("move " + move + " "));
    await page.locator("#viewer .visitBadge.played:visible").first().waitFor();

    // The full replay must remain usable when the browser can't load the 3D renderer.
    const flat = await browser.newPage({
      viewport: { width: 320, height: 568 },
      isMobile: true,
      hasTouch: true,
      reducedMotion: "reduce",
    });
    flat.on("pageerror", (e) => errors.push(e.message));
    flat.setDefaultTimeout(10000);
    await flat.route("**/studio-table.js", (route) => route.abort());
    await flat.goto(address);
    await flat.locator("#peak").tap();
    await flat.locator("#searchView").tap();
    const board = flat.locator("#board:not([hidden])");
    await flat.locator("#compareGames").tap();
    await flat.locator(".compareRow.isCurrent").waitFor();
    assert.ok(await flat.locator("#info").evaluate((el) => el.scrollWidth === el.clientWidth));
    await flat.locator("#info .dismiss").tap();
    await flat.locator("#viewer").scrollIntoViewIfNeeded();
    assert.equal(await board.locator(".cell").count(), 42);
    assert.equal(await board.locator(".visitBadge.played b").innerText(), "61%");
    assert.equal(await board.locator(".visitBadge").count(), 4);
    // Inspect an alternative in situ, then reveal a blind choice without
    // changing the position underneath. Touch the badge, not a row label.
    const otherPin = board.locator(".visitBadge:not(.played)").first();
    const id = await otherPin.getAttribute("data-choice");
    const pin = await otherPin.boundingBox();
    await flat.touchscreen.tap(pin.x + pin.width / 2, pin.y + pin.height / 2);
    const chosen = flat.locator(".choiceRow[aria-pressed=true]");
    await chosen.waitFor();
    assert.equal(await chosen.getAttribute("data-action"), id);
    assert.equal(await flat.locator(".choiceRow.wasPlayed .choicePct").innerText(), "61%");
    await flat.locator(".predict").tap();
    assert.equal(await flat.locator(".choicePct, .choiceRow.wasPlayed, .choiceNumbers").count(), 0);
    await flat.locator(".choiceRow").first().tap();
    await flat.locator(".choiceTag .yourGuess").waitFor();
    assert.ok(await flat.locator("#info").evaluate((el) => el.clientWidth === el.scrollWidth));
    await flat.locator("#info .dismiss").tap();
    assert.equal(await flat.locator("#seek").inputValue(), move);
    await flat.locator("#viewer").scrollIntoViewIfNeeded();
    const fit = await board.evaluate((el) => {
      const area = document.querySelector("#area").getBoundingClientRect();
      const last = el.lastElementChild.getBoundingClientRect();
      const play = document.querySelector("#play").getBoundingClientRect();
      return last.bottom <= area.bottom + 1 && last.right <= area.right + 1 && play.bottom <= innerHeight;
    });
    assert.ok(fit, "flat board and transport controls fit the narrow viewport");
    const color = () => board.evaluate((el) => getComputedStyle(el).backgroundColor);
    const before = await color();
    await flat.locator("#palette").tap();
    assert.notEqual(await color(), before);
    await flat.locator("#searchView").tap();
    assert.equal(await board.locator(".visitBadge").count(), 0);
    await flat.setViewportSize({ width: 568, height: 320 });
    await flat.locator("#expand").tap();
    const area = await flat.locator("#area").boundingBox();
    assert.ok(area.height > 190, "landscape controls leave the board usable");
    await flat.close();

    await page.setViewportSize({ width: 320, height: 568 });
    await drop(page, await design("rules-review"));
    await page.locator("#ruleHint").waitFor();
    assert.ok(await page.locator("#tryDraft").isHidden());
    assert.ok(await page.locator("#composePlan").isHidden());
    assert.ok(await page.locator("#composeCompute").isHidden());
    await page.locator("#start").click();
    const next = page.locator("#ruleNext");
    await page.locator("#ruleRuling").waitFor();
    assert.ok(await next.isDisabled(), "the designer must choose the ruling");
    await page.locator(".ruling").nth(1).click();
    await next.click();
    await page.locator("#ruleRuling").fill("Blue always starts.");
    await next.click();
    assert.match(await page.locator("#ruleAnswers").innerText(), /Blue always starts/);
    await next.click();
    await page.locator("#ruleHintTitle").filter({ hasText: "Rulings confirmed" }).waitFor();
    assert.match(
      await page.locator("#markdown").inputValue(),
      /## Confirmed rules[\s\S]+Blue always starts/,
    );
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    // Pasting bare code must retain confirmed rulings, remain local and be undoable.
    const confirmed = await page.locator("#markdown").inputValue();
    const text = await design("lanterns-offline");
    const fence = "\x60\x60\x60";
    const code = text
      .split(fence + "selfplay-js\n")[1]
      .split(fence)[0]
      .trim();
    await page.locator("#copyPrompt:visible:enabled").waitFor();
    await page.locator("#addCode").click();
    const add = page.getByRole("button", { name: "Add to draft" });
    await page.locator("#gameCode").fill("Which player goes first?");
    await add.click();
    await page.locator("#info [role=alert]").filter({ hasText: "spec" }).waitFor();
    assert.equal(await page.locator("#markdown").inputValue(), confirmed);
    await page.locator("#gameCode").fill(code);
    await add.click();
    await page.locator("#start:enabled").waitFor();
    assert.equal(
      await page.locator("#markdown").inputValue(),
      confirmed.trimEnd() + "\n\n" + fence + "selfplay-js\n" + code + "\n" + fence + "\n",
    );
    assert.equal(await page.locator("#draftName").innerText(), "design.md");
    await page.locator("#restoreDraft").click();
    await page.locator("#copyPrompt:visible:enabled").waitFor();
    await page.locator("#addCode:enabled").waitFor();
    assert.equal(await page.locator("#markdown").inputValue(), confirmed);
    assert.equal(submissions.length, 0);
    await page.keyboard.press("Escape");

    // Force the delayed inspection race. Closing an editor while its request
    // is in flight must not promote a draft to a running experiment.
    await page.locator("#write").click();
    let release;
    const gate = new Promise((resolve) => {
      release = resolve;
    });
    const isFile = (r) => r.url() === address + "/api/studio/inspect" && r.postDataJSON().markdown === text;
    await page.route(address + "/api/studio/inspect", async (route) => {
      if (isFile(route.request())) await gate;
      await route.fallback();
    });
    const waiting = page.waitForRequest(isFile);
    // A replacement may be waiting on a cloud file provider. The previous
    // design must be unavailable to any action that submits the draft.
    await page.locator("#addCode:enabled").waitFor();
    await page.evaluate(() => {
      const read = File.prototype.arrayBuffer;
      File.prototype.arrayBuffer = async function () {
        await new Promise((resolve) => {
          window.readFileNow = resolve;
        });
        File.prototype.arrayBuffer = read;
        return read.call(this);
      };
    });
    await drop(page, text);
    assert.equal(await page.locator("#importLabel").innerText(), "Reading…");
    for (const id of ["start", "addCode", "copyPrompt", "ruleHint", "tryDraft", "import"])
      assert.equal(await page.locator("#" + id).isDisabled(), true, id);
    assert.equal(await page.locator("#markdown").inputValue(), confirmed);
    await page.evaluate(() => window.readFileNow());
    await waiting;
    await page.keyboard.press("Escape");
    const inspected = page.waitForResponse((response) => isFile(response.request()));
    release();
    await inspected;
    await page.locator("#write").click();
    assert.equal(await page.locator("#markdown").inputValue(), text);
    await page.keyboard.press("Escape");
    assert.equal(submissions.length, 0);

    // A disconnected drop should show the filename and offer a retry for
    // the local check only. Recovering it must not authorize auto-start.
    let rejectCheck;
    const blockCheck = new Promise((resolve) => {
      rejectCheck = resolve;
    });
    await page.route(
      address + "/api/studio/inspect",
      async (route) => {
        await blockCheck;
        await route.abort();
      },
      { times: 1 },
    );
    await drop(page, text);
    await page.locator("#fileStage").filter({ hasText: "Checking rules locally" }).waitFor();
    assert.equal(await page.locator("#fileName").innerText(), "design.md");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    rejectCheck();
    await page.locator("#retryCheck").click();
    await page.locator("#start:enabled").waitFor();
    assert.equal(await page.locator("#markdown").inputValue(), text);
    assert.equal(submissions.length, 0);
    await page.keyboard.press("Escape");

    // Trial moves use the actual rules, never the active run slot or an account.
    await page.locator("#write").click();
    const trialDesign = await design("orrery-offline");
    await page.locator("#markdown").fill(trialDesign);
    await page.locator("#tryDraft:visible:enabled").click();
    for (const [i, id] of [11, 3, 23, 15, 24].entries()) {
      await page.locator('#tryBoard [data-action="' + id + '"]').click();
      await page
        .locator("#tryCount")
        .filter({ hasText: i + 1 + " / 36" })
        .waitFor();
    }
    assert.equal(await page.locator("#tryMoveStatus").innerText(), "Player 1 wins");
    assert.ok(await page.locator("#tryRules").evaluate((el) => el.scrollWidth <= el.clientWidth));
    await page.locator("#tryRecord summary").click();
    assert.deepEqual(JSON.parse(await page.locator("#tryRecord textarea").inputValue()), {
      actions: [11, 3, 23, 15, 24],
      outcome: 0,
    });
    await page.locator("#tryUndo").click();
    await page.locator("#tryCount").filter({ hasText: "4 / 36" }).waitFor();
    await page.locator("#tryReset").click();
    await page.locator("#tryCount").filter({ hasText: "0 / 36" }).waitFor();
    // The trap shown in the film. Every defence gives the other player
    // a win in one. Playing any defence must mark the exact counters.
    for (const [i, id] of [31, 9, 7, 34, 9, 7, 34].entries()) {
      await page.locator('#tryBoard [data-action="' + id + '"]').click();
      await page
        .locator("#tryCount")
        .filter({ hasText: i + 1 + " / 36" })
        .waitFor();
    }
    const check = page.locator("#tryScan");
    await check.click();
    await page.locator("#tryCount").filter({ hasText: "29 moves · 812 replies checked" }).waitFor();
    const badges = page.locator(".replyPin[data-result=exposed]");
    assert.equal(await badges.count(), 29);
    assert.equal(
      (await badges.allTextContents()).reduce((a, b) => a + Number(b), 0),
      39,
    );
    assert.equal(await page.locator("#tryHints").isHidden(), true);
    await page.locator('#tryBoard [data-action="20"]').click();
    await page.locator('#tryBoard [data-action="22"] .replyPin[data-result=win]').waitFor();
    await page.locator('#tryBoard [data-action="22"]').click();
    await page.locator("#tryMoveStatus").filter({ hasText: "Player 1 wins" }).waitFor();
    assert.equal(await page.locator(".replyPin").count(), 0);
    assert.equal(await check.isHidden(), true);
    await page.locator("#tryReturn").click();
    assert.equal(await page.locator("#markdown").inputValue(), trialDesign);
    await page.locator("#allExamples").click();
    await page.locator('[data-sample="orrery-ii-offline"]').click();
    assert.equal(await page.locator("#markdown").inputValue(), await design("orrery-ii-offline"));
    await page.locator("#tryDraft:visible:enabled").waitFor();
    await page.locator("#restoreDraft").click();
    assert.equal(await page.locator("#markdown").inputValue(), trialDesign);
    await page.locator("#markdown").fill(trialDesign + "\n");
    assert.equal(await page.locator("#presets [aria-current]").count(), 0);
    assert.equal(submissions.length, 0);
    await page.keyboard.press("Escape");

    // Hold a simulated, explicitly authorized review. Discard its reply
    // without changing the draft. No requests may leave this test server.
    const systemUrl = address + "/api/studio/system";
    const reviewUrl = address + "/api/studio/review";
    const localSystem = await (await page.request.get(systemUrl)).json();
    // Arriving from a sign-in tab refreshes the account and keeps the prose.
    // The local test returns a stub response to the subsequent explicit click.
    // A Windows file must match the CLI/API digest even though textarea.value uses LF.
    const newGame = (await design("orrery")).replaceAll("\r\n", "\n");
    const windowsGame = newGame.replaceAll("\n", "\r\n");
    const inspectUrl = address + "/api/studio/inspect";
    const inspecting = page.waitForRequest(
      (r) => r.url() === inspectUrl && r.postDataJSON().markdown.replaceAll("\r\n", "\n") === newGame,
    );
    await drop(page, windowsGame);
    assert.equal((await inspecting).postDataJSON().markdown, windowsGame);
    await page.getByRole("button", { name: "Connect to ChatGPT" }).click();
    await page.getByRole("button", { name: "Continue with ChatGPT" }).waitFor();
    assert.equal(await page.locator("#identity").evaluate((dialog) => dialog.open), true);
    assert.ok(await page.locator("#start").isHidden());
    assert.equal(submissions.length, 0);
    localSystem.chatgpt = { active: "test", accounts: [{ id: "test", label: "Test account" }] };
    await page.route(systemUrl, (route) => route.fulfill({ json: localSystem }));
    await page.evaluate(() => {
      const callback = new BroadcastChannel("selfplay-connected");
      callback.postMessage("connected");
      callback.close();
    });
    await page.locator("#pauseBuild").uncheck();
    const approve = page.getByRole("button", { name: "Build and preview", exact: true });
    await approve.waitFor();
    const positions = page.locator("#checkPositions");
    await positions.waitFor();
    assert.ok(await positions.isChecked());
    assert.match(await page.locator("#buildBudget").innerText(), /Up to 5 requests/);
    await positions.uncheck();
    assert.match(await page.locator("#buildBudget").innerText(), /Up to 2 requests/);
    await positions.check();
    assert.equal(submissions.length, 0);
    assert.equal(await page.locator("#markdown").inputValue(), newGame);
    const startUrl = address + "/api/studio";
    const builds = [];
    const intercept = (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      builds.push(route.request().postDataJSON());
      if (builds.length === 2) {
        localSystem.chatgpt = { active: null, accounts: [] };
        return route.fulfill({ status: 400, json: { detail: "Sign in again for this test." } });
      }
      return route.fulfill({ status: 409, json: { detail: "Test request held" } });
    };
    await page.route(startUrl, intercept);
    await approve.click();
    await page.locator("#composeError").filter({ hasText: "Test request held" }).waitFor();
    assert.equal(builds.length, 1);
    assert.equal(builds[0].markdown, windowsGame);
    assert.equal(builds[0].build_mode, "agent");
    assert.equal(builds[0].profile, "preview");
    assert.equal(builds[0].pause_after_build, undefined);
    assert.equal(builds[0].max_minutes, undefined);
    assert.equal(builds[0].use_chatgpt, true);
    assert.equal(builds[0].expected_connection, "test");
    const connected = localSystem.chatgpt;
    // A server-side expiry must restore the connection button in place,
    // with the exact written rules and the manual fallback still available.
    await approve.click();
    await page.locator("#composeError").filter({ hasText: "Sign in again for this test." }).waitFor();
    await page.getByRole("button", { name: "Connect to ChatGPT" }).waitFor();
    assert.equal(await page.locator("#accountLabel").textContent(), "ChatGPT");
    assert.equal(await page.locator("#markdown").inputValue(), newGame);
    assert.ok(await page.locator("#copyPrompt").isVisible());
    assert.ok(await page.locator("#start").isHidden());
    assert.equal(builds.length, 2);
    assert.deepEqual(builds[1], builds[0]);
    const saving = page.waitForEvent("download");
    await page.locator("#saveDraft").click();
    const savedDraft = await saving;
    assert.equal(await readFile(await savedDraft.path(), "utf8"), windowsGame);
    const changed = newGame + "A new rule.";
    const editing = page.waitForRequest(inspectUrl);
    await page.locator("#markdown").fill(changed);
    assert.equal((await editing).postDataJSON().markdown, changed);
    localSystem.chatgpt = connected;
    await page.unroute(startUrl, intercept);
    await page.keyboard.press("Escape");
    let releaseReview;
    const delayed = new Promise((resolve) => {
      releaseReview = resolve;
    });
    const plain = await design("lanterns");
    const localReview = await (
      await page.request.post(address + "/api/studio/inspect", {
        data: { markdown: plain },
        headers: { "X-Selfplay": "studio" },
      })
    ).json();
    const reviews = [];
    await page.route(reviewUrl, async (route) => {
      reviews.push(route.request().postDataJSON());
      await delayed;
      await route.fulfill({
        json: { digest: localReview.digest, source: "chatgpt", questions: [], summary: "Late review." },
      });
    });
    await page.reload();
    await page.locator("#peak").waitFor();
    await drop(page, plain);
    await page.locator("#ruleHint").click();
    const reviewButton = page.getByRole("button", { name: "Review with ChatGPT" });
    await reviewButton.click();
    assert.equal(reviews.length, 0);
    const sentReview = page.waitForRequest(reviewUrl);
    await page.getByRole("button", { name: "Use plan for review" }).click();
    await sentReview;
    await page.getByRole("button", { name: "Stop waiting", exact: true }).click();
    await page.keyboard.press("Escape");
    await page.locator("#copyPrompt:visible:enabled").waitFor();
    assert.ok(await page.locator("#addCode").isVisible());
    const received = page.waitForResponse(reviewUrl);
    releaseReview();
    await received;
    assert.equal(await page.locator("#markdown").inputValue(), plain);
    assert.equal(await page.locator("#ruleHintTitle").innerText(), "No obvious gaps found");
    assert.deepEqual(reviews, [{ markdown: plain, use_chatgpt: true, expected_connection: "test" }]);
    assert.equal(submissions.length, 0);
    await page.unroute(reviewUrl);
    // Undoing a detour through an example restores the completed review
    // and unfinished ruling without using the plan again.
    await page.route(reviewUrl, async (route) => {
      reviews.push(route.request().postDataJSON());
      await route.fulfill({
        json: {
          digest: localReview.digest,
          source: "chatgpt",
          summary: "Check who goes first.",
          questions: [
            {
              key: "chatgpt-1",
              topic: "First move",
              kind: "clarify",
              question: "Who moves first?",
              choices: [],
              evidence: [],
            },
          ],
        },
      });
    });
    await page.locator("#ruleHint").click();
    await reviewButton.click();
    await page.getByRole("button", { name: "Use plan for review" }).click();
    await page.locator("#ruleRuling").fill("Blue always starts.");
    await page.keyboard.press("Escape");
    await page.locator('[data-example="four-in-a-row"]').click();
    await page.locator("#tryDraft:visible:enabled").waitFor();
    await page.locator("#restoreDraft").click();
    await page.locator("#ruleHint").click();
    assert.equal(await page.locator("#ruleRuling").inputValue(), "Blue always starts.");
    assert.equal(await page.locator("#ruleSource").innerText(), "ChatGPT review");
    assert.equal(reviews.length, 2);
    assert.equal(submissions.length, 0);
    await page.keyboard.press("Escape");
    await page.unroute(systemUrl);
    await page.unroute(reviewUrl);
    await page.setViewportSize({ width: 1360, height: 800 });

    // A strict preference should survive a browser reload where a new
    // installation of Torch cannot see the previous GPU.
    const cpuOnly = {
      ...localSystem,
      devices: [{ id: "cpu", name: "CPU", backend: "CPU" }],
      gpu_hint: "No GPU here.",
    };
    cpuOnly.chatgpt = { active: null, accounts: [] };
    await page.reload();
    await page.locator("#peak").waitFor();
    await page.route(systemUrl, (route) => route.fulfill({ json: cpuOnly }));
    await page.getByRole("button", { name: "Compute settings" }).click();
    await page.locator("#device").selectOption("gpu");
    await page.locator("#searchDevice").selectOption("same");
    await page.getByRole("button", { name: "Apply settings" }).click();
    await page.reload();
    await page.locator("#deviceStatus.unavailable").waitFor();
    await page.locator("#peak").waitFor();
    await drop(page, text);
    await page.locator("#start").filter({ hasText: "Choose available devices" }).waitFor();
    assert.equal(submissions.length, 0);
    await page.locator("#start").click();
    assert.equal(await page.locator("#device").inputValue(), "gpu");
    assert.equal(await page.locator("#searchDevice").inputValue(), "same");
    assert.ok(await page.locator("#testDevices").isDisabled());
    assert.ok(await page.locator("#modelGuide").isHidden());
    assert.equal(await page.locator("#warmNext").isChecked(), false);
    await page.locator("#settingsPlan").selectOption("extended");
    assert.ok(await page.locator("#warmChoice").isHidden());
    await page.locator("#modelGuide summary").click();
    await page.locator("#device").selectOption("cpu");
    await page.locator("#guideRows").selectOption("9");
    await page.locator("#guideCols").selectOption("9");
    const largeTier = page.getByRole("button", { name: /^Large maximum,/ });
    await largeTier.focus();
    await page.keyboard.press("Enter");
    assert.equal(await page.locator("#maxTier").inputValue(), "Large");
    assert.equal(await largeTier.getAttribute("aria-pressed"), "true");
    assert.equal(await largeTier.locator(".sizeAmount").innerText(), "1.19 GiB");
    await page.locator("#guideRows").selectOption("19");
    assert.equal(await page.locator("#maxTier").inputValue(), "Large");
    await largeTier.click();
    assert.equal(await page.locator("#maxTier").inputValue(), "");
    await page.locator("#settingsPlan").selectOption("preview");
    assert.ok(await page.locator("#modelGuide").isHidden());
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    await page.unroute(systemUrl);
    await page.reload();
    await page.locator("#peak").waitFor();
    await page.getByRole("button", { name: "Compute settings" }).click();
    await page.getByLabel("Training device").selectOption("cpu");
    await page.getByRole("button", { name: "Apply settings" }).click();
    await page.reload();
    await page.getByRole("button", { name: "Compute settings" }).click();
    await page.getByRole("switch", { name: "Prepare next preview" }).check();
    await page.getByRole("button", { name: "Apply settings" }).click();
    await page.locator("#hardware").filter({ hasText: "CPU" }).waitFor();
    await page.locator("#peak").waitFor();
    const submitted = page.waitForResponse(
      (r) => r.url() === address + "/api/studio" && r.request().method() === "POST",
    );
    await drop(page, text);
    const created = await (await submitted).json();
    assert.equal(submissions.length, 1);
    assert.equal(submissions[0].use_chatgpt, false);
    assert.equal(submissions[0].warm_next, true);
    assert.equal(created.warm_next, true);
    assert.equal(created.device, "cpu");
    assert.equal(created.search_device, "cpu");
    await page
      .locator('#experiment[data-phase="completed"] #title')
      .filter({ hasText: "Lanterns" })
      .waitFor({ timeout: 60000 });
    const result = await page.request.get(address + "/api/studio/" + created.id + "/metrics");
    assert.ok(result.ok());
    const summary = await result.json();
    assert.equal(summary.training_games, 120);
    assert.equal(summary.training_steps, 80);
    assert.equal(summary.games, 32);
    assert.equal(await page.locator("#index").innerText(), summary.bushnell_index.toFixed(3));
    assert.match(await page.locator("#scoreBasis").innerText(), /Preview.*simulations.*Seed 7/);
    // Select a longer plan on a real preview, holding the new launch at the HTTP boundary.
    const longer = [];
    const holdLonger = (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      longer.push(route.request().postDataJSON());
      return route.fulfill({ status: 409, json: { detail: "Held longer run" } });
    };
    await page.route(startUrl, holdLonger);
    assert.match(await page.locator("#previewWork").innerText(), /120 self-play games.*80 updates/);
    await page.getByRole("button", { name: "Train longer", exact: true }).click();
    assert.equal(await page.locator("#longPlan").inputValue(), "120");
    assert.match(await page.locator("#longCompute").innerText(), /CPU/);
    await page.locator("#longPlan").selectOption("curriculum");
    assert.match(await page.locator("#longBudget").innerText(), /hours or days/);
    await page.locator("#longTraining .dialogFoot .dismiss").click();
    assert.deepEqual(longer, []);
    const size = page.viewportSize();
    await page.setViewportSize({ width: 360, height: 640 });
    await page.locator("#trainingTab").click();
    await page.locator("#trainLonger").click();
    await page.locator("#longPlan").selectOption("30");
    assert.match(await page.locator("#longStart").innerText(), /30-minute/);
    assert.ok(await page.locator("#longTraining").evaluate((el) => el.scrollWidth <= el.clientWidth));
    if (process.env.STUDIO_CHECKED_SHOTS)
      await page.screenshot({ path: join(process.env.STUDIO_CHECKED_SHOTS, "longer-360.png") });
    await page.locator("#longStart").click();
    await page.locator("#longError").filter({ hasText: "Held longer run" }).waitFor();
    assert.deepEqual(longer, [
      {
        profile: "extended",
        max_minutes: 30,
        seed: 7,
        device: "cpu",
        search_device: "same",
        markdown: text,
        compare_with: created.id,
      },
    ]);
    await page.keyboard.press("Escape");
    await page.setViewportSize(size);
    await page.locator("#resultsTab").click();
    await page.unroute(startUrl, holdLonger);
    await page.locator("#apiHelp").click();
    const example = page.getByLabel("API example");
    const snippet = page.getByLabel("Example code");
    assert.match(await snippet.innerText(), /Watch live/);
    await example.selectOption("compare");
    const recipe = await snippet.innerText();
    assert.ok(recipe.includes("compare_with=" + created.id));
    assert.ok(recipe.includes("/compare/" + created.id));
    assert.ok(recipe.includes("device=gpu&search_device=same&profile=preview"));
    assert.ok(recipe.includes("evaluation_games=32&seed=7"));
    assert.doesNotMatch(recipe, /Lanterns|use_chatgpt|expected_connection/);
    await example.selectOption("metrics");
    assert.ok((await snippet.innerText()).includes("/" + created.id + "/metrics"));
    await page.getByRole("button", { name: "cURL", exact: true }).click();
    assert.ok((await snippet.innerText()).includes(address + "/api/studio/" + created.id + "/metrics"));
    assert.doesNotMatch(await snippet.innerText(), /design\.md|Lanterns/);
    await page.keyboard.press("Escape");
    await page.locator("#scoreBasis").click();
    assert.match(await page.locator("#contents").innerText(), /Training seed/);
    await page.keyboard.press("Escape");
    assert.ok(
      (await page.locator("#decisiveRow").innerText()).includes(summary.decisive_from_start + " of 32"),
    );
    await page.getByRole("button", { name: /^Effective length\b/ }).click();
    const ruler = page.locator("#info .lengthStory");
    await ruler.waitFor();
    const explanation = await ruler.textContent();
    assert.ok(explanation.includes(summary.Mean_Effective_Game_Length.toFixed(2) + " effective turns"));
    assert.ok(explanation.includes(summary.decisive_from_start + " of 32 games"));
    await page.locator("#info .cutJump").click();
    const probe = page.locator("#cutProbe");
    await probe.waitFor();
    assert.equal(await probe.inputValue(), "0.85");
    await probe.press("ArrowRight");
    assert.equal(await probe.inputValue(), "0.86");
    assert.equal(await page.locator("#index").innerText(), summary.bushnell_index.toFixed(3));
    await page.getByRole("button", { name: "Reset to 0.85" }).click();
    assert.equal(await probe.inputValue(), "0.85");
    await page.keyboard.press("Escape");
    // A transient failure loading a saved report must not permanently collapse
    // the game list or replace the user's selection with a training sample.
    const games = address + "/api/studio/" + created.id + "/games";
    await page.locator('#sample option[value="g1"]').waitFor({ state: "attached" });
    // Inspect an actual terminal pattern from a custom game. The corner
    // colours alternate, so the four winning cells are not a straight line.
    const win = (await (await page.request.get(games)).json()).find((p) => p.winner != null);
    assert.ok(win);
    const showWin = async (target) => {
      const key = "g" + win.game;
      await target.locator('#sample option[value="' + key + '"]').waitFor({ state: "attached" });
      await target.locator("#play").waitFor();
      if ((await target.locator("#sample").inputValue()) !== key) {
        const ready = target.waitForResponse(games + "/" + win.game);
        await target.locator("#sample").selectOption(key);
        await ready;
        await target.locator("#play").waitFor();
      }
      await target.locator("#last").click();
      const announcement = target.locator("#viewer [role=status]").filter({ hasText: "Winning cells" });
      await announcement.waitFor({ state: "attached" });
      assert.match(await announcement.textContent(), /wins\. Winning cells [A-E][1-5](, [A-E][1-5]){3}\./);
    };
    await showWin(page);
    const fallback = await browser.newPage({
      viewport: { width: 320, height: 568 },
      isMobile: true,
      hasTouch: true,
      reducedMotion: "reduce",
    });
    fallback.on("pageerror", (e) => errors.push(e.message));
    fallback.setDefaultTimeout(10000);
    await fallback.route("**/studio-table.js", (route) => route.abort());
    await fallback.goto(address + "/#" + created.id);
    await showWin(fallback);
    assert.equal(await fallback.locator(".winningCell").count(), 4);
    await fallback.locator("#prev").tap();
    assert.equal(await fallback.locator(".winningCell").count(), 0);
    await fallback.close();
    await page.route(games, (route) => route.abort(), { times: 1 });
    await page.reload();
    await page.locator("#notice").waitFor();
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await page.locator("#play").waitFor();
    assert.equal(await page.locator('#sample option[value^="g"]').count(), summary.games);
    await page.route(games + "/3", (route) => route.abort(), { times: 1 });
    await page.locator("#sample").selectOption("g3");
    await page.locator("#waiting").waitFor();
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await page.locator("#play").waitFor();
    assert.equal(await page.locator("#sample").inputValue(), "g3");
    assert.equal(await page.locator("#title").innerText(), "Lanterns");
    const checkLines = async (target) => {
      await target.locator("#exploreLines").click();
      const depth = target.locator("#lineDepth");
      await depth.press("End");
      const lines = target.locator(".lineReading strong");
      assert.equal(await lines.innerText(), String(summary.distinct_lines));
      await depth.press("Home");
      assert.equal(await lines.innerText(), "1");
      const results = await target.locator(".lineOutcomes strong").allTextContents();
      assert.equal(
        results.reduce((total, n) => total + Number(n), 0),
        summary.games,
      );
      assert.match(await target.locator(".lineLegend").innerText(), /Game 03/);
      const played = await target.locator(".lineOption b").allTextContents();
      const tracked = target.locator(".lineOption[aria-current]");
      assert.match(await tracked.locator(".lineShare").innerText(), /%$/);
      assert.match(await tracked.getAttribute("aria-label"), /of \d+ visits/);
      assert.equal(
        played.reduce((total, n) => total + Number(n), 0),
        summary.games,
      );
      await target.locator(".lineOption[aria-current]").click();
      assert.equal(await depth.inputValue(), "1");
      await target.locator("#lineReplay").click();
      assert.equal(await target.locator("#sample").inputValue(), "g3");
      assert.equal(await target.locator("#seek").inputValue(), "1");
    };
    await checkLines(page);
    const startVariation = page.locator("#playPosition:visible, #playPositionSmall:visible");
    await startVariation.click();
    const hints = page.locator("#tryHints");
    let searches = 0;
    const countSearches = (request) => {
      if (request.url().endsWith("/games/3/try") && request.postDataJSON()?.agent) searches++;
    };
    page.on("request", countSearches);
    await hints.click();
    await page.locator(".tryHintPin.tryPick").waitFor({ timeout: 30000 });
    assert.match(await page.locator("#tryCount").innerText(), /^1 \/ /);
    assert.equal(await hints.getAttribute("aria-expanded"), "true");
    const previewPin = await page.locator(".tryHintPin.tryPick").innerText();
    assert.match(previewPin, /%$/);
    await hints.click();
    assert.equal(await page.locator(".tryHintPin").count(), 0);
    await hints.click();
    assert.equal(await page.locator(".tryHintPin.tryPick").innerText(), previewPin);
    // Switching between the rules and the saved model preserves the line
    // and never starts another search.
    await check.click();
    await page.locator("#tryCount").filter({ hasText: "replies checked" }).waitFor();
    assert.equal(await page.locator(".tryHintPin").count(), 0);
    assert.ok((await page.locator(".replyPin").count()) > 0);
    assert.equal(await hints.getAttribute("aria-expanded"), "false");
    await hints.click();
    assert.equal(await page.locator(".replyPin").count(), 0);
    assert.equal(await page.locator(".tryHintPin.tryPick").innerText(), previewPin);
    await page.locator("#tryAgent").click();
    await page.locator("#tryGuide").filter({ hasText: "visits" }).waitFor({ timeout: 30000 });
    assert.match(await page.locator("#tryCount").innerText(), /^2 \/ /);
    assert.equal(await page.locator(".tryHintPin").count(), 0);
    assert.equal(await hints.getAttribute("aria-expanded"), "false");
    assert.equal(searches, 1);
    page.off("request", countSearches);
    await page.locator("#tryReset").click();
    await page
      .locator("#tryCount")
      .filter({ hasText: /^1 \/ / })
      .waitFor();
    await page.locator("#tryReturn").click();
    assert.equal(await page.locator("#seek").inputValue(), "1");
    await page.locator("#download").click();
    assert.match(await page.locator('#contents a[download="design.md"]').innerText(), /Playable Markdown/);
    assert.match(await page.locator("#copyPosition").innerText(), /Game 3 · Move 1/);
    const reportMove = await page.locator("#seek").inputValue();
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#portableReport").click(),
    ]);
    assert.equal(download.suggestedFilename(), "lanterns-report.html");
    const savedReport = join(dir, "portable report.html");
    await download.saveAs(savedReport);
    const offline = await browser.newPage({ reducedMotion: "reduce" });
    offline.setDefaultTimeout(10000);
    const external = [];
    offline.on("pageerror", (e) => errors.push(e.message));
    offline.on("request", (r) => {
      if (!/^(?:file|blob|data):/.test(r.url())) external.push(r.url().slice(0, 100));
    });
    await offline.context().setOffline(true);
    await offline.goto(pathToFileURL(savedReport).href);
    await offline.locator("#play").waitFor();
    assert.equal(await offline.locator("#sample").inputValue(), "g3");
    assert.equal(await offline.locator("#seek").inputValue(), reportMove);
    assert.equal(await offline.locator("#title").innerText(), "Lanterns");
    await lesson(offline, "B4", "C4");
    assert.equal(await offline.locator("#sample option").count(), summary.games);
    assert.equal(await offline.locator("#index").textContent(), summary.bushnell_index.toFixed(3));
    await offline.locator("#offlinePrint").click();
    await offline.locator("#savePrint:not(:disabled)").waitFor();
    const print = offline.locator(".printPaper canvas");
    assert.deepEqual(await print.evaluate((el) => [el.width, el.height]), [1600, 2000]);
    assert.match(await print.getAttribute("aria-label"), /Lanterns.*Game 003.*Move 1/);
    const [image] = await Promise.all([
      offline.waitForEvent("download"),
      offline.locator("#savePrint").click(),
    ]);
    assert.equal(image.suggestedFilename(), "lanterns-game-003-move-01.png");
    // The animation must also work in the exported, disconnected viewer.
    // Decode the actual downloaded bytes through Chromium's native GIF codec.
    await offline.locator("#showGif").click();
    await offline.locator("#saveGif:enabled").waitFor();
    await offline.locator("#playGif").click();
    assert.equal(await offline.locator("#playGif").innerText(), "Play");
    const [loop] = await Promise.all([
      offline.waitForEvent("download"),
      offline.locator("#saveGif").click(),
    ]);
    assert.match(loop.suggestedFilename(), /^lanterns-game-003-moves-01-\d+\.gif$/);
    const bytes = await readFile(await loop.path());
    const frames = await offline.evaluate(async (data) => {
      const decoder = new ImageDecoder({
        data: Uint8Array.from(atob(data), (c) => c.charCodeAt(0)),
        type: "image/gif",
      });
      await decoder.tracks.ready;
      const count = decoder.tracks.selectedTrack.frameCount;
      const { image } = await decoder.decode({ frameIndex: count - 1 });
      const result = [count, image.displayWidth, image.displayHeight, image.duration];
      image.close();
      decoder.close();
      return result;
    }, bytes.toString("base64"));
    assert.deepEqual(frames, [
      Number(await offline.locator("#seek").getAttribute("max")) + 1,
      640,
      800,
      1600000,
    ]);
    await offline.locator("#showStill").click();
    await offline.locator("#savePrint:enabled").waitFor();
    await offline.keyboard.press("Escape");
    await offline.keyboard.press("h");
    const ending = offline.locator(".highlightMove").last();
    const endMove = await ending.getAttribute("data-move");
    await ending.press("Enter");
    assert.equal(await offline.locator("#seek").inputValue(), endMove);
    await offline.locator("#seek").fill("1");
    await checkLines(offline);
    await offline.locator("#decisiveRow").click();
    const cutJump = offline.locator(".cutReplay");
    await cutJump.waitFor();
    assert.match(await cutJump.getAttribute("aria-label"), /^Game 3, .* effective turns/);
    await offline.locator("#cutProbe").press("End");
    const target = Number((await cutJump.getAttribute("aria-label")).match(/Jump to move (\d+)/)[1]);
    await cutJump.click();
    assert.equal(await offline.locator("#seek").inputValue(), String(target));
    assert.equal(await offline.locator("#index").textContent(), summary.bushnell_index.toFixed(3));
    assert.equal(await offline.locator("#playPosition, #playPositionSmall").count(), 0);
    await offline.goto(pathToFileURL(savedReport).href + "#game/2/move/1");
    await offline.locator('#sample option[value="g2"]:checked').waitFor({ state: "attached" });
    assert.equal(await offline.locator("#seek").inputValue(), "1");
    await offline.locator("#last").click();
    assert.equal(
      await offline.locator("#seek").inputValue(),
      await offline.locator("#seek").getAttribute("max"),
    );
    await offline.locator("#compareGames").click();
    await offline.locator(".compareRow.isCurrent").waitFor();
    await offline.keyboard.press("Escape");
    await offline.locator("#trainingTab").click();
    await offline.locator("#lossChart").waitFor();
    assert.deepEqual(external, []);
    await offline.close();
    await page.keyboard.press("Escape");
    await page.locator("#viewDesign").click();
    await page.getByRole("button", { name: "Edit written rules" }).click();
    assert.equal(await page.locator("#markdown").inputValue(), (await design("lanterns")).trim());
    assert.equal(submissions.length, 1);
    await page.keyboard.press("Escape");
    // Add only stage annotations to two real saved preview recordings. A
    // short CPU preview has no scale changes of its own.
    const detailUrl = address + "/api/studio/" + created.id;
    const annotated = await (await page.request.get(detailUrl)).json();
    annotated.stages = ["Small", "Medium"].map((tier) => ({ tier, status: "completed" }));
    annotated.scales = [
      { tier: "Small", after_step: 0, channels: 64, blocks: 4 },
      { tier: "Medium", after_step: 40, channels: 128, blocks: 8 },
    ];
    annotated.loss_curve = annotated.losses.map((loss, i) => [i * 8 + 1, (i + 1) * 8, loss, loss, loss]);
    const saved = annotated.samples.filter((s) => s.stage === "Training");
    assert.ok(saved.length >= 2);
    for (const [i, tier] of ["Small", "Medium"].entries()) {
      Object.assign(saved[i], { tier, chunk: 1, source_iteration: 5, game_seed: 12347 });
    }
    const growth = localSystem.tiers.map((tier) => {
      const row = localSystem.tier_specs[tier];
      return {
        tier,
        channels: row.channels,
        blocks: row.residual_blocks,
        simulations: row.simulations,
        parameters: null, // Some older recordings have no input or output dimensions.
      };
    });
    const staged = {
      ...annotated,
      growth,
      curriculum: true,
      profile: "extended",
      tier: "Medium",
      custom_budget: true,
      max_minutes: 120,
      max_tier: "Medium",
      seed: 0,
      requested_device: "gpu",
    };
    await page.route(detailUrl, (route) => route.fulfill({ json: staged }));
    await page.reload();
    await page.locator("#play").waitFor();
    // Editing a completed run after reload should keep its training plan.
    // The local CPU preference takes precedence over a past GPU request.
    await page.locator("#viewDesign").click();
    await page.getByRole("button", { name: "Edit full file" }).click();
    await page.locator("#tryDraft:visible:enabled").waitFor();
    assert.equal(await page.locator("#composePlan").inputValue(), "extended");
    assert.match(await page.locator("#planInfo").innerText(), /120 min.*Medium.*32 evaluations/);
    await page.locator("#composeCompute").click();
    assert.equal(await page.locator("#device").inputValue(), "cpu");
    assert.equal(await page.locator("#runSeed").inputValue(), "0");
    assert.equal(await page.locator("#evalGames").inputValue(), "32");
    assert.equal(await page.locator("#maxTier").inputValue(), "Medium");
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    assert.equal(submissions.length, 1);
    await page.locator("#trainingTab").click();
    assert.match(await page.locator("#plot").getAttribute("aria-label"), /Medium after step 40/);
    await page.locator("#lossLegend button").last().press("Enter");
    assert.match(await page.locator("#lossProbe").getAttribute("aria-valuetext"), /^Medium · Steps 41–48/);
    await page.locator("#lossProbe").press("ArrowLeft");
    assert.match(await page.locator("#lossProbe").getAttribute("aria-valuetext"), /^Small · Steps 33–40/);
    const zoom = page.locator("#lossZoom");
    const lossAxis = await page.locator("#lossTicks").innerText();
    assert.match(await zoom.getAttribute("aria-label"), /^Zoom Small · 40 steps · 50%/);
    await page.locator("#lossProbe").press("Shift+Tab");
    assert.equal(await zoom.evaluate((el) => el === document.activeElement), true);
    await zoom.press("Enter");
    assert.match(await page.locator("#plot").getAttribute("aria-label"), /Small only/);
    assert.equal(await page.locator("#lossProbe").getAttribute("max"), "4");
    assert.equal(await page.locator("#lossTicks").innerText(), lossAxis);
    await page.locator("#lossLegend button").last().click();
    assert.match(await page.locator("#plot").getAttribute("aria-label"), /Medium only/);
    await page.locator("#lossProbe").press("ArrowLeft");
    assert.match(await page.locator("#lossProbe").getAttribute("aria-valuetext"), /^Medium · Steps 41–48/);
    await zoom.click();
    assert.equal(await page.locator("#lossProbe").getAttribute("min"), "0");
    assert.equal(await page.locator("#lossProbe").getAttribute("max"), "9");
    assert.match(await page.locator("#lossProbe").getAttribute("aria-valuetext"), /^Medium · Steps 41–48/);
    await page.locator("#exploreLearner").click();
    assert.equal(await page.locator(".growthTitle").textContent(), "Medium");
    assert.match(await page.locator(".growthReadout").innerText(), /Small → Medium after update 40/);
    assert.ok(await page.locator(".growthCount").isHidden());
    const selectedTier = page.locator('.growthStrip [aria-checked="true"]');
    await selectedTier.press("End");
    assert.equal(await page.locator(".growthTitle").textContent(), "XXLarge");
    assert.equal(await page.locator(".growthState").textContent(), "Above the limit");
    await selectedTier.press("ArrowLeft");
    assert.equal(await page.locator(".growthTitle").textContent(), "XLarge");
    await page.getByRole("button", { name: "Stack blocks" }).click();
    await page.getByRole("button", { name: "Separate blocks" }).click();
    await page.keyboard.press("Escape");
    assert.equal(await page.locator("#lossProbe").getAttribute("min"), "0");
    await page.locator("#lossGuide").click();
    assert.match(await page.locator("#contents").innerText(), /weighted by their number of updates/);
    await page.keyboard.press("Escape");
    const jump = page.getByRole("button", { name: "Play the first Medium self-play replay" });
    const replay = await jump.getAttribute("data-replay");
    await jump.press("Enter");
    await page.locator('#play[aria-label="Pause replay"]').waitFor();
    assert.equal(await page.locator("#sample").inputValue(), replay);
    await page.locator("#visits").click();
    assert.match(await page.locator("#contents").innerText(), /Training replay[\s\S]+12347/);
    await page.keyboard.press("Escape");
    await page.unroute(detailUrl);

    // Simulate a live-to-finished transition with real recorded frames.
    // Pinning a training replay must keep the position visible when the
    // complete evaluation index arrives, until the user chooses a game.
    let report = {
      ...annotated,
      status: "running",
      stage: "Training",
      metrics: null,
      sample: 2,
      samples: annotated.samples.slice(0, 2),
      evaluated: 0,
      training_games: 120,
      ended: null,
    };
    const briefUrl = address + "/api/studio?brief=true";
    await page.route(briefUrl, (route) => route.fulfill({ json: [report] }));
    await page.route(detailUrl, (route) => route.fulfill({ json: report }));
    // Serve one growing replay. A seek while the second response is in
    // flight must win, including in browsers that prefer reduced motion.
    const liveReplay = detailUrl + "/replay/2";
    const tape = await (await page.request.get(liveReplay)).json();
    assert.ok(tape.frames.length >= 4);
    let finishRequest;
    const proceed = new Promise((resolve) => (finishRequest = resolve));
    let firstRequest = true;
    await page.route(liveReplay, async (route) => {
      if (firstRequest) {
        firstRequest = false;
        return route.fulfill({ json: { ...tape, frames: tape.frames.slice(0, 3), done: false } });
      }
      await proceed;
      return route.fulfill({ json: tape });
    });
    await page.reload();
    const incoming = page.waitForRequest(liveReplay);
    await page.locator('#seek[max="2"]').waitFor();
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await incoming;
    await page.locator("#seek").fill("1");
    finishRequest();
    await page.locator(`#seek[max="${tape.frames.length - 1}"]`).waitFor();
    assert.equal(await page.locator("#seek").inputValue(), "1");
    assert.equal(await page.locator("#play").getAttribute("aria-label"), "Play replay");
    await page.unroute(liveReplay);
    // A prepared draft should become startable when the active run finishes,
    // even if the user closed the editor to follow the end of the run.
    await page.locator("#write").click();
    await page.locator("#markdown").fill(await design("four-in-a-row"));
    await page.locator("#start:disabled").filter({ hasText: "Another run is active" }).waitFor();
    await page.keyboard.press("Escape");
    const pinnedSample = page.waitForResponse(detailUrl + "/replay/1");
    await page.locator("#sample").selectOption("s1");
    await pinnedSample;
    await page.locator("#first").click();
    await page.locator("#next").click();
    const held = await page.locator("#seek").getAttribute("aria-valuetext");
    assert.match(held, /^Move 1 of/);
    await page.locator("#expand").click();
    await page.locator("#focusRun .focusTrace").waitFor();
    assert.match(await page.locator("#focusRun").innerText(), /Training/);
    report = annotated;
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await page.locator('#sample option[value="g1"]').waitFor({ state: "attached" });
    assert.equal(await page.locator("#sample").inputValue(), "s1");
    assert.equal(await page.locator("#seek").getAttribute("aria-valuetext"), held);
    await page.locator('#focusRun[data-phase="complete"]').click();
    assert.equal(await page.locator("#resultsTab").getAttribute("aria-pressed"), "true");
    assert.equal(await page.locator("#seek").getAttribute("aria-valuetext"), held);
    await page.unroute(briefUrl);
    await page.locator("#write").click();
    await page.locator("#start:enabled").waitFor();
    assert.equal(await page.locator("#markdown").inputValue(), await design("four-in-a-row"));
    await page.keyboard.press("Escape");
    await page.locator("#sample").selectOption("g2");
    await page.locator('#sample option[value="g2"]:checked').waitFor({ state: "attached" });

    // A failed implementation offers the original file and settings. It
    // does not need generated code or a second request to an account.
    report = {
      ...annotated,
      status: "failed",
      stage: "Implementation",
      can_resume: false,
      detail: "The implementation failed validation.",
      sample: 0,
      samples: [],
      metrics: null,
      method: "chatgpt",
      profile: "extended",
      custom_budget: true,
      max_minutes: 12,
      max_tier: "Medium",
      evaluation_games: 37,
      requested_device: "cpu",
      artifacts: ["design.md", "rules.js"],
    };
    await page.route(detailUrl + "/design.md", async (route) =>
      route.fulfill({ body: await design("lanterns") }),
    );
    await page.route(detailUrl + "/rules.js", (route) => {
      errors.push("Read failed implementation");
      return route.abort();
    });
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await page.getByRole("button", { name: "Edit this design" }).click();
    await page.locator("#ruleHint").waitFor();
    assert.equal(await page.locator("#markdown").inputValue(), await design("lanterns"));
    assert.equal(await page.locator("#composePlan").inputValue(), "extended");
    assert.ok(await page.locator("#planInfo").isHidden());
    assert.ok(await page.locator("#composeCompute").isHidden());
    assert.equal(submissions.length, 1);
    await page.keyboard.press("Escape");
    // A validated engine can survive a later training failure. Reopen it as
    // embedded rules while retaining the user's original budget for approval.
    const reuse = page.getByRole("button", { name: "Reuse validated rules" });
    assert.ok(await reuse.isHidden());
    report = {
      ...report,
      can_reuse_rules: true,
      detail: "Training was interrupted.",
      artifacts: [...report.artifacts, "game.md"],
    };
    const bundleUrl = detailUrl + "/game.md?reuse=true";
    await page.route(bundleUrl, (route) => route.fulfill({ body: text }));
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await reuse.click();
    await page.locator("#tryDraft:visible:enabled").waitFor();
    assert.equal(await page.locator("#markdown").inputValue(), text);
    assert.equal(await page.locator("#draftName").innerText(), "game.md");
    assert.match(await page.locator("#planInfo").innerText(), /12 min.*37/);
    assert.ok(await page.locator("#manual").isHidden());
    assert.equal(submissions.length, 1);
    await page.keyboard.press("Escape");
    await page.unroute(bundleUrl);
    await page.unroute(detailUrl);
    await page.unroute(detailUrl + "/design.md");
    await page.unroute(detailUrl + "/rules.js");

    // One damaged status file must leave the rest of the library usable.
    // The design and report files can still be recovered through Export.
    const broken = join(dir, "runs", ".studio", "c".repeat(32));
    await mkdir(broken);
    await writeFile(join(broken, "status.json"), '{"status":');
    await writeFile(join(broken, "design.md"), "# My saved draft");
    await page.reload();
    await page.locator("#play").waitFor();
    await page.locator("#library").click();
    await page.locator("#runs .runItem").filter({ hasText: "Unreadable run" }).click();
    await page.locator("#trainingTab").filter({ hasText: "Recovery" }).waitFor();
    assert.ok(await page.locator("#showSettings").isHidden());
    assert.ok(await page.locator("#stop").isHidden());
    assert.ok(await page.locator("#viewDesign").isVisible());
    await page.locator("#download").click();
    await page.locator('#contents a[download="design.md"]').waitFor();
    await page.keyboard.press("Escape");
    await page.locator("#library").click();
    await page.locator("#runs .runItem").filter({ hasText: "Lanterns" }).first().click();
    await page.locator("#play").waitFor();
    assert.equal(await page.locator("#index").innerText(), summary.bushnell_index.toFixed(3));
    // Start a real second offline game with a rotating board, then compare the
    // two CPU previews. The failed-draft flow above intentionally kept its plan.
    await page.getByRole("button", { name: "Compute settings" }).click();
    await page.locator("#settingsPlan").selectOption("preview");
    await page.locator("#device").selectOption("cpu");
    await page.getByRole("button", { name: "Apply settings" }).click();
    const submittedDial = page.waitForResponse(
      (r) => r.url() === address + "/api/studio" && r.request().method() === "POST",
    );
    // A replacement submitted from inside the editor must preserve the prior draft.
    const unsaved = "# Unfinished rules\n\nStart with one stone.";
    await page.locator("#write").click();
    await page.locator("#markdown").fill(unsaved);
    await page.locator("#ruleHint").waitFor();
    assert.deepEqual(
      await page.locator("#presets .shelf [data-example]:has(canvas)").evaluateAll(
        (buttons) => buttons.map((button) => button.dataset.example),
      ),
      ["four-in-a-row", "orrery-offline", "lanterns-offline", "go9x9", "canopy", "gobblet"],
    );
    await page.locator('[data-example="four-in-a-row"]').click();
    await page.locator('[data-example="orrery-offline"]').click();
    await page.getByRole("button", { name: "Jump to code" }).click();
    assert.equal(
      await page
        .locator("#markdown")
        .evaluate((e) => e.value.slice(e.selectionStart).startsWith("const spec")),
      true,
    );
    await page.getByRole("button", { name: "Edit written rules" }).click();
    await page.locator("#ruleHint").waitFor();
    assert.equal((await page.locator("#markdown").inputValue()).trim(), (await design("orrery")).trim());
    for (const text of [await design("orrery-offline"), await design("four-in-a-row"), unsaved]) {
      await page.locator("#restoreDraft").click();
      assert.equal(await page.locator("#markdown").inputValue(), text);
    }
    await drop(page, await design("orrery-offline"));
    await page.locator("#tryDraft:visible:enabled").waitFor();
    await page.locator("#start").click();
    const dial = await (await submittedDial).json();
    assert.equal(dial.device, "cpu");
    assert.equal(dial.profile, "preview");
    assert.equal(submissions.length, 2);
    await page
      .locator('#experiment[data-phase="completed"] #title')
      .filter({ hasText: "Orrery" })
      .waitFor({ timeout: 60000 });
    await page.locator("#write").click();
    assert.equal(await page.locator("#markdown").inputValue(), unsaved);
    assert.equal(await page.locator("#draftName").innerText(), "Design.md");
    await page.keyboard.press("Escape");
    const ledger = address + "/api/studio/" + dial.id + "/games";
    // A rotating ring can complete the opponent's spoke. Choose a winning
    // move by the mover with an actual preceding choice for the defender.
    let savedGame, line;
    for (const candidate of await (await page.request.get(ledger)).json()) {
      if (candidate.winner == null) continue;
      const game = await (await page.request.get(ledger + "/" + candidate.game)).json();
      const last = game.frames.at(-1),
        prior = game.frames.at(-2);
      if (last.outcome !== (last.player === 0 ? 1 : -1) || !(prior.distribution?.length >= 2)) continue;
      savedGame = game;
      line = candidate;
      break;
    }
    assert.ok(savedGame);
    const final = savedGame.frames.at(-1);
    assert.equal(final.board_layout, "rings");
    assert.equal(final.rotation.steps, 1);
    assert.ok(final.winning.length >= 3);
    const dialWin = async (target) => {
      const key = "g" + line.game;
      await target.locator('#sample option[value="' + key + '"]').waitFor({ state: "attached" });
      await target.locator("#play").waitFor();
      if ((await target.locator("#sample").inputValue()) !== key) {
        const ready = target.waitForResponse(ledger + "/" + line.game);
        await target.locator("#sample").selectOption(key);
        await ready;
        await target.locator("#play").waitFor();
      }
      await target.locator("#first").click();
      await target.locator("#next").click();
      await target.locator("#visits").click();
      const expand = target.locator(".choiceExpand");
      assert.equal(await expand.innerText(), "All 36 moves");
      const first = savedGame.frames[1];
      assert.ok(first.opening_draw >= 0 && first.opening_draw < 1);
      const sampled = first.distribution.filter(([, count]) => count > 0);
      if (sampled.length > 1) {
        const sampleAgain = target.locator(".drawAgain");
        const pointer = target.locator(".drawPointer");
        const at = () => pointer.evaluate((el) => parseFloat(el.style.left) / 100);
        assert.equal(await target.locator(".drawBand").count(), sampled.length);
        assert.ok(Math.abs((await at()) - first.opening_draw) < 1e-6);
        await sampleAgain.press("Enter");
        assert.match(await target.locator(".drawResult").innerText(), /Example draw/);
        assert.equal(await target.locator(".choiceMap .drawTarget").count(), 1);
        assert.equal(
          await target.locator(".choiceRow.wasPlayed").getAttribute("data-action"),
          String(first.action_id),
        );
        await target.locator(".drawReset").press("Enter");
        assert.ok(Math.abs((await at()) - first.opening_draw) < 1e-6);
        assert.equal(await target.locator(".choiceMap .drawTarget").count(), 0);
        assert.equal(await target.locator("#seek").inputValue(), "1");
      }
      await expand.click();
      const choices = target.locator(".allMoves .choiceRow");
      assert.equal(await choices.count(), 36);
      assert.equal(await target.locator(".allMoves .choicePin").count(), 36);
      assert.equal(await target.locator(".allMoves .wasPlayed.choiceRow").count(), 1);
      await choices.first().press("End");
      assert.ok(await choices.last().evaluate((el) => document.activeElement === el));
      await choices.last().press("Enter");
      assert.equal(await choices.last().getAttribute("aria-pressed"), "true");
      await target.keyboard.press("Escape");
      await target.locator("#last").click();
      const finalMove = await target.locator("#seek").inputValue();
      await target.locator("#moveText").click();
      await target.locator("#viewer[data-considering]").waitFor();
      assert.equal(Number(await target.locator("#seek").inputValue()), Number(finalMove) - 1);
      await target.locator("#viewer:not([data-considering])").waitFor();
      assert.equal(await target.locator("#seek").inputValue(), finalMove);
      assert.equal(await target.locator("#play").getAttribute("aria-label"), "Play replay");
      await target
        .locator("#viewer [role=status]")
        .filter({ hasText: "Winning cells" })
        .waitFor({ state: "attached" });
      assert.match(
        await target.locator("#moveText").innerText(),
        /(?:Outer|Middle|Inner) \d{1,2} → \d{1,2}/,
      );
    };
    await dialWin(page);
    const lastDefense = async (target) => {
      const cursor = await target.locator("#seek").inputValue();
      await target.locator("#highlights").click();
      const checked = target.waitForRequest(ledger + "/" + line.game + "/try");
      await target.locator(".checkDefense").click();
      assert.deepEqual((await checked).postDataJSON(), {
        move: Number(cursor) - 2,
        moves: [],
        agent: false,
        scan: true,
      });
      const recorded = target.locator("#tryRecorded");
      await recorded.waitFor();
      assert.equal(await recorded.getAttribute("data-move"), String(savedGame.frames.at(-2).action_id));
      assert.equal(await target.locator(".tryRecordedTarget").count(), 1);
      await recorded.click();
      await recorded.filter({ hasText: "Play winning reply" }).waitFor();
      assert.equal(await recorded.getAttribute("data-move"), String(final.action_id));
      await recorded.press("Enter");
      await target.locator("#tryMoveStatus").filter({ hasText: /wins/ }).waitFor();
      await target.locator("#tryReset").click();
      await target.locator("#tryCount").filter({ hasText: "replies checked" }).waitFor();
      await target.locator("#tryReturn").click();
      assert.equal(await target.locator("#seek").inputValue(), cursor);
    };
    await lastDefense(page);
    await page.locator("#library").click();
    await page
      .locator("#runs .runItem")
      .filter({ hasText: "Orrery" })
      .locator(".dialPrint canvas")
      .waitFor();
    await page.keyboard.press("Escape");
    const narrow = await browser.newPage({
      viewport: { width: 390, height: 844 },
      reducedMotion: "reduce",
    });
    narrow.setDefaultTimeout(10000);
    narrow.on("pageerror", (e) => errors.push(e.message));
    await narrow.route("**/studio-table.js", (route) => route.abort());
    await narrow.goto(address + "/#" + dial.id);
    await dialWin(narrow);
    await lastDefense(narrow);
    await lesson(narrow, "Inner 11", "Inner 12");
    const sockets = narrow.locator("#board.rings .cell");
    assert.equal(await sockets.count(), 36);
    assert.deepEqual(
      await sockets.evaluateAll((cells) => cells.map((c) => Number(c.dataset.n))),
      final.board.flat(),
    );
    assert.equal(await narrow.locator(".winningCell").count(), final.winning.length);
    assert.equal(await narrow.locator(".rings .marked").count(), 1);
    const centres = await sockets.evaluateAll((cells) =>
      [0, 3, 6, 9, 24].map((i) => {
        const box = cells[i].getBoundingClientRect();
        return [box.x + box.width / 2, box.y + box.height / 2];
      }),
    );
    assert.ok(centres[0][1] < centres[4][1] && centres[4][1] < centres[2][1]);
    assert.ok(centres[1][0] > centres[0][0] && centres[0][0] > centres[3][0]);
    await narrow.locator("#prev").click();
    assert.equal(await narrow.locator(".winningCell").count(), 0);
    // Opening history uses the saved first move in each training sample,
    // before rotation. Choosing a sample must return to the exact replay.
    const recorded = await narrow.request.get(address + "/api/studio/" + dial.id + "/openings");
    assert.ok(recorded.ok());
    const openings = await recorded.json();
    assert.ok(openings.length >= 2 && openings.every((r) => r.layout === "rings"));
    await narrow.locator("#trainingTab").click();
    await narrow.locator("#firstMoves").click();
    const firstOption = narrow.locator(".firstVotes button").first();
    await firstOption.click();
    assert.equal(await firstOption.getAttribute("aria-pressed"), "true");
    const recording = narrow.locator(".tapeChart input");
    await recording.press("End");
    const lastSample = openings.at(-1);
    assert.ok(
      (await narrow.locator(".firstPlayed").innerText()).includes(
        lastSample.visits + "/" + lastSample.total_visits,
      ),
    );
    await narrow.locator(".openingTape button.wide").click();
    await narrow.waitForFunction(
      (n) =>
        document.querySelector("#sample").value === "s" + n &&
        document.querySelector("#seek").value === "1",
      lastSample.sample,
    );
    assert.equal(await narrow.locator("#searchView").getAttribute("aria-pressed"), "true");
    await narrow.close();
    await page.locator("#compareGames").click();
    await page.locator(".compareSource").selectOption("pair");
    assert.equal(await page.locator(".compareRows .compareRow").count(), 2);
    assert.equal(await page.locator(".pairTable thead th").last().innerText(), "Lanterns");
    const options = page.locator(".outcomeChoice");
    assert.equal(await options.count(), 3);
    await options.nth(1).click();
    const outcomes = await page.locator(".outcomeAmount span").allTextContents();
    assert.equal(outcomes.length, 2);
    for (const text of outcomes) assert.match(text, /^\d+ of \d+$/);
    await options.nth(2).click();
    assert.equal(await options.nth(2).getAttribute("aria-pressed"), "true");
    assert.equal(
      await page.locator(".pairTable tbody tr").first().locator("td").first().innerText(),
      "Preview",
    );
    await page.getByLabel("Include historical games").check();
    assert.equal(await page.locator(".compareRows .compareRow").count(), 7);
    await page.locator('[data-measure="tension"]').click();
    assert.equal(await page.locator(".compareRows .compareRow.isPeer").count(), 1);
    assert.equal(await options.nth(2).getAttribute("aria-pressed"), "true");
    await page.locator(".compareSource").selectOption("local");
    assert.equal(await page.locator(".pairTable").count(), 0);
    assert.equal(await page.locator(".compareRows .compareRow").count(), 2);
    await page.locator(".comparedGame button").filter({ hasText: "Lanterns" }).click();
    await page.locator("#title").filter({ hasText: "Lanterns" }).waitFor();
    assert.equal(await page.locator("#index").innerText(), summary.bushnell_index.toFixed(3));
    // Re-evaluate the exact saved weights. The new job has its own seeds and
    // comparison, and the original games are still one click away.
    await page.locator("#retest").click();
    assert.equal(await page.locator("#retestGames").inputValue(), "32");
    assert.equal(await page.locator("#retestSeed").inputValue(), String(summary.seed));
    assert.equal(await page.locator("#retestDevice").inputValue(), "cpu");
    await page.locator("#retestSeed").fill(String(summary.seed + 193));
    await page.locator("#retestGuide").filter({ hasText: "reuses 31" }).waitFor();
    await page.locator("#retestReset").click();
    assert.equal(await page.locator("#retestSeed").inputValue(), String(summary.seed));
    await page.locator("#retestGames").fill("4");
    await page.locator("#retestSims").fill("8");
    await page.locator("#retestSeed").fill("0");
    // Model the list returning just before the worker publishes its final
    // status. The selected run's detail should unlock the comparison.
    await page.route(briefUrl, async (route) => {
      const response = await route.fetch();
      const rows = await response.json();
      for (const row of rows) {
        if (row.retest_of === created.id) row.status = "running";
      }
      return route.fulfill({ response, json: rows });
    });
    const posted = page.waitForResponse(address + "/api/studio/" + created.id + "/retest");
    await page.locator("#retestStart").click();
    const child = await posted;
    assert.equal(child.status(), 202);
    const rerun = await child.json();
    assert.equal(rerun.retest_of, created.id);
    assert.equal(rerun.training_seed, summary.seed);
    assert.equal(rerun.seed, 0);
    await page.waitForURL(address + "/#" + rerun.id);
    await page
      .locator('#experiment[data-phase="completed"] #planName')
      .filter({ hasText: "Re-evaluation" })
      .waitFor({ timeout: 30000 });
    const measured = await (
      await page.request.get(address + "/api/studio/" + rerun.id + "/metrics")
    ).json();
    assert.equal(measured.games, 4);
    assert.equal(measured.mcts_simulations, 8);
    assert.equal(measured.training_steps, summary.training_steps);
    // The exported comparison keeps the recorded position behind it.
    await page.goto(address + "/#" + rerun.id + "/game/3/move/0");
    await page.waitForFunction(
      () =>
        document.querySelector("#sample").value === "g3" &&
        document.querySelector("#seek").value === "0" &&
        Number(document.querySelector("#seek").max) > 0,
    );
    await page.locator("#compareGames").click();
    assert.equal(await page.locator(".compareSource").inputValue(), "pair");
    assert.equal(await page.getByLabel("Other run").inputValue(), created.id);
    assert.equal(
      await page
        .locator(".pairTable tbody tr")
        .filter({ hasText: "Evaluation seed" })
        .locator("td")
        .first()
        .innerText(),
      "0",
    );
    await page.locator(".pairModel").filter({ hasText: "same saved model" }).waitFor();
    const [pairExport] = await Promise.all([
      page.waitForEvent("download"),
      page.getByText("Save comparison", { exact: true }).click(),
    ]);
    const pairPath = join(dir, "comparison.html");
    await pairExport.saveAs(pairPath);
    const pairViewer = await browser.newPage({ reducedMotion: "reduce" });
    pairViewer.setDefaultTimeout(10000);
    pairViewer.on("pageerror", (e) => errors.push(e.message));
    const attempted = [];
    pairViewer.on("request", (r) => {
      if (!/^(?:file|blob|data):/.test(r.url())) attempted.push(r.url().slice(0, 100));
    });
    await pairViewer.context().setOffline(true);
    await pairViewer.setViewportSize({ width: 320, height: 680 });
    await pairViewer.goto(pathToFileURL(pairPath).href);
    await pairViewer.locator(".pairDynamics").waitFor();
    assert.equal(await pairViewer.locator(".ruleReplay").count(), 0);
    assert.equal(await pairViewer.locator(".pairActions").count(), 0);
    assert.equal(await pairViewer.locator(".compareSource").inputValue(), "pair");
    await pairViewer.locator(".pairModel").filter({ hasText: "summary" }).waitFor();
    assert.match(await pairViewer.locator(".pairModel").innerText(), /same saved model/);
    async function checkTurns(view, first, second) {
      await view.locator(".pairLengths summary").click();
      const slider = view.getByRole("slider", { name: "Minimum number of turns" });
      await slider.waitFor({ state: "attached" });
      assert.equal(await slider.inputValue(), "1");
      const mode = view.getByLabel("Length measure");
      await mode.selectOption("played");
      assert.deepEqual(await view.locator(".turnValues small").allTextContents(), [
        first + " of " + first,
        second + " of " + second,
      ]);
      await slider.press("End");
      const maximum = await slider.getAttribute("max");
      assert.equal(await slider.inputValue(), maximum);
      assert.ok((await slider.getAttribute("aria-valuetext")).includes("At least " + maximum + " turn"));
      assert.ok((await view.locator(".turnValues small").allTextContents()).some((t) => parseInt(t) > 0));
      await slider.press("Home");
      assert.equal(await slider.inputValue(), "1");
      assert.ok(await view.locator(".turnMarks").evaluate((el) => el.scrollWidth <= el.clientWidth + 26));
    }
    await checkTurns(pairViewer, measured.games, summary.games);
    assert.equal(await pairViewer.evaluate(() => document.documentElement.scrollWidth), 320);
    await pairViewer.keyboard.press("Escape");
    assert.equal(await pairViewer.locator("#sample option").count(), measured.games);
    assert.equal(await pairViewer.locator("#sample").inputValue(), "g3");
    assert.equal(await pairViewer.locator("#seek").inputValue(), "0");
    await pairViewer.close();
    assert.deepEqual(attempted, []);
    const linked = await browser.newPage({ reducedMotion: "reduce" });
    linked.setDefaultTimeout(10000);
    linked.on("pageerror", (e) => errors.push(e.message));
    await linked.goto(address + "/#" + created.id + "/compare/" + rerun.id);
    await linked.locator(".pairDynamics").waitFor();
    assert.equal(await linked.getByLabel("Other run").inputValue(), rerun.id);
    await checkTurns(linked, summary.games, measured.games);
    assert.match(await linked.locator(".pairModel").innerText(), /same saved model/);
    await linked.getByLabel("Other run").selectOption(dial.id);
    await linked.keyboard.press("Escape");
    await linked.locator("#compareGames").click();
    assert.equal(await linked.getByLabel("Other run").inputValue(), dial.id);
    assert.equal(await linked.locator(".compareSource").inputValue(), "pair");
    assert.equal(await linked.locator(".pairModel").count(), 0);
    await linked.close();
    await page.locator(".pairMatch").click();
    await page.unroute(briefUrl);
    assert.equal(await page.locator("#retestGames").inputValue(), String(summary.games));
    assert.equal(await page.locator("#retestSims").inputValue(), String(summary.mcts_simulations));
    assert.equal(await page.locator("#retestSeed").inputValue(), String(summary.seed));
    assert.ok(await page.locator("#matchSettings").isVisible());
    await page.locator("#retestReset").click();
    assert.ok(await page.locator("#matchSettings").isHidden());
    assert.equal(await page.locator("#retestSeed").inputValue(), "0");
    await page.keyboard.press("Escape");
    await page.locator("#trainingTab").click();
    assert.equal(await page.locator("#trainingTab").innerText(), "Evaluation");
    assert.ok(await page.locator("#trainLonger").isHidden());
    await page.locator("#sourceRun").click();
    await page.waitForURL(address + "/#" + created.id);
    await page.locator("#planName").filter({ hasText: "Preview" }).waitFor();
    assert.equal(await page.locator("#index").innerText(), summary.bushnell_index.toFixed(3));
    // The second rule trains a fresh model. The link survives a reload,
    // a temporary example, and Undo. Only direct re-evaluations share weights.
    await page.goto(address + "/#" + dial.id + "/game/1/move/3");
    await page.locator("#title").filter({ hasText: "Orrery" }).waitFor();
    await page.waitForFunction(
      () =>
        document.querySelector("#sample").value === "g1" && document.querySelector("#seek").value === "3",
    );
    await page.locator("#changeDesign").click();
    const peerLink = page.locator("#keepComparison");
    await peerLink.waitFor();
    assert.ok(await peerLink.isChecked());
    assert.equal(await page.locator("#compareTitle").textContent(), dial.title);
    await page.locator("#allExamples").click();
    await page.locator('[data-sample="orrery-ii-offline"]').click();
    assert.equal(await page.locator("#markdown").inputValue(), await design("orrery-ii-offline"));
    assert.ok(await peerLink.isChecked());
    await page.locator("#tryLine:visible:enabled").click();
    await page.locator("#tryGuide").filter({ hasText: "Same board." }).waitFor();
    assert.match(await page.locator("#tryHeading").innerText(), /game 1.*move 3/i);
    assert.ok(await page.locator("#tryModel").isHidden());
    await page.locator("#tryUndo").click();
    await page.locator("#tryCount").filter({ hasText: "2 /" }).waitFor();
    await page.locator("#tryReturn").click();
    // Importing a local edit into the revision keeps its original position.
    await drop(page, await design("orrery-offline"));
    await page.locator("#tryLine:visible:enabled").waitFor();
    assert.ok(await peerLink.isChecked());
    assert.match(await page.locator("#tryLine").innerText(), /game 1.*move 3/i);
    await peerLink.uncheck();
    await drop(page, await design("orrery-ii-offline"));
    await page.locator("#tryLine:visible:enabled").waitFor();
    assert.ok(!(await peerLink.isChecked()));
    await page.locator('[data-example="four-in-a-row"]').click();
    assert.ok(await page.locator("#compareDraft").isHidden());
    await page.locator("#restoreDraft").click();
    await peerLink.waitFor();
    assert.ok(!(await peerLink.isChecked()));
    await peerLink.check();
    await page.locator("#tryDraft:visible:enabled").waitFor();
    const revised = page.waitForResponse(
      (r) => r.url() === address + "/api/studio" && r.request().method() === "POST",
    );
    await page.locator("#start").click();
    const submittedChange = await revised;
    assert.equal(submittedChange.status(), 202);
    const changedRun = await submittedChange.json();
    assert.equal(changedRun.compare_with, dial.id);
    assert.equal(changedRun.retest_of, undefined);
    assert.equal(changedRun.seed, dial.seed);
    assert.equal(changedRun.profile, dial.profile);
    assert.equal(changedRun.device, "cpu");
    await page.waitForURL(address + "/#" + changedRun.id);
    await page
      .locator('#experiment[data-phase="completed"] #compareOriginal')
      .filter({ hasText: "Compare with Orrery" })
      .waitFor({ timeout: 60000 });
    await page.reload();
    await page.locator("#compareGames").click();
    await page.locator(".pairDynamics").waitFor();
    assert.equal(await page.getByLabel("Other run").inputValue(), dial.id);
    assert.equal(await page.locator(".pairModel").count(), 0);
    await checkTurns(page, dial.evaluation_games, dial.evaluation_games);
    await checkRuleReplay(page, dial, changedRun, dir);
    await page.keyboard.press("Escape");
    await page.locator("#compareOriginal").click();
    await page.locator(".pairDynamics").waitFor();
    assert.match(
      await page.locator(".pairOverview").innerText(),
      /Both indices use Go 9×9 XL as 1\.000/,
    );
    assert.equal(await page.getByLabel("Other run").inputValue(), dial.id);
    await page.keyboard.press("Escape");
    await page.locator("#changeDesign").filter({ hasText: "Edit again" }).click();
    await peerLink.waitFor();
    assert.ok(await peerLink.isChecked());
    assert.equal(await page.locator("#compareTitle").textContent(), changedRun.title);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("confirmed rules stay visible during a prose revision", { timeout: 60000 }, async (t) => {
  const { address } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion: "reduce" });
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (!r.url().startsWith(address + "/") || (r.method() === "POST" && !r.url().endsWith("/inspect")))
      errors.push(r.url());
  });
  await page.goto(address);
  await page.locator("#peak").waitFor();
  const text = [
    "# Five",
    "Play on a 6 x 6 board. Five in a row wins.",
    "Decide before each game who will move first. ".repeat(100),
    "## Confirmed rules",
    "- **Winning line** — Four in a row wins.",
    "- First move: Blue.",
  ].join("\n");
  await drop(page, text);
  const jump = page.locator("#rulingJump");
  const area = page.locator("#markdown");
  await jump.waitFor();
  assert.match(await jump.innerText(), /2 confirmed rules/);
  for (const width of [320, 1280]) {
    await page.setViewportSize({ width, height: 726 });
    await area.evaluate((e) => e.setSelectionRange(0, 0));
    for (const line of text.split("\n").slice(-2)) {
      await jump.click();
      assert.equal(await area.evaluate((e) => e.value.slice(e.selectionStart, e.selectionEnd)), line);
      assert.ok(await area.evaluate((e) => e.scrollTop > 0 && e === document.activeElement));
    }
    assert.ok(await jump.evaluate((e) => e.scrollWidth <= e.clientWidth + 1));
  }
  assert.equal(await area.inputValue(), text);
  await area.fill(text.split("## Confirmed rules")[0]);
  await page.locator("#composeBody:not([aria-busy])").waitFor();
  assert.ok(await jump.isHidden());
  assert.deepEqual(errors, []);
});

test(
  "a checked build waits for its own training click and keeps the local game after sign-out",
  { timeout: 60000 },
  async (t) => {
    const { address, dir } = await listen(t);
    const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
    t.after(() => browser.close());
    const page = await browser.newPage({ viewport: { width: 1310, height: 800 }, reducedMotion: "reduce" });
    page.setDefaultTimeout(7500);
    const api = address + "/api/studio",
      id = "c".repeat(32);
    const system = await (await page.request.get(api + "/system")).json();
    assert.equal(system.pause_after_build, true);
    const errors = [],
      sent = [],
      starts = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (!r.url().startsWith(address + "/")) errors.push(r.url());
    });
    const sha = (x) => createHash("sha256").update(x).digest("hex");
    const [prose, code] = (await design("orrery-ii-offline"))
      .replaceAll("\r\n", "\n")
      .split("\x60\x60\x60selfplay-js\n");
    const source = code.split("\x60\x60\x60")[0];
    const title = prose.split("\n")[0].slice(2);
    const path = join(dir, "runs", ".studio", id);
    const systemUrl = api + "/system";
    // A local fixture substitutes for the plan. The ready manifest and both
    // on-board tests go through the real HTTP and QuickJS handlers.
    await page.route(systemUrl, (route) =>
      route.fulfill({
        json: { ...system, chatgpt: { active: "test", accounts: [{ id: "test", label: "Test account" }] } },
      }),
    );
    const row = {
      id,
      title,
      created: Date.now() / 1000,
      losses: [],
      stage: "Playtest",
      status: "ready",
      profile: "preview",
      game: "designed",
      sample: 0,
      device: "cpu",
      search_device: "cpu",
      method: "chatgpt",
      digest: sha(prose),
      rules_sha256: sha(source),
      pause_after_build: true,
      playtest_moves: [],
      validation_lengths: [9, 10],
      opening: 3,
      max_moves: 36,
      training_steps: 0,
      training_games: 120,
      evaluation_games: 32,
      detail: "Ready to try",
    };
    await page.route(api, async (route) => {
      const data = route.request().postDataJSON();
      sent.push(data);
      await mkdir(path, { recursive: true });
      await writeFile(join(path, "design.md"), prose);
      await writeFile(join(path, "rules.js"), source);
      await writeFile(join(path, "status.json"), JSON.stringify(row));
      await route.fulfill({ status: 202, json: row });
    });
    await page.route(api + "/" + id + "/train", (route) => {
      starts.push(route.request().postDataJSON());
      return route.fulfill({ status: 409, json: { detail: "Keep this playtest open." } });
    });
    await page.goto(address);
    await page.locator("#peak").waitFor();
    await page.locator("#write").click();
    await page.locator("#implementation").filter({ hasText: "Start with the rules" }).waitFor();
    assert.ok(await page.locator("#start").isHidden());
    assert.ok(await page.locator("#composePlan").isHidden());
    await page.keyboard.press("Escape");
    // A previous, longer draft must not silently set the cost of a new build.
    await page.locator("#deviceStatus").click();
    await page.locator("#settingsPlan").selectOption("extended");
    await page.locator("#minutes").fill("45");
    await page.getByRole("button", { name: "Apply settings" }).click();
    await drop(page, prose);
    await page.locator("#pauseBuild").waitFor();
    assert.ok(await page.locator("#pauseBuild").isChecked());
    assert.ok(await page.locator("#composePlan").isHidden());
    assert.ok(await page.locator("#composeCompute").isHidden());
    if (process.env.STUDIO_CHECKED_SHOTS)
      await page.screenshot({ path: join(process.env.STUDIO_CHECKED_SHOTS, "before-build.png") });
    await page.getByRole("button", { name: "Build and playtest", exact: true }).click();
    await page.locator("#checkBoard:visible").waitFor();
    assert.equal(sent.length, 1);
    assert.equal(sent[0].pause_after_build, true);
    assert.equal(sent[0].profile, "preview");
    assert.equal(sent[0].max_minutes, undefined);
    assert.equal(await page.locator("#planName").textContent(), "");
    assert.equal(sent[0].markdown, prose);
    assert.equal(sent[0].expected_connection, "test");
    assert.equal(sent[0].build_mode, "agent");
    assert.equal(sent[0].playtest_moves, undefined);
    assert.match(await page.locator("#checkTitle").innerText(), /first turn/i);
    assert.deepEqual(starts, []);
    await page.unroute(systemUrl);
    // A saved line can be replayed after relaunch without account credentials.
    row.playtest_moves = [31, 9, 7, 34, 9, 7, 34, 20, 22];
    await writeFile(join(path, "status.json"), JSON.stringify(row));
    const replayUrl = api + "/" + id + "/try";
    let release;
    const pending = new Promise((resolve) => (release = resolve));
    await page.route(
      replayUrl,
      async (route) => {
        assert.deepEqual(route.request().postDataJSON().moves, row.playtest_moves);
        await pending;
        await route.fulfill({ status: 409, json: { detail: "The rules worker is busy." } });
      },
      { times: 1 },
    );
    await page.reload();
    await page.locator("#checkTitle").filter({ hasText: "Replaying" }).waitFor();
    assert.ok(await page.locator("#checkStart").isDisabled());
    release();
    await page.locator("#checkRetry").click();
    await page.locator("#checkBoard:visible").waitFor();
    assert.match(await page.locator("#checkBudget").innerText(), /CPU/);
    assert.ok(await page.locator("#hardware").isHidden());
    assert.ok(await page.locator("#checkRetry").isHidden());
    assert.match(await page.locator("#checkDifference").innerText(), /27 legal moves/);
    assert.match(await page.locator("#checkPosition").textContent(), /Move 9/);
    for (const [width, height] of [
      [1440, 900],
      [900, 736],
      [768, 820],
      [390, 844],
      [320, 593],
    ]) {
      await page.setViewportSize({ width, height });
      await page.evaluate(() => document.fonts.ready);
      assert.ok(
        await page.locator("#checkBoard canvas").evaluate((el) => {
          const r = el.getBoundingClientRect();
          return (
            el.width > 0 && r.width >= 140 && r.height >= 110 && r.left >= 0 && r.right <= innerWidth + 1
          );
        }),
        String(width),
      );
      assert.deepEqual(
        await page
          .locator("#checkBuild")
          .evaluate((el) =>
            [...el.querySelectorAll("button,h2,p")]
              .filter((n) => n.scrollWidth > n.clientWidth + 1)
              .map((n) => n.id),
          ),
        [],
      );
      if (process.env.STUDIO_CHECKED_SHOTS) {
        await page.screenshot({
          path: join(process.env.STUDIO_CHECKED_SHOTS, "board-" + width + ".png"),
          fullPage: true,
        });
      }
    }
    await page.locator("#checkBoard").click();
    await page.locator("#tryRules[open] #tryCount").filter({ hasText: "9 / 36" }).waitFor();
    assert.ok(await page.locator("#tryModel").isHidden());
    await page.locator("#tryUndo").click();
    await page.locator("#tryCount").filter({ hasText: "8 / 36" }).waitFor();
    await page.locator("#tryReturn").click();
    assert.deepEqual(starts, []);
    assert.equal(await page.locator("#checkStart").innerText(), "Start preview");
    await page.locator("#checkStart").click();
    await page.locator("#checkError").filter({ hasText: "Keep this playtest" }).waitFor();
    assert.deepEqual(starts, [{}]);
    await page.locator("#checkPlan").selectOption("30");
    assert.match(await page.locator("#checkBudget").innerText(), /500 evaluation games/);
    await page.getByRole("button", { name: "Start 30-minute run" }).click();
    await page.locator("#checkError").filter({ hasText: "Keep this playtest" }).waitFor();
    assert.equal(await page.locator("#checkPlan").inputValue(), "30");
    assert.deepEqual(starts, [{}, { profile: "extended", max_minutes: 30 }]);
    assert.equal(sent.length, 1);

    // Reopen a prose build with no comparison and no in-memory game. A new
    // implementation should still pause on precisely the stored moves.
    await page.route(systemUrl, (route) =>
      route.fulfill({
        json: { ...system, chatgpt: { active: "test", accounts: [{ id: "test", label: "Test account" }] } },
      }),
    );
    await page.reload();
    await page.locator("#checkBoard:visible").waitFor();
    await page.locator("#checkEdit").click();
    await page
      .locator("#composer[open] #markdown")
      .fill(prose + "\n\nIn the new version, require two complete spokes.");
    await page.locator("#pauseBuild").waitFor();
    assert.equal(await page.locator("#pauseBuild").isChecked(), true);
    assert.ok(await page.locator("#compareDraft").isHidden());
    await page.getByRole("button", { name: "Build and playtest", exact: true }).click();
    await page.locator("#composer[open]").waitFor({ state: "hidden" });
    assert.equal(sent.length, 2);
    assert.equal(sent[1].compare_with, undefined);
    assert.deepEqual(sent[1].playtest_moves, row.playtest_moves);
    assert.equal(sent[1].pause_after_build, true);

    // Play a different line and carry it into the editor. The original
    // implementation remains the only source of legal moves until submission.
    await page.locator("#checkPlay").click();
    await page.locator("#tryUndo").click();
    await page.locator("#tryCount").filter({ hasText: "8 / 36" }).waitFor();
    const next = page.locator("#tryBoard button[data-action]:not([data-action='22'])").first();
    const variation = row.playtest_moves
      .slice(0, -1)
      .concat(Number(await next.getAttribute("data-action")));
    await next.click();
    await page.locator("#tryCount").filter({ hasText: "9 / 36" }).waitFor();
    const edit = page.locator("#tryRevise");
    assert.equal(await edit.innerText(), "Edit and retest");
    if (process.env.STUDIO_CHECKED_SHOTS) {
      await page.screenshot({ path: join(process.env.STUDIO_CHECKED_SHOTS, "board-variation.png") });
    }
    await edit.click();
    await page.locator("#composer[open] #markdown").fill(prose + "\n\nCheck the new variation.");
    await page.locator("#pauseBuild").waitFor();
    assert.equal(await page.locator("#pauseBuild").isChecked(), true);
    await page.getByRole("button", { name: "Build and playtest", exact: true }).click();
    await page.locator("#composer[open]").waitFor({ state: "hidden" });
    assert.equal(sent.length, 3);
    assert.deepEqual(sent[2].playtest_moves, variation);
    assert.equal(sent[2].compare_with, undefined);
    assert.deepEqual(starts, [{}, { profile: "extended", max_minutes: 30 }]);

    // An open local playtest cannot keep offering moves after its rules change.
    await page.locator("#checkBoard").click();
    await page.locator("#tryRules[open] #tryCount").filter({ hasText: "9 / 36" }).waitFor();
    await writeFile(join(path, "rules.js"), source + "\n// different build\n");
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    await page.locator("#tryRules[open]").waitFor({ state: "hidden" });
    await page.locator("#checkTitle").filter({ hasText: "Check the saved rules" }).waitFor();
    assert.ok(await page.locator("#checkStart").isDisabled());
    assert.ok(await page.locator("#checkPlay").isDisabled());
    assert.ok(await page.locator("#checkBoard").isHidden());
    assert.deepEqual(errors, []);
  },
);

test("Local engine check and Preview need no AI service", { timeout: 60000 }, async (t) => {
  const { address } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/*", (route) => {
    if (new URL(route.request().url()).origin === address) return route.continue();
    errors.push(route.request().url());
    return route.abort();
  });
  await page.goto(address);
  await page.locator("#peak").waitFor();
  await page.locator("#write").click();
  await page.locator("#markdown").fill(await design("lanterns-offline"));
  await page.locator("#validateDraft").click();
  await page.locator("#draftFit").filter({ hasText: "Local timing without AI" }).waitFor();
  assert.match(await page.locator("#draftFit").innerText(), /sampled positions/);
  const response = await page.request.post(address + "/api/studio", {
    headers: { "X-Selfplay": "studio" },
    data: { markdown: await design("lanterns-offline"), device: "cpu", profile: "preview" },
  });
  assert.equal(response.status(), 202);
  const { id } = await response.json();
  await page.goto(address + "/#" + id);
  await page.reload();
  await page.locator("#previewEngine").waitFor({ timeout: 35000 });
  for (const width of [1280, 360]) {
    await page.setViewportSize({ width, height: 800 });
    await page.locator("#previewEngine").click();
    assert.equal(await page.locator("#infoTitle").innerText(), "Local engine check");
    assert.match(await page.locator("#contents").innerText(), /Standard encoding[\s\S]*With position cache/);
    assert.match(await page.locator("#contents").innerText(), /First check at each size[\s\S]*self-play games/);
    assert.ok(await page.locator("#info").evaluate((el) => el.scrollWidth <= el.clientWidth));
    if (process.env.STUDIO_CHECKED_SHOTS)
      await page.screenshot({ path: join(process.env.STUDIO_CHECKED_SHOTS, "engine-" + width + ".png") });
    await page.locator("#info .dismiss").click();
    assert.ok(await page.locator("#previewNext").evaluate((el) => el.scrollWidth <= el.clientWidth));
    await page.locator("#trainLonger").click();
    await page.locator("#longPlan").selectOption("curriculum");
    assert.match(await page.locator("#longBudget").innerText(), /first \w+ check after about \d+ self-play games/);
    assert.ok(await page.locator("#longTraining").evaluate((el) => el.scrollWidth <= el.clientWidth));
    await page.locator("#longPlan").selectOption("30");
    assert.doesNotMatch(await page.locator("#longBudget").innerText(), /first \w+ check/);
    await page.locator("#longTraining .dialogFoot .dismiss").click();
  }
  assert.deepEqual(errors, []);
});

test("Public pieces, stacks and chess work in Try the rules and custom replay", async (t) => {
  const { address, dir } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion: "reduce" });
  page.setDefaultTimeout(9000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const shot = async (name) => {
    if (process.env.STUDIO_CHECKED_SHOTS)
      await page.screenshot({ path: join(process.env.STUDIO_CHECKED_SHOTS, name + ".png") });
  };
  const sample = async (name) => {
    await page.locator("#allExamples").click();
    await page.locator('[data-sample="' + name + '"]').click();
    await page.locator("#tryDraft:visible:enabled").waitFor();
  };
  const play = async (sequence) => {
    for (const [i, id] of sequence.entries()) {
      await page.locator('#tryBoard [data-action="' + id + '"]').click();
      await page
        .locator("#tryCount")
        .filter({ hasText: i + 1 + " / " })
        .waitFor();
    }
  };
  await page.goto(address);
  await page.locator("#peak").waitFor();
  await page.locator("#write").click();
  await page.locator("#markdown").fill("# Test\nBoth players choose simultaneously.");
  await page.getByText("Unsupported as written").waitFor();
  assert.equal(await page.locator("#start").textContent(), "Review questions");
  await page.locator("#markdown").fill("# Pairs\nPlace two stones per turn.");
  await page.getByText("Several choices per turn").waitFor();
  await sample("chess");
  await page.locator("#tryDraft").click();
  await page.locator("#tryBoard [data-square=e2]").click();
  await shot("chess");
  assert.equal(await page.locator(".chessTrial .destination").count(), 2);
  await page.locator("#tryBoard [data-square=e4]").click();
  await page.locator("#tryCount").filter({ hasText: "1 / " }).waitFor();
  assert.match(await page.locator("[data-square=e4]").getAttribute("aria-label"), /White pawn/);
  await page.locator("#tryReturn").click();

  await sample("cairns-offline");
  await page.locator("#validateDraft").click();
  await page.locator("#draftFit").filter({ hasText: "6 of 6" }).waitFor();
  assert.match(await page.locator("#draftFit").textContent(), /4 sizes.*2 decisions per turn/);
  await shot("fit");
  await page.locator("#tryDraft").click();
  await play([13, 9, 4, 8]);
  await page.locator('#tryBoard [title*="bottom to top P1 size 1, P2 size 2"]').waitFor();
  await shot("cairns");
  await page.locator("#tryReturn").click();

  await sample("relay-offline");
  await page.locator("#tryDraft").click();
  await page.locator('#tryBoard [data-action="17"][title*="Kite"]').waitFor();
  assert.equal(await page.locator("#tryBoard .publicPiece").count(), 8);
  await shot("relay");
  await play([17, 6]);
  await page.locator("#tryReturn").click();
  await page.locator("#start").click();
  await page
    .locator('#experiment[data-phase="completed"] #board .publicPiece')
    .first()
    .waitFor({ timeout: 60000 });
  await shot("relay-replay");
  await page.locator("#download").click();
  const [file] = await Promise.all([page.waitForEvent("download"), page.locator("#portableReport").click()]);
  const report = join(dir, "relay.html");
  await file.saveAs(report);
  const offline = await browser.newPage({ reducedMotion: "reduce" });
  offline.on("pageerror", (e) => errors.push(e.message));
  await offline.context().setOffline(true);
  await offline.goto(pathToFileURL(report).href);
  await offline.locator("#board .publicPiece").first().waitFor({ timeout: 10000 });
  assert.equal(
    await offline.locator("#board .publicPiece").count(),
    await page.locator("#board .publicPiece").count(),
  );
  await offline.locator("#offlinePrint").click();
  await offline.locator("#savePrint:not(:disabled)").waitFor({ timeout: 8000 });
  assert.deepEqual(errors, []);
});

test("New design offers ChatGPT and an agent handoff before and after writing rules", async (t) => {
  const { address } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion: "reduce", viewport: { width: 1220, height: 800 } });
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (
      !r.url().startsWith(address + "/") ||
      (r.method() === "POST" && !/\/api\/studio\/(inspect|prompt)$/.test(r.url()))
    )
      errors.push(r.url());
  });
  const shot = async (name) => {
    if (process.env.STUDIO_CHECKED_SHOTS)
      await page.screenshot({ path: join(process.env.STUDIO_CHECKED_SHOTS, name + ".png") });
  };
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: async (value) => {
          window.copied = value;
        },
      },
    });
  });
  await page.goto(address);
  await page.locator("#peak").waitFor();
  await page.locator("#write").click();
  const connect = page.getByRole("button", { name: "Connect to ChatGPT" });
  const prompt = page.locator("#copyPrompt");
  const area = page.locator("#markdown");
  await connect.waitFor();
  assert.ok(await prompt.isVisible());
  assert.ok(await page.locator("#composePlan").isHidden());
  await shot("new-design");
  await prompt.click();
  await page.waitForFunction(() => window.copied?.includes("ask me for my game idea"));
  await page.locator("#addCode").click();
  const file = await design("relay-offline");
  await page.locator("#gameCode").fill(file);
  await page.getByRole("button", { name: "Add to draft" }).click();
  await page.locator("#tryDraft:visible:enabled").waitFor();
  assert.equal((await area.inputValue()).trim(), file.trim());
  await page.locator("#allExamples").click();
  await shot("examples");
  const samples = await page.locator(".exampleChoice").evaluateAll(
    (choices) => choices.map((choice) => choice.dataset.sample).sort(),
  );
  const system = await (await page.request.get(address + "/api/studio/system")).json();
  assert.deepEqual(samples, Object.keys(system.examples).sort());
  await page.locator('[data-sample="orrery-offline"]').click();
  await page.locator("#tryDraft:visible:enabled").waitFor();
  assert.doesNotMatch(
    await page.locator("#composeBody").innerText(),
    /One spoke|Two spokes|Pieces|Prose example/,
  );
  await shot("playable");
  await page.getByRole("button", { name: "Edit written rules" }).click();
  await connect.waitFor();
  await prompt.click();
  await page.waitForFunction(() => window.copied?.includes("<design>"));
  assert.ok((await page.evaluate(() => window.copied)).includes(await area.inputValue()));
  await shot("draft");
  await page.locator("#restoreDraft").click();
  await page.locator("#tryDraft:visible:enabled").waitFor();
  assert.equal(await area.inputValue(), await design("orrery-offline"));
  await page.locator("#blankDraft").click();
  await connect.waitFor();
  assert.equal(await area.inputValue(), "");
  assert.ok(await page.locator("#restoreDraft").isVisible());
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("mobile");
  assert.ok(await prompt.evaluate((el) => el.getBoundingClientRect().bottom <= innerHeight));
  assert.ok(await page.locator("#composer").evaluate((el) => el.scrollWidth === el.clientWidth));
  await page.getByRole("button", { name: "load sample rules" }).click();
  await page.locator("#ruleHint").waitFor();
  assert.equal(await area.inputValue(), await design("lanterns"));
  assert.ok(await prompt.isEnabled());
  await page.evaluate(() => {
    navigator.clipboard.writeText = async () => {
      throw new Error("No clipboard");
    };
  });
  const saved = page.waitForEvent("download");
  await prompt.click();
  const download = await saved;
  assert.equal(download.suggestedFilename(), "implementation-prompt.md");
  assert.ok((await readFile(await download.path(), "utf8")).includes(await area.inputValue()));
  await page.locator("#restoreDraft").click();
  assert.equal(await area.inputValue(), await design("orrery-offline"));
  assert.deepEqual(errors, []);
});


test("Canopy picks a source and nest, uncovers a win and undoes it", { timeout: 30000 }, async (t) => {
  const { address } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(address + "/?try=canopy");
  const board = page.getByRole("dialog", { name: /Canopy/ });
  const button = (name) => board.getByRole("button", { name });
  await button("Ember · Large").click();
  assert.equal(await button("B2 · empty").isDisabled(), true);
  await page.keyboard.press("Escape");
  assert.equal(await board.isVisible(), true);
  assert.equal(await button("A3 · empty").isDisabled(), true);
  const move = async (source, dest, turn) => {
    await button(source).click();
    await button(dest).click();
    await board.getByText(turn, { exact: true }).waitFor();
  };
  await move("Ember · Small", "A1 · empty", "Tide to move");
  await move("Tide · Small", "A3 · empty", "Ember to move");
  await move("Ember · Large", "A3 · Small Tide", "Tide to move");
  assert.equal(await button("A3 · Large Ember over Small Tide").isDisabled(), true);
  await move("Tide · Small", "B3 · empty", "Ember to move");
  await move("Ember · Medium", "B1 · empty", "Tide to move");
  await move("Tide · Medium", "C3 · empty", "Ember to move");
  assert.ok(await board.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await page.setViewportSize({ width: 1200, height: 840 });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await move("A3 · Large Ember", "C1 · empty", "Tide wins");
  await board.getByText(/uncovered a winning line/).waitFor();
  await button("Undo move").click();
  await button("A3 · Large Ember over Small Tide").waitFor();
  await button("Start over").click();
  await button("Ember · Large · 2 left").waitFor();
  assert.deepEqual(errors, []);
});

test("Gobblet stacks, defensive cover, reveal and undo on a phone", { timeout: 30000 }, async (t) => {
  const { address } = await listen(t);
  const browser = await chromium.launch({ args: ["--disable-webgl"] });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto(address + "/?try=gobblet");
  const board = page.getByRole("dialog", { name: /Gobblet/ });
  const button = name => board.getByRole("button", { name });
  const move = async (source, dest, turn) => {
    await button(source).click();
    await button(dest).click();
    await board.getByText(turn, { exact: true }).waitFor();
  };
  await button("Black · XL · Stack 1").click();
  assert.equal(await board.locator(".gobSquare.target").count(), 16);
  await page.keyboard.press("Escape");
  assert.equal(await button("A4 · empty").isDisabled(), true);
  await move("Black · XL · Stack 1", "A1 · empty", "White to move");
  await move("White · XL · Stack 1", "A4 · empty", "Black to move");
  await move("Black · Large", "B1 · empty", "White to move");
  await move("White · Large", "B4 · empty", "Black to move");
  await button("Black · XL · Stack 2").click();
  assert.equal(await button("B4 · White · Large").isDisabled(), true);
  await move("Black · Medium", "C1 · empty", "White to move");
  await move("White · Medium", "C4 · empty", "Black to move");
  assert.equal(await board.getByText("9 left").count(), 2);
  assert.ok(await board.evaluate(el => el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight));
  await move("Black · XL · Stack 2", "B4 · White · Large", "White to move");
  await move("White · XL · Stack 2", "D4 · empty", "Black to move");
  assert.equal(await board.getByText("8 left").count(), 2);
  await page.setViewportSize({ width: 1280, height: 840 });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await move("B4 · Black · XL", "D1 · empty", "White wins");
  await board.getByText(/uncovered a winning line/).waitFor();
  assert.equal(await board.getByText("8 left").count(), 2);
  await button("Undo move").click();
  await button("B4 · Black · XL").waitFor();
  await button("Start over").click();
  await button("Black · XL · Stack 3").waitFor();
  assert.equal(await board.getByText("12 left").count(), 2);
  assert.deepEqual(errors, []);
});
