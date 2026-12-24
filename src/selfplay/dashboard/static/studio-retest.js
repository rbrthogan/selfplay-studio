import { $, miniature } from "./studio-board.js";
import { integer, running } from "./studio-report.js";

// Budget and reference belong to the draft. Device and warm-up choices
// belong to this machine and should survive undoing a replacement.
export const budgetFields = ["max_minutes", "max_tier", "evaluation_games"];
const planFields = ["profile", "seed", "reference_id", ...budgetFields];

export function draftPlan(options) {
  return Object.fromEntries(planFields.filter((k) => options[k] != null).map((k) => [k, options[k]]));
}

export function restorePlan(options, plan) {
  const updated = { ...options };
  for (const key of planFields) delete updated[key];
  return { ...updated, ...draftPlan(plan) };
}

export function canReference(run) {
  return run?.status === "completed" && run.can_reference === true;
}

// A fresh training run needs the actual program, even after an account is disconnected.
// The evaluation seed on a saved retest may differ from its original training seed.
export function freshTraining(job, runs = []) {
  if (job.status !== "completed" || job.id === "demo") return;
  const file = ["builtin", "embedded"].includes(job.method) ? "design.md" : "game.md";
  if (!job.artifacts?.includes(file)) return;
  const prior = job.training_seed ?? job.seed ?? job.metrics?.seed ?? 7;
  const limit = 2 ** 31;
  if (!Number.isInteger(prior) || prior < 0 || prior >= limit) return;
  const seen = new Set([job.seed, prior]);
  for (const row of runs) {
    if (row.title === job.title) {
      seen.add(row.seed);
      seen.add(row.training_seed);
    }
  }
  let seed = (prior + 1) % limit;
  while (seen.has(seed)) seed = (seed + 1) % limit;
  return { file, seed };
}

// The open dialog remains tied to the model the designer picked, even if a
// separate tab starts a run before the form is submitted.
export function bindRetest({ request, show, choose, alertText, deviceOptions, resolveDevice }) {
  const box = $("evaluate");
  const games = $("retestGames");
  const sims = $("retestSims");
  const opening = $("retestOpening");
  const standard = $("retestStandard");
  const seed = $("retestSeed");
  const device = $("retestDevice");
  const start = $("retestStart");
  let source, matched;
  let sending = false;
  function guide() {
    const m = source.metrics;
    const valid = resolveDevice(device.value);
    const selected = opening.valueAsNumber;
    const saved = m.opening_moves;
    const suggested = source.retest_standard_opening;
    standard.disabled = selected === suggested;
    standard.textContent = (standard.disabled ? "Standard" : "Use standard") + " · " + suggested;
    start.disabled = sending || !valid || !opening.validity.valid;
    const median = m.opening_median_moves;
    const basis = Number.isFinite(median)
      ? ` Standard uses 12% of the median game length (${median} moves), rounded and capped at six or the lower design limit.`
      : "";
    $("openingGuide").textContent = opening.readOnly
      ? "Restart Studio to edit the opening on this server."
      : (selected === 0
          ? "No sampling. Play a most visited move from the start."
          : "Sample by visit count, then play the most visited move.") + basis;
    // Each Bushnell game uses the base seed plus 193 times its zero-based index.
    const offset = (+seed.value - m.seed) / 193;
    const shared = Number.isInteger(offset)
      ? Math.max(0, Math.min(m.games, offset + +games.value) - Math.max(0, offset))
      : 0;
    let message;
    if (!valid)
      message = "That device is unavailable. Select another device or reconnect it and restart Studio.";
    else if (!games.validity.valid || !sims.validity.valid || !seed.validity.valid)
      message =
        "Choose 1–10,000 games, 2–4,096 simulations per move and a whole seed from 0 to 2,147,483,647.";
    else if (!opening.validity.valid)
      message = `Choose a whole number from 0 to ${opening.max} for the sampled opening.`;
    else if (selected !== saved)
      message = `The saved result sampled ${saved} opening ${saved === 1 ? "move" : "moves"}. Changing this can affect the score and the variety of games.`;
    else if (shared && offset !== 0)
      message = `This reuses ${integer(shared)} of the original game seeds. Change the seed by one to avoid overlap with that run.`;
    else if (+seed.value !== m.seed)
      message = "The new seed changes the random draws. Different games can still follow the same line.";
    else if (+sims.value !== m.mcts_simulations)
      message = "A new search budget can change the visit counts and the moves sampled with this seed.";
    else if (+games.value > m.games)
      message =
        "Studio will replay the original random seeds first, then evaluate more games. Change the seed to vary the sample.";
    else
      message =
        "With the same seed and search budget, games can repeat. Change the seed to vary the sample.";
    $("retestGuide").textContent = message;
    const target = $("matchSettings");
    target.hidden =
      !matched ||
      +games.value !== matched.games ||
      +sims.value !== matched.mcts_simulations ||
      (Number.isInteger(matched.opening) && selected !== matched.opening) ||
      +seed.value !== matched.seed;
  }
  function restore() {
    matched = null;
    games.value = source.metrics.games;
    sims.value = source.metrics.mcts_simulations;
    seed.value = source.metrics.seed;
    opening.max = source.metrics.max_moves ?? 10000;
    opening.value = source.metrics.opening_moves;
    const suggested = source.retest_standard_opening;
    opening.readOnly = !Number.isInteger(suggested);
    standard.hidden = opening.readOnly;
    deviceOptions(device, source.search_device || source.metrics.search_device || "auto");
    alertText("retestError");
    guide();
  }
  standard.onclick = () => {
    opening.value = source.retest_standard_opening;
    guide();
  };
  $("retestReset").onclick = restore;
  $("retestForm").oninput = guide;
  $("retestForm").onsubmit = async (e) => {
    e.preventDefault();
    if (sending || !source || !resolveDevice(device.value)) return;
    sending = true;
    start.disabled = true;
    start.textContent = "Starting…";
    alertText("retestError");
    try {
      const row = await request("/" + source.id + "/retest", {
        evaluation_games: games.valueAsNumber,
        simulations: sims.valueAsNumber,
        ...(opening.valueAsNumber !== source.metrics.opening_moves && { opening_moves: opening.valueAsNumber }),
        seed: seed.valueAsNumber,
        search_device: device.value,
      });
      box.close();
      choose(row.id);
    } catch (e) {
      alertText(box.open ? "retestError" : "notice", e.message);
    } finally {
      sending = false;
      start.textContent = "Start evaluation";
      guide();
    }
  };
  return (run, runs, preferences) => {
    const m = run.metrics;
    const trigger = $("retest");
    const parent = $("sourceRun");
    parent.hidden = !run.retest_of || !runs.some((r) => r.id === run.retest_of);
    parent.onclick = () => choose(run.retest_of);
    trigger.hidden = !(
      m &&
      run.status === "completed" &&
      run.digest &&
      run.digest === m.design_sha256 &&
      run.method &&
      run.artifacts?.includes("final.pt") &&
      Number.isInteger(m.seed)
    );
    if (trigger.hidden) return;
    const active = runs.some(running);
    trigger.disabled = active || sending;
    trigger.title = active ? "Available after the active run finishes" : "Evaluate again";
    const open = (peer) => {
      if (sending || active) return;
      source = run;
      $("modelPrint").dataset.game = run.game;
      $("modelPrint").replaceChildren(miniature(run.thumbnail, run.board_layout));
      $("modelName").textContent = run.title;
      $("modelSpec").textContent = [
        run.tier || (run.profile === "preview" ? "Preview" : "Saved model"),
        integer(m.training_games) + " training games",
        integer(m.mcts_simulations) + " simulations per move",
      ].join(" · ");
      restore();
      if (peer) {
        matched = peer;
        games.value = peer.games;
        sims.value = peer.mcts_simulations;
        seed.value = peer.seed;
        const copyOpening = !opening.readOnly && Number.isInteger(peer.opening);
        if (copyOpening) opening.value = peer.opening;
        $("matchSettings").textContent =
          `Game count, simulations${copyOpening ? ", opening moves" : ""} and seed copied from ${peer.label}. Studio keeps this model’s rules and reference.`;
      }
      if (preferences)
        deviceOptions(
          device,
          preferences.search_device === "same" ? preferences.device : preferences.search_device,
        );
      guide();
      show(box);
    };
    trigger.onclick = () => open();
    return open;
  };
}
