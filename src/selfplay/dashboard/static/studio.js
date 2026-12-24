import { $, node, icon, miniature, Viewer, replayLink } from "./studio-board.js";
import {
  runPlan,
  engineDetails,
  engineReading,
  engineTiming,
  beforeTraining,
  computeLabel,
  methods,
  running,
  button,
  info,
  stateLabel,
  predictionNote,
  referenceLabel,
  scoreText,
  integer,
  tab,
  renderHeader,
  bindAnalysis,
} from "./studio-report.js";

import { bindLongTraining } from "./studio-plans.js";
import { renderBuild } from "./studio-builder.js";
import { apiGuide } from "./studio-api.js";
import { bindStorageGuide, bindTierGuide, exampleShape, searchDetails } from "./studio-tiers.js";
import { printOption } from "./studio-print.js";
import { ruleReplay } from "./studio-rule-replay.js";
import {
  bindRetest,
  budgetFields as fields,
  canReference,
  draftPlan,
  freshTraining,
  restorePlan,
} from "./studio-retest.js";
import { compareGames, comparisonLink, comparisonHash, showGameContext } from "./studio-compare.js";
import { RulesReview, withGameCode, examplePrint, gameSections, jumpToRules, sampleGames, sampleDrafts } from "./studio-rules.js";
import { bindCheckedBuild, bindPlaytest, captureLine, tryRules } from "./studio-try.js";

const endpoint = "/api/studio";
const usage = "https://chatgpt.com/settings/usage";
const labels = {
  "game.md": "Playable Markdown",
  "design.md": "Game design",
  "rules.js": "Implementation",
  "cases.json": "Engine checks",
  "summary.json": "Bushnell metrics",
  "games.jsonl": "Evaluation games",
  "evaluations.json": "Game coordinates",
  "config.json": "Model configuration",
  "final.pt": "Trained weights",
  "curriculum.json": "Training history",
  "strength.json": "Reference bot comparison",
  "reference.json": "Index reference",
  "worker.log": "Worker log",
};
const draftTemplate =
  "# My game\n\n## Board and setup\n\n## Moves and turns\n\n## Win condition\n\n## Draws and edge cases\n";
const viewer = new Viewer(request);
const checkedBuild = bindCheckedBuild(
  request,
  refresh,
  (line) => editSaved("edit", undefined, line),
  runPlan,
  computeLabel,
);
const tierGuide = bindTierGuide($, node, resolveDevice);
bindAnalysis(viewer);
bindPlaytest(viewer);
let pendingPosition = replayLink(location.hash);
let pendingPair = comparisonLink(location.hash);
let selected = pendingPosition?.id || pendingPair?.id || location.hash.slice(1);
let runs = [],
  job,
  system,
  demo;
// Remember only explicit device choices. A dropped design after a restart
// must still honor a GPU requirement. Budgets and drafts stay in the tab.
const deviceKey = "selfplay-studio.devices.v1";
function savedDevices() {
  try {
    const saved = JSON.parse(localStorage.getItem(deviceKey));
    const valid = (id) => typeof id === "string" && /^(auto|gpu|cpu|mps|cuda(?::[0-9]{1,6})?)$/.test(id);
    if (valid(saved?.device) && (saved.search_device === "same" || valid(saved.search_device)))
      return { device: saved.device, search_device: saved.search_device };
  } catch {
    // Storage can be blocked or contain data from a previous installation.
  }
  return null;
}
let preferredDevices = savedDevices();
let options = { profile: "preview", device: "auto", search_device: "same", ...preferredDevices };
const storageGuide = bindStorageGuide($, request, () => options);
let scheduled,
  revision = 0,
  historyStamp = "",
  loadingFile = false;
let draftVersion = 0,
  checked,
  checking,
  submitting = false,
  pending = false;
// In-memory only. A tour of the examples should not displace a written design.
let priorDrafts = [];
const showLongTraining = bindLongTraining({
  $,
  request,
  show,
  choose,
  alertText,
  deviceOptions,
  deviceName,
  resolveDevice,
  read: (id, file) => raw(`${endpoint}/${id}/${file}`),
});
const retest = bindRetest({ request, show, choose, alertText, deviceOptions, resolveDevice });
const rules = new RulesReview({ request, setDraft, draftText, refresh: renderConsent });

function show(dialog) {
  if (!dialog.open) dialog.showModal();
  if (dialog.id === "settings" || dialog.id === "composer") storageGuide.refresh();
  dialog.scrollTop = 0;
}
function alertText(id, message = "") {
  $(id).hidden = !message;
  $(id === "notice" ? "noticeText" : id).textContent = message;
}
$("dismissNotice").onclick = () => alertText("notice");
function fail(error) {
  if ($("composer").open) alertText("composeError", error.message);
  else alertText("notice", error.message);
}
function download(text, filename, type = "text/markdown") {
  const link = node("a");
  link.download = filename;
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 3000);
}
function link(text, href) {
  const a = node("a", "", text);
  a.href = href;
  a.target = "_blank";
  a.rel = "noreferrer";
  return a;
}
async function request(path = "", body, headers = {}, signal) {
  const response = await fetch(
    endpoint + path,
    body === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "X-Selfplay": "studio", "Content-Type": "application/json", ...headers },
          signal,
          body: JSON.stringify(body),
          cache: "no-store",
        },
  );
  const result = await response.json();
  if (!response.ok) {
    const reason = result.detail;
    if (reason?.status === "needs_input" && Array.isArray(reason.review?.questions))
      throw Object.assign(new Error("Please review these rules before starting."), {
        review: reason.review,
      });
    if (body?.use_chatgpt && [400, 403].includes(response.status)) await recheckAccount();
    const message =
      typeof reason === "string"
        ? reason
        : (reason?.[0]?.msg ?? "The server could not process that request.");
    throw Object.assign(new Error(message), { status: response.status });
  }
  return result;
}
async function raw(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error("This file is not available.");
  return response.text();
}
const profileHint = (p) => {
  const count = options.evaluation_games || system?.profiles[p]?.evaluation_games || 32;
  if (p === "preview") return `120 training games · ${count} evaluations`;
  const minutes = options.max_minutes || system?.profiles[p]?.minutes;
  return (
    (minutes ? (minutes < 1 ? Math.round(minutes * 60) + "s" : minutes + " min") : "Until plateau") +
    (options.max_tier ? " · " + options.max_tier : "") +
    " · " +
    count +
    " evaluations"
  );
};
function planText(profile) {
  if (profile === "preview")
    return "Studio tunes the engine locally, then runs 80 training updates. Choose Train longer when the preview finishes.";
  if (profile === "extended")
    return "The learner plays earlier versions of itself. If two checks in a row show little progress, it auto-scales by one size, up to your limit. Allow two hours plus evaluation by default.";
  return "The learner can grow up to XLarge by default. It keeps its weights and past games. At the final size, three checks in a row showing little progress end training. This can take hours or days.";
}
// Match studio.devices.select_device without replacing a strict request with Auto.
function resolveDevice(id) {
  if (id === "auto") return system.devices[0];
  if (id === "gpu") return system.devices.find((d) => d.id !== "cpu");
  return system.devices.find((d) => d.id === (id === "cuda" ? "cuda:0" : id));
}
function unavailableDevice() {
  return (
    !system || [options.device, options.search_device].some((id) => id !== "same" && !resolveDevice(id))
  );
}
function deviceName(id, compact = false) {
  const d = resolveDevice(id);
  if (!d) return `${id === "gpu" ? "GPU" : id} unavailable`;
  if (system.devices.some((other) => other.id !== d.id && other.name === d.name))
    return compact ? d.id : `${d.id} · ${d.name}`;
  return d.name;
}
function deviceOptions(select, requested) {
  select.replaceChildren();
  if (select.id === "searchDevice" || select.id === "longSearch")
    select.add(new Option("Same as training", "same"));
  select.add(new Option("Auto · GPU first", "auto"));
  select.add(new Option(resolveDevice("gpu") ? "Require a GPU" : "Require a GPU · unavailable", "gpu"));
  for (const d of system.devices) {
    const label = d.id === "cpu" ? d.name : `${deviceName(d.id)} · ${d.backend}`;
    const value = requested === "cuda" && d.id === "cuda:0" ? "cuda" : d.id;
    select.add(new Option(label, value));
  }
  // An older run can require an accelerator no longer attached to this machine.
  if (requested !== "same" && requested !== "gpu" && !resolveDevice(requested))
    select.add(new Option(deviceName(requested), requested));
  select.value = requested;
}
function labelBenchmark(select, minutes) {
  const max_minutes = select.value === "extended" ? Number(minutes) : 0;
  select.querySelector('[value="extended"]').textContent = runPlan({
    profile: "extended",
    max_minutes,
    custom_budget: max_minutes > 0 && max_minutes !== system.profiles.extended.minutes,
  });
}
function showPlan() {
  if (!system) return;
  $("composePlan").value = options.profile;
  storageGuide.draw();
  labelBenchmark($("composePlan"), options.max_minutes);
  $("planInfo").replaceChildren(
    node(
      "strong",
      "",
      profileHint(options.profile) + (Number.isInteger(options.seed) ? ` · Seed ${options.seed}` : ""),
    ),
    node("p", "", planText(options.profile)),
  );
  const searchId = options.search_device === "same" ? options.device : options.search_device;
  const device = deviceName(options.device, true);
  const search = deviceName(searchId, true);
  $("hardware").textContent = device;
  const training = resolveDevice(options.device);
  $("shortDevice").textContent = !training ? "Off" : training.id === "cpu" ? "CPU" : "GPU";
  $("deviceStatus").title =
    `New runs · Training on ${deviceName(options.device)} · Search on ${deviceName(searchId)}`;
  $("deviceStatus").classList.toggle("cpu", resolveDevice(options.device)?.id === "cpu");
  $("deviceStatus").classList.toggle(
    "unavailable",
    !resolveDevice(options.device) || !resolveDevice(searchId),
  );
  $("composeCompute").querySelector("span").textContent =
    search === device ? device : `${device} · Search on ${search}`;
  $("composeCompute").title = "Run settings · " + $("deviceStatus").title;
  renderConsent();
}
function choosePlan(profile) {
  options.profile = profile;
  for (const key of fields) delete options[key];
  showPlan();
}
function showLimits(reset = false, shape) {
  const p = $("settingsPlan").value;
  $("planHelp").textContent = planText(p) + (p === "curriculum"
    ? " Each trained tier plays two samples at the final search budget. The game count applies to each sample, standard and adaptive."
    : "");
  $("limits").hidden = p === "preview";
  $("warmChoice").hidden = p !== "preview" || typeof system.warm_previews !== "boolean";
  $("minutes").placeholder = p === "extended" ? "120" : "Until plateau";
  $("evalGames").placeholder = String(system.profiles[p].evaluation_games);
  $("maxTier").options[0].textContent = p === "extended" ? "Up to three tiers" : "XLarge";
  if (reset) {
    $("minutes").value = $("maxTier").value = $("evalGames").value = "";
  }
  labelBenchmark($("settingsPlan"), $("minutes").value);
  tierGuide(system, shape);
  storageGuide.draw();
}
$("minutes").oninput = () => labelBenchmark($("settingsPlan"), $("minutes").value);
let testRevision = 0;
$("testDevices").onclick = async () => {
  const requestId = ++testRevision;
  const output = $("computeResult");
  $("testDevices").disabled = true;
  output.dataset.state = "testing";
  output.textContent = "Testing a training update and batched predictions…";
  try {
    const report = await request("/devices/check", {
      device: $("device").value,
      search_device: $("searchDevice").value,
    });
    if (requestId !== testRevision) return;
    const train = deviceName(report.selected);
    const search = deviceName(report.search_device);
    output.dataset.state = "passed";
    output.textContent =
      train === search
        ? `${train} passed training and search · ${report.inference_backend}`
        : `Training passed on ${train}. Search passed on ${search} · ${report.inference_backend}`;
    const details = searchDetails(report);
    if (details) output.textContent += " · " + details;
  } catch (error) {
    if (requestId !== testRevision) return;
    output.dataset.state = "failed";
    output.textContent = error.message;
  } finally {
    if (requestId === testRevision) $("testDevices").disabled = false;
  }
};
function hardwareHelp() {
  const device = $("device").value,
    search = $("searchDevice").value;
  const unavailable = [device, search].find((id) => id !== "same" && !resolveDevice(id));
  testRevision++;
  $("testDevices").disabled = Boolean(unavailable);
  $("computeResult").dataset.state = "";
  $("computeResult").textContent = unavailable
    ? "Choose available devices to test."
    : "Runs a small local training and search check.";
  if (unavailable) {
    $("deviceInfo").textContent = [
      deviceName(unavailable) + ".",
      system.gpu_hint,
      "Choose an available device or reconnect it and restart Studio.",
    ]
      .filter(Boolean)
      .join(" ");
    return;
  }
  const trainOn = deviceName(device, true);
  const searchOn = search === "same" ? trainOn : deviceName(search, true);
  const assignment =
    trainOn === searchOn
      ? `Training and search use ${trainOn}.`
      : `Training on ${trainOn} and search on ${searchOn}.`;
  const advice =
    device === "auto" || search === "auto" ? " Auto falls back to CPU if no GPU is visible." : "";
  $("deviceInfo").textContent = !resolveDevice("gpu")
    ? (system.gpu_hint || "PyTorch sees only the CPU. Check your GPU driver and PyTorch build.") +
      " Restart Studio after making changes."
    : assignment + advice + " Search includes self-play, checkpoint matches and final evaluation.";
}
function missingReference(id = options.reference_id) {
  return Boolean(id && !runs.some((r) => r.id === id && canReference(r)));
}
function settings(source = options) {
  if (!system) return;
  $("settingsPlan").value = source.profile;
  deviceOptions($("device"), source.device);
  deviceOptions($("searchDevice"), source.search_device);
  $("minutes").value = source.max_minutes ?? "";
  $("evalGames").value = source.evaluation_games ?? "";
  $("runSeed").value = source.seed ?? "";
  $("maxTier").value = source.max_tier ?? "";
  $("warmNext").checked = source.warm_next ?? system.warm_previews ?? false;
  $("reference").replaceChildren(new Option((referenceLabel(system) || "Go 9×9 XL") + " · default", ""));
  for (const r of runs.filter(canReference)) {
    const when = new Date(r.created * 1000).toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
    });
    $("reference").add(new Option(`${r.title} · ${when} · ${r.id.slice(0, 5)}`, r.id));
  }
  const reference = $("reference");
  if (source.reference_id && missingReference(source.reference_id)) {
    const option = new Option("Unavailable · choose another reference", source.reference_id);
    option.disabled = true;
    reference.add(option);
  }
  reference.value = source.reference_id || "";
  reference.setCustomValidity(
    reference.selectedOptions[0]?.disabled ? "Choose an available reference." : "",
  );
  hardwareHelp();
  showLimits(
    false,
    exampleShape(
      viewer.frames[viewer.cursor]?.board,
      checked?.builtin,
      $("composer").open ? $("markdown").value : null,
      system.examples,
    ),
  );
  show($("settings"));
}
$("settingsForm").onsubmit = (event) => {
  event.preventDefault();
  const next = {
    profile: $("settingsPlan").value,
    device: $("device").value,
    search_device: $("searchDevice").value,
  };
  if (next.profile !== "preview") {
    if ($("maxTier").value) next.max_tier = $("maxTier").value;
    if ($("minutes").value) next.max_minutes = +$("minutes").value;
  }
  if (typeof system.warm_previews === "boolean") {
    const preference = next.profile === "preview" ? $("warmNext").checked : options.warm_next;
    if (preference !== undefined && preference !== system.warm_previews) next.warm_next = preference;
  }
  if ($("runSeed").value !== "") next.seed = $("runSeed").valueAsNumber;
  if ($("evalGames").value) next.evaluation_games = +$("evalGames").value;
  if ($("reference").value) next.reference_id = $("reference").value;
  options = next;
  preferredDevices = { device: next.device, search_device: next.search_device };
  try {
    localStorage.setItem(deviceKey, JSON.stringify(preferredDevices));
  } catch {
    fail(new Error("Device choices apply to this tab only. Browser storage is unavailable."));
  }
  showPlan();
  $("settings").close();
};
$("reference").onchange = () => $("reference").setCustomValidity("");
$("settingsPlan").onchange = () => showLimits(true);
$("device").onchange = $("searchDevice").onchange = () => {
  hardwareHelp();
  tierGuide(system);
};
$("defaults").onclick = () => settings({ profile: "preview", device: "auto", search_device: "same" });
$("settingsPlan").innerHTML = $("composePlan").innerHTML;
$("composePlan").onchange = (e) => choosePlan(e.target.value);
for (const id of ["deviceStatus", "composeCompute"]) $(id).onclick = () => settings();

// A failed review or build can expire a saved connection. Re-read only local
// state and leave the draft and settings intact. Never retry a plan request.
async function recheckAccount() {
  if (!system) return;
  try {
    await loadSystem({ accountOnly: true });
  } catch {
    // Keep the original error visible if the local service is unavailable.
  }
}
let systemRead = 0;
async function loadSystem({ accountOnly = false } = {}) {
  const read = ++systemRead;
  const next = await request("/system");
  if (read !== systemRead) return;
  if (accountOnly) {
    if (JSON.stringify(system.chatgpt) === JSON.stringify(next.chatgpt)) return;
    system.chatgpt = next.chatgpt;
  } else system = next;
  $("accountLabel").textContent = system.chatgpt.active ? "Connected" : "ChatGPT";
  $("account").classList.toggle("active", Boolean(system.chatgpt.active));
  if ($("identity").open) renderAccount();
  if (accountOnly) {
    if ($("composer").open) renderConsent();
    return;
  }
  $("classic").hidden = !system.classic;
  $("maxTier").replaceChildren(new Option("Automatic", ""), ...system.tiers.map((t) => new Option(t, t)));
  const shelf = $("sampleGames");
  shelf.replaceChildren();
  for (const sample of sampleGames) {
    if (!system.examples[sample.key]) continue;
    const print = examplePrint(sample.key);
    if (!print) continue;
    const choice = button(sample.title, () => loadSample(sample));
    choice.dataset.example = sample.key;
    choice.title = sample.detail;
    const seat = node("span", "examplePrint");
    seat.append(print);
    choice.prepend(seat);
    shelf.append(choice);
  }
  showPlan();
}

function loadSample(sample) {
  if (loadingFile?.reading || submitting) return;
  const text = system.examples[sample.key];
  if (!text) return;
  // A related example can still be compared at the same position. Loading an
  // unrelated game should leave its source and move history behind.
  const related =
    sample.family &&
    [...sampleGames, ...sampleDrafts].some(
      (other) => other.family === sample.family && system.examples[other.key] === draftText(),
    );
  replaceDraft(text, sample.key + ".md", related ? draftComparison : undefined);
  $("composer").scrollTop = 0;
  if (stackedComposer.matches) $("import").focus({ preventScroll: true });
}

$("allExamples").onclick = () => {
  const list = node("div", "exampleLibrary");
  for (const [heading, note, samples] of [
    ["Playable games", "Play locally without an account.", sampleGames],
    ["Written rules", "Build these drafts with ChatGPT or your agent.", sampleDrafts],
  ]) {
    const group = node("section");
    group.append(node("h3", "", heading), node("p", "", note));
    for (const sample of samples) {
      const text = system.examples[sample.key];
      if (!text) continue;
      const choice = button(
        "",
        () => {
          $("info").close();
          loadSample(sample);
        },
        "exampleChoice",
      );
      choice.dataset.sample = sample.key;
      if (text === draftText()) choice.setAttribute("aria-current", "true");
      choice.append(node("strong", "", sample.title), node("span", "", sample.detail), icon("arrow"));
      group.append(choice);
    }
    list.append(group);
  }
  info("Example designs", list);
};

function choose(id) {
  pendingPosition = pendingPair = null;
  selected = id;
  history.replaceState(null, "", "#" + id);
  refresh();
}
function liveRun() {
  return runs.find(running) || runs.find((r) => r.scoring?.active);
}
function historyItem(row) {
  const item = button(
    "",
    () => {
      $("history").close();
      choose(row.id);
    },
    "runItem",
  );
  const live = running(row) || row.scoring?.active;
  const stamp = row.created ? new Date(row.created * 1000) : null;
  const date = stamp?.toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    year: stamp.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
  });
  const time = stamp?.toLocaleTimeString(undefined, { hourCycle: "h23" });
  const current = selected === row.id;
  const searchSetup = [
    row.evaluation_simulations ? integer(row.evaluation_simulations) + " sims" : "",
    Number.isInteger(row.seed) ? "Seed " + row.seed : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const plan = beforeTraining(row) ? "Game rules" : runPlan(row);
  const title = node("span", "runLabel");
  const status = row.scoring
    ? `${row.scoring.active ? "Scoring" : "Bot scores"} · ${row.scoring.checked}/${row.scoring.total}`
    : live
      ? `Live · ${stateLabel(row)}`
      : row.status !== "completed"
        ? stateLabel(row)
        : "";
  const device = computeLabel(row, true);
  const setup = [row.tier, device].filter(Boolean).join(" · ");
  const score = row.bushnell_index ?? row.metrics?.bushnell_index;
  const caution =
    Number.isFinite(score) && predictionNote(row.prediction_check ?? row.metrics?.prediction_check);
  const normalized = referenceLabel(row.metrics || row);
  const mark = node("span", "runMark");
  if (live) mark.append(node("i", "dot live"));
  else if (current) mark.append(icon("check"));
  const value = node("span", "runScore");
  if (Number.isFinite(score)) {
    value.append(node("b", "", scoreText(score)), node("small", "", normalized || "Bushnell"));
    value.title = normalized ? "Bushnell index relative to " + normalized : "Bushnell index";
    value.setAttribute("aria-label", `${value.title} ${scoreText(score)}`);
  } else value.append(node("small", "", "—"));
  const started = node("span", "runTime");
  if (date) started.append(node("span", "", date), node("small", "", time));
  else started.textContent = "Bundled";
  const subtitle = row.retest_of && searchSetup ? "Re-eval · " + searchSetup : plan;
  title.append(
    node("b", "", row.title),
    node("small", "", status || (caution ? "Provisional score" : subtitle)),
  );
  if (caution) item.classList.add("provisional");
  const setupLabel = node("span", "runPlan");
  setupLabel.append(
    node("span", "", status || caution ? subtitle : setup),
    node(
      "small",
      "",
      status || caution
        ? setup
        : row.evaluation_games
          ? `${row.evaluation_games.toLocaleString()} evaluations`
          : "",
    ),
  );
  item.dataset.search = [
    row.title,
    row.id,
    row.game,
    status,
    plan,
    searchSetup,
    setup,
    date,
    time,
    device && device !== "CPU" ? "GPU" : "",
    row.status,
    caution ? "provisional score" : "",
  ]
    .join(" ")
    .toLowerCase();
  item.dataset.game = row.game || "";
  item.dataset.status = row.status;
  item.classList.toggle("running", Boolean(live));
  item.title = [row.title, searchSetup, date, time, row.id, caution].filter(Boolean).join(" · ");
  item.setAttribute("aria-current", String(current));
  item.append(miniature(row.thumbnail, row.board_layout), title, setupLabel, value, started, mark);
  return item;
}

function filterRuns() {
  const terms = $("findRun").value.toLowerCase().trim().split(/\s+/);
  const items = $("runs").children;
  const panel = $("history");
  if (!$("findRun").value) panel.style.minHeight = "";
  else if (!panel.style.minHeight && panel.open)
    panel.style.minHeight = `min(${panel.offsetHeight}px, 91dvh)`;
  let visible = 0;
  for (const item of items) {
    item.hidden = !terms.every((term) => item.dataset.search.includes(term));
    if (!item.hidden) visible++;
  }
  $("matches").textContent =
    visible === items.length
      ? `${visible} ${visible === 1 ? "run" : "runs"}`
      : `${visible} of ${items.length}`;
  $("noMatches").hidden = visible > 0;
  $("runs").scrollTop = 0;
}
function renderRunList() {
  $("historyTools").hidden = !runs.length;
  $("historyEmpty").hidden = Boolean(runs.length);
  const list = $("runs");
  const prior = document.activeElement?.closest(".runItem");
  const offset = list.scrollTop;
  const active = (row) => Number(running(row) || row.scoring?.active || false);
  const sorted = [...runs].sort((a, b) => active(b) - active(a));
  list.replaceChildren(...(sorted.length ? sorted : [demo]).filter(Boolean).map(historyItem));
  filterRuns();
  list.scrollTop = offset;
  if (prior) {
    const current = Array.from(list.children).find((item) => item.title === prior.title);
    (current || $("findRun")).focus({ preventScroll: true });
  }
}
$("findRun").oninput = filterRuns;
$("clearSearch").onclick = () => {
  $("findRun").value = "";
  filterRuns();
  $("findRun").focus();
};
$("history").onkeydown = (event) => {
  if (event.isComposing || !["ArrowDown", "ArrowUp", "Enter"].includes(event.key)) return;
  const items = Array.from($("runs").querySelectorAll(".runItem:not([hidden])"));
  const index = items.indexOf(event.target);
  if (!items.length || (index === -1 && event.target !== $("findRun"))) return;
  if (event.key === "Enter") {
    if (index === -1) {
      // The dialog returns focus to Runs. Native Enter would open it again.
      event.preventDefault();
      items[0].click();
    }
    return;
  }
  event.preventDefault();
  const next = index + (event.key === "ArrowDown" ? 1 : -1);
  (next < 0 ? $("findRun") : items[Math.min(items.length - 1, next)]).focus();
};

function renderHistory() {
  const stamp =
    selected +
    JSON.stringify(
      runs.map((r) => [
        r.id,
        r.status,
        r.tier,
        r.stage,
        r.stopping,
        r.scoring,
        r.unreadable,
        r.prediction_check ?? r.metrics?.prediction_check,
      ]),
    );
  if (stamp === historyStamp) return;
  historyStamp = stamp;
  const active = liveRun();
  const live = $("watchActive");
  live.hidden = !active || active.id === selected;
  $("browse").hidden = !live.hidden;
  if (!live.hidden) {
    live.href = "#" + active.id;
    live.querySelector("span").textContent = active.title;
    live.title = `${active.title} · ${beforeTraining(active) ? "Game rules" : runPlan(active)} · ${active.scoring?.active ? "Scoring" : active.tier || active.stage}`;
    live.setAttribute("aria-label", "Watch live · " + live.title);
  }
  $("count").textContent = runs.length || "";
  if ($("history").open) renderRunList();
  if ($("composer").open) renderConsent();
}
$("library").onclick = () => {
  $("findRun").value = "";
  renderRunList();
  show($("history"));
  $("runs").scrollTop = 0;
  if (runs.length && !matchMedia("(pointer: coarse)").matches) $("findRun").focus({ preventScroll: true });
};

async function refresh() {
  clearTimeout(scheduled);
  const seq = ++revision;
  try {
    if (!system) await loadSystem();
    const rows = await request("?brief=true");
    if (seq !== revision) return;
    const previousNewest = runs[0]?.id;
    // A pinned result can stay open while another curriculum finishes.
    const completed = (list) =>
      list.filter((r) => r.status === "completed" && r.profile === "curriculum").map((r) => r.id).join();
    const comparisonsChanged = completed(rows) !== completed(runs);
    runs = rows;
    // The bare workspace follows CLI and API starts, even if a quick preview
    // finished between refreshes. An explicit history link stays pinned.
    const active = liveRun();
    if (!location.hash && active) selected = active.id;
    else if (!location.hash && rows.length && rows[0].id !== previousNewest) selected = rows[0].id;
    if (!runs.some((r) => r.id === selected) && selected !== "demo") {
      const replacement = active || runs[0];
      selected = replacement?.id || "demo";
      if (location.hash) {
        pendingPosition = pendingPair = null;
        history.replaceState(null, "", "#" + selected);
        $("notice").dataset.network = "";
        alertText(
          "notice",
          "Linked run unavailable. Showing " + (replacement?.title || "the example replay") + ".",
        );
      }
    }
    if (selected === "demo" && !demo) {
      demo = JSON.parse(await raw("/static/studio-example.json"));
      demo.lesson = system.demo_lesson;
      demo.thumbnail = demo.evaluations[0].frames.at(-1).board;
    }
    const next = selected === "demo" ? demo : await request("/" + selected);
    if (seq !== revision) return;
    // The worker can finish after the list request but before its detail.
    // Use the newer result for this run, including when opening a comparison.
    const index = runs.findIndex((row) => row.id === next.id);
    if (
      index >= 0 &&
      (runs[index].status !== next.status || runs[index].scoring?.active !== next.scoring?.active)
    )
      runs[index] = next;
    if (next.can_resume) next.resumeBlocked = runs.some(running);
    const switched = job?.id !== next.id;
    const changed = switched || job.status !== next.status || job.unreadable !== next.unreadable;
    const redraw =
      changed ||
      running(next) ||
      job.can_resume !== next.can_resume ||
      job.can_reuse_rules !== next.can_reuse_rules ||
      job.resumeBlocked !== next.resumeBlocked ||
      job.artifacts?.length !== next.artifacts?.length ||
      job.mastery?.length !== next.mastery?.length ||
      JSON.stringify(job.metrics?.prediction_check) !== JSON.stringify(next.metrics?.prediction_check) ||
      job.scoring?.active !== next.scoring?.active ||
      job.strength?.checked !== next.strength?.checked ||
      job.strength?.evaluated_games !== next.strength?.evaluated_games ||
      job.strength?.normalized_auc !== next.strength?.normalized_auc;
    job = next;
    if (changed && job.method === "chatgpt" && job.status === "failed" && system.chatgpt.active)
      recheckAccount();
    renderHistory();
    retest(job, runs, preferredDevices);
    showRevisionAction(job);
    const canPrepare = system.comparison && freshTraining(job);
    const preview = job.profile === "preview" && !job.retest_of && job.metrics && canPrepare;
    const occupied = runs.some(running);
    showLongTraining(job, preview?.file, preferredDevices, occupied);
    const engine = job.engine || job.metrics?.engine;
    $("previewEngine").hidden = !preview || !engine;
    if (preview && engine) {
      $("previewEngine").textContent = "Engine · " + engineReading(engine);
      $("previewEngine").onclick = () => info("Local engine check", ...engineDetails(engine));
    }
    checkedBuild.render(job, occupied);
    $("buildFit").hidden = job.status !== "ready" || !job.validation;
    if (!$("buildFit").hidden) $("buildFit").textContent = fitDetails({ ...job.validation, engine });
    if (redraw) {
      const sourceId = job.id;
      const prepare = canPrepare
        ? () => {
            if (job.id !== sourceId) return;
            const fresh = freshTraining(job, runs);
            if (!fresh) return;
            $("info").close();
            editSaved("fresh", fresh);
          }
        : undefined;
      renderHeader(job, viewer, prepare);
      renderBuild($("engineBuild"), job);
      const openBuild = $("info").open && $("info").querySelector(".designBuild");
      if (openBuild && openBuild.dataset.run === job.id) renderBuild(openBuild, job);
      reuseRules.hidden = !job.can_reuse_rules || $("editFailed").hidden;
      $("editFailed").classList.toggle("primary", reuseRules.hidden);
      if (!reuseRules.hidden)
        $("failureDetail").append("Review the saved rules and start a fresh run without using ChatGPT.");
      $("compareGames").hidden = !job.metrics || !system.comparison;
      $("tryExample").hidden = job.id !== "demo";
      $("pieceHint").hidden = job.id !== "demo" || explored;
      if (changed) {
        tab(job.scoring?.active && job.strength ? "strength" : job.metrics ? "results" : "training");
        $("sheet").scrollTop = 0;
      }
      footnote(job);
      $("loading").hidden = true;
      $("experiment").hidden = false;
    }
    if (redraw || comparisonsChanged) {
      const sourceId = job.id;
      showGameContext(
        job,
        system.comparison && (() => request("/" + sourceId + "/comparison")),
        (metric) => openComparison(null, null, metric),
        (id) => request("/" + id),
      );
    }
    const position = pendingPosition?.id === job.id && job.status === "completed" ? pendingPosition : null;
    await viewer.sync(job, position?.game);
    if (seq === revision && position) {
      const loaded = await viewer.openLinked(position);
      if (seq !== revision) return;
      pendingPosition = null;
      if (!loaded) {
        $("notice").dataset.network = "";
        alertText("notice", "This position isn’t available. Choose a recorded game.");
      }
    }
    if (seq === revision && pendingPair?.id === job.id) {
      const pair = pendingPair;
      pendingPair = null;
      if (job.metrics && system.comparison) await openComparison(pair.peer, pair.replay);
      else {
        $("notice").dataset.network = "";
        alertText("notice", "This run has no final measurements to compare yet.");
      }
    }
    if (seq === revision && $("notice").dataset.network === "1") {
      alertText("notice");
      $("notice").dataset.network = "";
    }
  } catch (e) {
    if (seq === revision) {
      $("notice").dataset.network = "1";
      alertText(
        "notice",
        e.message.includes("fetch") ? "Connection lost. Reconnecting to the local worker…" : e.message,
      );
    }
  } finally {
    if (seq === revision) {
      const delay = document.hidden ? 6000 : running(job) ? 900 : liveRun() ? 2000 : 5500;
      scheduled = setTimeout(refresh, delay);
    }
  }
}
function footnote(current) {
  let note =
    current.id === "demo"
      ? "A recorded preview from the included Four in a Row design."
      : current.profile === "preview"
        ? "A preview is a short check of the game. It’s too early to judge playing strength."
        : current.curriculum
          ? "The controller compares the current model against two earlier checkpoints."
          : "Saved training run.";
  if (current.retest_of)
    note = current.metrics
      ? "Evaluated with saved weights. Open Evaluation to revisit the source run."
      : "This run uses a saved model and skips training.";
  if (current.unreadable) note = "Your saved files are unchanged.";
  if (beforeTraining(current)) note = "Training starts only after the game is playable.";
  if (current.status === "ready") return $("footnote").replaceChildren();
  if (current.status === "needs_input")
    note = "No training started. The draft stays in this run while you edit a new copy.";
  if (current.method === "chatgpt" && running(current) && current.stage === "Implementation") {
    $("footnote").replaceChildren("Using ChatGPT plan", link("Manage usage ↗", usage));
    return;
  }
  if (current.metrics?.truncated > 0)
    note = `${current.metrics.truncated} ${current.metrics.truncated === 1 ? "game" : "games"} reached the move limit without a result.`;
  $("footnote").replaceChildren(node("span", "", note));
}
let explored = false;
function dismissHint() {
  explored = true;
  $("pieceHint").hidden = true;
}
$("viewer").addEventListener("pointerdown", dismissHint, { once: true });
$("viewer").addEventListener("keydown", dismissHint, { once: true });
$("tryExample").onclick = () => openComposer(system.examples["four-in-a-row"]);
window.addEventListener("hashchange", () => {
  pendingPosition = replayLink(location.hash);
  pendingPair = comparisonLink(location.hash);
  selected = pendingPosition?.id || pendingPair?.id || location.hash.slice(1);
  if ($("info").open && $("contents").querySelector(".gameCompare, .loadingCompare")) $("info").close();
  refresh();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refresh();
});

function openComposer(prefill, comparison, source) {
  if (!system) return;
  if (loadingFile) {
    loadingFile.reviewed = true;
    $("fileStatus").hidden = true;
  }
  if (typeof prefill === "string") replaceDraft(prefill, undefined, comparison, source);
  else if (!checked && !pending) inspect();
  else renderConsent(); // A running job may have finished while the draft was closed.
  updateDraftDetails();
  show($("composer"));
  // Keep the editor visible above a touch keyboard.
  if (!$("markdown").value && !matchMedia("(pointer: coarse)").matches) $("markdown").focus();
}
// A textarea displays CRLF as LF. Keep unedited imports byte-identical to
// the CLI and file API so their exact-design cache is available here too.
let importedDraft,
  draftComparison,
  pauseBuild = true;
function compareDraftWith(comparison) {
  draftComparison = comparison;
  pauseBuild = comparison?.pause ?? true;
  $("composerTitle").textContent = comparison?.fresh
    ? "Fresh training"
    : comparison
      ? "Edit design"
      : "New design";
  $("compareDraft").hidden = !comparison?.id;
  $("compareTitle").textContent = comparison?.title || "";
  $("keepComparison").checked = Boolean(comparison?.enabled);
  $("tryLine").hidden = true;
  const line = comparison?.line;
  $("tryLine").lastElementChild.textContent = line?.branchAt
    ? `Retest your variation · Game ${line.number} from move ${line.branchAt}`
    : line?.number
      ? `Replay game ${line.number} to move ${line.moves.length}`
      : line
        ? `Replay the first ${line.moves.length} ${line.moves.length === 1 ? "move" : "moves"}`
        : "";
}
$("keepComparison").onchange = (event) => {
  if (draftComparison) draftComparison = { ...draftComparison, enabled: event.target.checked };
};
function loadDraftText(text) {
  const area = $("markdown");
  area.value = text;
  importedDraft = area.value === text ? null : { text, view: area.value };
}
function draftText() {
  const value = $("markdown").value;
  return value === importedDraft?.view ? importedDraft.text : value;
}
function currentDraft() {
  const text = draftText();
  return text
    ? {
        text,
        name: $("draftName").textContent,
        review: rules.snapshot(),
        comparison: draftComparison,
        pause: pauseBuild,
        plan: draftPlan(options),
      }
    : undefined;
}
function replaceDraft(text, name = "Design.md", comparison, source, fresh) {
  const prior = currentDraft();
  if (source) reusePlan(source, fresh);
  if (
    prior &&
    (prior.text !== text ||
      prior.comparison?.id !== comparison?.id ||
      (source && JSON.stringify(prior.plan) !== JSON.stringify(draftPlan(options))))
  ) {
    priorDrafts.push(prior);
    if (priorDrafts.length > 12) priorDrafts.shift();
    $("restoreDraft").hidden = false;
  }
  $("draftName").textContent = $("draftName").title = name;
  compareDraftWith(comparison);
  return setDraft(text, prior?.text === text ? prior.review : undefined);
}
$("blankDraft").onclick = () => {
  if (submitting || loadingFile?.reading) return;
  replaceDraft("");
  $("composer").scrollTop = 0;
  if (!matchMedia("(pointer: coarse)").matches) $("markdown").focus({preventScroll:true});
  else $("import").focus({preventScroll:true});
};
$("restoreDraft").onclick = () => {
  if (!priorDrafts.length) return;
  const { name, text, review, comparison, plan, pause } = priorDrafts.pop();
  options = restorePlan(options, plan);
  showPlan();
  compareDraftWith(comparison);
  pauseBuild = pause;
  $("restoreDraft").hidden = !priorDrafts.length;
  $("draftName").textContent = $("draftName").title = name;
  setDraft(text, review);
  $("markdown").focus();
};
function setDraft(text, review) {
  rules.invalidate({ replaced: true, restoring: review });
  const area = $("markdown");
  loadDraftText(text);
  area.setSelectionRange(0, 0);
  area.scrollTop = 0;
  beginInspection();
  return inspect();
}
// Keep both build options before the examples in the reading and tab order on phones.
const stackedComposer = matchMedia("(max-width:670px)");
function placeExamples() {
  const host = stackedComposer.matches ? $("composeBody") : $("composer").querySelector(".editPane");
  const shelf = $("presets");
  if (shelf.parentElement === host) return;
  const selected = shelf.contains(document.activeElement) && document.activeElement;
  host.append(shelf);
  if (selected) selected.focus({ preventScroll: true });
}
stackedComposer.addEventListener("change", placeExamples);
function updateDraftDetails() {
  const text = $("markdown").value;
  placeExamples();
  const size = new TextEncoder().encode(draftText()).length;
  $("blankDraft").hidden = $("saveDraft").hidden = size === 0;
  for (const sample of $("presets").querySelectorAll("[data-example]")) {
    const contents = system?.examples[sample.dataset.example];
    if (contents && contents === text)
      sample.setAttribute("aria-current", "true");
    else sample.removeAttribute("aria-current");
  }
  const usage = size < 1024 ? `${size} B` : `${(size / 1024).toFixed(1)} KB`;
  $("draftSize").textContent = size ? `${usage} / 64 KB` : "Markdown · 64 KB maximum";
  $("draftSize").classList.toggle("tooLarge", size > 65536);
}
// Only an explicit build approval sends these settings.
let checkPositions = true;
function planScope(target, row) {
  const title = node("h3", "", "Build with ChatGPT");
  const count = node("p", "buildBudget");
  count.id = "buildBudget";
  count.setAttribute("aria-live", "polite");
  const label = node("label", "buildOption");
  const toggle = node("input");
  toggle.id = "checkPositions";
  toggle.type = "checkbox";
  toggle.checked = checkPositions;
  toggle.disabled = submitting;
  toggle.setAttribute("aria-describedby", count.id);
  label.append(toggle, "Test against the written rules");
  const paint = () => {
    count.textContent = checkPositions
      ? "Up to 5 requests. Studio plays predicted moves locally, then asks ChatGPT to fix or review the engine."
      : "Up to 2 requests. Studio checks the code locally and can ask for one repair.";
  };
  toggle.onchange = () => {
    checkPositions = toggle.checked;
    paint();
  };
  paint();
  target.append(title, label, count);
  if (system.pause_after_build) {
    const option = node("label", "buildOption");
    const pause = node("input");
    pause.id = "pauseBuild";
    pause.type = "checkbox";
    pause.checked = pauseBuild;
    pause.disabled = submitting;
    pause.onchange = () => {
      pauseBuild = pause.checked;
      renderConsent();
      $("pauseBuild")?.focus({ preventScroll: true });
    };
    const line = draftComparison?.line;
    const label = line?.branchAt
      ? "Test your variation before training"
      : line
        ? `Replay move ${line.moves.length} before training`
        : "Playtest before training";
    option.append(pause, label);
    target.append(
      option,
      node(
        "p",
        "",
        pauseBuild
          ? "Try the board and choose a training plan once the game is playable."
          : "A short preview will start automatically once the game is playable.",
      ),
    );
  }
  target.append(
    node(
      "p",
      "",
      "Building uses your ChatGPT plan. Studio sends the design, instructions, code and check results to OpenAI.",
    ),
    node("span", "", (row?.label || "Your account") + " · Plan limits or credits apply. "),
    link("Manage usage ↗", usage),
  );
}
function fitDetails(report) {
  const shape = report.layout === "rings" ? "ring layout" : "grid";
  const largest = report.max_choices_seen;
  const opening = report.opening_search;
  const sequence = report.max_decisions_per_turn_seen;
  const summary = [
    `${report.rows} × ${report.columns} ${shape}`,
    report.stack_levels && `${report.stack_levels} sizes`,
    report.piece_shapes?.length && `${report.piece_shapes.length} piece types`,
    `${report.extra_planes}/20 extra model inputs`,
  ].filter(Boolean);
  return [
    `${report.finished} of ${report.playouts} test games finished. ` + summary.join(" · ") + ".",
    `Observed up to ${largest} legal choices and ${sequence} decision${sequence === 1 ? "" : "s"} per turn.`,
    opening && `With equal move probabilities, ${opening.simulations} simulations visited ${opening.visited} of ${opening.legal} opening choices.`,
    opening && !opening.reached_turn_end && "The search never finished the first turn. Narrow the choices or use a deeper search before trusting the score.",
    sequence > 1 && opening?.reached_turn_end && "The search reached a full turn. Check the handover in Try the rules.",
    report.finished < report.playouts && "Some tests ran out of decisions. Check the ending and any repetition rule.",
    report.engine && `Local timing without AI. ${engineReading(report.engine)}.`,
    engineTiming(report.engine),
  ].filter(Boolean).join(" ");
}

let validation;
$("validateDraft").onclick = async () => {
  const current = checked;
  if (!current || validation?.pending || loadingFile?.reading) return;
  const markdown = draftText();
  validation = { pending: true };
  renderConsent();
  try {
    const report = await request("/validate", { markdown });
    if (current !== checked) return;
    if (report.digest !== current.digest) throw new Error("The draft changed. Check it again.");
    validation = { text: fitDetails(report) };
  } catch (error) {
    if (current !== checked) return;
    validation = { error: error.message };
  }
  renderConsent();
};

function renderConsent() {
  $("blankDraft").disabled = $("allExamples").disabled = !!loadingFile?.reading || submitting;
  // A file provider may still be fetching the chosen design. Keep the
  // earlier draft intact but don't let its actions run during the handoff.
  if (loadingFile?.reading) {
    lockDraftActions("Reading file…");
    $("start").hidden = false;
    $("implementation").hidden = true;
    return;
  }
  if (pending) return;
  rules.bind(checked, system?.chatgpt);
  $("composeBody").removeAttribute("aria-busy");
  $("ruleHint").disabled = false;
  $("draftState").textContent =
    checked?.method === "chatgpt" ? $("ruleHintTitle").textContent : methods[checked?.method] || "";
  const target = $("implementation");
  const canSend = system?.chatgpt.active;
  const needsPlan = checked?.method === "chatgpt";
  const busy = runs.some(running);
  $("draftTraining").hidden = !checked || needsPlan;
  $("validateDraft").hidden = !["embedded", "cached"].includes(checked?.method);
  $("validateDraft").disabled = !!validation?.pending || submitting;
  $("validateDraft").textContent = validation?.pending ? "Checking rules and speed…" : "Check engine fit";
  $("draftFit").hidden = !validation;
  $("draftFit").className = validation?.error ? "notice" : "hint";
  $("draftFit").textContent = validation?.text || validation?.error || "";
  const blank = !draftText().trim();
  $("manual").hidden = !(blank || needsPlan) || rules.loading;
  $("copyPrompt").disabled = $("addCode").disabled = submitting || $("manual").hidden;
  $("handoffHint").textContent = blank
    ? "Copy the prompt into your coding agent. Describe your game there, then paste its reply here."
    : "The prompt includes your rules and Studio’s instructions. Give it to your coding agent, then paste the reply here.";
  $("tryDraft").hidden = !checked || needsPlan;
  $("tryDraft").disabled = submitting;
  $("keepComparison").disabled = submitting;
  $("tryLine").hidden = $("tryDraft").hidden || !draftComparison?.line;
  $("tryLine").disabled = submitting;
  $("copyPrompt").textContent = "Copy prompt";
  const unanswered = needsPlan && rules.blocked;
  $("start").disabled =
    !checked ||
    !!validation?.pending ||
    submitting ||
    (needsPlan && rules.loading) ||
    (!unanswered && (busy || Boolean(needsPlan && !canSend)));
  const label = options.profile === "preview" ? "Start preview" : "Start training";
  const needsConnection = needsPlan && !canSend && !unanswered && !busy;
  $("start").textContent = submitting
    ? "Starting…"
    : needsPlan && rules.loading
      ? "Checking rules…"
      : unanswered
        ? "Review questions"
        : busy
          ? "Another run is active"
          : needsPlan && canSend
            ? system.pause_after_build && pauseBuild
              ? "Build and playtest"
              : "Build and preview"
            : label;
  if (!$("start").disabled && !unanswered && unavailableDevice())
    $("start").textContent = "Choose available devices";
  else if (!$("start").disabled && !unanswered && missingReference())
    $("start").textContent = "Choose an index reference";
  $("start").hidden = !checked || Boolean(needsConnection);
  target.hidden = false;
  target.replaceChildren();
  if (!checked) {
    if (blank) {
      const intro = node("div", "draftIntro");
      intro.append(node("h3", "", "Start with the rules"));
      const sample = sampleDrafts.find(({key}) => system.examples[key]);
      intro.append("Write your rules, choose a file");
      if (sample) {
        const load = button("load sample rules", () => loadSample(sample), "link");
        intro.append(" or ", load);
      }
      intro.append(".");
      target.append(
        intro,
        node("h3", "", "Build with ChatGPT"),
        node("p", "", "Studio uses your ChatGPT plan to build and test your game. You decide when to send your rules."),
      );
      if (!canSend) target.append(button("Connect to ChatGPT", openAccount, "primary connectAction"));
      else target.append(node("strong", "", "Connected · Add rules to begin."));
    }
    return;
  }
  if (needsPlan) {
    const scope = checked.review?.questions?.find((q) => q.kind === "scope");
    if (unanswered && !rules.loading) {
      target.append(
        node("strong", "", scope ? "Unsupported as written" : "Check the rules first"),
        node(
          "p",
          "",
          scope?.question || "Review each question and add your answers to the draft. Editing your answers stays local.",
        ),
      );
      if (!scope) {
        target.append(node("h3", "afterReview", "Build with ChatGPT"));
        if (!canSend) target.append(button("Connect to ChatGPT", openAccount, "link"));
        else target.append(node("p", "", "Review the questions to continue with your ChatGPT plan."));
      }
    } else if (canSend) {
      const row = system.chatgpt.accounts.find((a) => a.id === canSend);
      planScope(target, row);
    } else {
      target.append(
        node("h3", "", "Build with ChatGPT"),
        node(
          "p",
          "",
          "Studio builds and tests the game using your ChatGPT plan. You can try it before training. Connecting keeps your draft local.",
        ),
        button("Connect to ChatGPT", openAccount, "primary connectAction"),
      );
    }
  } else {
    target.append(
      node("h3", "", "Ready to play"),
      node("p", "", {
        embedded: "This file includes game code. You can play and train locally without an account.",
        builtin: "Studio includes the rules for this game. You can play and train locally without an account.",
        cached: "Studio found a local build for these rules. Edit them to build a new version with ChatGPT or your own agent.",
      }[checked.method]),
    );
    if (checked.method === "embedded") {
      const { main, code } = gameSections($("markdown").value);
      const edits = node("div", "codeOptions");
      if (main && code)
        edits.append(
          button(
            "Edit written rules",
            () => {
              if (pending || !checked) return;
              replaceDraft(main, $("draftName").textContent, draftComparison);
              $("markdown").focus();
            },
            "link",
          ),
        );
      if (code) edits.append(button("Jump to code", jumpToRules, "link"));
      if (main && code) target.append(
        node("p", "", "To change how it plays, edit the written rules and rebuild with ChatGPT or your own agent."),
      );
      target.append(edits);
    }
  }
  for (const hint of checked.review?.guidance || []) {
    const item = node("p", "fitNote");
    item.append(node("strong", "", hint.title), hint.detail);
    target.append(item);
  }
  if (busy)
    target.append(
      node("p", "", "Stop the active run or wait for it to finish. You can keep editing here."),
    );
  if (missingReference())
    target.append(node("p", "", "The saved reference is unavailable. Choose a new one in Run settings."));
  else if (options.reference_id)
    target.append(node("p", "", "Reference · " + runs.find((r) => r.id === options.reference_id)?.title));
}
function beginInspection() {
  validation = undefined;
  checked = undefined;
  pending = true;
  alertText("composeError");
  alertText("draftError");
  $("retryCheck").hidden = true;
  $("markdown").removeAttribute("aria-invalid");
  updateDraftDetails();
  lockDraftActions("Checking locally…");
}
function lockDraftActions(message) {
  $("composeBody").setAttribute("aria-busy", "true");
  $("draftTraining").hidden = true;
  $("draftFit").hidden = $("validateDraft").hidden = true;
  $("copyPrompt").disabled = $("addCode").disabled = $("ruleHint").disabled = $("start").disabled = true;
  $("tryDraft").disabled = true;
  $("tryLine").disabled = true;
  for (const action of $("implementation").querySelectorAll(".codeOptions button")) action.disabled = true;
  $("start").textContent = $("draftState").textContent = message;
}

async function inspect() {
  clearTimeout(checking);
  const id = ++draftVersion;
  const markdown = draftText();
  if (!pending) beginInspection();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 12000);
  try {
    if (!markdown.trim()) return;
    if (new TextEncoder().encode(markdown).length > 65536)
      throw new Error("Shorten the design to 64 KB or less, then try again.");
    const info = await request("/inspect", { markdown }, {}, controller.signal);
    if (id === draftVersion) {
      checked = info;
      return info;
    }
  } catch (e) {
    if (id === draftVersion) {
      const invalid = e.status === 400 || e.status === 422 || $("draftSize").classList.contains("tooLarge");
      if (invalid) {
        $("markdown").setAttribute("aria-invalid", "true");
        alertText("draftError", e.message);
      } else {
        alertText(
          "draftError",
          "The local check didn’t finish. Your draft is here. Check that Studio is running and try again.",
        );
        $("retryCheck").hidden = false;
      }
    }
  } finally {
    clearTimeout(timeout);
    if (id === draftVersion) {
      pending = false;
      renderConsent();
    }
  }
}
// Only the read-only local check can be retried here. A fresh click on
// Start is required even if a dropped file would normally start a preview.
$("retryCheck").onclick = inspect;
$("markdown").oninput = () => {
  rules.invalidate();
  draftVersion++;
  beginInspection();
  clearTimeout(checking);
  checking = setTimeout(inspect, 280);
};
$("copyPrompt").onclick = async () => {
  const version = draftVersion;
  try {
    const markdown = draftText();
    const { prompt } = await request("/prompt", markdown.trim() ? { markdown } : undefined);
    if (version !== draftVersion) return;
    try {
      await navigator.clipboard.writeText(prompt);
      if (version === draftVersion) $("copyPrompt").textContent = "Prompt copied";
    } catch {
      if (version !== draftVersion) return;
      download(prompt, "implementation-prompt.md");
      $("copyPrompt").textContent = "Prompt downloaded";
    }
  } catch (e) {
    if (version === draftVersion) fail(e);
  }
};
$("tryDraft").onclick = () => tryRules(draftText(), request);
$("tryLine").onclick = () => {
  if (!draftComparison?.line || pending || !checked || checked.method === "chatgpt") return;
  tryRules(draftText(), request, null, draftComparison.line);
};
$("addCode").onclick = () => {
  const version = draftVersion;
  const code = node("textarea");
  code.id = "gameCode";
  code.spellcheck = false;
  code.autocapitalize = "none";
  code.setAttribute("autocorrect", "off");
  code.setAttribute("aria-label", "Game code");
  code.placeholder = "Paste the JavaScript or the reply with one selfplay-js block.";
  const error = node("div", "notice");
  error.hidden = true;
  error.setAttribute("role", "alert");
  code.oninput = () => (error.hidden = true);
  const add = button(
    "Add to draft",
    () => {
      const draft = currentDraft();
      try {
        if (version !== draftVersion) throw new Error("The draft changed. Reopen Paste code to use the current draft.");
        const text = withGameCode($("markdown").value, code.value);
        $("info").close();
        replaceDraft(text, draft?.name, draft?.comparison);
        if (draft) $("markdown").scrollTop = $("markdown").scrollHeight;
      } catch (e) {
        error.textContent = e.message;
        error.hidden = false;
        error.scrollIntoView({ block: "nearest" });
      }
    },
    "primary",
  );
  info(
    "Paste game code",
    draftText().trim()
      ? "Studio keeps your written rules and adds the code below them. You choose when to start."
      : "Paste the full reply to include the game’s title and rules. You can also paste just the code.",
    code,
    error,
    add,
  );
  if (!matchMedia("(pointer: coarse)").matches) code.focus();
};
async function submit(allowPlan = false, restore) {
  if (submitting || loadingFile?.reading || !checked) return;
  const markdown = draftText();
  const comparison = draftComparison?.enabled ? draftComparison : null;
  const use_chatgpt = allowPlan && checked.method === "chatgpt";
  if (!use_chatgpt && checked.method === "chatgpt") return openComposer();
  if (use_chatgpt && (!system.chatgpt.active || rules.loading || rules.blocked)) return;
  const pause = use_chatgpt && system.pause_after_build && pauseBuild;
  const line = pause ? draftComparison?.line : null;
  submitting = true;
  renderConsent();
  alertText("composeError");
  try {
    // A previous draft may have a long or unlimited budget. A prose build
    // can only start a preview until the user sees the playable game.
    const plan = use_chatgpt
      ? restorePlan(options, { profile: "preview", seed: options.seed, reference_id: options.reference_id })
      : options;
    const created = await request("", {
      ...plan,
      compare_with: comparison?.id,
      warm_next: options.profile === "preview" && !use_chatgpt ? options.warm_next : undefined,
      markdown,
      use_chatgpt,
      expected_connection: use_chatgpt ? system.chatgpt.active : undefined,
      build_mode: use_chatgpt && checkPositions ? "agent" : undefined,
      pause_after_build: pause || undefined,
      playtest_moves: line?.moves,
    });
    if (pause) checkedBuild.remember(created.id, line);
    if (comparison?.line?.number && !comparison.line.branchAt && created.compare_with === comparison.id) {
      // Remember the game and move in this tab, without retaining its board or action list.
      try {
        const { number, moves } = comparison.line;
        const hash = comparisonHash(created.id, comparison.id, {
          id: comparison.id,
          game: number,
          move: moves.length,
        });
        sessionStorage.setItem("studio.edit." + created.id, hash);
      } catch {
        // A private browser may block session storage. The comparison still works.
      }
    }
    if ($("composer").open) $("composer").close();
    // Keep edits made while starting. A designer can try an example or load
    // another file from the editor without losing the design it replaced.
    if (draftText() === markdown) {
      priorDrafts = priorDrafts.filter((d) => !markdown.includes(d.text));
      if (!restore) {
        const samples = Object.values(system.examples);
        restore =
          priorDrafts
            .slice()
            .reverse()
            .find((d) => !samples.includes(d.text)) || priorDrafts.at(-1);
      }
      if (restore) priorDrafts = priorDrafts.filter((d) => d.text !== restore.text);
      $("restoreDraft").hidden = !priorDrafts.length;
      $("draftName").textContent = $("draftName").title = restore?.name || "Design.md";
      loadDraftText(restore?.text || "");
      compareDraftWith(restore?.comparison);
      if (restore) pauseBuild = restore.pause ?? pauseBuild;
      rules.invalidate({ replaced: true, restoring: restore?.review });
      updateDraftDetails();
      checked = undefined;
      if (restore) {
        options = restorePlan(options, restore.plan);
        showPlan();
      }
    }
    alertText("notice");
    choose(created.id);
  } catch (e) {
    if (!$("composer").open) openComposer();
    const sameDraft = draftText() === markdown;
    if (sameDraft && e.review && checked?.method === "chatgpt") rules.open(e.review);
    else {
      // The plan and its error can sit below the fold on a phone.
      alertText(
        "composeError",
        sameDraft ? e.message : "The previous design couldn’t start. Your edits are unchanged.",
      );
      $("composeError").scrollIntoView({ block: "nearest" });
    }
  } finally {
    submitting = false;
    renderConsent();
  }
}
$("start").onclick = () => {
  if (checked?.method === "chatgpt" && rules.blocked) rules.open();
  else if (unavailableDevice() || missingReference()) settings();
  else submit(true);
};
$("saveDraft").onclick = () => {
  const name = $("draftName").textContent.replace(/\.(?:md|markdown)$/i, "");
  download(draftText(), `${name || "design"}.md`);
};
$("write").onclick = () => openComposer();
$("browse").onclick = $("import").onclick = () => $("file").click();
function fileError(error) {
  if (!$("composer").open) return fail(error);
  alertText("draftError", error.message);
  $("draftError").scrollIntoView({ block: "nearest" });
}
async function upload(files) {
  if (loadingFile || submitting) return;
  // Only a direct drop on the table can start a preview. Closing the editor
  // during a slow file read or inspection must never authorize a run.
  const inEditor = $("composer").open;
  const reviewFirst = runs.some(running) || options.profile !== "preview";
  const priorVersion = draftVersion;
  const source = files[0];
  if (files.length !== 1 || !/\.(md|markdown)$/i.test(source.name) || source.size > 65536 || !source.size) {
    return fileError(new Error("Choose one non-empty .md or .markdown file up to 64 KB."));
  }
  const operation = { reviewed: inEditor, reading: true };
  loadingFile = operation;
  $("import").disabled = true;
  $("importLabel").textContent = "Reading…";
  renderConsent();
  $("fileName").textContent = source.name;
  $("fileStage").textContent = "Reading file…";
  $("reviewFile").hidden = true;
  $("fileStatus").hidden = inEditor;
  try {
    alertText("notice");
    let bytes, timer;
    try {
      bytes = await Promise.race([
        source.arrayBuffer(),
        new Promise((_, reject) => {
          timer = setTimeout(reject, 30000);
        }),
      ]);
    } catch {
      throw new Error("Couldn’t read this file. Save a copy on this device and choose it again.");
    } finally {
      clearTimeout(timer);
    }
    let text;
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    } catch {
      throw new Error("Save the Markdown file in UTF-8 and choose it again.");
    }
    if (!text.trim()) throw new Error("This file is blank. Choose a Markdown file with game rules.");
    if (draftVersion !== priorVersion)
      throw new Error(
        "Your draft changed while the file was loading. Choose the file again to replace it.",
      );
    const prior = currentDraft();
    $("fileStage").textContent = "Checking rules locally…";
    $("reviewFile").hidden = false;
    operation.reading = false;
    const inspection = replaceDraft(text, source.name, inEditor ? draftComparison : undefined);
    const loadedVersion = draftVersion;
    const local = await inspection;
    if (operation.reviewed || $("composer").open || loadedVersion !== draftVersion) return;
    if (
      reviewFirst ||
      !local ||
      local.method === "chatgpt" ||
      unavailableDevice() ||
      missingReference() ||
      runs.some(running) ||
      options.profile !== "preview"
    ) {
      show($("composer"));
    } else {
      $("fileStage").textContent = "Starting preview…";
      $("reviewFile").hidden = true;
      await submit(false, prior);
    }
  } catch (e) {
    fileError(e);
  } finally {
    loadingFile = false;
    $("fileStatus").hidden = true;
    $("import").disabled = false;
    $("importLabel").textContent = "Choose file";
    if (operation.reading) renderConsent();
  }
}
$("reviewFile").onclick = () => openComposer();
$("file").onchange = () => {
  const files = Array.from($("file").files);
  $("file").value = "";
  if (files.length) upload(files);
};
let dragDepth = 0;
for (const name of ["dragover", "dragenter", "dragleave", "drop"])
  window.addEventListener(name, (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    if (name === "dragenter") dragDepth++;
    if (name === "dragleave") dragDepth = Math.max(0, dragDepth - 1);
    if (name === "drop") {
      dragDepth = 0;
      if (!document.querySelector("dialog[open]:not(#composer)")) upload([...e.dataTransfer.files]);
    }
    const inEditor = $("composer").open;
    const allowed = !submitting && !loadingFile && !document.querySelector("dialog[open]:not(#composer)");
    if (name === "dragover") e.dataTransfer.dropEffect = allowed ? "copy" : "none";
    $("composer").classList.toggle("receiving", Boolean(dragDepth && allowed && inEditor));
    $("dropOverlay").hidden = !dragDepth || !allowed || inEditor;
    if (!$("dropOverlay").hidden && name === "dragenter") {
      const auto =
        options.profile === "preview" && !runs.some(running) && !unavailableDevice() && !missingReference();
      $("dropAction").textContent = auto ? "Drop your design" : "Drop to review";
      $("dropDetails").textContent = auto
        ? "Known rules start a preview. New designs open for review."
        : "Check the rules and settings before starting.";
    }
  });
window.addEventListener("dragend", resetDrop);
window.addEventListener("blur", resetDrop);
function resetDrop() {
  dragDepth = 0;
  $("dropOverlay").hidden = true;
  $("composer").classList.remove("receiving");
}
$("template").onclick = () => download(draftTemplate, "design.md");

async function getDesign(id) {
  if (id === "demo") return system.examples["four-in-a-row"];
  return raw(`${endpoint}/${id}/design.md`);
}
function reuseDevices(current) {
  // Editing a past CPU run must not displace a chosen accelerator.
  if (preferredDevices) return;
  options.device = current.requested_device || current.device || "auto";
  options.search_device = current.requested_search_device || current.search_device || "same";
}
// An edit starts a new training run. Keep the saved training budget and seed
// across reloads while honoring devices explicitly chosen on this computer.
function reusePlan(current, fresh) {
  if (current.id === "demo" || !Object.hasOwn(system.profiles, current.profile)) return;
  options.profile = current.profile;
  reuseDevices(current);
  const seed = fresh?.seed ?? current.training_seed ?? current.seed;
  if (Number.isInteger(seed)) options.seed = seed;
  else delete options.seed;
  for (const key of fields) {
    delete options[key];
    if (current.custom_budget && current[key] != null) options[key] = current[key];
  }
  if (current.metrics) {
    const id = current.metrics.reference?.reference_run;
    delete options.reference_id;
    if (/^[0-9a-f]{32}$/.test(id)) options.reference_id = id;
  }
  showPlan();
}
function draftSource(current) {
  const peer = current.status === "completed" ? current.id : current.compare_with;
  const source = runs.find((r) => r.id === peer && r.status === "completed");
  const playtest = checkedBuild.prior(current);
  if (!source) return playtest;
  return {
    id: source.id,
    title: source.title,
    enabled: true,
    ...(playtest || { line: captureLine(viewer, source.id) }),
  };
}
function showRevisionAction(current) {
  const edit = $("changeDesign");
  const pair = $("compareOriginal");
  const ready =
    system.comparison && current.status === "completed" && current.metrics && current.id !== "demo";
  const paired =
    ready &&
    current.compare_with &&
    runs.find((r) => r.id === current.compare_with && r.status === "completed");
  edit.hidden = !ready || current.game !== "designed" || !current.artifacts?.includes("design.md");
  pair.hidden = !paired;
  viewer.revise = edit.hidden ? null : (line) => editSaved("revision", undefined, line);
  if (!edit.hidden) {
    const text = paired ? "Edit again" : "Edit and compare";
    if (edit.firstElementChild.textContent !== text) edit.firstElementChild.textContent = text;
    edit.onclick = () => viewer.revise?.();
  }
  if (paired) {
    const text = "Compare with " + (paired.title === current.title ? "the previous run" : paired.title);
    if (pair.firstElementChild.textContent !== text) pair.firstElementChild.textContent = text;
    pair.onclick = () => openComparison(paired.id);
  }
}
async function editSaved(mode, fresh, line) {
  const current = job;
  const previous = draftVersion;
  if (mode === "revision" || fresh) viewer.pause();
  const comparison = draftSource(current);
  if (line) {
    if (!comparison || (current.status !== "ready" && comparison.id !== current.id)) return;
    comparison.line = line;
  }
  const reuse = mode === "reuse";
  if (reuse && !current.can_reuse_rules) return;
  try {
    const playable = reuse || fresh?.file === "game.md";
    const design = playable
      ? await raw(`${endpoint}/${current.id}/game.md${reuse ? "?reuse=true" : ""}`)
      : await getDesign(current.id);
    if (job.id !== current.id || draftVersion !== previous || $("composer").open) return;
    if (reuse && !job.can_reuse_rules) return;
    if (fresh && comparison) comparison.fresh = true;
    show($("composer"));
    const info = await replaceDraft(design, playable ? "game.md" : undefined, comparison, current, fresh);
    if (mode === "review" && $("composer").open && info?.method === "chatgpt") rules.open(current.review);
  } catch (e) {
    fail(e);
  }
}
$("reviewRun").onclick = () => editSaved("review");
$("editFailed").onclick = () => editSaved("edit");
const reuseRules = button("Reuse validated rules", () => editSaved("reuse"), "primary");
reuseRules.hidden = true;
reuseRules.setAttribute("aria-haspopup", "dialog");
$("editFailed").before(reuseRules, " ");
$("viewDesign").onclick = async () => {
  const current = job;
  viewer.pause();
  const comparison = draftSource(current);
  try {
    const design = await getDesign(current.id);
    const { main, code: rules } = gameSections(design);
    const parts = [node("div", "designText", main.trim())];
    if (current.build_mode === "agent") {
      const build = node("div", "designBuild");
      build.dataset.run = current.id;
      renderBuild(build, job?.id === current.id ? job : current);
      parts.unshift(build);
    }
    if (current.notes && current.game === "designed")
      parts.push(node("h3", "", "Implementation notes"), current.notes);
    if (rules || current.artifacts?.includes("rules.js")) {
      const code = rules ? rules.trim() : await raw(`${endpoint}/${current.id}/rules.js`);
      const details = node("details");
      details.append(node("summary", "", "Game rules · JavaScript"), node("pre", "", code));
      parts.push(details);
    }
    function editCopy(contents) {
      $("info").close();
      openComposer(contents, comparison, current);
    }
    parts.push(button(rules ? "Edit full file" : "Edit and run", () => editCopy(design), "primary"));
    if (rules && main) {
      parts.push(
        button("Edit written rules", () => editCopy(main)),
        "This opens a copy without the code. Rebuild the edited rules with ChatGPT or your own agent.",
      );
    }
    info("Game design", ...parts);
  } catch (e) {
    fail(e);
  }
};
$("compareGames").onclick = () => openComparison();
async function openComparison(peer, linkedReplay, historyMetric) {
  const id = job.id;
  const pending = node("p", "loadingCompare", "Loading comparisons…");
  info("Compare games", pending);
  try {
    const data = await request("/" + id + "/comparison");
    if (!$("info").open || !pending.isConnected) return;
    if (job?.id !== id) {
      $("info").close();
      return;
    }
    if (peer && !data.local.some((row) => row.id === peer)) {
      pending.textContent = "The other run isn’t available on this computer.";
      return;
    }
    if (peer) data.focusPeer = peer;
    if (historyMetric) data.historyMetric = historyMetric;
    if (job.retest_of) data.peerId = job.retest_of;
    const align =
      $("retest").hidden || $("retest").disabled
        ? null
        : (peer) => {
            $("info").close();
            if (job.id !== id || runs.some(running)) {
              alertText("notice", "Open the saved run once the active worker has finished.");
              return;
            }
            retest(job, runs, preferredDevices)?.(peer);
          };
    compareGames(
      data,
      (next) => {
        $("info").close();
        choose(next);
      },
      align,
      (other) => pairActions(data.selected, other, !peer, other.id === peer ? linkedReplay : null),
      (runId) => request("/" + runId + "/turns"),
    );
    if (linkedReplay) {
      const target = $("contents").querySelector(".ruleReplay summary");
      if (target) {
        target.focus({ preventScroll: true });
        target.scrollIntoView({ block: "center" });
      } else {
        const unavailable = node(
          "p",
          "pairCaution",
          "These rules cannot be replayed together on this computer.",
        );
        $("contents").prepend(unavailable);
      }
    }
  } catch (error) {
    pending.textContent = error.message;
  }
}

function pairActions(selected, other, useCurrentReplay, linkedReplay) {
  const actions = node("div", "pairActions");
  let shared;
  const query = reportQuery(selected, other);
  const hint = node("small");
  hint.setAttribute("role", "status");
  const detail = node(
    "small",
    "",
    selected.label === other.label
      ? "Saves replays from this run and only a summary of the other run."
      : `The file includes ${selected.label} replays and a summary of ${other.label}.`,
  );
  const copy = button(
    "Copy local link",
    async () => {
      const local = new URL(location.pathname, location.origin);
      const position = shared?.position();
      local.hash = comparisonHash(selected.id, other.id, position);
      try {
        await navigator.clipboard.writeText(local.href);
        hint.textContent = position
          ? `Link to game ${position.game}, move ${position.move} copied. It opens on this computer.`
          : "Comparison link copied. It opens on this computer.";
      } catch {
        const field = node("input");
        field.readOnly = true;
        field.value = local.href;
        field.setAttribute("aria-label", "Comparison link for this computer");
        copy.replaceWith(field);
        field.select();
      }
    },
    "link",
  );
  copy.append(icon("arrow"));
  const save = button(
    "Save comparison",
    async () => {
      save.disabled = true;
      try {
        const position = shared?.position();
        if (shared?.box.open && !position?.fingerprint) {
          hint.textContent = "Wait for both boards to load, or close the replay to omit it.";
          return;
        }
        const replay = position && {
          source: position.id === selected.id ? "this" : "other",
          number: position.game,
          move: position.move,
          fingerprint: position.fingerprint,
        };
        hint.textContent = replay
          ? "Checking and saving both boards…"
          : "Preparing the offline comparison…";
        await saveReport(selected.id, selected.label, query, "comparison", replay);
        hint.textContent = "Comparison saved. Open the HTML file in a browser.";
      } catch (error) {
        hint.textContent = error.message || "Could not save this comparison.";
      } finally {
        save.disabled = false;
      }
    },
    "link",
  );
  save.append(icon("export"));
  actions.append(save, copy, detail, hint);
  if (!other.can_replay_rules) return actions;
  const initial = useCurrentReplay ? Number(new URLSearchParams(query).get("game")) : 0;
  const holder = document.createDocumentFragment();
  let target = linkedReplay;
  if (!target && job.compare_with === other.id) {
    try {
      const saved = comparisonLink(sessionStorage.getItem("studio.edit." + selected.id));
      if (saved?.id === selected.id && saved.peer === other.id) target = saved.replay;
    } catch {
      // Use the ordinary start position if storage is unavailable.
    }
  }
  shared = ruleReplay(selected, other, initial, request, playOtherRules, target);
  const summaryOnly = detail.textContent;
  shared.box.addEventListener("toggle", () => {
    detail.textContent = shared.box.open
      ? "Includes this run’s replays, the other summary and both boards. Close the shared replay to leave it out."
      : summaryOnly;
    hint.textContent = "";
  });
  holder.append(shared.box, actions);
  return holder;
}

function playOtherRules(line) {
  tryRules(undefined, request, null, line);
}

async function saveReport(id, title, query, suffix, replay) {
  const options = { cache: "no-store" };
  if (replay) {
    options.method = "POST";
    options.headers = { "X-Selfplay": "studio", "Content-Type": "application/json" };
    options.body = JSON.stringify(replay);
  }
  const response = await fetch(endpoint + "/" + id + "/report.html" + query, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "Could not prepare this report.");
  }
  const filename = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  download(await response.blob(), (filename || "selfplay") + "-" + suffix + ".html", "text/html");
}
function reportQuery(current, other) {
  const params = new URLSearchParams();
  if (viewer.job?.id === current.id && viewer.last?.startsWith("g") && !viewer.loading) {
    params.set("game", viewer.last.slice(1));
    params.set("move", viewer.cursor);
  }
  if (other) params.set("compare", other.id);
  const query = params.toString();
  return query ? "?" + query : "";
}

function reportDownload(current) {
  const query = reportQuery(current);
  const detail = node("small", "", "Open offline · Title, results and evaluation replays");
  const label = node("span", "", "Interactive report");
  const status = node("small");
  status.setAttribute("role", "status");
  status.hidden = true;
  label.append(detail, status);
  const action = button(
    "",
    async () => {
      action.disabled = true;
      status.hidden = false;
      status.textContent = "Preparing the HTML file…";
      try {
        await saveReport(current.id, current.title, query, "report");
        status.textContent = "Report ready. Open the saved file in a browser.";
      } catch (error) {
        status.textContent = error.message || "Could not save this report. Try again.";
      } finally {
        action.disabled = false;
      }
    },
    "download",
  );
  action.id = "portableReport";
  action.append(label, icon("export"));
  return action;
}

function moveLink(current) {
  if (viewer.job?.id !== current.id || !viewer.last?.startsWith("g") || viewer.loading) return [];
  const n = Number(viewer.last.slice(1));
  const move = viewer.cursor;
  const local = new URL(location.pathname, location.origin);
  local.hash = `${current.id}/game/${n}/move/${move}`;
  const position = `Game ${n} · Move ${move} · This computer only`;
  const label = node("span", "", "Copy link to position");
  const hint = node("small", "", position);
  hint.setAttribute("role", "status");
  label.append(hint);
  const control = button(
    "",
    async () => {
      try {
        await navigator.clipboard.writeText(local.href);
        hint.textContent = "Link copied · " + position;
      } catch {
        const field = node("input");
        field.readOnly = true;
        field.value = local.href;
        field.setAttribute("aria-label", "Link to this move on this computer");
        control.replaceWith(field);
        field.select();
      }
    },
    "download",
  );
  control.id = "copyPosition";
  control.append(label, icon("arrow"));
  return [control];
}
$("download").onclick = () => {
  const current = job;
  viewer.pause();
  if (current.id === "demo") {
    info(
      "Export example",
      "These files come from the bundled CPU preview.",
      reportDownload(current),
      ...printOption(viewer, info, current),
      ...moveLink(current),
      button("Download metrics", () =>
        download(JSON.stringify(current.metrics, null, 2), "summary.json", "application/json"),
      ),
      button("Download design", () => download(system.examples["four-in-a-row"], "four-in-a-row.md")),
    );
    return;
  }
  const artifacts = current.artifacts || [];
  const anchors = Object.keys(labels)
    .filter((name) => artifacts.includes(name))
    .map((name) => {
      const a = node("a", "download");
      a.href = `${endpoint}/${current.id}/${name}`;
      a.download = name;
      const offline =
        name === "game.md" || (name === "design.md" && ["builtin", "embedded"].includes(current.method));
      const desc = node("span", "", offline ? "Playable Markdown" : labels[name]);
      desc.append(node("small", "", offline ? name + " · Run offline in Studio" : name));
      a.append(desc, icon("export"));
      return a;
    });
  if (current.status === "completed" && artifacts.includes("games.jsonl"))
    anchors.unshift(reportDownload(current), ...printOption(viewer, info, current), ...moveLink(current));
  else anchors.unshift(...printOption(viewer, info, current));
  info("Run files", ...anchors);
};
$("stop").onclick = () => {
  const current = job;
  const action = current.stopping ? "Force stop" : "Stop run";
  const msg =
    current.method === "chatgpt" && current.stage === "Implementation"
      ? "Stop implementation and skip further requests. A request already sent to OpenAI may count toward your plan."
      : current.stopping
        ? "Request immediate interruption. Unsaved training progress may be lost."
        : current.curriculum && current.curriculum_id
          ? "Studio will save progress at the next safe point. You can resume from the last checkpoint."
          : "This will end the run. Saved replays stay in your history.";
  info(
    action + "?",
    msg,
    button(
      action,
      async () => {
        $("info").close();
        try {
          await request("/" + current.id + "/stop", {
            attempt: current.resumed ?? current.train_started ?? current.created,
            force: Boolean(current.stopping),
          });
          refresh();
        } catch (e) {
          fail(e);
        }
      },
      "stop",
    ),
  );
};
$("resume").onclick = async () => {
  $("resume").disabled = true;
  try {
    await request("/" + job.id + "/resume", {});
    refresh();
  } catch (e) {
    fail(e);
  } finally {
    $("resume").disabled = Boolean(job.resumeBlocked);
  }
};
function signInButton(id) {
  const form = node("form");
  form.method = "post";
  form.target = "_blank";
  form.rel = "noopener";
  form.action = endpoint + "/connect" + (id ? "?registration=" + encodeURIComponent(id) : "");
  const b = node("button", "signIn", "Continue with ChatGPT");
  b.setAttribute("data-oai-siwc-button", "");
  const image = node("img");
  image.src = "/static/chatgpt-logo-white.svg";
  image.alt = "";
  b.prepend(image);
  form.append(b);
  return form;
}
function renderAccount() {
  const { chatgpt: account } = system;
  $("accounts").replaceChildren();
  $("connect").replaceChildren();
  if (account.error) {
    alertText("identityAlert", account.error);
    return;
  }
  if (location.hostname !== "127.0.0.1") {
    $("connect").append(link("Open the sign-in address ↗", "http://127.0.0.1:" + location.port + "/"));
    return;
  }
  if (account.needs_pairing) {
    const secret = node("input");
    secret.type = "password";
    secret.autocomplete = "off";
    secret.setAttribute("aria-label", "Studio pairing key");
    secret.placeholder = "Paste pairing key";
    const pair = button("Pair this browser", async () => {
      if (!secret.value.trim()) return secret.focus();
      pair.disabled = true;
      try {
        const key = secret.value.trim();
        secret.value = "";
        await request("/pair", {}, { "X-Selfplay-User": key });
        alertText("identityAlert");
        await loadSystem();
      } catch {
        alertText("identityAlert", "Pairing failed. Use the private local.key file on this computer.");
        secret.focus();
      } finally {
        pair.disabled = false;
      }
    });
    const row = node("form", "pair row");
    row.onsubmit = (e) => {
      e.preventDefault();
      if (!pair.disabled) pair.click();
    };
    row.append(secret, pair);
    $("accounts").append(
      node(
        "p",
        "",
        "You already connected on this computer. Paste the Studio pairing key from your local file to authorize this browser.",
      ),
      node("code", "", "~/.config/selfplay-studio/local.key"),
      row,
    );
    return;
  }
  for (const record of account.accounts) {
    const row = node("div", "accountRow");
    const state = record.needs_consent
      ? " · Plan disabled"
      : record.id === account.active
        ? " · Active"
        : "";
    row.append(node("span", "", record.label + state));
    row.classList.toggle("active", record.id === account.active);
    if (!record.connected || record.id !== account.active) row.append(signInButton(record.id));
    if (record.connected)
      row.append(
        button("Sign out", async (evt) => {
          evt.currentTarget.disabled = true;
          try {
            const { revoked } = await request("/disconnect/" + record.id, {});
            alertText(
              "identityAlert",
              revoked
                ? ""
                : "Local tokens cleared. Remote revocation was not confirmed. Disconnect Studio in ChatGPT settings.",
            );
            await loadSystem();
          } catch (e) {
            alertText("identityAlert", e.message);
            renderAccount();
          }
        }),
      );
    $("accounts").append(row);
  }
  if (!account.accounts.length) $("connect").append(signInButton());
  else {
    const detail = node("details");
    detail.append(node("summary", "", "Connect another workspace"), signInButton());
    $("connect").append(detail);
  }
}
function openAccount() {
  if (!system) return;
  alertText("identityAlert");
  renderAccount();
  show($("identity"));
  recheckAccount();
}
$("account").onclick = openAccount;
window.addEventListener("focus", async () => {
  if (!$("identity").open) return;
  try {
    const active = system.chatgpt.active;
    await loadSystem();
    if (system.chatgpt.active && active !== system.chatgpt.active) $("identity").close();
  } catch (e) {
    alertText("identityAlert", e.message);
  }
});
if ("BroadcastChannel" in window) {
  const events = new BroadcastChannel("selfplay-connected");
  events.onmessage = async () => {
    try {
      await loadSystem();
      if (system.chatgpt.active) $("identity").close();
    } catch (e) {
      fail(e);
    }
  };
}
$("guide").onclick = () =>
  info(
    "Studio guide",
    node("h3", "", "1. Describe a game"),
    "Write rules for a two-player game with public information and no randomness. Include setup, legal actions, turn order, wins and draws.",
    "Build with ChatGPT in Studio, or choose Copy prompt and take it to your coding agent. Bring the reply back with Paste code. To get started with a playable game, open Browse all.",
    node("h3", "", "What Studio supports"),
    "Both players must know the full position. Secret moves, chance, simultaneous choices and continuous timing need different rules. Use a grid up to 19 × 19 with optional gaps or concentric rings. A custom game can use 4,096 stable action IDs, 512 decisions per game and 20 extra input planes.",
    "Try Chess for the built-in rules. Cairns shows four sizes, covering and revealing pieces. Relay defines a new kite outline and a jumping move in spec.pieces. Edit its outline or moves to try your own piece, or open API and choose Test a custom piece. Select Check engine fit on a playable custom draft to test six games locally. The check samples play and cannot certify every rule.",
    button("Download a Markdown template", () => $("template").click()),
    node("h3", "", "2. Try the rules, then train"),
    "Answer any questions from the local rules check. For a new written design, build the game and playtest it before choosing a training plan. Dropping a playable file on the table starts a preview when Preview is selected.",
    "A preview runs 120 short training games. Choose Train longer on the finished preview to train a fresh model on the same rules. Pick a time limit or let the full curriculum run until progress stalls. The two results stay available for comparison.",
    node("h3", "", "3. Watch sampled games"),
    "Press Space to pause and the arrow keys to step. With Auto and Visits on, you can weigh close choices before the piece lands. Select the move label or press R to replay that move slowly. Press F for the expanded table and live progress. Press M for piece sounds. Drag to turn the board. The dot marks the last placement. Tap a piece to jump to its move, or hover over the timeline to preview a position.",
    "Choose Play from here on a finished evaluation, or Try the rules in a playable draft. Check replies marks moves that win immediately and counts how many winning replies each move would allow. The check uses only the rules. Show hints uses the saved model’s search. Your experiments leave the original games and scores unchanged.",
    "The timeline shows Player 1’s value. Press H for highlights. Turn on Visits and tap a percentage to see the position before that move or try predicting the search. Use Export to save a replay print.",
    node("h3", "", "4. Interpret the results"),
    "Open Distinct move sequences to follow the same opening across games. Choose a move to see replies or an outcome to see a replay.",
    "Check the generated rules against your intent. Review truncations, move diversity and training strength before comparing indices. The final games use search without exploration noise.",
    button("Local API", () => showAPI()),
  );
function showAPI() {
  const ref = job?.metrics?.reference?.reference_run;
  const unavailable = /^[0-9a-f]{32}$/.test(ref) && missingReference(ref);
  apiGuide(location.origin, job, viewer, link("Open API schema ↗", "/openapi.json"), download, unavailable);
}
$("apiHelp").onclick = showAPI;
for (const el of document.querySelectorAll(".dismiss")) el.onclick = () => el.closest("dialog").close();
for (const box of document.querySelectorAll("dialog"))
  box.addEventListener("click", (event) => {
    if (event.target !== box) return;
    const r = box.getBoundingClientRect();
    if (
      event.clientX < r.left ||
      event.clientX > r.right ||
      event.clientY < r.top ||
      event.clientY > r.bottom
    )
      box.close();
  });
refresh().then(() => {
  // A playtest link can only load a bundled example. Never take code or
  // a local path from a URL, and never replace a draft that's already open.
  const key = new URLSearchParams(location.search).get("try");
  if (!key || !system || location.hash || $("composer").open || draftText()) return;
  const sample = Object.hasOwn(system.examples, key) && system.examples[key];
  if (sample && (gameSections(sample).code || sample.includes("<!-- selfplay:"))) {
    openComposer(sample);
    tryRules(sample, request);
  }
});
