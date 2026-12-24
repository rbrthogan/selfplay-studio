import { renderReplayScene } from "./replay/index.js";
import { escapeHtml } from "./replay/shared.js";

const state = {
  activeView: resolveInitialView(),
  runs: [],
  selectedRun: null,
  games: [],
  gamesTotal: 0,
  selectedGame: null,
  gameGenerationFilter: "latest",
  replayIndex: 0,
  selectedCheckpoint: "",
  selectedHumanSide: "",
  playSession: null,
  playBusy: false,
  playError: "",
  arcadeGames: [],
  selectedArcadeGame: "",
  selectedArcadeBotId: "",
  selectedArcadeHumanSide: "",
  arcadeSession: null,
  arcadeBusy: false,
  arcadeError: "",
  trainingPresets: [],
  selectedPresetId: "",
  selectedPresetSummary: null,
  trainingConfigText: "",
  trainingExperimentName: "",
  trainingCheckpointDir: "",
  trainingCheckpointDirEdited: false,
  trainingResumeCheckpoint: "",
  trainingConfigSchema: null,
  trainingShowAdvanced: false,
  trainingIsSavingAs: false,
  trainingJobs: [],
  trainingBusy: false,
  trainingStatusMessage: "",
  pendingRunSelection: "",
};

const colors = {
  accent: "#19674d",
  warm: "#b85c38",
  cool: "#2a526f",
  gold: "#c18f2f",
  ink: "#17251d",
  grid: "rgba(23, 37, 29, 0.12)",
  fill: "rgba(25, 103, 77, 0.12)",
};

const DISPLAY_LIMITS = {
  chartPoints: 600,
  evaluationChartPoints: 500,
  ledgerRows: 250,
};

const METRIC_EMA_ALPHA = 0.18;

const arcadeDescriptions = {
  brace: "Frictionless slides, shared pillars, and sharp custodian captures on a 9x9 board.",
  chess: "Standard Western chess with castling, en passant, promotion, and checkmate tactics.",
  checkers: "Forced captures, promotion races, and compact tactical traps.",
  connect4: "Fast vertical tactics with immediate threats and clean board reads.",
  continuum: "Toroidal territory play with shifting control and pie-rule tempo.",
  ecliptic: "Line-of-sight territory projection where every new obelisk also casts a shadow.",
  go9x9: "Short-form Go with local fights, ko pressure, and fast territory swings.",
  gyre: "Hinged polyhex dominos pivot across a hex board to link three outer edges.",
  gyre_rob: "Gyre with permanent corner obstacles that force links through edge lanes.",
  gyre_variant1: "Gyre's hinged dominos with a wider non-adjacent edge-link win condition.",
  gyre_variant2: "Gyre's hinged dominos with ordinary three-edge links that only score after a pivot.",
  gyre_variant3: "Gyre's hinged dominos where the scoring pivot must create the three-edge link.",
  moraine: "Frictionless light discs crash into heavy stacks, trading mobility for walls.",
  othello: "Corner battles, parity, and sudden reversals on a dense tactical board.",
  tictactoe: "Tiny but useful for probing new nets, policies, and UX flows.",
  vector5: "Edge-entry vectors on a triangular hex grid, racing to exact five-in-a-row.",
};

const chartLibraryAvailable = typeof window.ApexCharts === "function";
const chartRegistry = new Map();

const viewToggleEls = document.querySelectorAll("[data-view-toggle]");
const launcherViewEl = document.getElementById("launcher-view");
const dashboardViewEl = document.getElementById("dashboard-view");
const arcadeViewEl = document.getElementById("arcade-view");
const runCatalogSectionEl = document.getElementById("run-catalog-section");
const arcadeCatalogSectionEl = document.getElementById("arcade-catalog-section");
const runListEl = document.getElementById("run-list");
const arcadeGameListEl = document.getElementById("arcade-game-list");
const dashboardCommandCenterEl = document.getElementById("dashboard-command-center");
const summaryGridEl = document.getElementById("summary-grid");
const insightGridEl = document.getElementById("insight-grid");
const curriculumBlockEl = document.getElementById("curriculum-block");
const curriculumStatusEl = document.getElementById("curriculum-status");
const curriculumDecisionsEl = document.getElementById("curriculum-decisions");
const selfPlayMetricsEl = document.getElementById("self-play-metrics");
const trainingMetricsEl = document.getElementById("training-metrics");
const evaluationMetricsEl = document.getElementById("evaluation-metrics");
const iterationTableEl = document.getElementById("iteration-table");
const gameListEl = document.getElementById("game-list");
const gameGenerationFilterEl = document.getElementById("game-generation-filter");
const gameFilterSummaryEl = document.getElementById("game-filter-summary");
const runTitleEl = document.getElementById("run-title");
const runSubtitleEl = document.getElementById("run-subtitle");
const statusPillEl = document.getElementById("status-pill");
const replayBoardEl = document.getElementById("replay-board");
const moveMetaEl = document.getElementById("move-meta");
const replayLabelEl = document.getElementById("replay-label");
const replayParticipantsEl = document.getElementById("replay-participants");
const replayValueSummaryEl = document.getElementById("replay-value-summary");
const replayValueLegendEl = document.getElementById("replay-value-legend");
const replayValueChartContainerEl = document.getElementById("replay-value-chart-container");
const playCheckpointSelectEl = document.getElementById("play-checkpoint-select");
const playHumanSideSelectEl = document.getElementById("play-human-side-select");
const playStartButtonEl = document.getElementById("play-start-button");
const playResetButtonEl = document.getElementById("play-reset-button");
const playSessionSummaryEl = document.getElementById("play-session-summary");
const playLastModelEl = document.getElementById("play-last-model");
const playActionListEl = document.getElementById("play-action-list");
const playBoardEl = document.getElementById("play-board");
const playStatusLabelEl = document.getElementById("play-status-label");
const playStatusMetaEl = document.getElementById("play-status-meta");
const playSideSummaryEl = document.getElementById("play-side-summary");
const arcadeGameTitleEl = document.getElementById("arcade-game-title");
const arcadeGameCopyEl = document.getElementById("arcade-game-copy");
const arcadeGameMetaEl = document.getElementById("arcade-game-meta");
const arcadeBotSelectEl = document.getElementById("arcade-bot-select");
const arcadeHumanSideSelectEl = document.getElementById("arcade-human-side-select");
const arcadeStartButtonEl = document.getElementById("arcade-start-button");
const arcadeResetButtonEl = document.getElementById("arcade-reset-button");
const arcadeSessionSummaryEl = document.getElementById("arcade-session-summary");
const arcadeLastModelEl = document.getElementById("arcade-last-model");
const arcadeActionListEl = document.getElementById("arcade-action-list");
const arcadeBoardEl = document.getElementById("arcade-board");
const arcadeStatusLabelEl = document.getElementById("arcade-status-label");
const arcadeStatusMetaEl = document.getElementById("arcade-status-meta");
const arcadeSideSummaryEl = document.getElementById("arcade-side-summary");
const useRunConfigBtnEl = document.getElementById("use-run-config-btn");
const trainingPresetSelectEl = document.getElementById("training-preset-select");
const trainingExperimentNameEl = document.getElementById("training-experiment-name");
const trainingCheckpointDirEl = document.getElementById("training-checkpoint-dir");
const trainingResumeCheckpointEl = document.getElementById("training-resume-checkpoint");
const trainingConfigEditorEl = document.getElementById("training-config-editor");
const trainingLaunchButtonEl = document.getElementById("training-launch-button");
const trainingFormMessageEl = document.getElementById("training-form-message");
const trainingJobSummaryEl = document.getElementById("training-job-summary");
const trainingJobListEl = document.getElementById("training-job-list");

const trainingConfigFormEl = document.getElementById("training-config-form");
const presetUpdateBtnEl = document.getElementById("preset-update-btn");
const presetSaveAsBtnEl = document.getElementById("preset-save-as-btn");
const presetDuplicateBtnEl = document.getElementById("preset-duplicate-btn");
const presetDeleteBtnEl = document.getElementById("preset-delete-btn");
const presetSavePanelEl = document.getElementById("preset-save-panel");
const presetSaveNameEl = document.getElementById("preset-save-name");
const presetConfirmSaveBtnEl = document.getElementById("preset-confirm-save-btn");
const presetCancelSaveBtnEl = document.getElementById("preset-cancel-save-btn");

document.getElementById("refresh-button").addEventListener("click", refreshWorkspace);
document.getElementById("prev-move").addEventListener("click", () => stepReplay(-1));
document.getElementById("next-move").addEventListener("click", () => stepReplay(1));
gameGenerationFilterEl.addEventListener("change", handleGameGenerationFilterChange);
playCheckpointSelectEl.addEventListener("change", handleCheckpointSelectionChange);
playHumanSideSelectEl.addEventListener("change", handleHumanSideChange);
playStartButtonEl.addEventListener("click", startPlaySession);
playResetButtonEl.addEventListener("click", resetPlaySession);
arcadeBotSelectEl.addEventListener("change", handleArcadeBotChange);
arcadeHumanSideSelectEl.addEventListener("change", handleArcadeHumanSideChange);
arcadeStartButtonEl.addEventListener("click", startArcadeSession);
arcadeResetButtonEl.addEventListener("click", resetArcadeSession);
trainingPresetSelectEl.addEventListener("change", handleTrainingPresetChange);
trainingExperimentNameEl.addEventListener("input", handleTrainingExperimentNameChange);
trainingCheckpointDirEl.addEventListener("input", handleTrainingCheckpointDirChange);
trainingResumeCheckpointEl.addEventListener("input", handleTrainingResumeCheckpointChange);
trainingConfigEditorEl.addEventListener("input", handleTrainingConfigTextChange);
trainingLaunchButtonEl.addEventListener("click", launchTrainingJob);

useRunConfigBtnEl.addEventListener("click", handleUseRunConfig);
presetUpdateBtnEl.addEventListener("click", handlePresetUpdate);
presetSaveAsBtnEl.addEventListener("click", () => handlePresetSaveToggle(true));
presetDuplicateBtnEl.addEventListener("click", handlePresetDuplicate);
presetDeleteBtnEl.addEventListener("click", handlePresetDelete);
presetConfirmSaveBtnEl.addEventListener("click", handlePresetConfirmSave);
presetCancelSaveBtnEl.addEventListener("click", () => handlePresetSaveToggle(false));
viewToggleEls.forEach((element) => {
  element.addEventListener("click", () => {
    setActiveView(element.dataset.viewToggle);
  });
});

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : await response.text();
  if (!response.ok) {
    const detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? payload.detail
        : payload;
    throw new Error(String(detail || `Request failed: ${response.status}`));
  }
  return payload;
}

async function fetchJson(url) {
  return requestJson(url);
}

async function postJson(url, body) {
  return requestJson(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
async function putJson(url, body) {
  return requestJson(url, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

async function deleteJson(url) {
  return requestJson(url, {
    method: "DELETE",
  });
}
async function refreshWorkspace() {
  await Promise.all([
    loadTrainingJobs(),
    loadRuns(state.pendingRunSelection),
    loadArcadeGames(state.selectedArcadeGame),
  ]);
}

function setActiveView(view) {
  if (view === "dashboard" || view === "arcade") {
    state.activeView = view;
  } else {
    state.activeView = "launch";
  }
  renderActiveView();
}

function renderActiveView() {
  const showingDashboard = state.activeView === "dashboard";
  const showingArcade = state.activeView === "arcade";
  launcherViewEl.classList.toggle("is-hidden", state.activeView !== "launch");
  dashboardViewEl.classList.toggle("is-hidden", !showingDashboard);
  arcadeViewEl.classList.toggle("is-hidden", !showingArcade);
  runCatalogSectionEl.classList.toggle("is-hidden", showingArcade);
  arcadeCatalogSectionEl.classList.toggle("is-hidden", !showingArcade);
  viewToggleEls.forEach((element) => {
    const active = element.dataset.viewToggle === state.activeView;
    element.classList.toggle("active", active);
    element.setAttribute("aria-pressed", active ? "true" : "false");
  });
  renderHero();
}

function renderHero() {
  if (state.activeView === "launch") {
    renderTrainingHero();
    return;
  }
  if (state.activeView === "arcade") {
    renderArcadeHero();
    return;
  }
  renderDashboardHero();
}

function renderTrainingHero() {
  const presetSummary = state.selectedPresetSummary;
  const runningJobs = state.trainingJobs.filter((job) => normalizeStatus(job.status) === "running");
  const activeLabel = presetSummary
    ? `${presetSummary.game} preset · ${presetSummary.iterations} iterations · ${presetSummary.simulations} simulations`
    : "Choose a preset, edit the TOML if needed, and start a run.";

  runTitleEl.textContent = "Training Console";
  runSubtitleEl.textContent = activeLabel;
  if (state.trainingBusy) {
    statusPillEl.textContent = "launching";
    statusPillEl.className = "status-pill status-running";
    return;
  }
  if (runningJobs.length) {
    statusPillEl.textContent = `${runningJobs.length} running`;
    statusPillEl.className = "status-pill status-running";
    return;
  }
  statusPillEl.textContent = state.trainingJobs.length ? "ready" : "idle";
  statusPillEl.className = "status-pill status-completed";
}

function renderArcadeHero() {
  const gameRecord = selectedArcadeGameRecord();
  const featuredBot = selectedArcadeBotRecord() || gameRecord?.featured_bot || null;

  if (!state.arcadeGames.length) {
    runTitleEl.textContent = "Playable Arcade";
    runSubtitleEl.textContent = "Train a run or add a checkpoint to publish a browser-playable bot.";
    statusPillEl.textContent = "empty";
    statusPillEl.className = "status-pill status-interrupted";
    return;
  }

  if (!gameRecord) {
    runTitleEl.textContent = "Playable Arcade";
    runSubtitleEl.textContent = "Choose a game from the library to load its latest playable bot.";
    statusPillEl.textContent = "idle";
    statusPillEl.className = "status-pill";
    return;
  }

  const playerNames = normalizePlayerNames(gameRecord.game_metadata?.player_names);
  const subtitleBits = [
    playerNames.join(" vs "),
    featuredBot
      ? `${featuredBot.experiment_name} · ${formatCheckpointLabel(featuredBot.checkpoint)}`
      : "no published bot",
  ];
  if (gameRecord.bot_count) {
    subtitleBits.push(`${gameRecord.bot_count} bot${gameRecord.bot_count === 1 ? "" : "s"}`);
  }

  runTitleEl.textContent = `${gameRecord.title} Arcade`;
  runSubtitleEl.textContent = subtitleBits.join(" · ");
  if (state.arcadeBusy) {
    statusPillEl.textContent = "working";
    statusPillEl.className = "status-pill status-running";
    return;
  }
  if (state.arcadeSession) {
    statusPillEl.textContent = "live";
    statusPillEl.className = "status-pill status-completed";
    return;
  }
  statusPillEl.textContent = featuredBot ? "ready" : "empty";
  statusPillEl.className = `status-pill ${featuredBot ? "status-completed" : "status-interrupted"}`;
}

function renderDashboardHero() {
  if (!state.selectedRun) {
    runTitleEl.textContent = "No runs found";
    runSubtitleEl.textContent = "Launch a run from the training view to populate the dashboard.";
    statusPillEl.textContent = "idle";
    statusPillEl.className = "status-pill";
    return;
  }

  const run = state.selectedRun;
  const metrics = groupMetricsByStream(run.metrics || []);
  const totalIterations = maxStep(metrics);
  const subtitleBits = [run.game, run.agent_family];
  const stageProgress = curriculumStageProgress(run);
  if (stageProgress) {
    subtitleBits.push(stageProgress);
  }
  const curriculumStatus = curriculumStatusLine(run);
  if (curriculumStatus) {
    subtitleBits.push(curriculumStatus);
  }
  if (totalIterations) {
    subtitleBits.push(`${totalIterations} iters`);
  }
  if (run.game_count) {
    subtitleBits.push(`${run.game_count} replays`);
  } else {
    subtitleBits.push(run.run_id);
  }
  runTitleEl.textContent = run.experiment_name;
  runSubtitleEl.textContent = subtitleBits.join(" · ");
  statusPillEl.textContent = run.status;
  statusPillEl.className = `status-pill status-${normalizeStatus(run.status)}`;
}

async function loadTrainingPresets() {
  state.trainingPresets = await fetchJson("/api/training/presets");
  if (!state.trainingConfigSchema) {
    state.trainingConfigSchema = await fetchJson("/api/training/schema");
  }

  const requestedPresetId =
    state.selectedPresetId && state.trainingPresets.some((preset) => preset.id === state.selectedPresetId)
      ? state.selectedPresetId
      : state.trainingPresets[0]?.id || "";

  if (!requestedPresetId) {
    state.selectedPresetId = "";
    state.selectedPresetSummary = null;
    state.trainingConfigText = "";
    state.trainingExperimentName = "";
    state.trainingCheckpointDir = "";
    state.trainingCheckpointDirEdited = false;
    renderTrainingForm();
    renderActiveView();
    return;
  }
  await loadTrainingPreset(requestedPresetId);
}

async function loadTrainingPreset(presetId) {
  const preset = await fetchJson(`/api/training/presets/${encodePath(presetId)}`);
  state.selectedPresetId = preset.id;
  state.selectedPresetSummary = {
    ...preset.summary,
    source: preset.source,
  };
  state.trainingConfigText = preset.text;
  state.trainingExperimentName = preset.summary.experiment_name || "";
  state.trainingCheckpointDir = defaultCheckpointDir(state.trainingExperimentName);
  state.trainingCheckpointDirEdited = false;
  state.trainingResumeCheckpoint = "";
  state.trainingStatusMessage = "";

  syncTomlToForm(preset.text);
  renderTrainingForm();
  renderActiveView();
}

async function handleUseRunConfig(runId) {
  runId = runId || state.selectedRun?.run_id;
  if (!runId) return;
  try {
    const configText = await requestJson(`/api/runs/${encodePath(runId)}/config`);
    const nameMatch = String(configText).match(/^experiment_name\s*=\s*"([^"]+)"/m);
    const experimentName = nameMatch ? nameMatch[1] : "";
    state.selectedPresetId = null;
    state.selectedPresetSummary = null;
    state.trainingConfigText = configText;
    state.trainingExperimentName = experimentName;
    state.trainingCheckpointDir = defaultCheckpointDir(experimentName);
    state.trainingCheckpointDirEdited = false;
    state.trainingResumeCheckpoint = "";
    state.trainingStatusMessage = `Config loaded from run: ${runId}`;
    syncTomlToForm(configText);
    setActiveView("launch");
    renderTrainingForm();
    renderActiveView();
  } catch (err) {
    state.trainingStatusMessage = `Failed to load run config: ${err.message}`;
    renderActiveView();
  }
}

async function loadTrainingJobs() {
  state.trainingJobs = await fetchJson("/api/training/jobs");
  if (
    state.pendingRunSelection &&
    state.trainingJobs.some((job) => job.run_id === state.pendingRunSelection)
  ) {
    renderTrainingJobs();
    renderActiveView();
    return;
  }
  renderTrainingJobs();
  renderActiveView();
}

function renderTrainingForm() {
  const presets = state.trainingPresets;
  const selectedPreset = presets.find((p) => p.id === state.selectedPresetId);
  const isUserPreset = selectedPreset?.source === "user";

  // Render dropdown
  trainingPresetSelectEl.innerHTML = presets.length
    ? presets
        .map(
          (preset) => `
            <option value="${preset.id}" ${preset.id === state.selectedPresetId ? "selected" : ""}>
              ${preset.source === "user" ? "👤 " : "📦 "}${escapeHtml(
                preset.summary.experiment_name,
              )} · ${escapeHtml(preset.summary.game)}
            </option>
          `,
        )
        .join("")
    : '<option value="">No presets found</option>';
  trainingPresetSelectEl.disabled = state.trainingBusy;

  // Render Preset Meta
  presetUpdateBtnEl.disabled = !isUserPreset || state.trainingBusy;
  presetDeleteBtnEl.disabled = !isUserPreset || state.trainingBusy;
  presetSaveAsBtnEl.disabled = state.trainingBusy || !state.trainingConfigText;
  presetDuplicateBtnEl.disabled = state.trainingBusy || !state.trainingConfigText;

  presetSavePanelEl.classList.toggle("is-hidden", !state.trainingIsSavingAs);
  if (state.trainingIsSavingAs) {
    presetSaveNameEl.focus();
  }

  // Render Meta fields
  trainingExperimentNameEl.value = state.trainingExperimentName;
  trainingExperimentNameEl.disabled = state.trainingBusy;
  trainingCheckpointDirEl.value = state.trainingCheckpointDir;
  trainingCheckpointDirEl.disabled = state.trainingBusy;
  trainingResumeCheckpointEl.value = state.trainingResumeCheckpoint;
  trainingResumeCheckpointEl.disabled = state.trainingBusy;

  // Render Form
  renderConfigForm();

  // Render Editor
  trainingConfigEditorEl.value = state.trainingConfigText;
  trainingConfigEditorEl.disabled = state.trainingBusy;

  // Launch button
  trainingLaunchButtonEl.disabled = !state.trainingConfigText || state.trainingBusy;
  trainingLaunchButtonEl.textContent = state.trainingBusy ? "Launching..." : "Launch Training Job";

  trainingFormMessageEl.textContent =
    state.trainingStatusMessage ||
    "Launch metadata overrides the editor for experiment name and output paths.";
}

function renderConfigForm() {
  if (!state.trainingConfigSchema || !state.trainingConfigSchema.sections) {
    trainingConfigFormEl.innerHTML =
      '<div class="empty-state">Loading config schema...</div>';
    return;
  }

  // Fields already shown in the meta grid above the form.
  const META_FIELDS = new Set(["experiment_name"]);

  const sectionsMarkup = state.trainingConfigSchema.sections
    .map((section) => {
      const visibleFields = section.name === "general"
        ? section.fields.filter((f) => !META_FIELDS.has(f.name))
        : section.fields;
      const primaryFields = visibleFields.filter((f) => f.primary);
      const advancedFields = visibleFields.filter((f) => !f.primary);
      const desc = section.description
        ? `<p class="config-section-desc">${escapeHtml(section.description)}</p>`
        : "";

      return `
      <section class="config-section">
        <div class="config-section-head">
          <h4>${escapeHtml(section.label)}</h4>
          ${desc}
        </div>
        <div class="config-fields-grid">
          ${primaryFields.map((f) => renderConfigField(section.name, f)).join("")}
        </div>
        ${
          advancedFields.length
            ? `
          <details class="config-group-advanced">
            <summary class="replay-aside-label">Advanced</summary>
            <div class="config-fields-grid">
              ${advancedFields.map((f) => renderConfigField(section.name, f)).join("")}
            </div>
          </details>
        `
            : ""
        }
      </section>
    `;
    })
    .join("");

  trainingConfigFormEl.innerHTML = sectionsMarkup;

  // Attach listeners to all inputs and selects in the form
  trainingConfigFormEl.querySelectorAll("input, select").forEach((el) => {
    const eventType = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener(eventType, (e) => {
      const section = e.target.dataset.section;
      const field = e.target.dataset.field;
      const type = e.target.dataset.type;
      let value = e.target.value;

      if (type === "boolean") {
        value = e.target.checked;
      } else if (type === "integer") {
        value = parseInt(value, 10);
      } else if (type === "number") {
        value = parseFloat(value);
      }

      updateFormData(section, field, value);
    });
  });
}

function renderConfigField(sectionName, field) {
  const id = `field-${sectionName}-${field.name}`;
  const value = getFormData(sectionName, field.name);
  const val = value !== undefined ? value : field.default;
  const disabled = state.trainingBusy ? "disabled" : "";

  if (field.type === "boolean") {
    return `
      <label class="game-filter game-filter--checkbox" for="${id}">
        <input id="${id}" type="checkbox" data-section="${sectionName}" data-field="${field.name}" data-type="boolean" ${val ? "checked" : ""} ${disabled} />
        <span>${escapeHtml(formatFieldName(field.name))}</span>
      </label>
    `;
  }

  // Render a <select> dropdown for fields with choices
  if (field.choices && field.choices.length > 0) {
    const options = field.choices
      .map(
        (c) =>
          `<option value="${escapeHtml(String(c))}" ${String(val) === String(c) ? "selected" : ""}>${escapeHtml(String(c))}</option>`
      )
      .join("");
    return `
      <label class="game-filter" for="${id}">
        <span>${escapeHtml(formatFieldName(field.name))}</span>
        <select id="${id}" class="game-filter-select" data-section="${sectionName}" data-field="${field.name}" data-type="${field.type}" ${disabled}>
          ${options}
        </select>
      </label>
    `;
  }

  if (field.type === "array") {
    return `
      <label class="game-filter" for="${id}">
        <span>${escapeHtml(formatFieldName(field.name))}</span>
        <input id="${id}" class="training-input" type="text" data-section="${sectionName}" data-field="${field.name}" data-type="array" value="${escapeHtml(
          Array.isArray(val) ? val.join(", ") : ""
        )}" ${disabled} />
      </label>
    `;
  }

  return `
    <label class="game-filter" for="${id}">
      <span>${escapeHtml(formatFieldName(field.name))}</span>
      <input id="${id}" class="training-input" type="${
        field.type === "number" || field.type === "integer" ? "number" : "text"
      }" step="any" data-section="${sectionName}" data-field="${field.name}" data-type="${field.type}" value="${escapeHtml(String(val ?? ""))}" ${disabled} />
    </label>
  `;
}

function formatFieldName(name) {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function getFormData(section, field) {
  if (!state._trainingFormData) return undefined;
  if (section === "general") return state._trainingFormData[field];
  return state._trainingFormData[section]?.[field];
}

function updateFormData(section, field, value) {
  if (!state._trainingFormData) state._trainingFormData = {};
  if (section === "general") {
    state._trainingFormData[field] = value;
  } else {
    if (!state._trainingFormData[section]) state._trainingFormData[section] = {};
    state._trainingFormData[section][field] = value;
  }
  syncFormToToml();
}

function syncFormToToml() {
  const data = state._trainingFormData || {};
  let toml = "";

  // Helper for general fields
  for (const [key, val] of Object.entries(data)) {
    if (typeof val !== "object" || Array.isArray(val)) {
      toml += `${key} = ${formatTomlValue(val)}\n`;
    }
  }

  // Helper for sections
  for (const [section, fields] of Object.entries(data)) {
    if (typeof fields === "object" && !Array.isArray(fields)) {
      toml += `\n[${section}]\n`;
      for (const [key, val] of Object.entries(fields)) {
        toml += `${key} = ${formatTomlValue(val)}\n`;
      }
    }
  }

  state.trainingConfigText = toml.trim();
  trainingConfigEditorEl.value = state.trainingConfigText;

  // Also update experiment name if the general name field changed
  if (data.experiment_name && !state.trainingCheckpointDirEdited) {
     state.trainingExperimentName = data.experiment_name;
     state.trainingCheckpointDir = defaultCheckpointDir(state.trainingExperimentName);
     trainingExperimentNameEl.value = state.trainingExperimentName;
     trainingCheckpointDirEl.value = state.trainingCheckpointDir;
  }
}

function formatTomlValue(val) {
  if (typeof val === "string") return `"${JSON.stringify(val).slice(1, -1)}"`;
  if (typeof val === "boolean") return val ? "true" : "false";
  if (Array.isArray(val)) return `[${val.map(formatTomlValue).join(", ")}]`;
  return String(val);
}

function syncTomlToForm(text) {
  // Very simplistic TOML parser
  const data = {};
  let currentSection = null;
  const lines = text.split("\n");

  for (let line of lines) {
    line = line.trim();
    if (!line || line.startsWith("#")) continue;

    const sectionMatch = line.match(/^\[(.*)\]$/);
    if (sectionMatch) {
      currentSection = sectionMatch[1].trim();
      data[currentSection] = {};
      continue;
    }

    const kvMatch = line.match(/^([^=]+)=(.*)$/);
    if (kvMatch) {
      const key = kvMatch[1].trim();
      let valStr = kvMatch[2].trim();
      let val = valStr;

      if (valStr === "true") val = true;
      else if (valStr === "false") val = false;
      else if (valStr.startsWith('"') && valStr.endsWith('"')) val = valStr.slice(1, -1);
      else if (!isNaN(valStr)) val = parseFloat(valStr);
      else if (valStr.startsWith("[") && valStr.endsWith("]")) {
        val = valStr
          .slice(1, -1)
          .split(",")
          .map((s) => {
            s = s.trim();
            if (s.startsWith('"') && s.endsWith('"')) return s.slice(1, -1);
            if (!isNaN(s)) return parseFloat(s);
            return s;
          });
      }

      if (currentSection) {
        data[currentSection][key] = val;
      } else {
        data[key] = val;
      }
    }
  }

  state._trainingFormData = data;
}

// Preset CRUD Handlers
async function handlePresetUpdate() {
  if (!state.selectedPresetId || state.trainingBusy) return;
  state.trainingBusy = true;
  renderTrainingForm();
  try {
    await putJson(`/api/training/presets/${encodePath(state.selectedPresetId)}`, {
      config_text: state.trainingConfigText,
    });
    state.trainingStatusMessage = "Preset updated successfully.";
    await loadTrainingPresets();
  } catch (error) {
    state.trainingStatusMessage = error.message;
  } finally {
    state.trainingBusy = false;
    renderTrainingForm();
  }
}

function handlePresetSaveToggle(show) {
  state.trainingIsSavingAs = show;
  if (show) {
    presetSaveNameEl.value = state.trainingExperimentName + "-copy";
  }
  renderTrainingForm();
}

async function handlePresetConfirmSave() {
  const name = presetSaveNameEl.value.trim();
  if (!name || state.trainingBusy) return;
  state.trainingBusy = true;
  renderTrainingForm();
  try {
    const newPreset = await postJson("/api/training/presets", {
      name,
      config_text: state.trainingConfigText,
    });
    state.trainingStatusMessage = `Saved as new preset: ${name}`;
    state.selectedPresetId = newPreset.id;
    state.trainingIsSavingAs = false;
    await loadTrainingPresets();
  } catch (error) {
    state.trainingStatusMessage = error.message;
  } finally {
    state.trainingBusy = false;
    renderTrainingForm();
  }
}

async function handlePresetDelete() {
  if (!state.selectedPresetId || state.trainingBusy) return;
  if (!confirm(`Are you sure you want to delete the preset "${state.selectedPresetId}"?`)) return;

  state.trainingBusy = true;
  renderTrainingForm();
  try {
    await deleteJson(`/api/training/presets/${encodePath(state.selectedPresetId)}`);
    state.trainingStatusMessage = "Preset deleted.";
    state.selectedPresetId = "";
    await loadTrainingPresets();
  } catch (error) {
    state.trainingStatusMessage = error.message;
  } finally {
    state.trainingBusy = false;
    renderTrainingForm();
  }
}

function handlePresetDuplicate() {
  // Just clear the selected preset ID and let the user save it as something else
  state.trainingStatusMessage = "Modified config. Save as a new preset to persist.";
  state.trainingExperimentName += "-copy";
  state._trainingFormData.experiment_name = state.trainingExperimentName;
  syncFormToToml();
  renderTrainingForm();
}

function renderTrainingJobs() {
  const jobs = state.trainingJobs;
  const runningJobs = jobs.filter((job) => normalizeStatus(job.status) === "running");
  trainingJobSummaryEl.textContent = jobs.length
    ? `${runningJobs.length} running · ${jobs.length - runningJobs.length} finished`
    : "No training jobs launched from this app yet.";

  if (!jobs.length) {
    trainingJobListEl.innerHTML =
      "<div class='empty-state'>Launch a run to track its subprocess status and latest log lines here.</div>";
    return;
  }

  trainingJobListEl.innerHTML = jobs
    .map(
      (job) => `
        <article class="job-card">
          <div class="metric-head">
            <div>
              <div class="metric-label">${escapeHtml(job.experiment_name)}</div>
              <div class="run-meta">${escapeHtml(job.run_id)}${job.pid ? ` · pid ${job.pid}` : ""}</div>
            </div>
            <div class="status-pill status-${normalizeStatus(job.status)} job-status-pill">${escapeHtml(job.status)}</div>
          </div>
          <div class="game-meta">
            <div>Preset ${escapeHtml(job.preset_id || "custom")} · started ${describeTimestamp(job.started_at)}</div>
            <div>Checkpoint dir ${escapeHtml(job.checkpoint_dir)}</div>
          </div>
          <div class="job-action-row">
            <button class="ghost-button" data-job-run-id="${escapeHtml(job.run_id)}">Open Dashboard</button>
            <button class="ghost-button" data-job-use-config="${escapeHtml(job.run_id)}">Use Config</button>
            <a class="ghost-button" href="/logs/${escapeHtml(job.job_id)}" target="_blank" rel="noopener">View Logs</a>
          </div>
        </article>
      `,
    )
    .join("");

  trainingJobListEl.querySelectorAll("[data-job-run-id]").forEach((element) => {
    element.addEventListener("click", async () => {
      await switchToRun(element.dataset.jobRunId);
    });
  });
  trainingJobListEl.querySelectorAll("[data-job-use-config]").forEach((element) => {
    element.addEventListener("click", () => handleUseRunConfig(element.dataset.jobUseConfig));
  });
}

async function switchToRun(runId) {
  state.pendingRunSelection = runId;
  await loadRuns(runId);
  setActiveView("dashboard");
}

async function waitForRunAvailability(runId, attempts = 12, delayMs = 250) {
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    const runs = await fetchJson("/api/runs");
    if (runs.some((run) => run.run_id === runId)) {
      return true;
    }
    if (attempt < attempts - 1) {
      await new Promise((resolve) => window.setTimeout(resolve, delayMs));
    }
  }
  return false;
}

function handleTrainingPresetChange(event) {
  loadTrainingPreset(event.target.value).catch(handleGlobalError);
}

function handleTrainingExperimentNameChange(event) {
  state.trainingExperimentName = event.target.value;
  if (!state.trainingCheckpointDirEdited) {
    state.trainingCheckpointDir = defaultCheckpointDir(state.trainingExperimentName);
  }
  state.trainingStatusMessage = "";
  renderTrainingForm();
  renderActiveView();
}

function handleTrainingCheckpointDirChange(event) {
  state.trainingCheckpointDir = event.target.value;
  state.trainingCheckpointDirEdited = true;
  state.trainingStatusMessage = "";
  renderTrainingForm();
}

function handleTrainingResumeCheckpointChange(event) {
  state.trainingResumeCheckpoint = event.target.value;
  state.trainingStatusMessage = "";
  renderTrainingForm();
}

function handleTrainingConfigTextChange(event) {
  state.trainingConfigText = event.target.value;
  state.trainingStatusMessage = "";
  syncTomlToForm(state.trainingConfigText);
  renderConfigForm();

  trainingLaunchButtonEl.disabled =
    !state.trainingConfigText || state.trainingBusy;
  trainingFormMessageEl.textContent =
    "Launch metadata overrides the editor for experiment name and output paths.";
}

async function launchTrainingJob() {
  if (!state.trainingConfigText || state.trainingBusy) {
    return;
  }

  state.trainingBusy = true;
  state.trainingStatusMessage = "";
  renderTrainingForm();
  renderActiveView();

  try {
    const job = await postJson("/api/training/jobs", {
      preset_id: state.selectedPresetId || null,
      config_text: state.trainingConfigText,
      experiment_name: state.trainingExperimentName || null,
      checkpoint_dir: state.trainingCheckpointDir || null,
      resume_checkpoint: state.trainingResumeCheckpoint || null,
    });
    state.trainingStatusMessage = `Launched ${job.experiment_name} as ${job.run_id}.`;
    state.pendingRunSelection = job.run_id;
    await loadTrainingJobs();
    if (await waitForRunAvailability(job.run_id)) {
      await loadRuns(job.run_id);
    } else {
      await loadRuns();
    }
    setActiveView("dashboard");
  } catch (error) {
    state.trainingStatusMessage = error.message;
  } finally {
    state.trainingBusy = false;
    renderTrainingForm();
    renderActiveView();
  }
}

async function loadRuns(preferredRunId = null) {
  state.runs = await fetchJson("/api/runs");
  renderRunList();
  if (!state.runs.length) {
    renderEmptyDashboard();
    return;
  }

  const requestedRunId = preferredRunId || state.pendingRunSelection;
  const nextRunId = state.runs.some((run) => run.run_id === requestedRunId)
    ? requestedRunId
    : state.selectedRun?.run_id || state.runs[0].run_id;
  if (requestedRunId && nextRunId === requestedRunId) {
    state.pendingRunSelection = "";
  }
  await selectRun(nextRunId, false);
}

async function loadArcadeGames(preferredGameName = null) {
  state.arcadeGames = await fetchJson("/api/arcade/games");
  state.selectedArcadeGame = normalizeArcadeGameSelection(
    preferredGameName || state.selectedArcadeGame,
  );
  const selectedGame = selectedArcadeGameRecord();
  state.selectedArcadeBotId = normalizeArcadeBotSelection(
    state.selectedArcadeBotId,
    selectedGame,
  );
  state.selectedArcadeHumanSide = normalizeHumanSideForMetadata(
    state.selectedArcadeHumanSide,
    selectedGame?.game_metadata,
  );

  const selectedBot = selectedArcadeBotRecord();
  if (
    state.arcadeSession &&
    (!selectedBot ||
      state.arcadeSession.run_id !== selectedBot.run_id ||
      state.arcadeSession.checkpoint?.relative_path !== selectedBot.checkpoint?.relative_path)
  ) {
    state.arcadeSession = null;
    state.arcadeError = "";
  }

  renderArcadeCatalog();
  renderArcadeView();
  renderActiveView();
}

function renderArcadeCatalog() {
  if (!state.arcadeGames.length) {
    arcadeGameListEl.innerHTML =
      "<div class='run-card'><h3>No games found</h3><p class='run-meta'>Add a game module or train a run to populate the arcade.</p></div>";
    return;
  }

  arcadeGameListEl.innerHTML = state.arcadeGames
    .map((record) => {
      const active = record.game === state.selectedArcadeGame ? "active" : "";
      const featuredBot = record.featured_bot;
      const playerNames = normalizePlayerNames(record.game_metadata?.player_names);
      const metaLines = [
        playerNames.join(" vs "),
        record.available
          ? `${record.bot_count} bot${record.bot_count === 1 ? "" : "s"} ready`
          : "No trained bot yet",
        featuredBot
          ? `${featuredBot.experiment_name} · ${formatCheckpointLabel(featuredBot.checkpoint)}`
          : "Train a run to publish a bot",
      ];
      return `
        <button class="run-card arcade-game-card ${active}" data-arcade-game="${record.game}">
          <div class="arcade-game-card-head">
            <h3>${escapeHtml(record.title)}</h3>
            <span class="status-pill arcade-availability-pill status-${
              record.available ? "completed" : "interrupted"
            }">${record.available ? "live" : "empty"}</span>
          </div>
          <div class="run-meta">
            ${metaLines.map((line) => `<div>${escapeHtml(line)}</div>`).join("")}
          </div>
        </button>
      `;
    })
    .join("");

  arcadeGameListEl.querySelectorAll("[data-arcade-game]").forEach((element) => {
    element.addEventListener("click", () => {
      selectArcadeGame(element.dataset.arcadeGame);
    });
  });
}

function selectArcadeGame(gameName) {
  if (!gameName) {
    return;
  }
  state.selectedArcadeGame = normalizeArcadeGameSelection(gameName);
  const selectedGame = selectedArcadeGameRecord();
  state.selectedArcadeBotId = normalizeArcadeBotSelection("", selectedGame);
  state.selectedArcadeHumanSide = normalizeHumanSideForMetadata(
    state.selectedArcadeHumanSide,
    selectedGame?.game_metadata,
  );
  state.arcadeSession = null;
  state.arcadeError = "";
  renderArcadeCatalog();
  renderArcadeView();
  renderActiveView();
}

function sortGamesForDisplay(games) {
  return [...games].sort((left, right) => {
    const leftModifiedAt = Number(left.modified_at);
    const rightModifiedAt = Number(right.modified_at);
    if (Number.isFinite(leftModifiedAt) && Number.isFinite(rightModifiedAt)) {
      const modifiedDelta = rightModifiedAt - leftModifiedAt;
      if (modifiedDelta !== 0) {
        return modifiedDelta;
      }
    }
    return (right.file || "").localeCompare(left.file || "", undefined, {
      numeric: true,
      sensitivity: "base",
    });
  });
}

function parseGenerationTag(value) {
  const match = value?.match(/(?:^|_)iter_(\d+)/i);
  return match ? Number(match[1]) : null;
}

function gameGeneration(game) {
  const explicitGeneration = Number(game.iteration);
  if (Number.isInteger(explicitGeneration)) {
    return explicitGeneration;
  }
  return parseGenerationTag(game.category || "") ?? parseGenerationTag(game.file || "");
}

function formatGenerationLabel(generation) {
  return `Generation ${String(generation).padStart(3, "0")}`;
}

function availableGameGenerations(games) {
  return Array.from(
    new Set(
      games
        .map((game) => gameGeneration(game))
        .filter((generation) => Number.isInteger(generation)),
    ),
  ).sort((left, right) => right - left);
}

function checkpointIteration(checkpoint) {
  const explicitIteration = Number(checkpoint?.iteration);
  if (Number.isInteger(explicitIteration)) {
    return explicitIteration;
  }
  return (
    parseGenerationTag(checkpoint?.relative_path || "") ??
    parseGenerationTag(checkpoint?.file || "")
  );
}

function formatCheckpointLabel(checkpoint) {
  if (!checkpoint) {
    return "Checkpoint";
  }
  const stageSuffix = checkpoint.stage_tier ? ` · ${checkpoint.stage_tier}` : "";
  if (checkpoint.is_bootstrap) {
    return `Bootstrap${stageSuffix}`;
  }
  const iteration = checkpoint.global_iteration ?? checkpointIteration(checkpoint);
  if (Number.isInteger(iteration)) {
    return `Iteration ${String(iteration).padStart(3, "0")}${stageSuffix}`;
  }
  return `${checkpoint.file || checkpoint.relative_path || "Checkpoint"}${stageSuffix}`;
}

function normalizeCheckpointSelection(checkpoints, preferred = "") {
  if (!checkpoints.length) {
    return "";
  }
  if (preferred && checkpoints.some((checkpoint) => checkpoint.relative_path === preferred)) {
    return preferred;
  }
  const activeCheckpoint = checkpoints.find((checkpoint) => checkpoint.is_latest || checkpoint.is_active);
  return (activeCheckpoint || checkpoints[0]).relative_path;
}

function gameGenerationFilterOptions(games) {
  const generations = availableGameGenerations(games);
  const options = [{ value: "all", label: "All generations" }];
  if (generations.length) {
    options.unshift({
      value: "latest",
      label: `Latest generation (${formatGenerationLabel(generations[0])})`,
    });
    options.push(
      ...generations.map((generation) => ({
        value: String(generation),
        label: formatGenerationLabel(generation),
      })),
    );
  }
  if (games.some((game) => gameGeneration(game) === null)) {
    options.push({ value: "unknown", label: "Unknown generation" });
  }
  return options;
}

function normalizeGameGenerationFilter(games, preferredFilter = "latest") {
  const validOptions = new Set(gameGenerationFilterOptions(games).map((option) => option.value));
  if (validOptions.has(preferredFilter)) {
    return preferredFilter;
  }
  return validOptions.has("latest") ? "latest" : "all";
}

function filterGamesForGeneration(games, generationFilter = state.gameGenerationFilter) {
  const sortedGames = sortGamesForDisplay(games);
  if (generationFilter === "all") {
    return sortedGames;
  }
  if (generationFilter === "unknown") {
    return sortedGames.filter((game) => gameGeneration(game) === null);
  }
  if (generationFilter === "latest") {
    const [latestGeneration] = availableGameGenerations(sortedGames);
    if (!Number.isInteger(latestGeneration)) {
      return sortedGames;
    }
    return sortedGames.filter((game) => gameGeneration(game) === latestGeneration);
  }
  const requestedGeneration = Number(generationFilter);
  if (!Number.isInteger(requestedGeneration)) {
    return sortedGames;
  }
  return sortedGames.filter((game) => gameGeneration(game) === requestedGeneration);
}

function defaultGameFile(games, preferredFile = null) {
  const sortedGames = sortGamesForDisplay(games);
  if (!sortedGames.length) {
    return null;
  }
  if (preferredFile && sortedGames.some((game) => game.file === preferredFile)) {
    return preferredFile;
  }
  return sortedGames[0].file;
}

async function loadSelectedGame(file) {
  return {
    ...(await fetchJson(
      `/api/runs/${encodePath(state.selectedRun.run_id)}/game?file_name=${encodeURIComponent(file)}`,
    )),
    file,
  };
}

function renderGameGenerationFilter(allGames, visibleGames) {
  const options = gameGenerationFilterOptions(allGames);
  gameGenerationFilterEl.innerHTML = options
    .map(
      (option) =>
        `<option value="${option.value}" ${
          option.value === state.gameGenerationFilter ? "selected" : ""
        }>${option.label}</option>`,
    )
    .join("");
  gameGenerationFilterEl.disabled = !allGames.length;
  gameFilterSummaryEl.textContent = allGames.length
    ? `${visibleGames.length} shown · ${allGames.length} total`
    : "No games";
}

async function handleGameGenerationFilterChange(event) {
  if (!state.selectedRun) {
    return;
  }
  state.gameGenerationFilter = event.target.value;
  const visibleGames = filterGamesForGeneration(
    state.games,
    state.gameGenerationFilter,
  );
  const nextFile = defaultGameFile(visibleGames, state.selectedGame?.file);
  if (!nextFile) {
    state.selectedGame = null;
    state.replayIndex = 0;
  } else if (nextFile !== state.selectedGame?.file) {
    state.selectedGame = await loadSelectedGame(nextFile);
    state.replayIndex = 0;
  }
  renderGameList();
  renderReplay();
}

function renderEmptyDashboard() {
  destroyCharts();
  state.selectedRun = null;
  state.games = [];
  state.gamesTotal = 0;
  state.selectedGame = null;
  state.selectedCheckpoint = "";
  state.selectedHumanSide = "";
  state.playSession = null;
  state.playError = "";
  state.playBusy = false;
  summaryGridEl.innerHTML = "<div class='empty-state'>No run summaries yet.</div>";
  insightGridEl.innerHTML = "<div class='empty-state'>Insights will appear after training.</div>";
  dashboardCommandCenterEl.innerHTML =
    "<div class='empty-state'>Launch or select a run to open the command center.</div>";
  curriculumBlockEl.hidden = true;
  curriculumStatusEl.innerHTML = "<div class='empty-state'>Curriculum state appears for staged runs.</div>";
  curriculumDecisionsEl.innerHTML = "";
  selfPlayMetricsEl.innerHTML = "<div class='empty-state'>No self-play metrics yet.</div>";
  trainingMetricsEl.innerHTML = "<div class='empty-state'>No training metrics yet.</div>";
  evaluationMetricsEl.innerHTML = "<div class='empty-state'>No evaluation metrics yet.</div>";
  iterationTableEl.innerHTML = "";
  renderGameGenerationFilter([], []);
  gameListEl.innerHTML = "<div class='empty-state'>No recorded games yet.</div>";
  renderReplay();
  renderPlayPanel();
  renderActiveView();
}

function renderRunList() {
  if (!state.runs.length) {
    runListEl.innerHTML =
      "<div class='run-card'><h3>No runs found</h3><p class='run-meta'>Train a run to populate the dashboard.</p></div>";
    return;
  }

  runListEl.innerHTML = state.runs
    .map((run) => {
      const active = state.selectedRun?.run_id === run.run_id ? "active" : "";
      const latestEval = run.latest_metrics.evaluation || {};
      const latestCheckpoint = (run.checkpoints || []).find(
        (checkpoint) => checkpoint.is_latest || checkpoint.is_active,
      );
      const evalText = preferredEvaluationSummary(latestEval);
      const curriculumBadge = curriculumRunBadge(run);
      const curriculumLine = curriculumStatusLine(run);
      const snapshotLine = latestCheckpoint
        ? `${formatCheckpointLabel(latestCheckpoint)} · ${evalText}`
        : evalText;
      return `
        <button class="run-card ${active}" data-run-id="${run.run_id}">
          <h3>${run.experiment_name}</h3>
          <div class="run-meta">
            <div>${run.game} · ${run.agent_family}</div>
            <div>${run.status} · ${run.device || "unknown device"}</div>
            <div>${
              curriculumBadge
                ? `${curriculumBadge}${curriculumLine ? ` · ${curriculumLine}` : ""} · ${snapshotLine}`
                : snapshotLine
            }</div>
          </div>
        </button>
      `;
    })
    .join("");

  runListEl.querySelectorAll("[data-run-id]").forEach((element) => {
    element.addEventListener("click", async () => {
      await selectRun(element.dataset.runId);
      setActiveView("dashboard");
    });
  });
}

async function selectRun(runId, rerenderList = true) {
  const sameRun = state.selectedRun?.run_id === runId;
  const preferredGameFile = sameRun ? state.selectedGame?.file : null;
  const preferredGenerationFilter = sameRun ? state.gameGenerationFilter : "latest";
  const preferredCheckpoint = sameRun ? state.selectedCheckpoint : "";
  const preferredHumanSide = sameRun ? state.selectedHumanSide : "";
  const preferredReplayIndex = sameRun ? state.replayIndex : 0;
  const selectedGameSnapshot = sameRun ? state.selectedGame : null;
  const [runDetail, gamesResponse] = await Promise.all([
    fetchJson(`/api/runs/${encodePath(runId)}`),
    fetchJson(`/api/runs/${encodePath(runId)}/games`),
  ]);
  state.selectedRun = runDetail;
  state.games = gamesResponse.games || [];
  state.gamesTotal = gamesResponse.total || 0;
  state.gameGenerationFilter = normalizeGameGenerationFilter(
    state.games,
    preferredGenerationFilter,
  );
  state.selectedCheckpoint = normalizeCheckpointSelection(
    state.selectedRun.checkpoints || [],
    preferredCheckpoint,
  );
  if (!sameRun) {
    state.playSession = null;
    state.playError = "";
    state.playBusy = false;
  }
  state.selectedHumanSide = normalizeHumanSideSelection(preferredHumanSide, state.selectedRun);
  state.selectedGame = null;
  state.replayIndex = preferredReplayIndex;
  const initialGameFile = defaultGameFile(
    filterGamesForGeneration(state.games, state.gameGenerationFilter),
    preferredGameFile,
  );
  if (initialGameFile) {
    if (sameRun && selectedGameSnapshot?.file === initialGameFile) {
      state.selectedGame = selectedGameSnapshot;
    } else {
      state.selectedGame = await loadSelectedGame(initialGameFile);
      state.replayIndex = 0;
    }
  } else {
    state.replayIndex = 0;
  }
  if (rerenderList) {
    renderRunList();
  }
  renderRunSummary();
  renderDashboardCommandCenter();
  renderInsights();
  renderCurriculumPanel();
  renderTelemetry();
  renderIterationLedger();
  renderGameList();
  renderReplay();
  renderPlayPanel();
}

function renderRunSummary() {
  if (!state.selectedRun) {
    return;
  }

  const run = state.selectedRun;
  const metrics = groupMetricsByStream(run.metrics || []);
  const manifest = run.manifest || {};
  const evaluationConfig = manifest.config?.evaluation || {};
  const latestSelfPlay = latestRow(metrics.self_play);
  const latestTraining = latestRow(metrics.training);
  const latestEvaluation = latestRow(metrics.evaluation);
  const durationLabel = describeDuration(manifest.created_at, manifest.completed_at, run.status);
  const curriculum = run.curriculum || null;
  const stageProgress = curriculumStageProgress(run);
  const curriculumTone = curriculumDecisionTone(run);
  const stageIteration = curriculumStageIteration(run);
  const stageEvaluatedIteration = curriculumStageEvaluatedIteration(run);
  const currentChunkIndex = curriculumCurrentChunkIndex(run);
  const plateauProgress = curriculumPlateauProgress(run);
  const lossShift = describeSeriesShift(metricSeries(metrics.training, "total_loss"), "scalar");
  const decisiveRate = resolveDecisiveRate(latestSelfPlay?.metrics);
  const truncatedRate = resolveTruncatedRate(latestSelfPlay?.metrics);
  const entropy = latestSelfPlay?.metrics?.avg_policy_entropy;
  const latestGeneration = availableGameGenerations(run.games || [])[0];
  const prefixes = evaluationPrefixes(metrics.evaluation);
  const primaryPrefix = prefixes[0] || null;
  const latestEvalGames = primaryPrefix
    ? resolveEvalGames(
        latestEvaluation?.metrics || {},
        primaryPrefix.key,
        evaluationConfig.games_per_iteration || 0,
      )
    : 0;
  const latestEvalRecord = primaryPrefix
    ? formatOutcomeRecordFromMetrics(
        latestEvaluation?.metrics || {},
        primaryPrefix.key,
        latestEvalGames,
      )
    : "n/a";
  const latestEvalMeta = primaryPrefix
    ? `${primaryPrefix.shortLabel} · ${latestEvalGames || "?"} games`
    : describeEvaluationSchedule(evaluationConfig);

  const cards = [
    {
      label: "Status",
      value: run.status,
      meta: `${manifest.device || run.device || "unknown"} · ${durationLabel}`,
      tone: normalizeStatus(run.status) === "completed" ? "accent" : "cool",
    },
    ...(curriculum
      ? [
          {
            label: "Current Stage",
            value: curriculumCurrentTier(run),
            meta: `${stageProgress || "curriculum"} · ${curriculum.controller || "controller unknown"}`,
            tone: "cool",
          },
          {
            label: "Controller",
            value: curriculumDecisionBadge(run),
            meta: curriculumDecisionMeta(run),
            tone: curriculumTone,
          },
          {
            label: "Stage Iteration",
            value: formatInteger(stageIteration),
            meta:
              `eval ${formatInteger(stageEvaluatedIteration)}` +
              `${Number.isFinite(currentChunkIndex) ? ` · chunk ${Math.round(currentChunkIndex)}` : ""}` +
              `${plateauProgress ? ` · ${plateauProgress}` : ""}`,
            tone: "cool",
          },
        ]
      : []),
    {
      label: "Total Loss",
      value: formatNumber(latestTraining?.metrics?.total_loss),
      meta: `delta ${lossShift} · value ${formatNumber(latestTraining?.metrics?.value_loss)}`,
      tone: lossShift.startsWith("-") ? "accent" : "warm",
    },
    {
      label: "Decisive Games",
      value: formatPercent(decisiveRate),
      meta: `entropy ${formatNumber(entropy)} · trunc ${formatPercent(truncatedRate)}`,
      tone: decisiveRate >= 0.5 && truncatedRate < 0.3 ? "accent" : "warm",
    },
    {
      label: "Latest Baseline",
      value: latestEvalRecord,
      meta: latestEvalMeta,
      tone: primaryPrefix ? evaluationToneForPrefix(primaryPrefix.key) : "neutral",
    },
    {
      label: "Recorded Games",
      value: String(run.game_count),
      meta: `${run.checkpoint_files.length} checkpoints${
        Number.isInteger(latestGeneration)
          ? ` · ${formatGenerationLabel(latestGeneration)}`
          : curriculum
            ? ` · ${curriculum.stage_tiers?.join(" → ")}`
            : ""
      }`,
      tone: "neutral",
    },
  ];

  summaryGridEl.innerHTML = cards
    .map(
      (card) => `
        <article class="summary-card summary-card-${card.tone || "neutral"}">
          <div class="summary-label">${card.label}</div>
          <div class="summary-value">${card.value}</div>
          <div class="summary-meta">${card.meta}</div>
        </article>
      `,
    )
    .join("");
  useRunConfigBtnEl.classList.toggle("is-hidden", !run);
  renderActiveView();
}

function renderDashboardCommandCenter() {
  const run = state.selectedRun;
  if (!run) {
    dashboardCommandCenterEl.innerHTML =
      "<div class='empty-state'>Select a run to inspect controller state, checkpoint health, and baseline evidence.</div>";
    return;
  }

  const metrics = groupMetricsByStream(run.metrics || []);
  const manifest = run.manifest || {};
  const evaluationConfig = manifest.config?.evaluation || {};
  const latestSelfPlay = latestRow(metrics.self_play);
  const latestTraining = latestRow(metrics.training);
  const latestEvaluation = latestRow(metrics.evaluation);
  const latestCheckpoint = preferredCheckpoint(run);
  const stageMarkers = Array.isArray(run.curriculum?.stage_markers)
    ? run.curriculum.stage_markers
    : [];
  const prefixes = evaluationPrefixes(metrics.evaluation);
  const primaryPrefix = prefixes[0] || null;
  const latestEvalGames = primaryPrefix
    ? resolveEvalGames(
        latestEvaluation?.metrics || {},
        primaryPrefix.key,
        evaluationConfig.games_per_iteration || 0,
      )
    : 0;
  const latestEvalRecord = primaryPrefix
    ? formatOutcomeRecordFromMetrics(
        latestEvaluation?.metrics || {},
        primaryPrefix.key,
        latestEvalGames,
      )
    : "no eval yet";
  const controller = activeCurriculumController(run);
  const latestDecision = latestCurriculumDecision(run);
  const probe = manifest.probe || {};
  const recipe = manifest.recipe || {};
  const currentIteration = maxStep(metrics);
  const currentStageIteration = curriculumStageIteration(run);
  const latestTrainingTime = latestTraining?.timestamp || latestSelfPlay?.timestamp || run.created_at;
  const currentCheckpointPath =
    controller?.current_checkpoint || manifest.latest_global_checkpoint || manifest.latest_checkpoint || "";
  const referenceCheckpointPath = controller?.reference_checkpoint || "";

  dashboardCommandCenterEl.innerHTML = `
    <section class="command-panel panel">
      <div class="command-hero">
        <div class="command-copy">
          <p class="section-kicker">Command Center</p>
          <h3>${escapeHtml(run.experiment_name)}</h3>
          <p>${escapeHtml(
            [
              run.game,
              run.agent_family,
              curriculumStageProgress(run) || `${currentIteration || 0} iterations`,
              run.run_id,
            ]
              .filter(Boolean)
              .join(" · "),
          )}</p>
        </div>
        <div class="command-status status-pill status-${normalizeStatus(run.status)}">${escapeHtml(run.status)}</div>
      </div>

      <div class="command-pulse-grid">
        ${renderPulseCard({
          label: "Stage Local",
          value: run.run_kind === "curriculum" ? curriculumCurrentTier(run) : formatIterationLabel(currentIteration),
          meta:
            run.run_kind === "curriculum"
              ? `stage iter ${formatInteger(currentStageIteration)} · eval ${formatInteger(curriculumStageEvaluatedIteration(run))}`
              : `${formatInteger(currentIteration)} total iterations`,
          tone: "cool",
        })}
        ${renderPulseCard({
          label: "Controller Now",
          value: curriculumDecisionBadge(run),
          meta: curriculumDecisionMeta(run),
          tone: curriculumDecisionTone(run),
        })}
        ${renderPulseCard({
          label: "Baseline",
          value: latestEvalRecord,
          meta: primaryPrefix
            ? `${primaryPrefix.shortLabel} · ${latestEvalGames || "?"} games · ${
                windowedMetricTrend(metrics.evaluation, `${primaryPrefix.key}_win_rate`)?.last !== undefined
                  ? `rolling ${formatPercent(windowedMetricTrend(metrics.evaluation, `${primaryPrefix.key}_win_rate`).last)}`
                  : "latest sample"
              }`
            : describeEvaluationSchedule(evaluationConfig),
          tone: primaryPrefix ? evaluationToneForPrefix(primaryPrefix.key) : "neutral",
        })}
        ${renderPulseCard({
          label: "Self-Play",
          value: formatPercent(resolveDecisiveRate(latestSelfPlay?.metrics)),
          meta: `entropy ${formatNumber(latestSelfPlay?.metrics?.avg_policy_entropy)} · trunc ${formatPercent(
            resolveTruncatedRate(latestSelfPlay?.metrics),
          )}`,
          tone: resolveTruncatedRate(latestSelfPlay?.metrics) > 0.3 ? "warm" : "accent",
        })}
      </div>

      ${renderStageRail(stageMarkers, run)}
    </section>

    <section class="command-sidecar">
      <article class="panel command-now">
        <div class="command-section-head">
          <p class="section-kicker">Active Evidence</p>
          <h3>${escapeHtml(controller ? curriculumControllerPhaseLabel(controller.phase) : curriculumDecisionReasonLabel(latestDecision?.reason))}</h3>
        </div>
        <p class="command-explanation">${escapeHtml(
          controller
            ? `Comparing the active checkpoint against a ${curriculumControllerPhaseLabel(controller.phase)} reference.`
            : curriculumDecisionExplanation(run, latestDecision),
        )}</p>
        <div class="evidence-list">
          ${renderEvidenceRow("Current", compactPath(currentCheckpointPath) || formatCheckpointLabel(latestCheckpoint))}
          ${renderEvidenceRow("Reference", compactPath(referenceCheckpointPath) || evaluationPrefixAnchor(latestEvaluation?.metrics, primaryPrefix?.key))}
          ${renderEvidenceRow("Updated", describeTimestamp(controller?.updated_at || latestDecision?.checked_at || latestTrainingTime))}
          ${renderEvidenceRow("Checkpoint", latestCheckpoint ? formatCheckpointLabel(latestCheckpoint) : "none")}
        </div>
      </article>

      <article class="panel command-now">
        <div class="command-section-head">
          <p class="section-kicker">Hidden Run Context</p>
          <h3>${escapeHtml(probe.recommended_tier ? `Probe says ${probe.recommended_tier}` : "Run recipe")}</h3>
        </div>
        <div class="lab-note-grid">
          ${renderLabNote("Search", recipe.search_device || manifest.device || run.device || "unknown")}
          ${renderLabNote("Train", recipe.training_device || manifest.device || run.device || "unknown")}
          ${renderLabNote("Chunk", recipe.chunk_minutes ? `${Math.round(recipe.chunk_minutes)} min` : "n/a")}
          ${renderLabNote("Lag Games", recipe.lag_games ? `${recipe.lag_games}` : "n/a")}
          ${renderLabNote("Branching", Number.isFinite(probe.avg_branching_factor) ? formatNumber(probe.avg_branching_factor) : "n/a")}
          ${renderLabNote("State Space", Number.isFinite(probe.log10_state_space) ? `10^${formatNumber(probe.log10_state_space)}` : "n/a")}
        </div>
      </article>
    </section>
  `;
}

function renderPulseCard(card) {
  return `
    <article class="pulse-card pulse-card-${card.tone || "neutral"}">
      <div class="summary-label">${escapeHtml(card.label)}</div>
      <div class="pulse-value">${escapeHtml(String(card.value ?? "n/a"))}</div>
      <div class="summary-meta">${escapeHtml(card.meta || "")}</div>
    </article>
  `;
}

function renderStageRail(markers, run) {
  if (!markers.length) {
    return `
      <div class="stage-rail stage-rail-empty">
        <span>Standard run</span>
        <strong>${escapeHtml(formatIterationLabel(maxStep(groupMetricsByStream(run.metrics || []))))}</strong>
      </div>
    `;
  }

  const totalEnd = Math.max(...markers.map((marker) => Number(marker.end_step) || 0), 1);
  const currentStep = maxStep(groupMetricsByStream(run.metrics || []));
  return `
    <div class="stage-rail" aria-label="Curriculum stage progress">
      <div class="stage-rail-track">
        ${markers
          .map((marker, index) => {
            const start = Math.max(0, Number(marker.start_step) || 0);
            const end = Math.max(start, Number(marker.end_step) || start);
            const left = Math.max(0, Math.min(100, (start / totalEnd) * 100));
            const width = Math.max(6, Math.min(100 - left, ((end - start) / totalEnd) * 100));
            const active =
              currentStep >= start && currentStep <= end
                ? "is-active"
                : currentStep > end
                  ? "is-complete"
                  : "";
            return `
              <span
                class="stage-segment ${active}"
                style="left:${left}%;width:${width}%"
                title="${escapeHtml(marker.tier || `stage ${index + 1}`)}"
              ></span>
            `;
          })
          .join("")}
      </div>
      <div class="stage-rail-labels">
        ${markers
          .map(
            (marker) => `
              <span>
                <strong>${escapeHtml(marker.tier || "stage")}</strong>
                ${escapeHtml(formatIterationLabel(marker.end_step))}
              </span>
            `,
          )
          .join("")}
      </div>
    </div>
  `;
}

function renderEvidenceRow(label, value) {
  return `
    <div class="evidence-row">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(String(value || "n/a"))}</strong>
    </div>
  `;
}

function renderLabNote(label, value) {
  return `
    <div class="lab-note">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(String(value || "n/a"))}</strong>
    </div>
  `;
}

function compactPath(value) {
  if (!value) {
    return "";
  }
  const parts = String(value).split(/[\\/]+/).filter(Boolean);
  if (parts.length <= 3) {
    return parts.join("/");
  }
  return parts.slice(-3).join("/");
}

function preferredCheckpoint(run) {
  const checkpoints = run?.checkpoints || [];
  return (
    checkpoints.find((checkpoint) => checkpoint.is_latest || checkpoint.is_active) ||
    checkpoints.find((checkpoint) => checkpoint.is_latest_accepted || checkpoint.is_latest_candidate) ||
    checkpoints[0] ||
    null
  );
}

function renderInsights() {
  if (!state.selectedRun) {
    return;
  }

  const metrics = groupMetricsByStream(state.selectedRun.metrics || []);
  const manifest = state.selectedRun.manifest || {};
  const evaluationConfig = manifest.config?.evaluation || {};

  const cards = [
    ...(state.selectedRun.run_kind === "curriculum" ? [buildCurriculumInsight(state.selectedRun)] : []),
    buildLearningInsight(metrics.training),
    buildSelfPlayInsight(metrics.self_play),
    buildEvaluationInsight(metrics.evaluation, evaluationConfig),
  ];

  insightGridEl.innerHTML = cards
    .map(
      (card) => `
        <article class="insight-card insight-card-${card.tone || "neutral"}">
          <div class="metric-head">
            <div>
              <div class="summary-label">${card.kicker}</div>
              <h3>${card.title}</h3>
            </div>
            <div class="insight-badge">${card.badge}</div>
          </div>
          <div class="insight-summary">${card.summary}</div>
          <div class="insight-stat-row">
            ${card.facts.map((fact) => `<span class="insight-stat">${fact}</span>`).join("")}
          </div>
          <details class="insight-detail">
            <summary>Why</summary>
            <div class="insight-detail-copy">${card.details}</div>
          </details>
        </article>
      `,
    )
    .join("");
}

function renderCurriculumPanel() {
  const run = state.selectedRun;
  const curriculum = run?.curriculum || null;
  if (!curriculum || run?.run_kind !== "curriculum") {
    curriculumBlockEl.hidden = true;
    curriculumStatusEl.innerHTML = "";
    curriculumDecisionsEl.innerHTML = "";
    return;
  }

  curriculumBlockEl.hidden = false;
  const statusCards = [
    {
      label: "Stage",
      value: curriculumCurrentTier(run),
      meta:
        `${curriculumStageProgress(run) || "curriculum"}` +
        `${Number.isFinite(curriculumCurrentChunkIndex(run)) ? ` · chunk ${Math.round(curriculumCurrentChunkIndex(run))}` : ""}`,
    },
    {
      label: "Controller",
      value: curriculumDecisionBadge(run),
      meta: curriculumDecisionMeta(run),
    },
    {
      label: "History Gate",
      value: curriculumHistoryBadge(run),
      meta: curriculumHistoryMeta(run),
    },
    {
      label: "Plateau Count",
      value: curriculumPlateauProgress(run) || "n/a",
      meta: curriculumLatestDecisionSummary(run),
    },
  ];
  curriculumStatusEl.innerHTML = statusCards
    .map(
      (card) => `
        <article class="curriculum-status-card">
          <div class="summary-label">${escapeHtml(card.label)}</div>
          <div class="summary-value">${escapeHtml(card.value)}</div>
          <div class="summary-meta">${escapeHtml(card.meta)}</div>
        </article>
      `,
    )
    .join("");

  const decisions = Array.isArray(curriculum.recent_decisions) ? [...curriculum.recent_decisions].reverse() : [];
  curriculumDecisionsEl.innerHTML = decisions.length
    ? decisions
        .map(
          (decision) => `
            <article class="curriculum-decision-item">
              <div class="curriculum-decision-head">
                <div>
                  <div class="summary-label">${escapeHtml(titleCase(decision.tier || "stage"))}</div>
                  <div class="summary-meta">${escapeHtml(describeTimestamp(decision.checked_at))}</div>
                </div>
                <div class="delta-chip">${escapeHtml(curriculumDecisionReasonLabel(decision.reason))}</div>
              </div>
              <div class="insight-summary">${escapeHtml(curriculumDecisionExplanation(run, decision))}</div>
              <div class="insight-stat-row">
                ${curriculumDecisionFacts(run, decision)
                  .map((fact) => `<span class="insight-stat">${escapeHtml(fact)}</span>`)
                  .join("")}
              </div>
            </article>
          `,
        )
        .join("")
    : "<div class='empty-state'>No curriculum decisions recorded yet.</div>";
}

function renderTelemetry() {
  if (!state.selectedRun) {
    return;
  }

  destroyCharts();
  const metrics = groupMetricsByStream(state.selectedRun.metrics || []);
  const manifest = state.selectedRun.manifest || {};

  renderEvaluationPanels(
    evaluationMetricsEl,
    metrics.evaluation,
    manifest.config?.evaluation?.games_per_iteration || 0,
  );

  renderMetricCardGrid(selfPlayMetricsEl, metrics.self_play, [
    {
      id: "selfplay-length",
      key: "avg_length",
      label: "Avg Game Length",
      kind: "scalar",
      color: colors.accent,
      formatter: formatNumber,
      note: "resolution pressure",
    },
    {
      id: "selfplay-entropy",
      key: "avg_policy_entropy",
      label: "Search Entropy",
      kind: "scalar",
      color: colors.cool,
      formatter: formatNumber,
      note: "root uncertainty",
    },
    {
      id: "selfplay-decisive",
      key: "decisive_rate",
      accessor: (row) => resolveDecisiveRate(row.metrics),
      label: "Decisive Rate",
      kind: "rate",
      color: colors.warm,
      formatter: formatPercent,
      note: "board resolution",
    },
    {
      id: "selfplay-truncated",
      key: "truncated_rate",
      accessor: (row) => resolveTruncatedRate(row.metrics),
      label: "Truncated Rate",
      kind: "rate",
      color: colors.gold,
      formatter: formatPercent,
      note: "move-cap load",
    },
  ]);

  renderMetricCardGrid(trainingMetricsEl, metrics.training, [
    {
      id: "train-total",
      key: "total_loss",
      label: "Total Loss",
      kind: "scalar",
      color: colors.accent,
      formatter: formatNumber,
      note: "fit to replay target",
    },
    {
      id: "train-policy",
      key: "policy_loss",
      label: "Policy Loss",
      kind: "scalar",
      color: colors.warm,
      formatter: formatNumber,
      note: "policy head fit",
    },
    {
      id: "train-value",
      key: "value_loss",
      label: "Value Loss",
      kind: "scalar",
      color: colors.cool,
      formatter: formatNumber,
      note: "value head fit",
    },
    {
      id: "train-sampled-decisive",
      key: "sampled_decisive_fraction",
      label: "SGD Decisive Mix",
      kind: "rate",
      color: colors.cool,
      formatter: formatPercent,
      note: "sample weighting",
    },
    {
      id: "train-buffer",
      key: "buffer_size",
      label: "Replay Buffer",
      kind: "count",
      color: colors.gold,
      formatter: formatInteger,
      note: "available experience",
    },
  ]);
}

function renderMetricCardGrid(container, rows, specs) {
  if (!rows.length) {
    container.innerHTML = "<div class='empty-state'>No metrics in this section yet.</div>";
    return;
  }

  container.innerHTML = specs
    .map((spec) => {
      const series = seriesForSpec(rows, spec);
      const latest = latestValue(series);
      return `
        <article class="metric-card">
          <div class="metric-head">
            <div class="metric-label">${spec.label}</div>
            <div class="delta-chip">${describeSeriesShift(series, spec.kind)}</div>
          </div>
          <div class="metric-value">${spec.formatter(latest)}</div>
          ${spec.note ? `<div class="metric-note">${spec.note}</div>` : ""}
          ${renderChartMount(spec.id, spec.label)}
        </article>
      `;
    })
    .join("");

  specs.forEach((spec) => {
    const series = seriesForSpec(rows, spec);
    const smoothedSeries = exponentialMovingAverageSeries(series);
    const displayRawSeries = sampleSeriesForDisplay(series, DISPLAY_LIMITS.chartPoints);
    const displaySmoothedSeries = sampleSeriesForDisplay(
      smoothedSeries,
      DISPLAY_LIMITS.chartPoints,
    );
    const bounds = metricChartBounds(series, spec.kind);
    const stageLines = curriculumStageReferenceLines(state.selectedRun);
    const seriesList = [
      {
        name: `${spec.label} raw`,
        color: transparentizeColor(spec.color, 0.22),
        points: displayRawSeries,
        strokeWidth: 0.9,
      },
      {
        name: `${spec.label} EMA`,
        color: spec.color,
        points: displaySmoothedSeries,
        strokeWidth: 3.8,
      },
    ];
    if (chartLibraryAvailable) {
      renderLineChart(
        spec.id,
        seriesList,
        {
          bounds,
          rateScale: spec.kind === "rate",
          xReferenceLines: stageLines,
          valueFormatter: spec.formatter,
        },
      );
      return;
    }
    drawMultiSparkline(
      document.getElementById(spec.id),
      seriesList,
      bounds,
    );
  });
}

function renderEvaluationPanels(container, rows, fallbackGames) {
  if (!rows.length) {
    container.innerHTML = "<div class='empty-state'>No evaluation metrics yet.</div>";
    return;
  }

  const prefixes = evaluationPrefixes(rows);
  if (!prefixes.length) {
    container.innerHTML = "<div class='empty-state'>No baseline comparisons have landed yet.</div>";
    return;
  }

  container.innerHTML = prefixes
    .map((prefix) => renderOutcomePanel(prefix, rows, fallbackGames))
    .join("");

  prefixes.forEach((prefix) => {
    const scorePoints = evaluationScoreSeries(rows, prefix.key);
    const rollingScore = rollingEvaluationScoreSeries(rows, prefix.key, 10);
    const displayScorePoints = sampleSeriesForDisplay(
      scorePoints,
      DISPLAY_LIMITS.evaluationChartPoints,
    );
    const displayRollingScore = rollingScore
      ? {
          ...rollingScore,
          points: sampleSeriesForDisplay(
            rollingScore.points,
            DISPLAY_LIMITS.evaluationChartPoints,
          ),
        }
      : null;
    const stageLines = curriculumStageReferenceLines(state.selectedRun);
    const seriesList = [
      {
        name: "Raw score",
        color: scoreColor(prefix.key, 0.24),
        points: displayScorePoints,
        strokeWidth: 2.2,
      },
    ];
    if (displayRollingScore) {
      seriesList.push({
        name: `Rolling ${displayRollingScore.window}`,
        color: scoreColor(prefix.key, 0.96),
        points: displayRollingScore.points,
        strokeWidth: 4.1,
      });
    }
    const boundsSource = rollingScore?.points?.length ? rollingScore.points : scorePoints;
    const mainBounds = focusedRateBounds(boundsSource, {
      minSpan: 0.16,
      preserveExtents: true,
    });
    if (chartLibraryAvailable) {
      renderLineChart(`${prefix.key}-sparkline`, seriesList, {
        bounds: mainBounds,
        rateScale: true,
        emphasis: true,
        height: 264,
        xReferenceLines: stageLines,
        referenceLines: evaluationReferenceLines(prefix.key, latestEvaluationMetrics(rows, prefix.key)),
        valueFormatter: formatPercent,
      });
    } else {
      drawMultiSparkline(document.getElementById(`${prefix.key}-sparkline`), seriesList, {
        ...mainBounds,
      });
    }
  });
}

function evaluationPrefixes(rows) {
  const keys = Array.from(
    rows.reduce((found, row) => {
      Object.keys(row.metrics || {}).forEach((key) => {
        const match = key.match(/^(vs_[a-z0-9_]+)_win_rate$/);
        if (match) {
          found.add(match[1]);
        }
      });
      return found;
    }, new Set()),
  ).sort(compareEvaluationPrefix);
  return keys.map((key) => ({
    key,
    title: evaluationPrefixTitle(key),
    shortLabel: evaluationPrefixShortLabel(key),
    copy: evaluationPrefixCopy(key),
  }));
}

function evaluationPrefixLag(prefix) {
  const value = String(prefix || "");
  if (value === "vs_previous") {
    return 1;
  }
  const match = value.match(/^vs_(?:accepted_)?lag_(\d+)$/);
  return match ? Number(match[1]) : null;
}

function compareEvaluationPrefix(left, right) {
  const score = (prefix) => {
    if (prefix === "vs_bootstrap") {
      return 0;
    }
    const lag = evaluationPrefixLag(prefix);
    if (lag !== null) {
      return 100 + lag;
    }
    if (prefix === "vs_random") {
      return 1_000;
    }
    return 2_000;
  };
  const delta = score(left) - score(right);
  return delta || String(left).localeCompare(String(right));
}

function humanizeEvaluationKey(value) {
  const lag = evaluationPrefixLag(value);
  if (lag !== null) {
    return `Lag ${lag}`;
  }
  return String(value || "")
    .replace(/^vs_/, "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function evaluationPrefixTitle(prefix) {
  if (prefix === "vs_bootstrap") {
    return "Against Bootstrap";
  }
  if (prefix === "vs_random") {
    return "Against Random";
  }
  const lag = evaluationPrefixLag(prefix);
  if (lag !== null) {
    return `Against Lag ${lag}`;
  }
  return `Against ${humanizeEvaluationKey(prefix)}`;
}

function evaluationPrefixShortLabel(prefix) {
  if (prefix === "vs_bootstrap") {
    return "bootstrap";
  }
  if (prefix === "vs_random") {
    return "random";
  }
  const lag = evaluationPrefixLag(prefix);
  if (lag !== null) {
    return `lag ${lag}`;
  }
  return humanizeEvaluationKey(prefix).toLowerCase();
}

function evaluationPrefixCopy(prefix) {
  if (prefix === "vs_bootstrap") {
    return "start-of-run checkpoint";
  }
  if (prefix === "vs_random") {
    return "random policy baseline";
  }
  const lag = evaluationPrefixLag(prefix);
  if (lag !== null) {
    return `${lag}-iteration checkpoint lag`;
  }
  return `${humanizeEvaluationKey(prefix).toLowerCase()} baseline`;
}

function evaluationPrefixAnchor(metrics, prefix) {
  if (prefix === "vs_bootstrap") {
    return "bootstrap";
  }
  if (prefix === "vs_random") {
    return "random";
  }
  const referenceIteration = metrics?.[`${prefix}_reference_iteration`];
  if (Number.isFinite(referenceIteration)) {
    return formatIterationLabel(referenceIteration);
  }
  const lag = evaluationPrefixLag(prefix);
  if (lag !== null) {
    return `${lag}-iter lag`;
  }
  return "named baseline";
}

function hasEvaluationSeries(rows, prefix) {
  return rows.some((row) => Number.isFinite(row.metrics?.[`${prefix}_win_rate`]));
}

function renderOutcomePanel(prefix, rows, fallbackGames) {
  const latest = latestEvaluationMetrics(rows, prefix.key);
  const rollingScore = rollingEvaluationScoreSeries(rows, prefix.key, 10);
  if (!latest) {
    return `
      <article class="outcome-card">
        <div class="outcome-title">${prefix.title}</div>
        <div class="outcome-copy">No data yet for this opponent.</div>
      </article>
    `;
  }

  const games = resolveEvalGames(latest, prefix.key, fallbackGames);
  const counts = resolveOutcomeCounts(latest, prefix.key, games);
  const winRate = latest[`${prefix.key}_win_rate`];
  const drawRate = latest[`${prefix.key}_draw_rate`];
  const lossRate = latest[`${prefix.key}_loss_rate`];
  const scoreRate = evaluationScore(latest, prefix.key);
  const record = `${counts.wins}W ${counts.draws}D ${counts.losses}L`;
  const aggregate = aggregateOutcomeCounts(rows, prefix.key, fallbackGames);
  const recordSummary = `${aggregate.wins}W ${aggregate.draws}D ${aggregate.losses}L`;
  const rollingValue = rollingScore ? formatPercent(latestValue(rollingScore.points)) : null;
  const latestNote = drawRate > 0 ? `${formatPercent(scoreRate)} score` : `${formatPercent(winRate)} win rate`;
  const stats = [
    { label: "Latest score", value: formatPercent(scoreRate) },
    { label: "Run total", value: recordSummary },
    { label: "Anchor", value: evaluationPrefixAnchor(latest, prefix.key) },
  ];
  if (rollingValue) {
    stats.push({ label: `Rolling ${rollingScore.window}`, value: rollingValue });
  } else {
    stats.push({ label: "Role", value: prefix.copy });
  }

  return `
    <article class="outcome-card">
      <div class="outcome-head">
        <div class="outcome-head-copy">
          <div class="outcome-title">${prefix.title}</div>
          <div class="outcome-copy">${prefix.copy}</div>
        </div>
        <div class="sample-chip">${games} / iter</div>
      </div>
      <div class="outcome-layout">
        <div class="outcome-rail">
          <div class="outcome-record-block">
            <div class="summary-label">Latest record</div>
            <div class="outcome-record">${record}</div>
            <div class="record-chip">${latestNote}</div>
          </div>
          <div class="outcome-stat-list">
            ${stats
              .map(
                (stat) => `
                  <div class="outcome-stat">
                    <span>${stat.label}</span>
                    <strong>${stat.value}</strong>
                  </div>
                `,
              )
              .join("")}
          </div>
        </div>
        <div class="outcome-visuals">
          <div class="outcome-trend-head">
            <div>
              <div class="trend-label">Candidate score trend</div>
              <div class="trend-caption">${
                rollingScore
                  ? `scaled to recent range · ${rollingScore.window}-eval avg over raw`
                  : "scaled to recent range"
              }</div>
            </div>
            <div class="outcome-legend" aria-hidden="true">
              <div class="outcome-key">
                <span class="outcome-dot dot-win"></span>
                Wins <strong>${counts.wins}</strong>
              </div>
              <div class="outcome-key">
                <span class="outcome-dot dot-draw"></span>
                Draws <strong>${counts.draws}</strong>
              </div>
              <div class="outcome-key">
                <span class="outcome-dot dot-loss"></span>
                Losses <strong>${counts.losses}</strong>
              </div>
            </div>
          </div>
          ${renderChartMount(`${prefix.key}-sparkline`, `${prefix.title} score trend`, {
            className: "sparkline-focus",
            height: 264,
          })}
        </div>
      </div>
    </article>
  `;
}

function renderIterationLedger() {
  if (!state.selectedRun) {
    iterationTableEl.innerHTML = "";
    return;
  }

  const metrics = groupMetricsByStream(state.selectedRun.metrics || []);
  const manifest = state.selectedRun.manifest || {};
  const evalGames = manifest.config?.evaluation?.games_per_iteration || 0;
  const steps = uniqueSteps(metrics);
  const prefixes = evaluationPrefixes(metrics.evaluation);
  const showStageColumn = Boolean(state.selectedRun?.curriculum?.stage_markers?.length);
  if (!steps.length) {
    iterationTableEl.innerHTML = "";
    return;
  }
  const totalSteps = steps.length;
  const ledgerSteps =
    totalSteps > DISPLAY_LIMITS.ledgerRows
      ? steps.slice(totalSteps - DISPLAY_LIMITS.ledgerRows)
      : steps;
  const ledgerCaption =
    totalSteps > DISPLAY_LIMITS.ledgerRows
      ? `Showing latest ${ledgerSteps.length} of ${totalSteps} iterations to keep the dashboard responsive.`
      : `Showing all ${totalSteps} recorded iterations.`;

  iterationTableEl.innerHTML = `
    <caption class="iteration-caption">${ledgerCaption}</caption>
    <thead>
            <tr>
              <th>Iter</th>
              ${showStageColumn ? "<th>Stage</th>" : ""}
              <th>Avg Len</th>
              <th>Entropy</th>
              <th>Draw Rate</th>
              <th>Total Loss</th>
        <th>Value Loss</th>
        ${prefixes
          .map((prefix) => `<th>${prefix.title.replace("Against ", "Vs ")}</th>`)
          .join("")}
      </tr>
    </thead>
    <tbody>
      ${ledgerSteps
        .map((step) => {
          const selfRow = rowForStep(metrics.self_play, step);
          const trainRow = rowForStep(metrics.training, step);
          const evalRow = rowForStep(metrics.evaluation, step);
          const stageTier = stageTierForStep(state.selectedRun, step);
          return `
            <tr>
              <td class="table-mono">${step}</td>
              ${showStageColumn ? `<td>${stageTier || "n/a"}</td>` : ""}
              <td>${formatNumber(selfRow?.metrics?.avg_length)}</td>
              <td>${formatNumber(selfRow?.metrics?.avg_policy_entropy)}</td>
              <td>${formatPercent(selfRow?.metrics?.draw_rate)}</td>
              <td>${formatNumber(trainRow?.metrics?.total_loss)}</td>
              <td>${formatNumber(trainRow?.metrics?.value_loss)}</td>
              ${prefixes
                .map(
                  (prefix) =>
                    `<td class="table-mono">${formatOutcomeRecordFromMetrics(evalRow?.metrics || {}, prefix.key, evalGames)}</td>`,
                )
                .join("")}
            </tr>
          `;
        })
        .join("")}
    </tbody>
  `;
}

function renderGameList() {
  if (!state.selectedRun) {
    return;
  }
  const allGames = state.games;
  const games = filterGamesForGeneration(allGames, state.gameGenerationFilter);
  renderGameGenerationFilter(allGames, games);
  if (!games.length) {
    gameListEl.innerHTML =
      "<div class='empty-state'>No recorded games match this generation yet.</div>";
    return;
  }
  gameListEl.innerHTML = games
    .map((game) => {
      const controllerInfo = controllerInfoForRecordedGame(game, state.selectedRun);
      const gameLabel = game.display_file || game.file;
      const stageMeta = game.stage_tier ? ` · ${game.stage_tier}` : "";
      return `
        <button class="game-card ${state.selectedGame?.file === game.file ? "active" : ""}" data-file="${game.file}">
          <h4>${gameLabel}</h4>
          <div class="game-meta">
            <div>${describeGameCategory(game.category)}${stageMeta} · moves ${game.move_count}</div>
            <div>winner ${formatPlayerLabel(game.winner, controllerInfo.playerNames, "draw")} · truncated ${String(game.truncated)}</div>
          </div>
          <div class="game-card-controller">${controllerInfo.summary}</div>
        </button>
      `;
    })
    .join("");

  gameListEl.querySelectorAll("[data-file]").forEach((element) => {
    element.addEventListener("click", async () => {
      state.selectedGame = await loadSelectedGame(element.dataset.file);
      state.replayIndex = 0;
      renderGameList();
      renderReplay();
    });
  });
}

function renderReplay() {
  if (!state.selectedGame) {
    replayLabelEl.textContent = "Choose a game to inspect move-by-move.";
    replayParticipantsEl.innerHTML = "";
    replayBoardEl.innerHTML = "<div class='empty-state'>No game loaded.</div>";
    moveMetaEl.textContent = "";
    clearReplayValueTimeline("Choose a game to trace root values over time.");
    return;
  }

  const positions = state.selectedGame.positions || [];
  const moves = state.selectedGame.moves || [];
  if (!positions.length) {
    replayLabelEl.textContent = `${describeGameCategory(state.selectedGame.category)} · no replay positions`;
    renderRoleStrip(replayParticipantsEl, controllerInfoForRecordedGame(state.selectedGame));
    replayBoardEl.innerHTML =
      "<div class='empty-state'>This game record does not contain any saved positions.</div>";
    moveMetaEl.textContent = "";
    clearReplayValueTimeline("This replay has no saved positions to chart.");
    return;
  }

  const safeIndex = Math.max(0, Math.min(state.replayIndex, positions.length - 1));
  state.replayIndex = safeIndex;
  const position = positions[safeIndex];
  const move = safeIndex > 0 ? moves[safeIndex - 1] : null;
  const gameMetadata = replayGameMetadata();
  const playerNames = replayPlayerNames();
  const categoryLabel = describeGameCategory(state.selectedGame.category);
  renderRoleStrip(replayParticipantsEl, controllerInfoForRecordedGame(state.selectedGame));
  renderReplayScene(replayBoardEl, {
    gameName: state.selectedGame.game || state.selectedRun?.game,
    gameMetadata,
    game: state.selectedGame,
    position,
    move,
    positionIndex: safeIndex,
    totalPositions: positions.length,
  });
  renderReplayValueTimeline(state.selectedGame, safeIndex, playerNames);

  if (safeIndex === 0) {
    replayLabelEl.textContent = `${categoryLabel} · initial position`;
    moveMetaEl.textContent = buildReplayPositionSummary(position, playerNames);
    return;
  }

  const visitText = (move?.root_visit_distribution || [])
    .slice(0, 3)
    .map((entry) => `${entry.action_label}:${formatPercent(entry.probability)}`)
    .join(" · ");

  replayLabelEl.textContent = `${categoryLabel} · move ${move.move_index}`;
  moveMetaEl.textContent =
    `${formatPlayerLabel(move.player, playerNames)} played ${move.action_label} · ` +
    `root_value ${formatNumber(move.root_value)}${visitText ? ` · ${visitText}` : ""}`;
}

function renderArcadeView() {
  const gameRecord = selectedArcadeGameRecord();
  const bots = gameRecord?.bots || [];
  const playerNames = normalizePlayerNames(gameRecord?.game_metadata?.player_names);
  state.selectedArcadeBotId = normalizeArcadeBotSelection(
    state.selectedArcadeBotId,
    gameRecord,
  );
  state.selectedArcadeHumanSide = normalizeHumanSideForMetadata(
    state.selectedArcadeHumanSide,
    gameRecord?.game_metadata,
  );
  const selectedBot = selectedArcadeBotRecord();

  arcadeGameTitleEl.textContent = gameRecord?.title || "Choose a game";
  arcadeGameCopyEl.textContent = gameRecord
    ? arcadeDescriptions[gameRecord.game] ||
      "Load the latest trained bot for this game and play it directly in the browser."
    : "Pick a game from the library to load its latest playable bot.";
  arcadeGameMetaEl.innerHTML = gameRecord
    ? [
        `<span class="status-chip status-chip-accent">${escapeHtml(playerNames.join(" vs "))}</span>`,
        `<span class="status-chip status-chip-neutral">${gameRecord.bot_count} bot${
          gameRecord.bot_count === 1 ? "" : "s"
        }</span>`,
        `<span class="status-chip status-chip-cool">${escapeHtml(
          gameRecord.game_metadata?.default_human_side || playerNames[1],
        )} starts by default</span>`,
      ].join("")
    : "";

  arcadeBotSelectEl.innerHTML = bots.length
    ? bots
        .map((bot) => {
          const selected = bot.bot_id === state.selectedArcadeBotId ? "selected" : "";
          return `
            <option value="${escapeHtml(bot.bot_id)}" ${selected}>
              ${escapeHtml(bot.experiment_name)} · ${escapeHtml(formatCheckpointLabel(bot.checkpoint))}
            </option>
          `;
        })
        .join("")
    : '<option value="">No trained bots available</option>';
  arcadeBotSelectEl.disabled = !bots.length || state.arcadeBusy;
  arcadeHumanSideSelectEl.innerHTML = playerNames
    .map(
      (side) => `
        <option value="${escapeHtml(side)}" ${
          side === state.selectedArcadeHumanSide ? "selected" : ""
        }>
          ${escapeHtml(titleCase(side))}
        </option>
      `,
    )
    .join("");
  arcadeHumanSideSelectEl.value = state.selectedArcadeHumanSide;
  arcadeHumanSideSelectEl.disabled = !bots.length || state.arcadeBusy;
  arcadeStartButtonEl.disabled = !selectedBot || state.arcadeBusy;
  arcadeStartButtonEl.textContent = state.arcadeBusy ? "Working..." : "Start Game";
  arcadeResetButtonEl.disabled = !state.arcadeSession || state.arcadeBusy;

  if (!gameRecord) {
    arcadeSessionSummaryEl.textContent = "Choose a game with an available bot to begin.";
  } else if (!bots.length) {
    arcadeSessionSummaryEl.textContent =
      "This game is wired into the arcade, but it does not have a trained bot published yet.";
  } else if (state.arcadeError) {
    arcadeSessionSummaryEl.textContent = state.arcadeError;
  } else if (state.arcadeSession) {
    arcadeSessionSummaryEl.textContent =
      `${state.arcadeSession.checkpoint.label} loaded · ` +
      `human ${state.arcadeSession.human_side} vs model ${state.arcadeSession.ai_side}`;
  } else {
    arcadeSessionSummaryEl.textContent =
      `${selectedBot.experiment_name} ready · human ${state.selectedArcadeHumanSide} vs model ${opponentSide(
        state.selectedArcadeHumanSide,
        playerNames,
      )}`;
  }

  renderRoleStrip(
    arcadeSideSummaryEl,
    controllerInfoForArcade(gameRecord, selectedBot, state.arcadeSession),
  );
  renderSessionBoard({
    session: state.arcadeSession,
    boardEl: arcadeBoardEl,
    statusLabelEl: arcadeStatusLabelEl,
    statusMetaEl: arcadeStatusMetaEl,
    busy: state.arcadeBusy,
    onAction: submitArcadeHumanMove,
    emptyStatusLabel: selectedBot
      ? "Load the selected bot to begin."
      : "Choose a game with an available bot.",
    emptyBoardCopy: "No live game started.",
  });
  renderSessionActions({
    session: state.arcadeSession,
    actionListEl: arcadeActionListEl,
    busy: state.arcadeBusy,
    onAction: submitArcadeHumanMove,
    emptyCopy: "Start a game to see legal moves here.",
  });
  renderSessionLastMove({
    session: state.arcadeSession,
    outputEl: arcadeLastModelEl,
  });
}

function renderPlayPanel() {
  const run = state.selectedRun;
  const checkpoints = run?.checkpoints || [];
  const playerNames = runPlayerNames(run);
  state.selectedCheckpoint = normalizeCheckpointSelection(checkpoints, state.selectedCheckpoint);
  state.selectedHumanSide = normalizeHumanSideSelection(state.selectedHumanSide, run);
  const selectedCheckpoint = checkpoints.find(
    (checkpoint) => checkpoint.relative_path === state.selectedCheckpoint,
  );

  playCheckpointSelectEl.innerHTML = checkpoints.length
    ? checkpoints
        .map((checkpoint) => {
          const selected = checkpoint.relative_path === state.selectedCheckpoint ? "selected" : "";
          const markers = [
            checkpoint.is_latest ? "latest" : "",
            checkpoint.is_bootstrap ? "bootstrap" : "",
          ].filter(Boolean);
          const suffix = markers.length ? ` · ${markers.join(" · ")}` : "";
          return `<option value="${checkpoint.relative_path}" ${selected}>${formatCheckpointLabel(checkpoint)}${suffix}</option>`;
        })
        .join("")
    : "<option value=\"\">No checkpoints available</option>";
  playCheckpointSelectEl.disabled = !checkpoints.length || state.playBusy;
  playHumanSideSelectEl.innerHTML = playerNames
    .map(
      (side) =>
        `<option value="${escapeHtml(side)}" ${
          side === state.selectedHumanSide ? "selected" : ""
        }>${escapeHtml(titleCase(side))}</option>`,
    )
    .join("");
  playHumanSideSelectEl.value = state.selectedHumanSide;
  playHumanSideSelectEl.disabled = !checkpoints.length || state.playBusy;
  playStartButtonEl.disabled =
    !run || !selectedCheckpoint || state.playBusy;
  playStartButtonEl.textContent = state.playBusy ? "Working..." : "Start New Game";
  playResetButtonEl.disabled = !state.playSession || state.playBusy;

  if (!run) {
    playSessionSummaryEl.textContent = "Select a run to enable live play.";
  } else if (!checkpoints.length) {
    playSessionSummaryEl.textContent = "This run has no saved checkpoints yet.";
  } else if (state.playError) {
    playSessionSummaryEl.textContent = state.playError;
  } else if (state.playSession) {
    playSessionSummaryEl.textContent =
      `${state.playSession.checkpoint.label} loaded · ` +
      `human ${state.playSession.human_side} vs model ${state.playSession.ai_side}`;
  } else {
    playSessionSummaryEl.textContent =
      `${formatCheckpointLabel(selectedCheckpoint)} ready · ` +
      `human ${state.selectedHumanSide} vs model ${opponentSide(
        state.selectedHumanSide,
        playerNames,
      )}`;
  }

  renderRoleStrip(playSideSummaryEl, controllerInfoForPlay(run, state.playSession));
  renderSessionBoard({
    session: state.playSession,
    boardEl: playBoardEl,
    statusLabelEl: playStatusLabelEl,
    statusMetaEl: playStatusMetaEl,
    busy: state.playBusy,
    onAction: submitHumanMove,
    emptyStatusLabel: "Choose a checkpoint to begin.",
    emptyBoardCopy: "No live game started.",
  });
  renderSessionActions({
    session: state.playSession,
    actionListEl: playActionListEl,
    busy: state.playBusy,
    onAction: submitHumanMove,
    emptyCopy: "Start a game to see legal moves here.",
  });
  renderSessionLastMove({
    session: state.playSession,
    outputEl: playLastModelEl,
  });
}

function renderSessionBoard({
  session,
  boardEl,
  statusLabelEl,
  statusMetaEl,
  busy,
  onAction,
  emptyStatusLabel,
  emptyBoardCopy,
}) {
  if (!session) {
    statusLabelEl.textContent = emptyStatusLabel;
    boardEl.innerHTML = `<div class='empty-state'>${escapeHtml(emptyBoardCopy)}</div>`;
    statusMetaEl.textContent = "";
    return;
  }

  const sessionComplete =
    session.status === "truncated" ||
    session.status.endsWith("_win") ||
    session.status === "draw";
  const interactiveActions =
    !sessionComplete && session.current_player === session.human_player
      ? session.legal_actions || []
      : [];

  renderReplayScene(boardEl, {
    gameName: session.game,
    gameMetadata: session.game_metadata,
    game: {
      winner: session.winner,
      truncated: session.truncated,
      complete: sessionComplete,
    },
    position: session.position,
    move: session.last_move,
    positionIndex: session.move_count,
    totalPositions: session.move_count + 1,
    liveMode: true,
    interactiveActions,
    interactiveDisabled: busy,
    onAction,
  });

  statusLabelEl.textContent = buildSessionStatusLabel(session);
  statusMetaEl.textContent = buildSessionStatusMeta(session);
}

function renderSessionActions({
  session,
  actionListEl,
  busy,
  onAction,
  emptyCopy,
}) {
  if (!session) {
    actionListEl.innerHTML = `<div class='empty-state'>${escapeHtml(emptyCopy)}</div>`;
    return;
  }

  if (session.status === "truncated") {
    actionListEl.innerHTML =
      "<div class='empty-state'>Move cap reached. Reset the session or start from another checkpoint.</div>";
    return;
  }

  if (session.status.endsWith("_win") || session.status === "draw") {
    actionListEl.innerHTML = `<div class='empty-state'>${buildSessionResultText(session)}</div>`;
    return;
  }

  if (session.current_player !== session.human_player) {
    actionListEl.innerHTML =
      "<div class='empty-state'>The model is finishing its turn.</div>";
    return;
  }

  const legalActions = session.legal_actions || [];
  if (!legalActions.length) {
    actionListEl.innerHTML = "<div class='empty-state'>No legal moves available.</div>";
    return;
  }

  const othelloMode = session.game === "othello";
  const hasPassOnly =
    legalActions.length === 1 && String(legalActions[0].label || "").toLowerCase() === "pass";
  const helperCopy = othelloMode
    ? hasPassOnly
      ? "No placement is available. Use the forced pass to hand the turn back."
      : "Tap a glowing square on the board or use a coordinate button here."
    : "";

  actionListEl.innerHTML = `
    <div class="play-actions-head">
      <div>
        <div class="replay-aside-label">${othelloMode ? "Move Deck" : "Your Moves"}</div>
        ${helperCopy ? `<p class="play-action-note">${helperCopy}</p>` : ""}
      </div>
      <div class="game-filter-summary">${legalActions.length} legal move${
        legalActions.length === 1 ? "" : "s"
      }</div>
    </div>
    <div class="play-action-grid ${othelloMode ? "play-action-grid-othello" : ""}">
      ${legalActions
        .map(
          (entry) =>
            renderSessionActionButton(entry, {
              disabled: busy,
              othelloMode,
            }),
        )
        .join("")}
    </div>
  `;

  actionListEl.querySelectorAll("[data-action]").forEach((element) => {
    element.addEventListener("click", async () => {
      await onAction(Number(element.dataset.action));
    });
  });
}

function renderSessionLastMove({ session, outputEl }) {
  if (!session?.last_move) {
    outputEl.textContent = "";
    return;
  }

  const lastMove = session.last_move;
  const flipCount =
    session.game === "othello"
      ? Number(session.position?.state?.last_flips?.length || 0)
      : 0;
  const flipText = flipCount ? ` · flipped ${flipCount}` : "";
  const topActions = (lastMove.top_actions || [])
    .slice(0, 3)
    .map((entry) => `${entry.label}:${formatPercent(entry.probability)}`)
    .join(" · ");
  if (lastMove.source === "model") {
    outputEl.textContent =
      `Model played ${lastMove.action_label} · root_value ${formatNumber(
        lastMove.root_value,
      )}${flipText}${topActions ? ` · ${topActions}` : ""}`;
    return;
  }
  outputEl.textContent = `You played ${lastMove.action_label}${flipText}`;
}

function buildSessionStatusLabel(session) {
  if (session.status === "human_turn") {
    return `Your turn as ${session.human_side} on ${session.checkpoint.label}.`;
  }
  if (session.status === "truncated") {
    return `${session.checkpoint.label} · move cap reached`;
  }
  if (session.status.endsWith("_win") || session.status === "draw") {
    return `${session.checkpoint.label} · ${buildSessionResultText(session)}`;
  }
  return `${session.checkpoint.label} · model turn`;
}

function buildSessionStatusMeta(session) {
  const details = [
    `${session.move_count}/${session.max_moves} plies`,
    `${session.current_side} to move`,
  ];
  if (session.position?.legal_actions?.length) {
    details.push(`${session.position.legal_actions.length} legal moves`);
  }
  const othelloSummary = summarizeOthelloBoardState(session.position?.state);
  if (othelloSummary) {
    details.push(`discs ${othelloSummary.black}-${othelloSummary.white}`);
    if (othelloSummary.consecutivePasses > 0) {
      details.push(`${othelloSummary.consecutivePasses} consecutive pass${
        othelloSummary.consecutivePasses === 1 ? "" : "es"
      }`);
    }
  }
  return details.join(" · ");
}

function buildSessionResultText(session) {
  if (session.truncated) {
    return "Game truncated at the move limit.";
  }
  const othelloSummary = summarizeOthelloBoardState(session.position?.state);
  if (session.winner === 0 || session.winner === 1) {
    if (othelloSummary) {
      const winnerCount = session.winner === 0 ? othelloSummary.black : othelloSummary.white;
      const loserCount = session.winner === 0 ? othelloSummary.white : othelloSummary.black;
      return `${formatPlayerLabel(session.winner, sessionPlayerNames(session))} wins ${winnerCount}-${loserCount}.`;
    }
    return `${formatPlayerLabel(session.winner, sessionPlayerNames(session))} wins.`;
  }
  if (othelloSummary) {
    return `Game drawn ${othelloSummary.black}-${othelloSummary.white}.`;
  }
  return "Game drawn.";
}

function renderSessionActionButton(entry, options = {}) {
  const label = String(entry?.label || "");
  const disabled = options.disabled ? "disabled" : "";
  if (!options.othelloMode) {
    return `<button class="play-action-button" data-action="${entry.action}" ${disabled}>${escapeHtml(label)}</button>`;
  }

  const pass = label.toLowerCase() === "pass";
  return `
    <button
      class="play-action-button play-action-button-othello ${pass ? "play-action-button-pass" : ""}"
      data-action="${entry.action}"
      ${disabled}
    >
      <span class="play-action-primary">${escapeHtml(label)}</span>
      <span class="play-action-secondary">${pass ? "forced handoff" : "board coordinate"}</span>
    </button>
  `;
}

function handleCheckpointSelectionChange(event) {
  state.selectedCheckpoint = event.target.value;
  state.playError = "";
  renderPlayPanel();
}

function handleHumanSideChange(event) {
  state.selectedHumanSide = event.target.value;
  state.playError = "";
  renderPlayPanel();
}

function handleArcadeBotChange(event) {
  state.selectedArcadeBotId = event.target.value;
  state.arcadeSession = null;
  state.arcadeError = "";
  renderArcadeView();
  renderActiveView();
}

function handleArcadeHumanSideChange(event) {
  state.selectedArcadeHumanSide = event.target.value;
  state.arcadeError = "";
  renderArcadeView();
}

async function startArcadeSession() {
  const selectedBot = selectedArcadeBotRecord();
  if (!selectedBot || state.arcadeBusy) {
    return;
  }
  state.arcadeBusy = true;
  state.arcadeError = "";
  renderArcadeView();
  renderActiveView();
  try {
    state.arcadeSession = await postJson("/api/arcade/sessions", {
      run_id: selectedBot.run_id,
      checkpoint: selectedBot.checkpoint.relative_path,
      human_player: state.selectedArcadeHumanSide,
    });
    applySessionGameMetadata(state.arcadeSession);
    state.selectedArcadeHumanSide = state.arcadeSession.human_side;
  } catch (error) {
    state.arcadeSession = null;
    state.arcadeError = error.message;
  } finally {
    state.arcadeBusy = false;
    renderArcadeView();
    renderActiveView();
  }
}

async function resetArcadeSession() {
  if (!state.arcadeSession || state.arcadeBusy) {
    return;
  }
  state.arcadeBusy = true;
  state.arcadeError = "";
  renderArcadeView();
  renderActiveView();
  try {
    state.arcadeSession = await postJson(`/api/play/${state.arcadeSession.session_id}/reset`, {});
    applySessionGameMetadata(state.arcadeSession);
    state.selectedArcadeHumanSide = state.arcadeSession.human_side;
  } catch (error) {
    state.arcadeError = error.message;
  } finally {
    state.arcadeBusy = false;
    renderArcadeView();
    renderActiveView();
  }
}

async function submitArcadeHumanMove(action) {
  if (!state.arcadeSession || state.arcadeBusy) {
    return;
  }
  state.arcadeBusy = true;
  state.arcadeError = "";
  renderArcadeView();
  renderActiveView();
  try {
    state.arcadeSession = await postJson(`/api/play/${state.arcadeSession.session_id}/move`, {
      action,
    });
    applySessionGameMetadata(state.arcadeSession);
    state.selectedArcadeHumanSide = state.arcadeSession.human_side;
  } catch (error) {
    state.arcadeError = error.message;
  } finally {
    state.arcadeBusy = false;
    renderArcadeView();
    renderActiveView();
  }
}

async function startPlaySession() {
  if (!state.selectedRun || !state.selectedCheckpoint || state.playBusy) {
    return;
  }
  state.playBusy = true;
  state.playError = "";
  renderPlayPanel();
  try {
    state.playSession = await postJson(`/api/runs/${encodePath(state.selectedRun.run_id)}/play`, {
      checkpoint: state.selectedCheckpoint,
      human_player: state.selectedHumanSide,
    });
    applySessionGameMetadata(state.playSession);
    state.selectedHumanSide = state.playSession.human_side;
  } catch (error) {
    state.playSession = null;
    state.playError = error.message;
  } finally {
    state.playBusy = false;
    renderPlayPanel();
  }
}

async function resetPlaySession() {
  if (!state.playSession || state.playBusy) {
    return;
  }
  state.playBusy = true;
  state.playError = "";
  renderPlayPanel();
  try {
    state.playSession = await postJson(`/api/play/${state.playSession.session_id}/reset`, {});
    applySessionGameMetadata(state.playSession);
    state.selectedHumanSide = state.playSession.human_side;
  } catch (error) {
    state.playError = error.message;
  } finally {
    state.playBusy = false;
    renderPlayPanel();
  }
}

async function submitHumanMove(action) {
  if (!state.playSession || state.playBusy) {
    return;
  }
  state.playBusy = true;
  state.playError = "";
  renderPlayPanel();
  try {
    state.playSession = await postJson(`/api/play/${state.playSession.session_id}/move`, {
      action,
    });
    applySessionGameMetadata(state.playSession);
    state.selectedHumanSide = state.playSession.human_side;
  } catch (error) {
    state.playError = error.message;
  } finally {
    state.playBusy = false;
    renderPlayPanel();
  }
}

function buildReplayPositionSummary(position, playerNames = null) {
  const details = [];
  if (typeof position.player === "number") {
    details.push(`${formatPlayerLabel(position.player, playerNames)} to move`);
  }
  if (Array.isArray(position.legal_actions) && position.legal_actions.length) {
    details.push(`${position.legal_actions.length} legal moves`);
  }
  return details.join(" · ") || "Initial state";
}

function stepReplay(delta) {
  if (!state.selectedGame) {
    return;
  }
  state.replayIndex += delta;
  renderReplay();
}

function clearReplayValueTimeline(summary) {
  destroyChart("replay-value-chart");
  replayValueSummaryEl.textContent = summary;
  replayValueLegendEl.innerHTML = "";
  replayValueChartContainerEl.innerHTML =
    "<div class='empty-state'>Step through a replay to reveal the value trace.</div>";
}

function renderReplayValueTimeline(game, positionIndex, playerNames) {
  const timeline = replayValueSeries(game, game?.moves || [], positionIndex, playerNames);
  replayValueLegendEl.innerHTML = timeline.seriesList
    .map(
      (series) => `
        <div class="outcome-key">
          <span class="outcome-dot" style="background:${series.color}"></span>
          <strong>${escapeHtml(series.name)}</strong>
        </div>
      `,
    )
    .join("");

  if (!timeline.visiblePlies) {
    replayValueSummaryEl.textContent =
      timeline.totalPlies > 0 ? `Ply 0 of ${timeline.totalPlies}.` : "No per-move root values.";
    destroyChart("replay-value-chart");
    replayValueChartContainerEl.innerHTML =
      "<div class='empty-state'>Advance one move to start drawing the value history.</div>";
    return;
  }

  replayValueSummaryEl.textContent = `Ply ${timeline.visiblePlies} of ${timeline.totalPlies}.`;
  if (!document.getElementById("replay-value-chart")) {
    replayValueChartContainerEl.innerHTML = renderChartMount(
      "replay-value-chart",
      "Replay root value timeline",
      {
        className: "sparkline-focus",
        height: 232,
      },
    );
  }

  if (chartLibraryAvailable) {
    renderLineChart("replay-value-chart", timeline.seriesList, {
      bounds: timeline.bounds,
      emphasis: true,
      height: 232,
      reuseExisting: true,
      showYAxis: true,
      valueFormatter: formatNumber,
      referenceLines: [{ value: 0, color: colors.grid }],
      xLabel: "Ply",
      numericX: true,
      xMin: 1,
      xMax: timeline.totalPlies,
      xTickAmount: 5,
      markerSize: 4,
    });
    return;
  }
  drawMultiSparkline(
    document.getElementById("replay-value-chart"),
    timeline.seriesList,
    timeline.bounds,
    {
      yFormatter: formatNumber,
    },
  );
}

function replayValueSeries(game, moves, positionIndex, playerNames) {
  const resolvedNames = normalizePlayerNames(playerNames);
  const palette = replayValuePalette(game, resolvedNames);
  const recordedMoves = moves.filter(
    (move) =>
      Number.isFinite(move?.root_value) && (move.player === 0 || move.player === 1),
  );
  const pointsByPlayer = [[], []];
  const boundsPointsByPlayer = [[], []];

  recordedMoves.forEach((move) => {
    const ply = move.move_index + 1;
    const rootValue = Number(move.root_value);
    const point = { x: ply, y: rootValue };
    boundsPointsByPlayer[move.player].push(point);
    if (move.move_index < positionIndex) {
      pointsByPlayer[move.player].push(point);
    }
  });

  const boundsSeriesList = [
    { points: boundsPointsByPlayer[0] },
    { points: boundsPointsByPlayer[1] },
  ];

  return {
    bounds: replayValueBounds(boundsSeriesList),
    totalPlies: recordedMoves.length,
    visiblePlies: pointsByPlayer[0].length + pointsByPlayer[1].length,
    seriesList: [
      {
        name: palette[0].label,
        color: palette[0].color,
        points: pointsByPlayer[0],
        strokeWidth: 3.2,
      },
      {
        name: palette[1].label,
        color: palette[1].color,
        points: pointsByPlayer[1],
        strokeWidth: 3.2,
      },
    ],
  };
}

function replayValuePalette(game, playerNames) {
  const rendererName = String(
    game?.game_metadata?.replay_renderer || game?.game || state.selectedRun?.game || "",
  ).toLowerCase();
  return playerNames.map((playerName, index) => {
    const normalized = String(playerName || "").toLowerCase();
    if (rendererName.includes("othello")) {
      return {
        label: titleCase(playerName),
        color: normalized === "white" ? "#b4872d" : "#1e2824",
      };
    }
    if (rendererName.includes("connect4") || normalized === "red" || normalized === "yellow") {
      return {
        label: titleCase(playerName),
        color: normalized === "yellow" ? "#d6a323" : "#b63b1a",
      };
    }
    if (rendererName.includes("continuum")) {
      return {
        label: titleCase(playerName),
        color: normalized === "white" ? "#d9c8a4" : "#6b8590",
      };
    }
    if (rendererName.includes("checkers")) {
      return {
        label: titleCase(playerName),
        color: normalized === "white" ? "#d7c2a1" : "#223029",
      };
    }
    if (rendererName.includes("go")) {
      return {
        label: titleCase(playerName),
        color: normalized === "white" ? "#d9d9d9" : "#333333",
      };
    }
    if (rendererName.includes("tictactoe")) {
      return {
        label: titleCase(playerName),
        color: normalized === "o" ? "#4a9edd" : "#e05a3a",
      };
    }
    return {
      label: titleCase(playerName),
      color: index === 0 ? colors.accent : colors.cool,
    };
  });
}

function replayValueBounds(seriesList) {
  const allPoints = seriesList.flatMap((series) => series.points);
  if (!allPoints.length) {
    return { min: -1, max: 1 };
  }
  const focused = focusedValueBounds(allPoints, {
    preserveExtents: true,
    minSpan: 0.16,
    topPadding: 0.03,
    bottomPadding: 0.03,
  });
  return normalizeBounds(
    clamp(Math.min(focused.min ?? -0.08, -0.04), -1, 1),
    clamp(Math.max(focused.max ?? 0.08, 0.04), -1, 1),
    {
      clampMin: -1,
      clampMax: 1,
      minSpan: 0.12,
      expandBias: 0.5,
    },
  );
}

function groupMetricsByStream(rows) {
  return rows.reduce(
    (acc, row) => {
      if (!acc[row.stream]) {
        acc[row.stream] = [];
      }
      acc[row.stream].push(row);
      return acc;
    },
    { self_play: [], training: [], evaluation: [] },
  );
}

function metricSeries(rows, key) {
  return rows
    .filter((row) => row.metrics && Number.isFinite(row.metrics[key]))
    .map((row) => ({ x: row.step, y: row.metrics[key] }));
}

function metricSeriesWithAccessor(rows, accessor) {
  return rows
    .map((row) => ({ x: row.step, y: accessor(row) }))
    .filter((point) => Number.isFinite(point.y));
}

function sampleSeriesForDisplay(points, maxPoints) {
  if (!Array.isArray(points) || points.length <= maxPoints || maxPoints < 3) {
    return points;
  }

  const first = points[0];
  const last = points[points.length - 1];
  const interior = points.slice(1, -1);
  const bucketCount = Math.max(1, Math.floor((maxPoints - 2) / 2));
  const bucketSize = Math.ceil(interior.length / bucketCount);
  const sampled = [first];

  for (let index = 0; index < interior.length; index += bucketSize) {
    const bucket = interior.slice(index, index + bucketSize);
    if (!bucket.length) {
      continue;
    }
    if (bucket.length === 1) {
      sampled.push(bucket[0]);
      continue;
    }

    let minPoint = bucket[0];
    let maxPoint = bucket[0];
    bucket.forEach((point) => {
      if (point.y < minPoint.y) {
        minPoint = point;
      }
      if (point.y > maxPoint.y) {
        maxPoint = point;
      }
    });

    if (minPoint.x === maxPoint.x && minPoint.y === maxPoint.y) {
      sampled.push(minPoint);
      continue;
    }

    if (minPoint.x <= maxPoint.x) {
      sampled.push(minPoint, maxPoint);
    } else {
      sampled.push(maxPoint, minPoint);
    }
  }

  sampled.push(last);

  const deduped = sampled.filter((point, index) => {
    if (index === 0) {
      return true;
    }
    const previous = sampled[index - 1];
    return previous.x !== point.x || previous.y !== point.y;
  });
  if (deduped.length <= maxPoints) {
    return deduped;
  }

  const stride = (deduped.length - 1) / (maxPoints - 1);
  return Array.from({ length: maxPoints }, (_, index) => deduped[Math.round(index * stride)]);
}

function seriesForSpec(rows, spec) {
  if (spec.accessor) {
    return metricSeriesWithAccessor(rows, spec.accessor);
  }
  return metricSeries(rows, spec.key);
}

function exponentialMovingAverageSeries(points, alpha = METRIC_EMA_ALPHA) {
  if (!Array.isArray(points) || !points.length) {
    return [];
  }
  const normalizedAlpha = clamp(alpha, 0, 1);
  let previous = points[0].y;
  return points.map((point, index) => {
    if (index === 0) {
      return { x: point.x, y: previous };
    }
    previous = normalizedAlpha * point.y + (1 - normalizedAlpha) * previous;
    return { x: point.x, y: previous };
  });
}

function latestRow(rows) {
  return rows.length ? rows[rows.length - 1] : null;
}

function latestValue(series) {
  return series.length ? series[series.length - 1].y : null;
}

function maxStep(metrics) {
  return uniqueSteps(metrics).slice(-1)[0] || 0;
}

function uniqueSteps(metrics) {
  return Array.from(
    new Set(
      Object.values(metrics)
        .flat()
        .map((row) => row.step),
    ),
  ).sort((left, right) => left - right);
}

function rowForStep(rows, step) {
  return rows.find((row) => row.step === step) || null;
}

function resolveDecisiveRate(metrics) {
  if (Number.isFinite(metrics?.decisive_rate)) {
    return metrics.decisive_rate;
  }
  if (Number.isFinite(metrics?.draw_rate)) {
    return 1 - metrics.draw_rate;
  }
  return null;
}

function resolveTruncatedRate(metrics) {
  if (Number.isFinite(metrics?.truncated_rate)) {
    return metrics.truncated_rate;
  }
  if (
    Number.isFinite(metrics?.truncated_games) &&
    Number.isFinite(metrics?.games) &&
    metrics.games > 0
  ) {
    return metrics.truncated_games / metrics.games;
  }
  return null;
}

function buildLearningInsight(trainingRows) {
  const totalSeries = metricSeries(trainingRows, "total_loss");
  const valueSeries = metricSeries(trainingRows, "value_loss");
  const totalShift = describeSeriesShift(totalSeries, "scalar");
  const improving =
    totalSeries.length >= 2 && totalSeries[totalSeries.length - 1].y <= totalSeries[0].y;
  return {
    kicker: "Learning",
    badge: totalShift,
    title: improving ? "Loss is tighter than the run start" : "Loss has drifted above the run start",
    summary: improving
      ? "The optimizer is fitting the current replay target more closely than at the start."
      : "The optimizer is fitting a harder moving target less cleanly than at the start.",
    facts: [
      `latest total ${formatNumber(latestValue(totalSeries))}`,
      `latest value ${formatNumber(latestValue(valueSeries))}`,
    ],
    details:
      `Total loss is ${totalShift.toLowerCase()}. In self-play that is a fit signal, not a direct strength score, ` +
      "because replay targets shift as search, openings, and opponents change. Use evaluation records to judge actual progress.",
    tone: improving ? "accent" : "warm",
  };
}

function buildSelfPlayInsight(selfRows) {
  const entropySeries = metricSeries(selfRows, "avg_policy_entropy");
  const decisiveSeries = metricSeriesWithAccessor(selfRows, (row) => resolveDecisiveRate(row.metrics));
  const truncatedSeries = metricSeriesWithAccessor(selfRows, (row) =>
    resolveTruncatedRate(row.metrics),
  );
  const latestDecisive = latestValue(decisiveSeries);
  const latestTruncated = latestValue(truncatedSeries);
  const entropy = latestValue(entropySeries);
  const healthyPressure = latestDecisive >= 0.5 && latestTruncated < 0.3;
  return {
    kicker: "Self-Play",
    badge: formatPercent(latestDecisive),
    title: healthyPressure ? "Self-play is producing usable pressure" : "Self-play signal is getting thin",
    summary: healthyPressure
      ? "Enough games are ending decisively without leaning too hard on the move cap."
      : "Too many games are ending as draws or at the move cap for a clean learning signal.",
    facts: [
      `entropy ${formatNumber(entropy)}`,
      `truncation ${formatPercent(latestTruncated)}`,
    ],
    details:
      "If decisive rate drops while entropy also collapses, the policy may be getting overconfident without improving. " +
      "If truncation climbs, increase board-resolution pressure before trusting training loss.",
    tone: healthyPressure ? "accent" : "warm",
  };
}

function buildEvaluationInsight(evaluationRows, evaluationConfig) {
  const latest = latestRow(evaluationRows);
  const prefixes = evaluationPrefixes(evaluationRows);
  const primaryPrefix = prefixes[0] || null;
  const confidenceLabel = evaluationPlanLabel(evaluationConfig, prefixes.length);
  const latestGames = primaryPrefix
    ? resolveEvalGames(
        latest?.metrics || {},
        primaryPrefix.key,
        evaluationConfig.games_per_iteration || 0,
      )
    : 0;
  const primaryRecord = primaryPrefix
    ? formatOutcomeRecordFromMetrics(
        latest?.metrics || {},
        primaryPrefix.key,
        latestGames,
      )
    : "n/a";
  const primaryTrend = primaryPrefix
    ? windowedMetricTrend(evaluationRows, `${primaryPrefix.key}_win_rate`)
    : null;
  const trustworthySample = latestGames >= 8;
  return {
    kicker: "Evaluation",
    badge: confidenceLabel,
    title: primaryPrefix
      ? (trustworthySample ? "Baseline evidence is usable" : "Baseline evidence is still sparse")
      : "No baseline comparisons have landed yet",
    summary: primaryPrefix
      ? `Latest ${primaryPrefix.shortLabel} record ${primaryRecord}.`
      : "This run has not reached a scheduled baseline checkpoint yet.",
    facts: [
      `${prefixes.length} baseline${prefixes.length === 1 ? "" : "s"} tracked`,
      primaryTrend
        ? `rolling ${primaryPrefix.shortLabel} ${formatPercent(primaryTrend.last)}`
        : `plan ${confidenceLabel}`,
    ],
    details:
      `${describeEvaluationSample(evaluationConfig)} ` +
      (primaryPrefix
        ? `Current lead anchor: ${primaryPrefix.title.toLowerCase()} (${evaluationPrefixAnchor(latest?.metrics, primaryPrefix.key)}). `
        : "") +
      (primaryTrend
        ? (
            `Across the run, ${primaryPrefix.shortLabel} win rate moved from ${formatPercent(primaryTrend.first)} ` +
            `in the first ${primaryTrend.window} evals to ${formatPercent(primaryTrend.last)} ` +
            `in the last ${primaryTrend.window}.`
          )
        : ""),
    tone: trustworthySample ? "cool" : "warm",
  };
}

function buildCurriculumInsight(run) {
  const controller = activeCurriculumController(run);
  const decision = latestCurriculumDecision(run);
  const title = controller
    ? `Controller is running a ${curriculumControllerPhaseLabel(controller.phase)}`
    : decision?.reason === "minimum_dwell"
      ? "Curriculum is waiting out the dwell gate"
      : decision?.reason === "insufficient_iteration_history"
        ? "Curriculum is waiting for more within-tier history"
        : decision?.reason === "lag_improving"
          ? "Current checkpoint is still ahead of lagged references"
          : decision?.reason === "lag_plateau"
            ? "Plateau evidence is accumulating"
            : decision?.reason === "final_plateau_confirmed"
              ? "Final stage plateau is confirmed"
              : "Curriculum controller is advancing stage by stage";
  const badge = controller
    ? controller.device || "controller"
    : curriculumDecisionBadge(run);
  return {
    kicker: "Curriculum",
    badge,
    title,
    summary: controller
      ? `The controller is actively comparing the current checkpoint against a ${curriculumControllerPhaseLabel(controller.phase)} reference.`
      : curriculumDecisionExplanation(run, decision),
    facts: [
      `${curriculumStageProgress(run) || "curriculum"}`,
      `stage iter ${formatInteger(curriculumStageIteration(run))}`,
      `eval iter ${formatInteger(curriculumStageEvaluatedIteration(run))}`,
      curriculumPlateauProgress(run) || "no plateau count yet",
    ],
    details:
      "Lag checks are stage-local on purpose. When the curriculum promotes from Small to Medium to Large to XLarge, " +
      "the controller resets its comparison history because the self-play distribution and training target changed with the tier. " +
      "Global charts should stay continuous, but promote/stop logic should only compare checkpoints within the current tier.",
    tone: curriculumDecisionTone(run),
  };
}

function formatIterationLabel(iteration) {
  if (!Number.isFinite(iteration)) {
    return "n/a";
  }
  const rounded = Math.round(iteration);
  return rounded <= 0 ? "bootstrap" : `iter ${rounded}`;
}

function evaluationPrefixesFromMetrics(metrics) {
  return Object.keys(metrics || {})
    .map((key) => key.match(/^(vs_[a-z0-9_]+)_win_rate$/))
    .filter(Boolean)
    .map((match) => match[1])
    .sort(compareEvaluationPrefix);
}

function preferredEvaluationSummary(metrics) {
  const prefixes = evaluationPrefixesFromMetrics(metrics);
  for (const prefix of prefixes) {
    const games = resolveEvalGames(metrics, prefix, 0);
    return `${evaluationPrefixShortLabel(prefix)} ${formatOutcomeRecordFromMetrics(metrics, prefix, games)}`;
  }
  return "no eval yet";
}

function evaluationPlanLabel(evaluationConfig, baselineCount = 0) {
  const fullGames = evaluationConfig?.games_per_iteration || 0;
  if (!fullGames) {
    return "n/a";
  }
  if (!baselineCount) {
    return `${fullGames}g`;
  }
  return `${fullGames}g x ${baselineCount}`;
}

function describeEvaluationSchedule(evaluationConfig) {
  const clauses = [];
  if (evaluationConfig?.compare_with_random) {
    clauses.push(`random every ${evaluationConfig.compare_with_random_interval || 1} iters`);
  }
  if (evaluationConfig?.compare_with_bootstrap) {
    clauses.push(`bootstrap every ${evaluationConfig.compare_with_bootstrap_interval || 1} iters`);
  }
  const lags = evaluationConfig?.compare_with_checkpoint_lags || [];
  if (lags.length) {
    clauses.push(
      `lag ${lags.map((lag) => Number(lag)).join("/")} every ${
        evaluationConfig.compare_with_checkpoint_lag_interval || 1
      } iters`,
    );
  }
  return clauses.length ? clauses.join(" · ") : "no baselines configured";
}

function describeEvaluationSample(evaluationConfig) {
  const fullGames = evaluationConfig?.games_per_iteration || 0;
  if (!fullGames) {
    return "No evaluation sample is configured yet.";
  }
  if (fullGames < 8) {
    return (
      `Each scheduled baseline runs ${fullGames} game${fullGames === 1 ? "" : "s"}; ` +
      "treat single checkpoints as directional only. " +
      `${describeEvaluationSchedule(evaluationConfig)}.`
    );
  }
  if (fullGames < 16) {
    return (
      `Each scheduled baseline runs ${fullGames} games, which is usually enough for local iteration ` +
      `without being a strong benchmark. ${describeEvaluationSchedule(evaluationConfig)}.`
    );
  }
  return (
    `Each scheduled baseline runs ${fullGames} games, which gives a much steadier read than a single short spot-check. ` +
    `${describeEvaluationSchedule(evaluationConfig)}.`
  );
}

function latestEvaluationMetrics(rows, prefix) {
  return (
    [...rows]
      .reverse()
      .find((row) => Number.isFinite(row.metrics?.[`${prefix}_win_rate`]))
      ?.metrics || null
  );
}

function resolveEvalGames(metrics, prefix, fallbackGames) {
  return metrics?.[`${prefix}_games`] || fallbackGames || 0;
}

function resolveOutcomeCounts(metrics, prefix, fallbackGames) {
  const games = resolveEvalGames(metrics, prefix, fallbackGames);
  const wins =
    metrics?.[`${prefix}_wins`] ?? Math.round((metrics?.[`${prefix}_win_rate`] || 0) * games);
  const draws =
    metrics?.[`${prefix}_draws`] ?? Math.round((metrics?.[`${prefix}_draw_rate`] || 0) * games);
  const losses =
    metrics?.[`${prefix}_losses`] ??
    Math.max(0, games - wins - draws);
  return { games, wins, draws, losses };
}

function aggregateOutcomeCounts(rows, prefix, fallbackGames) {
  return rows.reduce(
    (accumulator, row) => {
      if (!Number.isFinite(row.metrics?.[`${prefix}_win_rate`])) {
        return accumulator;
      }
      const counts = resolveOutcomeCounts(row.metrics, prefix, fallbackGames);
      return {
        wins: accumulator.wins + counts.wins,
        draws: accumulator.draws + counts.draws,
        losses: accumulator.losses + counts.losses,
      };
    },
    { wins: 0, draws: 0, losses: 0 },
  );
}

function windowedMetricTrend(rows, key, preferredWindow = 10) {
  const seriesRows = rows.filter((row) => Number.isFinite(row.metrics?.[key]));
  const window = Math.min(preferredWindow, Math.floor(seriesRows.length / 2));
  if (window < 2) {
    return null;
  }
  const first = averageMetricValue(seriesRows.slice(0, window), key);
  const last = averageMetricValue(seriesRows.slice(-window), key);
  if (!Number.isFinite(first) || !Number.isFinite(last)) {
    return null;
  }
  return { window, first, last, delta: last - first };
}

function averageMetricValue(rows, key) {
  const values = rows
    .map((row) => row.metrics?.[key])
    .filter((value) => Number.isFinite(value));
  if (!values.length) {
    return null;
  }
  return values.reduce((total, value) => total + value, 0) / values.length;
}

function rollingMetricSeries(rows, key, preferredWindow = 10) {
  return rollingAveragePoints(metricSeries(rows, key), preferredWindow);
}

function rollingEvaluationScoreSeries(rows, prefix, preferredWindow = 10) {
  return rollingAveragePoints(evaluationScoreSeries(rows, prefix), preferredWindow);
}

function rollingAveragePoints(source, preferredWindow = 10) {
  const window = Math.min(preferredWindow, source.length);
  if (window < 2) {
    return null;
  }
  return {
    window,
    points: source.map((point, index) => {
      const start = Math.max(0, index - window + 1);
      const slice = source.slice(start, index + 1);
      const average =
        slice.reduce((total, entry) => total + entry.y, 0) / Math.max(1, slice.length);
      return { x: point.x, y: average };
    }),
  };
}

function evaluationScore(metrics, prefix) {
  if (!metrics || !Number.isFinite(metrics[`${prefix}_win_rate`])) {
    return null;
  }
  const winRate = metrics[`${prefix}_win_rate`] || 0;
  const drawRate = metrics[`${prefix}_draw_rate`] || 0;
  return Math.min(1, Math.max(0, winRate + drawRate * 0.5));
}

function evaluationScoreSeries(rows, prefix) {
  return rows
    .map((row) => {
      const score = evaluationScore(row.metrics, prefix);
      return Number.isFinite(score) ? { x: row.step, y: score } : null;
    })
    .filter(Boolean);
}

function focusedRateBounds(points, options = {}) {
  const values = points
    .map((point) => point?.y)
    .filter((value) => Number.isFinite(value));
  if (!values.length) {
    return { min: 0, max: 1 };
  }
  const focusWindow = Math.min(values.length, options.window ?? Math.max(10, Math.round(values.length * 0.35)));
  const focusValues = values.slice(-focusWindow);
  const minValue = Math.min(...focusValues);
  const maxValue = Math.max(...focusValues);
  const fullMin = Math.min(...values);
  const fullMax = Math.max(...values);
  const minSpan = options.minSpan ?? 0.14;
  const spread = Math.max(minSpan, maxValue - minValue, fullMax - fullMin);
  const topPadding = options.topPadding ?? Math.max(0.01, spread * 0.07);
  const bottomPadding = options.bottomPadding ?? Math.max(0.014, spread * 0.11);
  const rawMin = options.preserveExtents
    ? clamp(Math.min(fullMin, minValue - bottomPadding), 0, 1)
    : clamp(minValue - bottomPadding, 0, 1);
  const rawMax = options.preserveExtents
    ? clamp(Math.max(fullMax, maxValue + topPadding), 0, 1)
    : clamp(maxValue + topPadding, 0, 1);
  return normalizeBounds(rawMin, rawMax, {
    clampMin: 0,
    clampMax: 1,
    minSpan,
    expandBias: 0.68,
  });
}

function focusedValueBounds(points, options = {}) {
  const values = points
    .map((point) => point?.y)
    .filter((value) => Number.isFinite(value));
  if (!values.length) {
    return {};
  }
  const focusWindow = Math.min(values.length, options.window ?? Math.max(10, Math.round(values.length * 0.35)));
  const focusValues = values.slice(-focusWindow);
  const focusMin = Math.min(...focusValues);
  const focusMax = Math.max(...focusValues);
  const fullMin = Math.min(...values);
  const fullMax = Math.max(...values);
  const sourceMin = options.preserveExtents === false ? focusMin : Math.min(fullMin, focusMin);
  const sourceMax = options.preserveExtents === false ? focusMax : Math.max(fullMax, focusMax);
  const spread = Math.max(sourceMax - sourceMin, Math.abs(sourceMax || 1) * 0.04, options.minSpan ?? 0.001);
  const topPadding = options.topPadding ?? Math.max(spread * 0.05, 0.001);
  const bottomPadding = options.bottomPadding ?? Math.max(spread * 0.08, 0.001);
  return normalizeBounds(sourceMin - bottomPadding, sourceMax + topPadding, {
    minSpan: options.minSpan ?? spread * 0.24,
    expandBias: 0.7,
  });
}

function metricChartBounds(points, kind) {
  if (!points.length) {
    return {};
  }
  if (kind === "rate") {
    return focusedRateBounds(points, {
      preserveExtents: true,
      minSpan: 0.08,
      topPadding: 0.008,
      bottomPadding: 0.012,
    });
  }
  return focusedValueBounds(points, {
    preserveExtents: true,
  });
}

function normalizeBounds(minValue, maxValue, options = {}) {
  let min = minValue;
  let max = maxValue;
  const minSpan = options.minSpan ?? 0;
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return {};
  }
  if (max <= min) {
    const fallbackSpan = Math.max(minSpan, Math.abs(max || 1) * 0.12, 0.001);
    min -= fallbackSpan * 0.65;
    max += fallbackSpan * 0.35;
  }
  if (max - min < minSpan) {
    const deficit = minSpan - (max - min);
    const expandBias = options.expandBias ?? 0.6;
    min -= deficit * expandBias;
    max += deficit * (1 - expandBias);
  }
  if (Number.isFinite(options.clampMin)) {
    min = Math.max(options.clampMin, min);
  }
  if (Number.isFinite(options.clampMax)) {
    max = Math.min(options.clampMax, max);
  }
  if (Number.isFinite(options.clampMin) && Number.isFinite(options.clampMax) && max - min < minSpan) {
    min = Math.max(options.clampMin, max - minSpan);
    max = Math.min(options.clampMax, min + minSpan);
  }
  return { min, max };
}

function evaluationReferenceLines(prefix, metrics) {
  return [{ value: 0.5, color: colors.grid }];
}

function scoreColor(prefix, alpha = 1) {
  if (prefix === "vs_random") {
    return withAlpha(colors.accent, alpha);
  }
  if (prefix === "vs_bootstrap") {
    return withAlpha(colors.cool, alpha);
  }
  if (evaluationPrefixLag(prefix) !== null) {
    return withAlpha(colors.gold, alpha);
  }
  return withAlpha(colors.gold, alpha);
}

function evaluationToneForPrefix(prefix) {
  if (prefix === "vs_random") {
    return "accent";
  }
  if (prefix === "vs_bootstrap") {
    return "cool";
  }
  if (evaluationPrefixLag(prefix) !== null) {
    return "warm";
  }
  return "neutral";
}

function formatOutcomeRecordFromMetrics(metrics, prefix, fallbackGames) {
  if (!metrics || !Number.isFinite(metrics[`${prefix}_win_rate`])) {
    return "n/a";
  }
  const counts = resolveOutcomeCounts(metrics, prefix, fallbackGames);
  return `${counts.wins}W-${counts.draws}D-${counts.losses}L`;
}

function describeSeriesShift(series, kind) {
  if (series.length < 2) {
    return "baseline only";
  }
  const start = series[0].y;
  const end = series[series.length - 1].y;
  const delta = end - start;
  if (kind === "rate") {
    const sign = delta > 0 ? "+" : "";
    return `${sign}${(delta * 100).toFixed(0)} pp`;
  }
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(3)}`;
}

function renderChartMount(id, label, options = {}) {
  const className = ["sparkline", options.className].filter(Boolean).join(" ");
  const height = Number.isFinite(options.height) ? options.height : null;
  const dataHeight = height ? ` data-height="${height}"` : "";
  const style = height ? ` style="height:${height}px"` : "";
  if (chartLibraryAvailable) {
    return `<div id="${id}" class="${className}" role="img" aria-label="${label} chart"${dataHeight}${style}></div>`;
  }
  const canvasHeight = height ?? 118;
  const canvasWidth = options.width ?? Math.round(canvasHeight * 3);
  return `<canvas id="${id}" class="${className}" width="${canvasWidth}" height="${canvasHeight}" aria-label="${label} chart"${dataHeight}${style}></canvas>`;
}

function destroyChart(targetId) {
  const existingChart = chartRegistry.get(targetId);
  if (!existingChart) {
    return;
  }
  existingChart.destroy();
  chartRegistry.delete(targetId);
}

function destroyCharts() {
  Array.from(chartRegistry.keys()).forEach((targetId) => {
    destroyChart(targetId);
  });
}

function renderLineChart(targetId, seriesList, options = {}) {
  if (!chartLibraryAvailable) {
    return;
  }

  const target = document.getElementById(targetId);
  if (!target) {
    return;
  }

  const chartData = buildChartData(seriesList, options);
  if (!chartData.pointCount) {
    destroyChart(targetId);
    target.innerHTML = "<div class='sparkline-empty'>No chart data yet.</div>";
    return;
  }

  const isRateChart =
    Boolean(options.rateScale) ||
    (Number.isFinite(options.bounds?.min) &&
      Number.isFinite(options.bounds?.max) &&
      options.bounds.min >= 0 &&
      options.bounds.max <= 1);
  const mountHeight = Number(target.dataset.height);
  const chartHeight =
    options.height ??
    (Number.isFinite(mountHeight) ? mountHeight : target.clientHeight || 132);
  const emphasized = Boolean(options.emphasis || chartHeight >= 180);
  const showYAxis = options.showYAxis ?? isRateChart;
  const valueFormatter = options.valueFormatter ?? formatNumber;
  const xaxis = options.numericX
    ? {
        type: "numeric",
        min: options.xMin,
        max: options.xMax,
        tickAmount: options.xTickAmount ?? 5,
        axisBorder: { show: true, color: colors.grid },
        axisTicks: { show: true, color: colors.grid, height: 5 },
        labels: {
          show: true,
          hideOverlappingLabels: true,
          formatter: (value) => `${Math.round(Number(value))}`,
          style: {
            colors: Array(6).fill(colors.ink),
            fontSize: "11px",
            fontWeight: 600,
          },
        },
        tooltip: { enabled: false },
        crosshairs: { show: false },
      }
    : {
        categories: chartData.categories,
        axisBorder: { show: true, color: colors.grid },
        axisTicks: { show: true, color: colors.grid, height: 5 },
        labels: {
          show: true,
          trim: false,
          hideOverlappingLabels: true,
          formatter: (value) =>
            chartData.visibleCategoryLabels.has(String(value)) ? String(value) : "",
          style: {
            colors: Array(chartData.categories.length).fill(colors.ink),
            fontSize: "11px",
            fontWeight: 600,
          },
        },
        tooltip: { enabled: false },
        crosshairs: { show: false },
      };
  const annotationConfig = {};
  if (options.referenceLines?.length) {
    annotationConfig.yaxis = options.referenceLines
      .filter((line) => Number.isFinite(line?.value))
      .map((line) => ({
        y: line.value,
        borderColor: line.color || colors.grid,
        strokeDashArray: 4,
        opacity: 0.8,
      }));
  }
  if (options.xReferenceLines?.length) {
    annotationConfig.xaxis = options.xReferenceLines
      .filter((line) => Number.isFinite(line?.value))
      .map((line) => ({
        x: options.numericX ? line.value : String(line.value),
        borderColor: line.color || colors.grid,
        strokeDashArray: 3,
        opacity: 0.9,
        label: line.label
          ? {
              text: line.label,
              borderColor: "transparent",
              style: {
                background: "#f0e7d6",
                color: colors.ink,
                fontSize: "10px",
                fontWeight: 700,
              },
            }
          : undefined,
      }));
  }

  const apexOptions = {
    chart: {
      type: options.area ? "area" : "line",
      height: chartHeight,
      background: "transparent",
      toolbar: { show: false },
      zoom: { enabled: false },
      parentHeightOffset: 0,
      fontFamily: '"SFMono-Regular", "IBM Plex Mono", Menlo, Consolas, monospace',
      animations: {
        enabled: true,
        speed: 360,
        animateGradually: { enabled: true, delay: 80 },
        dynamicAnimation: { enabled: true, speed: 220 },
      },
    },
    series: chartData.series.map((entry) => ({
      name: entry.name,
      data: entry.data,
    })),
    colors: chartData.series.map((entry) => entry.color),
    dataLabels: { enabled: false },
    stroke: {
      curve: "straight",
      width: chartData.series.map((entry) => entry.strokeWidth ?? (emphasized ? 3.5 : 3)),
      dashArray: chartData.series.map((entry) => entry.dashArray ?? 0),
      lineCap: "round",
    },
    fill: options.area
      ? {
          type: "gradient",
          gradient: {
            shadeIntensity: 0,
            inverseColors: false,
            opacityFrom: 0.28,
            opacityTo: 0.05,
            stops: [0, 100],
          },
        }
      : { opacity: 1 },
    markers: {
      size: options.markerSize ?? (chartData.pointCount <= 8 ? (emphasized ? 5 : 4) : 0),
      strokeWidth: 0,
      hover: { sizeOffset: 4 },
    },
    legend: { show: false },
    states: {
      hover: { filter: { type: "none" } },
      active: { filter: { type: "none" } },
    },
    grid: {
      borderColor: colors.grid,
      strokeDashArray: 0,
      padding: emphasized
        ? { top: 3, right: 8, bottom: -2, left: 6 }
        : { top: 1, right: 8, bottom: -4, left: 4 },
      xaxis: { lines: { show: false } },
      yaxis: { lines: { show: true } },
    },
    xaxis,
    yaxis: {
      show: showYAxis,
      min: options.bounds?.min,
      max: options.bounds?.max,
      tickAmount: isRateChart ? 4 : 5,
      labels: {
        formatter: isRateChart ? formatPercent : valueFormatter,
        style: {
          colors: Array(4).fill(colors.ink),
          fontSize: "11px",
          fontWeight: 600,
        },
      },
    },
    annotations:
      annotationConfig.xaxis?.length || annotationConfig.yaxis?.length
        ? annotationConfig
        : undefined,
    tooltip: {
      shared: chartData.series.length > 1,
      intersect: false,
      followCursor: true,
      theme: "light",
      x: {
        formatter: (value) =>
          `${options.xLabel || "Iter"} ${
            options.numericX ? Math.round(Number(value)) : value
          }`,
      },
      y: {
        formatter: valueFormatter,
      },
    },
  };

  const existingChart = chartRegistry.get(targetId);
  if (existingChart && options.reuseExisting) {
    void existingChart.updateSeries(apexOptions.series, true);
    return;
  }

  destroyChart(targetId);
  const chart = new window.ApexCharts(target, apexOptions);

  chartRegistry.set(targetId, chart);
  void chart.render();
}

function buildChartData(seriesList, options = {}) {
  if (options.numericX) {
    const allPoints = seriesList.flatMap((series) => series.points);
    return {
      categories: [],
      visibleCategoryLabels: new Set(),
      pointCount: allPoints.length,
      series: seriesList.map((series) => ({
        name: series.name,
        color: series.color,
        strokeWidth: series.strokeWidth,
        dashArray: series.dashArray,
        data: series.points.map((point) => ({ x: point.x, y: point.y })),
      })),
    };
  }
  return normalizeChartSeries(seriesList);
}

function normalizeChartSeries(seriesList) {
  const categories = Array.from(
    new Set(
      seriesList.flatMap((series) => series.points.map((point) => point.x)),
    ),
  ).sort((left, right) => left - right);

  return {
    categories,
    visibleCategoryLabels: visibleAxisLabels(categories),
    pointCount: categories.length,
    series: seriesList.map((series) => {
      const pointsByStep = new Map(series.points.map((point) => [point.x, point.y]));
      return {
        name: series.name,
        color: series.color,
        strokeWidth: series.strokeWidth,
        dashArray: series.dashArray,
        data: categories.map((step) => pointsByStep.get(step) ?? null),
      };
    }),
  };
}

function visibleAxisLabels(categories, limit = 6) {
  const labels = Array.from(new Set(categories.map((value) => String(value))));
  if (labels.length <= limit) {
    return new Set(labels);
  }
  const selected = new Set();
  const step = (labels.length - 1) / Math.max(1, limit - 1);
  for (let index = 0; index < limit; index += 1) {
    selected.add(labels[Math.round(index * step)]);
  }
  return selected;
}

function drawSparkline(canvas, points, color, bounds = {}, options = {}) {
  if (!canvas) {
    return;
  }

  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);

  if (!points.length) {
    return;
  }

  const margin = chartMargin(bounds);
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const xMin = Math.min(...points.map((point) => point.x));
  const xMax = Math.max(...points.map((point) => point.x));
  const yMin = bounds.min ?? Math.min(...points.map((point) => point.y));
  const yMax = bounds.max ?? Math.max(...points.map((point) => point.y));
  const safeXMax = xMax === xMin ? xMin + 1 : xMax;
  const safeYMin = yMin === yMax ? yMin - 1 : yMin;
  const safeYMax = yMin === yMax ? yMax + 1 : yMax;

  drawAxisFrame(
    context,
    width,
    height,
    margin,
    plotHeight,
    points,
    { min: safeYMin, max: safeYMax },
    bounds,
    options.yFormatter,
  );

  context.beginPath();
  points.forEach((point, index) => {
    const x = scaleX(point.x, xMin, safeXMax, margin.left, plotWidth);
    const y = scaleY(point.y, safeYMin, safeYMax, margin.top, plotHeight);
    if (index === 0) {
      context.moveTo(x, y);
    } else {
      context.lineTo(x, y);
    }
  });
  context.strokeStyle = color;
  context.lineWidth = 2.5;
  context.stroke();

  const gradient = context.createLinearGradient(0, margin.top, 0, height - margin.bottom);
  gradient.addColorStop(0, `${color}33`);
  gradient.addColorStop(1, `${color}00`);

  context.lineTo(
    scaleX(points[points.length - 1].x, xMin, safeXMax, margin.left, plotWidth),
    height - margin.bottom,
  );
  context.lineTo(margin.left, height - margin.bottom);
  context.closePath();
  context.fillStyle = gradient;
  context.fill();

  points.forEach((point) => {
    const x = scaleX(point.x, xMin, safeXMax, margin.left, plotWidth);
    const y = scaleY(point.y, safeYMin, safeYMax, margin.top, plotHeight);
    context.beginPath();
    context.fillStyle = color;
    context.arc(x, y, 2.6, 0, Math.PI * 2);
    context.fill();
  });
}

function drawMultiSparkline(canvas, seriesList, bounds = {}, options = {}) {
  if (!canvas) {
    return;
  }

  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);

  const allPoints = seriesList.flatMap((series) => series.points);
  if (!allPoints.length) {
    return;
  }

  const margin = chartMargin(bounds);
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const xMin = Math.min(...allPoints.map((point) => point.x));
  const xMax = Math.max(...allPoints.map((point) => point.x));
  const yMin = bounds.min ?? Math.min(...allPoints.map((point) => point.y));
  const yMax = bounds.max ?? Math.max(...allPoints.map((point) => point.y));
  const safeXMax = xMax === xMin ? xMin + 1 : xMax;
  const safeYMin = yMin === yMax ? yMin - 1 : yMin;
  const safeYMax = yMin === yMax ? yMax + 1 : yMax;

  drawAxisFrame(
    context,
    width,
    height,
    margin,
    plotHeight,
    allPoints,
    { min: safeYMin, max: safeYMax },
    bounds,
    options.yFormatter,
  );

  seriesList.forEach((series) => {
    if (!series.points.length) {
      return;
    }
    context.beginPath();
    series.points.forEach((point, index) => {
      const x = scaleX(point.x, xMin, safeXMax, margin.left, plotWidth);
      const y = scaleY(point.y, safeYMin, safeYMax, margin.top, plotHeight);
      if (index === 0) {
        context.moveTo(x, y);
      } else {
        context.lineTo(x, y);
      }
    });
    context.strokeStyle = series.color;
    context.lineWidth = series.strokeWidth ?? series.lineWidth ?? 2.5;
    context.stroke();

    series.points.forEach((point) => {
      const x = scaleX(point.x, xMin, safeXMax, margin.left, plotWidth);
      const y = scaleY(point.y, safeYMin, safeYMax, margin.top, plotHeight);
      context.beginPath();
      context.fillStyle = series.color;
      context.arc(x, y, 2.4, 0, Math.PI * 2);
      context.fill();
    });
  });
}

function chartMargin(bounds) {
  const rateChart =
    Number.isFinite(bounds.min) &&
    Number.isFinite(bounds.max) &&
    bounds.min >= 0 &&
    bounds.max <= 1;
  return {
    top: 8,
    right: 8,
    bottom: 30,
    left: rateChart ? 36 : 22,
  };
}

function drawAxisFrame(
  context,
  width,
  height,
  margin,
  plotHeight,
  points,
  yBounds,
  bounds = {},
  yFormatter = formatPercent,
) {
  for (let index = 0; index < 3; index += 1) {
    const y = margin.top + (plotHeight / 2) * index;
    context.strokeStyle = colors.grid;
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(margin.left, y);
    context.lineTo(width - margin.right, y);
    context.stroke();
  }

  const axisY = height - margin.bottom;
  context.strokeStyle = colors.grid;
  context.lineWidth = 1.2;
  context.beginPath();
  context.moveTo(margin.left, margin.top);
  context.lineTo(margin.left, axisY);
  context.stroke();
  context.beginPath();
  context.moveTo(margin.left, axisY);
  context.lineTo(width - margin.right, axisY);
  context.stroke();

  const xMin = Math.min(...points.map((point) => point.x));
  const xMax = Math.max(...points.map((point) => point.x));
  const safeXMax = xMax === xMin ? xMin + 1 : xMax;
  const plotWidth = width - margin.left - margin.right;
  const ticks = axisTicks(points);

  context.fillStyle = colors.ink;
  context.font = "10px SFMono-Regular, IBM Plex Mono, Menlo, Consolas, monospace";
  context.textAlign = "center";
  ticks.forEach((tick) => {
    const x = scaleX(tick, xMin, safeXMax, margin.left, plotWidth);
    context.beginPath();
    context.moveTo(x, axisY);
    context.lineTo(x, axisY + 5);
    context.stroke();
    context.fillText(String(tick), x, height - 10);
  });

  if (Number.isFinite(bounds.min) && Number.isFinite(bounds.max)) {
    const tickValues = yAxisTicks(bounds.min, bounds.max);
    context.textAlign = "right";
    context.fillStyle = colors.ink;
    tickValues.forEach((value, index) => {
      const ratio = tickValues.length <= 1 ? 0 : index / (tickValues.length - 1);
      const y = axisY - plotHeight * ratio;
      context.fillText(yFormatter(value), margin.left - 6, y + 3);
    });
  }
}

function yAxisTicks(min, max, count = 4) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) {
    return [min, max].filter((value) => Number.isFinite(value));
  }
  return Array.from({ length: count }, (_, index) => {
    const ratio = count === 1 ? 0 : index / (count - 1);
    return min + (max - min) * ratio;
  });
}

function axisTicks(points) {
  const values = Array.from(new Set(points.map((point) => point.x))).sort((left, right) => left - right);
  if (values.length <= 3) {
    return values;
  }
  return [values[0], values[Math.floor(values.length / 2)], values[values.length - 1]];
}

function scaleX(value, min, max, left, width) {
  return left + ((value - min) / (max - min)) * width;
}

function scaleY(value, min, max, top, height) {
  return top + (1 - (value - min) / (max - min)) * height;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function withAlpha(color, alpha) {
  if (!Number.isFinite(alpha)) {
    return color;
  }
  const normalized = clamp(alpha, 0, 1);
  if (!/^#([0-9a-f]{6})$/i.test(color)) {
    return color;
  }
  const red = Number.parseInt(color.slice(1, 3), 16);
  const green = Number.parseInt(color.slice(3, 5), 16);
  const blue = Number.parseInt(color.slice(5, 7), 16);
  return `rgba(${red}, ${green}, ${blue}, ${normalized})`;
}

function transparentizeColor(color, alpha) {
  return withAlpha(color, alpha);
}

function describeDuration(startIso, endIso, status = "") {
  if (!startIso) {
    return "unknown duration";
  }
  const start = new Date(startIso);
  const end = endIso ? new Date(endIso) : new Date();
  const minutes = Math.round((end.getTime() - start.getTime()) / 60000);
  if (endIso) {
    return `${minutes} min run`;
  }
  if (normalizeStatus(status) === "completed") {
    return "duration unavailable";
  }
  return `${minutes} min and still running`;
}

function curriculumCurrentTier(run) {
  const currentTier = run?.curriculum?.current_stage_tier;
  if (currentTier) {
    return currentTier;
  }
  const stages = run?.curriculum?.stage_tiers || [];
  return stages.length ? stages[stages.length - 1] : "n/a";
}

function curriculumStageProgress(run) {
  const tiers = run?.curriculum?.stage_tiers || [];
  if (!tiers.length) {
    return "";
  }
  const currentIndex = Number(run?.curriculum?.current_stage_index);
  const safeIndex = Number.isInteger(currentIndex)
    ? Math.min(Math.max(currentIndex, 0), Math.max(0, tiers.length - 1))
    : tiers.length - 1;
  return `${safeIndex + 1}/${tiers.length} tiers · ${curriculumCurrentTier(run)}`;
}

function curriculumRunBadge(run) {
  if (run?.run_kind !== "curriculum") {
    return "";
  }
  return `curriculum · ${curriculumStageProgress(run)}`;
}

function curriculumStageReferenceLines(run) {
  const markers = Array.isArray(run?.curriculum?.stage_markers) ? run.curriculum.stage_markers : [];
  if (markers.length < 2) {
    return [];
  }
  return markers
    .slice(0, -1)
    .filter((marker) => Number.isFinite(marker?.end_step))
    .map((marker) => ({
      value: marker.end_step,
      label: marker.tier,
      color: withAlpha(colors.ink, 0.18),
    }));
}

function finiteNumber(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : null;
}

function latestCurriculumDecision(run) {
  return run?.curriculum?.latest_decision || null;
}

function activeCurriculumController(run) {
  return run?.curriculum?.controller_state || null;
}

function curriculumStageIteration(run) {
  return finiteNumber(run?.curriculum?.stage_latest_iteration);
}

function curriculumStageEvaluatedIteration(run) {
  return finiteNumber(run?.curriculum?.stage_latest_evaluated_iteration);
}

function curriculumCurrentChunkIndex(run) {
  return finiteNumber(run?.curriculum?.current_chunk_index);
}

function curriculumDecisionReasonLabel(reason) {
  switch (String(reason || "")) {
    case "minimum_dwell":
      return "waiting for dwell";
    case "insufficient_iteration_history":
      return "waiting for history";
    case "missing_iteration_lag_checkpoint":
      return "missing lag checkpoint";
    case "missing_checkpoint":
      return "missing checkpoint";
    case "lag_improving":
      return "lag improving";
    case "lag_plateau":
      return "plateau watch";
    case "plateau_confirmed":
      return "promote";
    case "final_plateau_confirmed":
      return "final plateau";
    case "plateau_confirmed_run_forever":
      return "run forever";
    case "continue":
      return "continue";
    default:
      return String(reason || "n/a").replace(/_/g, " ");
  }
}

function curriculumControllerPhaseLabel(phase) {
  switch (String(phase || "")) {
    case "short_lag_match":
      return "short lag match";
    case "long_lag_match":
      return "long lag match";
    default:
      return String(phase || "idle").replace(/_/g, " ");
  }
}

function curriculumPlateauProgress(run) {
  const current = finiteNumber(run?.curriculum?.plateau_confirmations) || 0;
  const required = finiteNumber(run?.curriculum?.plateau_confirmations_required) || 0;
  if (!required) {
    return "";
  }
  return `${Math.round(current)}/${Math.round(required)} plateau`;
}

function curriculumHistoryBadge(run) {
  const decision = latestCurriculumDecision(run);
  const stageIteration = curriculumStageIteration(run);
  const longLag = finiteNumber(decision?.long_lag_iterations);
  const shortLag = finiteNumber(decision?.short_lag_iterations);
  if (decision?.reason === "minimum_dwell") {
    const elapsed = finiteNumber(decision?.stage_elapsed_minutes) || finiteNumber(run?.curriculum?.stage_elapsed_minutes);
    const dwell = finiteNumber(decision?.minimum_dwell_minutes);
    if (elapsed !== null && dwell !== null) {
      return `${Math.round(elapsed)}/${Math.round(dwell)} min`;
    }
  }
  if (decision?.reason === "insufficient_iteration_history" && stageIteration !== null && longLag !== null) {
    return `${Math.round(stageIteration)}/${Math.round(longLag)} iters`;
  }
  if (shortLag !== null || longLag !== null) {
    const shortText = shortLag !== null ? `short ${Math.round(shortLag)}` : "short n/a";
    const longText = longLag !== null ? `long ${Math.round(longLag)}` : "long n/a";
    return `${shortText} · ${longText}`;
  }
  return "n/a";
}

function curriculumHistoryMeta(run) {
  const decision = latestCurriculumDecision(run);
  const stageIteration = curriculumStageIteration(run);
  const stageEvaluatedIteration = curriculumStageEvaluatedIteration(run);
  if (decision?.reason === "insufficient_iteration_history") {
    return `stage iter ${formatInteger(stageIteration)} · eval ${formatInteger(stageEvaluatedIteration)}`;
  }
  if (decision?.reason === "minimum_dwell") {
    return "controller starts only after dwell and lag history are both satisfied";
  }
  if (decision?.short_match && decision?.long_match) {
    return `short ${formatPercent(decision.short_match.expected_score)} · long ${formatPercent(decision.long_match.expected_score)}`;
  }
  return `stage iter ${formatInteger(stageIteration)} · eval ${formatInteger(stageEvaluatedIteration)}`;
}

function curriculumDecisionBadge(run) {
  const controller = activeCurriculumController(run);
  if (controller) {
    return curriculumControllerPhaseLabel(controller.phase);
  }
  return curriculumDecisionReasonLabel(latestCurriculumDecision(run)?.reason);
}

function curriculumDecisionExplanation(run, decision) {
  if (!decision) {
    return "No controller decision has been recorded yet.";
  }
  if (decision.reason === "minimum_dwell") {
    return "This stage has not spent enough wall-clock time at the current tier to allow lag checks yet.";
  }
  if (decision.reason === "insufficient_iteration_history") {
    return "The dwell gate has passed, but there is still not enough within-tier history to compare against lagged checkpoints.";
  }
  if (decision.reason === "lag_improving") {
    return "The current checkpoint is still clearly ahead of both lagged references, so the stage continues.";
  }
  if (decision.reason === "lag_plateau") {
    return "Both lagged matches fell under the plateau threshold, but another confirmation is still required.";
  }
  if (decision.reason === "plateau_confirmed") {
    return "The stage plateau was confirmed, so the curriculum promoted to the next tier.";
  }
  if (decision.reason === "final_plateau_confirmed") {
    return "The final stage plateau was confirmed, so the curriculum completed.";
  }
  if (decision.reason === "plateau_confirmed_run_forever") {
    return "The final plateau was confirmed, but this run is configured to keep chunking at the max tier.";
  }
  if (decision.reason === "missing_iteration_lag_checkpoint") {
    return "The controller could not find the required lagged checkpoint snapshots for comparison.";
  }
  return `Controller outcome: ${curriculumDecisionReasonLabel(decision.reason)}.`;
}

function curriculumLatestDecisionSummary(run) {
  const decision = latestCurriculumDecision(run);
  if (!decision) {
    return "Waiting for the first chunk boundary.";
  }
  if (decision?.short_match && decision?.long_match) {
    return `short ${formatPercent(decision.short_match.expected_score)} · long ${formatPercent(decision.long_match.expected_score)}`;
  }
  return curriculumDecisionExplanation(run, decision);
}

function curriculumDecisionMeta(run) {
  const controller = activeCurriculumController(run);
  if (controller) {
    const referenceIteration = finiteNumber(controller.reference_iteration);
    const device = controller.device || "unknown device";
    return `${device}${referenceIteration !== null ? ` · ref iter ${Math.round(referenceIteration)}` : ""}`;
  }
  const decision = latestCurriculumDecision(run);
  if (!decision) {
    return "Waiting for the first chunk boundary.";
  }
  if (decision.reason === "minimum_dwell") {
    const elapsed = finiteNumber(decision.stage_elapsed_minutes);
    const dwell = finiteNumber(decision.minimum_dwell_minutes);
    return elapsed !== null && dwell !== null
      ? `${Math.round(elapsed)}/${Math.round(dwell)} min before checks begin`
      : "Curriculum dwell gate is still active.";
  }
  if (decision.reason === "insufficient_iteration_history") {
    const longLag = finiteNumber(decision.long_lag_iterations);
    const stageIteration = curriculumStageIteration(run);
    return longLag !== null
      ? `stage iter ${formatInteger(stageIteration)} of ${Math.round(longLag)} needed`
      : "Waiting for more within-tier history.";
  }
  return curriculumLatestDecisionSummary(run);
}

function curriculumDecisionTone(run) {
  const reason = latestCurriculumDecision(run)?.reason;
  if (activeCurriculumController(run)) {
    return "cool";
  }
  if (reason === "lag_improving") {
    return "accent";
  }
  if (reason === "lag_plateau" || reason === "final_plateau_confirmed") {
    return "warm";
  }
  return "cool";
}

function curriculumStatusLine(run) {
  if (run?.run_kind !== "curriculum") {
    return "";
  }
  const controller = activeCurriculumController(run);
  if (controller) {
    return `${curriculumControllerPhaseLabel(controller.phase)} on ${controller.device || "unknown device"}`;
  }
  const decision = latestCurriculumDecision(run);
  if (!decision) {
    return "";
  }
  if (decision.reason === "minimum_dwell" || decision.reason === "insufficient_iteration_history") {
    return `${curriculumDecisionReasonLabel(decision.reason)} · ${curriculumHistoryBadge(run)}`;
  }
  return curriculumDecisionReasonLabel(decision.reason);
}

function curriculumDecisionFacts(run, decision) {
  const facts = [];
  const elapsed = finiteNumber(decision?.stage_elapsed_minutes);
  const dwell = finiteNumber(decision?.minimum_dwell_minutes);
  const shortLag = finiteNumber(decision?.short_lag_iterations);
  const longLag = finiteNumber(decision?.long_lag_iterations);
  const controllerSeconds = finiteNumber(decision?.controller_seconds);
  if (elapsed !== null) {
    facts.push(`elapsed ${Math.round(elapsed)} min`);
  }
  if (dwell !== null) {
    facts.push(`dwell ${Math.round(dwell)} min`);
  }
  if (shortLag !== null || longLag !== null) {
    facts.push(
      `${shortLag !== null ? `short ${Math.round(shortLag)}` : "short n/a"} · ${
        longLag !== null ? `long ${Math.round(longLag)}` : "long n/a"
      }`,
    );
  }
  if (decision?.short_match?.expected_score !== undefined) {
    facts.push(`short score ${formatPercent(decision.short_match.expected_score)}`);
  }
  if (decision?.long_match?.expected_score !== undefined) {
    facts.push(`long score ${formatPercent(decision.long_match.expected_score)}`);
  }
  if (controllerSeconds !== null && controllerSeconds > 1.0) {
    facts.push(`${Math.round(controllerSeconds / 60)} min controller`);
  }
  if (decision?.consecutive_plateau_checks !== undefined) {
    facts.push(curriculumPlateauProgress(run) || `${decision.consecutive_plateau_checks} plateau`);
  }
  return facts;
}

function stageTierForStep(run, step) {
  const markers = Array.isArray(run?.curriculum?.stage_markers) ? run.curriculum.stage_markers : [];
  for (const marker of markers) {
    if (!Number.isFinite(marker?.start_step) || !Number.isFinite(marker?.end_step)) {
      continue;
    }
    if (step >= marker.start_step && step <= marker.end_step) {
      return marker.tier;
    }
  }
  return null;
}

function normalizeStatus(status) {
  return String(status || "idle").toLowerCase().replace(/[^a-z0-9]+/g, "-");
}

function encodePath(path) {
  return String(path)
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
}

function formatNumber(value) {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return "n/a";
  }
  return Number(value).toFixed(3);
}

function formatInteger(value) {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return "n/a";
  }
  return Math.round(Number(value)).toString();
}

function formatPercent(value) {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return "n/a";
  }
  return `${Math.round(Number(value) * 100)}%`;
}

function runPlayerNames(run) {
  return normalizePlayerNames(run?.game_metadata?.player_names);
}

function sessionPlayerNames(session) {
  return normalizePlayerNames(session?.game_metadata?.player_names);
}

function applySessionGameMetadata(session) {
  if (!session?.game || !session?.game_metadata) {
    return;
  }
  if (state.selectedRun?.game === session.game) {
    state.selectedRun.game_metadata = session.game_metadata;
  }
  const arcadeRecord = state.arcadeGames.find((record) => record.game === session.game);
  if (arcadeRecord) {
    arcadeRecord.game_metadata = session.game_metadata;
  }
}

function replayGameMetadata() {
  return state.selectedGame?.game_metadata || state.selectedRun?.game_metadata || null;
}

function replayPlayerNames() {
  return normalizePlayerNames(replayGameMetadata()?.player_names);
}

function selectedArcadeGameRecord() {
  return state.arcadeGames.find((record) => record.game === state.selectedArcadeGame) || null;
}

function selectedArcadeBotRecord(gameRecord = selectedArcadeGameRecord()) {
  if (!gameRecord?.bots?.length) {
    return null;
  }
  return (
    gameRecord.bots.find((bot) => bot.bot_id === state.selectedArcadeBotId) ||
    gameRecord.featured_bot ||
    gameRecord.bots[0]
  );
}

function normalizeArcadeGameSelection(preferredGame = "") {
  if (!state.arcadeGames.length) {
    return "";
  }
  if (preferredGame && state.arcadeGames.some((record) => record.game === preferredGame)) {
    return preferredGame;
  }
  return (state.arcadeGames.find((record) => record.available) || state.arcadeGames[0]).game;
}

function normalizeArcadeBotSelection(preferredBotId, gameRecord) {
  const bots = gameRecord?.bots || [];
  if (!bots.length) {
    return "";
  }
  if (preferredBotId && bots.some((bot) => bot.bot_id === preferredBotId)) {
    return preferredBotId;
  }
  return gameRecord?.featured_bot?.bot_id || bots[0].bot_id;
}

function normalizePlayerNames(playerNames) {
  if (Array.isArray(playerNames) && playerNames.length >= 2) {
    return [String(playerNames[0]), String(playerNames[1])];
  }
  return ["player 1", "player 2"];
}

function summarizeOthelloBoardState(serializedState) {
  const rows = serializedState?.board;
  if (
    !Array.isArray(rows) ||
    rows.length !== 8 ||
    rows.some((row) => !Array.isArray(row) || row.length !== 8)
  ) {
    return null;
  }

  let black = 0;
  let white = 0;
  rows.flat().forEach((value) => {
    if (Number(value) === 1) {
      black += 1;
    } else if (Number(value) === -1) {
      white += 1;
    }
  });
  return {
    black,
    white,
    consecutivePasses: Number(serializedState?.consecutive_passes || 0),
  };
}

function normalizeHumanSideForMetadata(side, gameMetadata) {
  const playerNames = normalizePlayerNames(gameMetadata?.player_names);
  if (playerNames.includes(side)) {
    return side;
  }
  return gameMetadata?.default_human_side || playerNames[1];
}

function normalizeHumanSideSelection(side, run) {
  return normalizeHumanSideForMetadata(side, run?.game_metadata);
}

function opponentSide(selectedSide, playerNames) {
  const resolvedNames = normalizePlayerNames(playerNames);
  const opponent = resolvedNames.find((side) => side !== selectedSide);
  return opponent || resolvedNames[0];
}

function formatPlayerLabel(player, playerNames = null, fallback = "unknown") {
  const resolvedNames = normalizePlayerNames(playerNames);
  if (player === 0 || player === 1) {
    return resolvedNames[player];
  }
  return fallback;
}

function describeGameCategory(category) {
  const normalized = String(category || "").toLowerCase();
  if (normalized.startsWith("selfplay")) {
    return "self-play";
  }
  if (normalized.startsWith("eval_bootstrap")) {
    return "vs bootstrap";
  }
  if (normalized.startsWith("eval_random")) {
    return "vs random";
  }
  const lagMatch = normalized.match(/^eval_lag_(\d+)/);
  if (lagMatch) {
    return `vs lag ${Number(lagMatch[1])}`;
  }
  return normalized ? normalized.replaceAll("_", " ") : "recorded game";
}

function controllerInfoForRecordedGame(game, run = state.selectedRun) {
  const playerNames = normalizePlayerNames(
    game?.game_metadata?.player_names || run?.game_metadata?.player_names,
  );
  const category = String(game?.category || "").toLowerCase();
  const gameIndex = Number(game?.game_index);
  const candidatePlayer = Number.isInteger(gameIndex) ? gameIndex % 2 : 0;
  const players = playerNames.map((side, player) => ({
    player,
    side,
    label: "unknown",
    tone: "neutral",
  }));
  let matchup = describeGameCategory(game?.category);

  if (category.startsWith("selfplay")) {
    matchup = "self-play";
    players.forEach((entry) => {
      entry.label = "current checkpoint";
      entry.tone = "accent";
    });
  } else if (category.startsWith("eval_bootstrap")) {
    matchup = "current vs bootstrap";
    assignControllerLabels(players, candidatePlayer, "current checkpoint", "bootstrap checkpoint", "accent", "gold");
  } else if (category.startsWith("eval_random")) {
    matchup = "current vs random";
    assignControllerLabels(players, candidatePlayer, "current checkpoint", "random baseline", "accent", "warm");
  } else if (category.startsWith("eval_lag_")) {
    const lagMatch = category.match(/^eval_lag_(\d+)/);
    const lagLabel = lagMatch ? `lag ${Number(lagMatch[1])} checkpoint` : "lag checkpoint";
    matchup = `current vs ${lagLabel}`;
    assignControllerLabels(players, candidatePlayer, "current checkpoint", lagLabel, "accent", "cool");
  } else {
    players.forEach((entry) => {
      entry.label = entry.side;
    });
  }

  return {
    matchup,
    playerNames,
    players,
    summary: players.map((entry) => `${titleCase(entry.side)} = ${entry.label}`).join(" · "),
  };
}

function assignControllerLabels(
  players,
  candidatePlayer,
  candidateLabel,
  opponentLabel,
  candidateTone,
  opponentTone,
) {
  players.forEach((entry) => {
    const candidate = entry.player === candidatePlayer;
    entry.label = candidate ? candidateLabel : opponentLabel;
    entry.tone = candidate ? candidateTone : opponentTone;
  });
}

function controllerInfoForArcade(gameRecord, selectedBot, session) {
  if (!gameRecord && !session) {
    return null;
  }
  const playerNames = session
    ? sessionPlayerNames(session)
    : normalizePlayerNames(gameRecord?.game_metadata?.player_names);
  const players = playerNames.map((side) => ({
    side,
    label: "idle",
    tone: "neutral",
  }));

  let matchup = selectedBot
    ? `${selectedBot.experiment_name} · ${formatCheckpointLabel(selectedBot.checkpoint)}`
    : "arcade";
  if (session) {
    matchup = `${session.checkpoint.label} live`;
    players[session.human_player].label = "human";
    players[session.human_player].tone = "cool";
    players[session.ai_player].label = "model";
    players[session.ai_player].tone = "accent";
  } else if (selectedBot) {
    const selectedSide = normalizeHumanSideForMetadata(
      state.selectedArcadeHumanSide,
      gameRecord?.game_metadata,
    );
    const modelSide = opponentSide(selectedSide, playerNames);
    players.forEach((entry) => {
      if (entry.side === selectedSide) {
        entry.label = "human";
        entry.tone = "cool";
      } else if (entry.side === modelSide) {
        entry.label = "model";
        entry.tone = "accent";
      }
    });
  }

  return {
    matchup,
    players,
  };
}

function controllerInfoForPlay(run, session) {
  if (!run && !session) {
    return null;
  }
  const playerNames = session ? sessionPlayerNames(session) : runPlayerNames(run);
  const players = playerNames.map((side) => ({
    side,
    label: "idle",
    tone: "neutral",
  }));

  let matchup = "live play";
  if (session) {
    matchup = `${session.checkpoint.label} live`;
    players[session.human_player].label = "human";
    players[session.human_player].tone = "cool";
    players[session.ai_player].label = "model";
    players[session.ai_player].tone = "accent";
  } else if (run) {
    const selectedCheckpoint = (run.checkpoints || []).find(
      (checkpoint) => checkpoint.relative_path === state.selectedCheckpoint,
    );
    const selectedSide = normalizeHumanSideSelection(state.selectedHumanSide, run);
    const modelSide = opponentSide(selectedSide, playerNames);
    players.forEach((entry) => {
      if (entry.side === selectedSide) {
        entry.label = "human";
        entry.tone = "cool";
      } else if (entry.side === modelSide) {
        entry.label = "model";
        entry.tone = "accent";
      }
    });
    matchup = selectedCheckpoint ? `${formatCheckpointLabel(selectedCheckpoint)} ready` : "ready";
  }

  return {
    matchup,
    players,
  };
}

function renderRoleStrip(element, controllerInfo) {
  if (!element) {
    return;
  }
  if (!controllerInfo) {
    element.innerHTML = "";
    return;
  }
  element.innerHTML = `
    <div class="role-strip-head">
      <div class="replay-aside-label">Sides</div>
      <div class="role-strip-context">${controllerInfo.matchup}</div>
    </div>
    <div class="role-strip-items">
      ${controllerInfo.players
        .map(
          (entry) => `
            <div class="role-chip role-chip-${entry.tone || "neutral"}">
              <span class="role-chip-side">${titleCase(entry.side)}</span>
              <span class="role-chip-label">${entry.label}</span>
            </div>
          `,
        )
        .join("")}
    </div>
  `;
}

function titleCase(value) {
  if (typeof value !== "string" || !value.length) {
    return "Unknown";
  }
  return value[0].toUpperCase() + value.slice(1);
}

function defaultCheckpointDir(experimentName) {
  return `checkpoints/${defaultRunId(experimentName)}`;
}

function defaultRunId(experimentName) {
  const normalized = String(experimentName || "selfplay-run")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return normalized || "selfplay-run";
}

function describeTimestamp(value) {
  if (!value) {
    return "unknown";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString();
}

function resolveInitialView() {
  const params = new URLSearchParams(window.location.search);
  const requestedView = params.get("view");
  if (requestedView === "dashboard" || requestedView === "arcade" || requestedView === "launch") {
    return requestedView;
  }
  if (window.location.pathname.startsWith("/arcade")) {
    return "arcade";
  }
  return "dashboard";
}

function handleGlobalError(error) {
  console.error(error);
  state.trainingStatusMessage = error.message;
  runListEl.innerHTML = `
    <div class="run-card">
      <h3>Dashboard error</h3>
      <p class="run-meta">${error.message}</p>
    </div>
  `;
  renderTrainingForm();
  renderActiveView();
}

async function initializeApp() {
  await Promise.all([
    loadTrainingPresets(),
    loadTrainingJobs(),
    loadRuns(),
    loadArcadeGames(),
  ]);
  renderTrainingForm();
  renderArcadeView();
  renderActiveView();
}

initializeApp().catch(handleGlobalError);
