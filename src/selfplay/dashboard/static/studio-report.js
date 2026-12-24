import { canInspectOpenings, inspectOpenings } from "./studio-openings.js";
import { showLearnerTime, stageStatus } from "./studio-pace.js";
import { showChecks } from "./studio-checks.js";
import { inspectSearch } from "./studio-search.js";
import { exploreCutoffs, scoreText } from "./studio-cutoffs.js";
export { scoreText };
import { exploreLines } from "./studio-lines.js";
import { showHighlights } from "./studio-highlights.js";
import { offerGrowth, outcomeRates, renderMastery } from "./studio-growth.js";
import { offerLesson } from "./studio-lesson.js";
import { $, node, icon } from "./studio-board.js";

export const plans = { preview: "Preview", extended: "2-hour benchmark", curriculum: "Full curriculum" };

// PyTorch names both AMD and NVIDIA devices cuda:N. Use the saved runtime,
// never the device list on the computer that happens to open a report.
export function computeLabel(job, library = false) {
  const m = job.metrics || {};
  const train = m.training_device || job.device;
  const search = m.search_device || job.search_device;
  const runtime = m.accelerator_runtime || job.accelerator_runtime;
  const build = typeof m.torch_version === "string" ? m.torch_version : "";
  function display(id) {
    if (id === "mps" && library) return "Apple GPU";
    if (/^cuda(?::\d+)?$/.test(id)) {
      if (runtime === "ROCm" || (!runtime && build.includes("+rocm"))) return id.replace("cuda", "ROCm");
      if (!runtime && !build.includes("+cu")) return id;
    }
    return id?.toUpperCase();
  }
  return train && search && train !== search ? `${display(train)} / ${display(search)}` : display(train);
}

function budgetLabel(minutes) {
  if (minutes < 1) return `${Number((minutes * 60).toFixed(2))}s`;
  return minutes % 60 === 0 ? `${minutes / 60}h` : `${minutes} min`;
}

export function beforeTraining(row) {
  return (
    row.status === "ready" ||
    row.status === "needs_input" ||
    (row.method === "chatgpt" && !row.train_started && ["Implementation", "Validation"].includes(row.stage))
  );
}

export function runPlan(row) {
  if (row.retest_of || row.retest) return "Re-evaluation";
  if (row.id === "demo") return "Example replay";
  const name = plans[row.profile] || "Saved run";
  if (!row.custom_budget) return name;
  if (row.profile === "extended" && row.max_minutes) return `${budgetLabel(row.max_minutes)} benchmark`;
  return `Custom ${name.toLowerCase()}`;
}
export const methods = {
  builtin: "Built-in rules",
  cached: "Saved implementation",
  embedded: "Embedded rules",
  chatgpt: "ChatGPT plan",
};
const names = {
  canopy: "Canopy",
  gobblet: "Gobblet",
  go9x9: "Go 9×9",
  chess: "Chess",
  checkers: "Checkers",
  othello: "Othello",
  connect4: "Four in a Row",
  tictactoe: "Tic-tac-toe",
  designed: "Custom game",
  twin_flames: "Twin Flames",
};
export const stages = ["Implementation", "Validation", "Training", "Evaluation", "Results"];
export const running = (run) => run?.status === "running";
export const fmt = (n, k = 3) => (Number.isFinite(n) ? n.toFixed(k) : "—");
export const integer = (n) => (Number.isFinite(n) ? n.toLocaleString("en") : "—");
const countLabel = (n, noun) => `${integer(n)} ${noun}${n === 1 ? "" : "s"}`;
export const shortTime = (seconds) => {
  if (!Number.isFinite(seconds)) return "";
  if (seconds > 0 && seconds < 10) return fmt(seconds, seconds < 1 ? 2 : 1) + "s";
  const n = Math.floor(Math.max(0, seconds));
  if (n < 60) return n + "s";
  const m = Math.floor(n / 60);
  if (m < 60) return m + "m " + (n % 60) + "s";
  return Math.floor(m / 60) + "h " + (m % 60) + "m";
};
export const stateLabel = (run) =>
  run.id === "demo"
    ? "Example replay"
    : run.unreadable
      ? "Status unavailable"
      : run.stopping
        ? "Stopping"
        : running(run)
          ? run.stage
          : run.scoring?.active
            ? "Scoring"
            : ({
                ready: "Ready to play",
                needs_input: "Needs your input",
                failed: "Failed",
                stopped: "Stopped",
                completed: "Complete",
              }[run.status] ?? run.status);

export function button(text, onClick, className = "") {
  const b = node("button", className, text);
  b.type = "button";
  b.onclick = onClick;
  return b;
}
export function info(heading, ...parts) {
  $("infoTitle").textContent = heading;
  $("contents").replaceChildren(...parts.map((p) => (typeof p === "string" ? node("p", "", p) : p)));
  if (!$("info").open) $("info").showModal();
  $("info").scrollTop = 0;
}
function fact(key, value) {
  const item = node("div", "fact");
  item.append(node("span", "", key), node("b", "", value ?? "—"));
  return item;
}
export function facts(rows) {
  const el = node("div", "facts");
  el.append(...rows.map(([k, v]) => fact(k, v)));
  return el;
}
export const GO_REFERENCE = "go9x9-xl-202612";

function reference(m) {
  const ref = m.reference || {};
  if (ref.reference_run === GO_REFERENCE) return ["Go 9×9 XL", "Go 9×9 XL"];
  if (ref.reference_run === "human-games-20260813") return ["reference", "reference"];
  const name = (key) => names[key] || key || "reference run";
  return [
    name(ref.x_reference_game || ref.reference_game),
    name(ref.y_reference_game || ref.reference_game),
  ];
}
export function referenceLabel(m) {
  if (m.reference?.reference_run === "human-games-20260813") return "August 2026";
  return m.reference ? [...new Set(reference(m))].join(" and ") : "";
}
export function decisiveCount(m, points) {
  if (Number.isInteger(m.decisive_from_start)) return m.decisive_from_start;
  if (
    !points?.length ||
    points.length !== m.games ||
    !points.every((p) => Number.isInteger(p.effective_turns))
  )
    return null;
  return points.filter((p) => p.effective_turns === 0).length;
}

function effectiveLength(m, points) {
  const box = node("div", "lengthStory");
  const effective = m.Mean_Effective_Game_Length,
    turns = m.average_game_length;
  const labels = node("div");
  labels.append(
    node("strong", "", scoreText(effective, 2) + " effective turns"),
    node("span", "", fmt(turns, 2) + " played"),
  );
  const line = node("div", "lengthLine"),
    bar = node("i");
  bar.style.width = Math.min(100, Math.max(0, (100 * effective) / turns)) + "%";
  line.append(bar);
  const threshold = fmt(m.decisive_threshold, 2);
  box.append(
    labels,
    line,
    node(
      "p",
      "",
      "These are averages. In each game, Studio counts turns until the absolute value of the most visited move stays at " +
        threshold +
        " or higher for the rest of play.",
    ),
  );
  const n = decisiveCount(m, points);
  if (n !== null) {
    const row = node("p");
    row.append(
      node("strong", "", integer(n) + " of " + countLabel(m.games, "game")),
      " met this test",
      " from the first move.",
    );
    if (n > 0)
      row.append(
        n === 1 ? " That game counts" : " Those games count",
        " in the averages with zero decision volume and tension.",
      );
    box.append(row);
  }
  return box;
}

function canExploreCutoffs(job, m) {
  return (
    job &&
    (job.cutoffs?.length ||
      (job.id !== "demo" && job.id !== "offline" && job.artifacts?.includes("games.jsonl"))) &&
    m.decisive_threshold >= 0.5 &&
    m.decisive_threshold <= 1
  );
}

export function indexReading(m) {
  const x = m.normalized_decision_volume,
    y = m.normalized_tension;
  if (!Number.isFinite(x) || !Number.isFinite(y))
    return "The Bushnell index combines decision volume and tension.";
  if (x === 0 && y === 0) {
    if (m.Mean_Effective_Game_Length === 0)
      return "Every game has zero effective turns at this cutoff. That makes both axes zero.";
    return m.Mean_Effective_Game_Length > 0
      ? "Both averages are zero even though some turns counted."
      : "Both decision volume and tension are zero.";
  }
  if (y < 0)
    return "Tension is negative. The most visited move can have a lower value than the search average.";
  if (x === 0 || y === 0)
    return (x === 0 ? "Decision volume" : "Tension") + " is zero, so the index is zero.";
  if (x === y) return "Both measures reach the same fraction of their references.";
  const lower = x < y ? "Decision volume" : "Tension";
  return lower + " is lower after scaling. The index falls closer to that value.";
}

export function explainIndex(m, points, viewer) {
  const [x, y] = reference(m);
  const items = [
    indexReading(m),
    "Every game counts, including repeats. Win rates do not enter the formula.",
    ...(m.reference?.reference_run === GO_REFERENCE
      ? ["Go 9×9 XL sets both reference values. It scores 1.000. The same scale applies from Nano to XL, so scores can exceed 1."]
      : []),
    ...(m.reference?.reference_run === "human-games-20260813"
      ? ["The August 2026 reference keeps the same two scaling values across runs."]
      : []),
    "Decision volume grows when search explores more options. Tension grows when the most visited move looks better than the visit-weighted average. Studio multiplies each game’s average values by its effective length.",
  ];
  if (
    m.average_game_length > 0 &&
    Number.isFinite(m.Mean_Effective_Game_Length) &&
    Number.isFinite(m.decisive_threshold)
  ) {
    const reading = effectiveLength(m, points);
    const job = viewer?.job;
    if (canExploreCutoffs(job, m)) {
      const open = button(
        "Explore the cutoff",
        () => exploreCutoffs(viewer, m, info, () => explainIndex(m, points, viewer)),
        "link cutJump",
      );
      open.append(icon("arrow"));
      reading.append(open);
    }
    items.push(reading);
  }
  if (m.reference)
    items.push(
      facts([
        [
          `Decision volume ÷ ${x}`,
          `${scoreText(m.Mean_Effective_Decision_Volume)} ÷ ${scoreText(m.reference.decision_volume)}`,
        ],
        [`Tension ÷ ${y}`, `${scoreText(m.Mean_Tension)} ÷ ${scoreText(m.reference.tension)}`],
        ["Scaled decision volume (x)", scoreText(m.normalized_decision_volume, 5)],
        ["Scaled tension (y)", scoreText(m.normalized_tension, 5)],
        ["Bushnell index", scoreText(m.bushnell_index, 5)],
      ]),
      "When both scaled values are positive, the index is their harmonic mean, 2xy / (x + y). Otherwise it is zero. Model strength and search settings can change the result.",
    );
  else items.push("This run has no reference. The raw measures are still available.");
  info("Reading the index", ...items);
}

// Equal outputs across different inputs do not mean the legal choices are the same.
function validPredictionCheck(check) {
  return (
    check &&
    ["replay", "search"].includes(check.source) &&
    Number.isInteger(check.positions) &&
    check.positions > 0 &&
    check.positions <= 512 &&
    [check.policies, check.values].every((n) => Number.isInteger(n) && n > 0 && n <= check.positions)
  );
}

const VALUE_SPAN_LIMIT = 1e-6;

function narrowValues(check) {
  const span = check.value_span;
  return (
    check.positions >= 64 &&
    check.values > 1 &&
    Number.isFinite(span) &&
    span > 0 &&
    span <= VALUE_SPAN_LIMIT
  );
}

export function predictionNote(check) {
  if (!validPredictionCheck(check) || check.positions < 64) return "";
  const fixedMoves = check.policies === 1;
  const fixedValues = check.values === 1;
  if (narrowValues(check)) {
    const note = `Position values were nearly constant across ${integer(check.positions)} positions.`;
    return note + (fixedMoves ? " Initial move scores were constant." : " Initial move scores varied.");
  }
  if (!fixedMoves && !fixedValues) return "";
  const subject =
    fixedMoves && fixedValues
      ? "Both predictions were constant"
      : fixedMoves
        ? "Initial move scores were constant"
        : "The model gave the same value";
  const result = `${subject} across ${integer(check.positions)} positions.`;
  if (fixedMoves && fixedValues) return result;
  return result + (fixedMoves ? " Position values varied." : " Initial move scores varied.");
}

function predictionDetails(check, checkpoint = false, held = false) {
  const caution = predictionNote(check);
  const items = [
    facts([
      ["Distinct positions checked", integer(check.positions)],
      ["Sets of move scores", integer(check.policies)],
      ["Position values", integer(check.values)],
    ]),
    checkpoint
      ? "Studio sampled the current model while it played an earlier version of itself."
      : check.source === "replay"
        ? "Studio checked the saved model on recorded positions using the CPU."
        : "Studio sampled the network’s predictions during the final searches.",
    "The network scores every possible move and estimates the value of the position. Legal moves and tree search can still change the choice.",
  ];
  if (narrowValues(check))
    items.push(
      "The highest and lowest position values differed by at most one millionth (0.000001). Studio counts distinct values before rounding.",
    );
  if (held)
    items.push(
      "This check reset the plateau streak. Studio pauses for review after four consecutive checks with constant or nearly constant position values.",
    );
  else if (checkpoint)
    items.push("Studio checks the final model separately during evaluation.");
  else if (caution)
    items.push(
      "Treat these results as provisional. Train again with a different seed to see if the result holds. “Evaluate again” keeps the same model.",
    );
  else if (check.positions < 64)
    items.push("Studio needs at least 64 distinct inputs to flag a model warning.");
  else items.push("Variation alone can’t establish playing strength.");
  return items;
}

export function allMetrics(m, points, viewer) {
  const decisive = decisiveCount(m, points);
  const metrics = [
    ["Bushnell index", scoreText(m.bushnell_index, 5)],
    ["Decision volume", scoreText(m.Mean_Effective_Decision_Volume, 5)],
    ["Tension", scoreText(m.Mean_Tension, 5)],
    ["Scaled decision volume", scoreText(m.normalized_decision_volume, 5)],
    ["Scaled tension", scoreText(m.normalized_tension, 5)],
    ["Effective game length", scoreText(m.Mean_Effective_Game_Length)],
    ...(decisive === null
      ? []
      : [["Decisive from the first move", integer(decisive) + " of " + integer(m.games)]]),
    ["Effective branching factor", fmt(m.Average_Effective_Branching_Factor)],
    ["Shannon entropy (bits)", scoreText(m.Mean_Shannon_Entropy, 5)],
    ["Stakes", scoreText(m.Mean_Stakes, 5)],
    ["Accumulated stakes", scoreText(m.Mean_Accumulated_Stakes, 5)],
    ["Value volatility (side to move)", fmt(m.Average_Value_Volatility, 5)],
    ["Fraction before root value stays decisive", scoreText(m.Average_Decisiveness_Percentage, 5)],
  ];
  info(
    "Bushnell metrics",
    facts(metrics),
    node("h3", "", "Final evaluation"),
    facts([
      ["Model", m.tier || (m.profile === "preview" ? "Preview" : "—")],
      ["Training games", integer(m.training_games)],
      ["Optimizer updates", integer(m.training_steps)],
      ["Games", integer(m.games)],
      ["Distinct move sequences", integer(m.distinct_lines)],
      ["Games at the move limit", integer(m.truncated)],
      ["Average turns", fmt(m.average_game_length, 2)],
      ["Simulations per move", m.mcts_simulations],
      ["Sampled opening moves", m.opening_moves],
      ["Move limit", m.max_moves],
      ["Decisive threshold", m.decisive_threshold],
      ["Training seed", m.training_seed ?? m.seed],
      ["Evaluation seed", m.seed],
    ]),
    "During the opening, moves are sampled from the visit counts. Later the most visited move is played. Each game counts toward the averages, including repeated move sequences.",
    ...(validPredictionCheck(m.prediction_check)
      ? [node("h3", "", "Model check"), ...predictionDetails(m.prediction_check)]
      : []),
    button("How the index works", () => explainIndex(m, points, viewer)),
  );
}

function showDecisive(m, points, viewer) {
  const count = decisiveCount(m, points);
  const el = $("decisiveRow");
  if (!el) return;
  el.hidden = count === null;
  if (el.hidden) return;
  const text = integer(count) + " of " + integer(m.games);
  const insight = $("scoreInsight");
  if (count > 0) {
    // Don't infer this from overlapping points at the origin. A game with
    // played turns can have zero volume and zero tension for other reasons.
    insight.hidden = false;
    insight.replaceChildren(el);
    const dial = node("i", "decisiveShare");
    dial.setAttribute("aria-hidden", "true");
    dial.style.setProperty("--fraction", (100 * count) / m.games + "%");
    const sentence = node("span");
    sentence.append(node("strong", "", text), " looked settled from move 1");
    el.replaceChildren(dial, sentence, icon("arrow"));
    el.setAttribute(
      "aria-label",
      text + " games looked decided to the model from the first move. Explore the cutoff.",
    );
  } else {
    insight.hidden = true;
    const title = node("span", "", "Decisive from start");
    title.append(icon("arrow"));
    el.replaceChildren(title, node("b", "", text));
  }
  el.title = "How often the model considered the game settled from move one";
  el.onclick = () => {
    const explain = () => explainIndex(m, viewer?.points, viewer);
    if (canExploreCutoffs(viewer?.job, m)) exploreCutoffs(viewer, m, info, explain);
    else explain();
  };
}

export function renderResults(m, viewer, prepareTraining, job = viewer?.job) {
  renderMastery(job, info, scoreText);
  const index = $("index");
  index.textContent = scoreText(m.bushnell_index);
  index.title = Number.isFinite(m.bushnell_index) ? String(m.bushnell_index) : "No reference set";
  index.classList.toggle("tinyValue", index.textContent.length > 5);
  const check = $("predictionCheck");
  const caution = predictionNote(m.prediction_check);
  check.hidden = !caution;
  check.replaceChildren();
  if (caution) {
    check.append(
      node("strong", "", "Model check · Provisional score"),
      node("span", "", caution),
      icon("arrow"),
    );
    check.onclick = () => {
      const details = predictionDetails(m.prediction_check);
      if (prepareTraining) {
        const action = button("Set up fresh training", prepareTraining, "primary");
        action.setAttribute("aria-haspopup", "dialog");
        details.push(action);
      }
      info("Model check", caution, ...details);
    };
  }
  const basis = $("scoreBasis");
  const model = m.tier || (m.profile === "preview" ? "Preview" : null);
  const labels = [
    model,
    m.mcts_simulations ? integer(m.mcts_simulations) + " simulations / move" : "",
    Number.isInteger(m.seed) ? "Seed " + m.seed : "",
  ].filter(Boolean);
  basis.hidden = !labels.length;
  basis.replaceChildren(node("span", "", labels.join("  ·  ")), icon("arrow"));
  basis.title = "Open the precise score and model settings";
  basis.onclick = () => allMetrics(m, viewer?.points, viewer);
  const el = $("axes");
  el.replaceChildren();
  for (const [name, value] of [
    ["Decision volume", m.Mean_Effective_Decision_Volume],
    ["Tension", m.Mean_Tension],
  ]) {
    const row = node("div");
    row.append(node("dt", "", name), node("dd", "", scoreText(value, 2)));
    el.append(row);
  }
  $("refNote").textContent = m.reference
    ? "Index relative to " + referenceLabel(m) + "."
    : "Raw measures only. No reference set.";
  $("evalCount").textContent = countLabel(m.games, "game");
  $("outcomeMeter").replaceChildren();
  $("rates").replaceChildren();
  const { draws, capped } = outcomeRates(m);
  for (const [name, color, rate] of [
    ["Player 1", "p1", m.P0_Win_Percentage],
    ["Draw", "draw", draws],
    ["Player 2", "p2", m.P0_Loss_Percentage],
    ...(capped > 0 ? [["Move limit", "capped", capped]] : []),
  ]) {
    if (rate > 0) {
      const bar = node("span", color);
      bar.style.flex = String(rate);
      $("outcomeMeter").append(bar);
    }
    const label = node("b", "", name);
    label.prepend(node("i", "dot " + color));
    const legend = node("div", "legend");
    legend.append(label, node("span", "", fmt(rate, 1) + "%"));
    $("rates").append(legend);
  }
  $("scoreInsight").hidden = true;
  $("scoreInsight").replaceChildren();
  const decisive = button("", null, "fact lengthLink");
  decisive.id = "decisiveRow";
  decisive.setAttribute("aria-haspopup", "dialog");
  $("summary").replaceChildren(
    fact("Average length", fmt(m.average_game_length, 2) + " turns"),
    ...(Number.isFinite(m.Mean_Effective_Game_Length) ? [buttonEffective(m, viewer)] : []),
    linesButton(m, viewer),
    ...topSequence(m, job),
    ...openingRow(m),
    ...optimalityRow(m.search_optimality, "search"),
    ...optimalityRow(m.optimality),
    decisive,
  );
  showDecisive(m, viewer?.job?.metrics === m ? viewer.points : [], viewer);
  if (m.truncated) $("summary").append(fact("Move limit reached", integer(m.truncated)));
  $("allMetrics").onclick = () => allMetrics(m, viewer?.points, viewer);
  $("how").onclick = () => explainIndex(m, viewer?.points, viewer);
}

function topSequence(m, job) {
  const count = m.most_common_count ?? job?.mastery?.at?.(-1)?.most_common_count;
  if (!Number.isInteger(count) || count <= 1 || count > m.games) return [];
  return [fact("Most common sequence", countLabel(count, "game") + " · " + fmt(100 * count / m.games, 1) + "%")];
}

export function openingReading(m) {
  const count = m.opening_moves;
  if (!Number.isSafeInteger(count) || count < 0) return null;
  const standard = m.standard_opening_moves;
  const known = Number.isSafeInteger(standard) && standard >= 0;
  const label = count === 0 ? "None" : countLabel(count, "move");
  const details = [count
    ? `Studio samples ${count === 1 ? "the first move" : `the first ${countLabel(count, "move")} across both players`} in proportion to search visits. After that Studio plays a most visited move.`
    : "Studio plays a most visited move from the start. There is no opening draw."];
  if (known && Number.isFinite(m.opening_median_moves)) {
    details.push(`The rules checks had a median length of ${m.opening_median_moves} moves. Standard takes about 12% of that length, rounded to whole moves, with a maximum of six. A lower design or checkpoint limit still applies. That gives ${countLabel(standard, "move")}.`);
  } else if (known) {
    details.push("No completed rules checks were available. Standard samples at most one move.");
  }
  details.push("Each move is one decision. A turn can contain several decisions. Use the same opening length when comparing scores.");
  return { label: known ? label + (standard === count ? " · Standard" : " · Custom") : label, details };
}

function openingRow(m) {
  const reading = openingReading(m);
  if (!reading) return [];
  const title = "Sampled opening";
  const row = button("", () => info(title, ...reading.details), "fact lengthLink");
  const caption = node("span", "", title);
  caption.append(icon("help"));
  row.append(caption, node("b", "", reading.label));
  row.setAttribute("aria-haspopup", "dialog");
  return [row];
}

// Saved reports may come from elsewhere. A partial count can never establish perfect play.
export function optimalityReading(check, policy = "greedy") {
  if (check?.policy !== policy || Array.isArray(check)) return null;
  if (policy === "search" && (!Number.isSafeInteger(check.simulations) || check.simulations < 1)) return null;
  const { status, reason, checked, decisions, mistakes, guarantees } = check;
  if (
    ![checked, decisions, mistakes].every((n) => Number.isSafeInteger(n) && n >= 0) ||
    mistakes > checked || checked > decisions
  ) return null;

  if (status === "inconclusive") {
    if (guarantees !== null || (reason !== null && typeof reason !== "string")) return null;
    const why = ["time_limit", "depth_limit", "state_limit", "edge_limit"].includes(reason)
      ? "The game exceeded the limits of the exact check."
      : "Studio could not complete the exact check for these rules and this model.";
    return { label: "Inconclusive", details: [why, `Decisions checked · ${integer(checked)}`] };
  }

  if (
    reason !== null || !checked || checked !== decisions ||
    status !== (mistakes ? "imperfect" : "perfect") ||
    !Array.isArray(guarantees) || guarantees.length !== 2 ||
    typeof guarantees[0] !== "boolean" || typeof guarantees[1] !== "boolean" ||
    (!mistakes && !guarantees.every(Boolean))
  ) return null;

  const label = mistakes ? countLabel(mistakes, "mistake") : "Perfect play";
  const accuracy = `The model chose an optimal move at ${integer(checked - mistakes)} of ${integer(decisions)} reachable decision points.` +
    (mistakes ? ` It made ${countLabel(mistakes, "mistake")}.` : "");
  const side = guarantees.every(Boolean) ? "either player" : guarantees[0] ? "Player 1 only" : "Player 2 only";
  const opening = guarantees.some(Boolean)
    ? `From the starting position the model can secure the optimal result against every reply as ${side}.`
    : "From the starting position an opponent can force a worse result against the model on either side.";
  return { label, details: [accuracy, opening] };
}

function optimalityRow(check, policy = "greedy") {
  const reading = optimalityReading(check, policy);
  if (!reading) return [];
  const search = policy === "search";
  const title = search ? "Model with search" : "Model without search";
  const explain = () => info(
    title,
    search
      ? `This check compares the most visited move after ${integer(check.simulations)} simulations with optimal play. It uses no opening sampling.`
      : "This check compares the final model’s highest-scoring legal move with optimal play. The model uses no sampling or tree search.",
    ...reading.details,
  );
  const row = button("", explain, "fact lengthLink");
  const caption = node("span", "", title);
  caption.append(icon("help"));
  let label = reading.label;
  if (check.status === "imperfect") {
    const pct = (100 * (1 - check.mistakes / check.checked)).toFixed(2);
    if (+pct < 100) label = pct + "% optimal";
  }
  row.append(caption, node("b", "", label));
  row.setAttribute("aria-haspopup", "dialog");
  return [row];
}

function linesButton(m, viewer) {
  const title = "Distinct move sequences";
  const amount = `${integer(m.distinct_lines)} of ${integer(m.games)}`;
  if (!viewer || !(m.games > 1 && m.distinct_lines > 0)) return fact(title, amount);
  const row = button("", () => exploreLines(viewer, m, info), "fact lengthLink");
  row.id = "exploreLines";
  const caption = node("span", "", title);
  caption.append(icon("arrow"));
  row.append(caption, node("b", "", amount));
  row.setAttribute("aria-haspopup", "dialog");
  row.title = "Explore the opening moves";
  return row;
}

function buttonEffective(m, viewer) {
  const row = button("", () => explainIndex(m, viewer?.points, viewer), "fact lengthLink");
  const caption = node("span", "", "Effective length");
  caption.append(icon("help"));
  row.append(caption, node("b", "", scoreText(m.Mean_Effective_Game_Length, 2) + " turns"));
  row.setAttribute("aria-haspopup", "dialog");
  return row;
}

function svgPart(parent, tag, attrs) {
  const part = document.createElementNS(parent.namespaceURI, tag);
  for (const [k, v] of Object.entries(attrs)) part.setAttribute(k, v);
  parent.append(part);
  return part;
}

// An HTML range keeps arrow keys and assistive technology working. Pointer
// positions use the plotted coordinates, since the samples are unevenly spaced.
function bindProbe(probe, { nearest, show, reset }) {
  probe.onpointermove = (event) => show(nearest(event, probe.getBoundingClientRect()));
  probe.onpointerdown = (event) => {
    event.preventDefault();
    probe.focus({ preventScroll: true });
    probe.setPointerCapture(event.pointerId);
    probe.onpointermove(event);
  };
  probe.onpointerleave = () => {
    if (document.activeElement !== probe) reset();
  };
  probe.onblur = reset;
  probe.onkeydown = (event) => {
    if (event.key === "Escape") probe.blur();
  };
  probe.oninput = probe.onfocus = () => show(Number(probe.value));
}

// A clock is useful only when every plotted interval and transfer has an
// observed endpoint. Never interpolate a promotion from a fraction of steps.
export function lossClock({ loss_curve: rows, loss_elapsed: seconds, scales = [], training_steps }) {
  if (!Array.isArray(seconds) || seconds.length < 2 || seconds.length !== rows?.length || seconds[0] !== 0)
    return null;
  const times = new Map([[0, 0]]);
  let step = 0;
  for (const [i, t] of seconds.entries()) {
    const [start, end] = rows[i];
    if (
      !Number.isFinite(t) ||
      (i && t <= seconds[i - 1]) ||
      start !== step + 1 ||
      !Number.isSafeInteger(end) ||
      end < start
    )
      return null;
    times.set(end, t);
    step = end;
  }
  if (step !== training_steps || scales.some((s) => !times.has(s.after_step))) return null;
  return (n) => times.get(n);
}

const byStep = (n) => n;
const lossTime = (seconds) => {
  if (seconds < 60) return shortTime(seconds);
  const pad = (n) => String(Math.floor(n) % 60).padStart(2, "0");
  const hours = seconds >= 3600 ? Math.floor(seconds / 3600) + ":" : "";
  return hours + pad(seconds / 60) + ":" + pad(seconds);
};

// Color spans describe the entire axis, even while inspecting a single tier.
export function lossWindows(scales, total, steps, ranges, position = byStep) {
  if (
    !Number.isSafeInteger(total) ||
    total < 1 ||
    !steps?.length ||
    steps.at(-1) !== total ||
    scales.length < 2 ||
    scales[0].after_step !== 0 ||
    steps.some((n, i) => !Number.isSafeInteger(n) || n <= (steps[i - 1] ?? 0))
  )
    return [];
  let first = 0;
  const windows = [];
  for (const [i, scale] of scales.entries()) {
    const start = scale.after_step;
    const end = scales[i + 1]?.after_step ?? total;
    const count = end - start;
    if (!Number.isSafeInteger(end) || count < 0 || end > total) return [];
    let last = first - 1;
    while (steps[last + 1] <= end) last++;
    if (count && (steps[last] !== end || (ranges && ranges[first]?.[0] !== start + 1))) return [];
    const percent = 100 * ((position(end) - position(start)) / position(total));
    const share =
      percent > 0 && percent < 0.1
        ? "<0.1%"
        : percent > 99.9 && percent < 100
          ? ">99.9%"
          : Number(percent.toFixed(1)) + "%";
    windows.push({ start, end, first, last, count, share, tier: scale.tier });
    first = last + 1;
  }
  return windows;
}

function lossLens(windows, zoom, color, changeView, position) {
  const lens = $("lossZoom") || button("");
  lens.id = "lossZoom";
  if (!lens.parentNode) $("lossControls").after(lens);
  lens.hidden = !windows.length;
  if (lens.hidden) {
    lens.onclick = null;
    return () => {};
  }
  const rail = node("span", "lensRail");
  const timed = position !== byStep;
  lens.classList.toggle("byTime", timed);
  rail.setAttribute("aria-hidden", "true");
  for (const [i, size] of windows.entries()) {
    const bar = node("i");
    bar.style.flex = String(position(size.end) - position(size.start));
    bar.style.background = color(i);
    rail.append(bar);
  }
  const tally = node("span", "lensTally");
  const action = node("span", "lensAction");
  lens.replaceChildren(rail, tally, action);
  lens.setAttribute("aria-controls", "lossChart");
  // A pointer press must retain the inspected step until the click fires.
  lens.onpointerdown = (event) => {
    if (document.activeElement === $("lossProbe")) event.preventDefault();
  };
  let shown;
  return (i, step, reading) => {
    const w = windows[i];
    rail.classList.toggle("tracking", reading);
    if (reading)
      rail.style.setProperty("--step", (100 * position(step)) / position(windows.at(-1).end) + "%");
    lens.onclick = () => changeView(zoom ? null : w, step);
    if (i === shown) return;
    shown = i;
    for (const [j, bar] of Array.from(rail.children).entries()) bar.classList.toggle("current", i === j);
    const text = zoom ? "All sizes" : "Zoom " + w.tier;
    action.replaceChildren(icon(zoom ? "collapse" : "expand"), text);
    const count = timed ? shortTime(position(w.end) - position(w.start)) : countLabel(w.count, "step");
    tally.textContent = count + " · " + w.share;
    lens.disabled = !zoom && w.first === w.last;
    lens.title = lens.disabled
      ? "Zoom becomes available with a second reading"
      : text + (timed ? " over time" : " by step");
    const title = zoom ? text + ". Showing " + w.tier : text;
    lens.setAttribute(
      "aria-label",
      `${title} · ${count} · ${w.share} of ${timed ? "elapsed time" : "optimizer steps"}`,
    );
  };
}

// Match the exact step or recorded time, even inside a downsampled interval.
// The symbol sits on the drawn line, not at an invented checkpoint loss.
export function lossPins(comparison, { origin, end, clock, points, tier }) {
  if (!comparison || (tier && tier !== comparison.tier)) return [];
  const axis = clock || byStep;
  const span = axis(end) - axis(origin);
  const versions = [comparison.long, comparison.short, comparison.tested];
  if (!(span > 0) || !points.length) return [];
  const pins = [];
  for (const v of versions) {
    if (!Number.isSafeInteger(v.step) || v.step < origin || v.step > end) return [];
    const at = clock ? v.elapsed ?? clock(v.step) : v.step;
    const x = (338 * (at - axis(origin))) / span;
    if (!Number.isFinite(x) || x < 0 || x > 338 || (pins.length && x < pins.at(-1).x)) return [];
    const i = points.findIndex(([cx]) => cx >= x);
    const [x1, y1] = points[i < 0 ? points.length - 1 : i];
    const [x0, y0] = points[i - 1] ?? [x1, y1];
    const y = x1 > x0 ? y0 + ((y1 - y0) * (x - x0)) / (x1 - x0) : y1;
    pins.push({ ...v, x, y });
  }
  return pins;
}

function markVersions(pins) {
  const root = $("lossPins");
  root.hidden = !pins.length;
  root.classList.toggle("wide", pins.some((pin) => pin.label.length > 8));
  root.replaceChildren();
  // Keep the text inside the chart when the three models are very close.
  // Only the labels may move. The hairlines always keep their exact positions.
  let edge = "0px";
  for (const [i, pin] of pins.entries()) {
    const point = node("i", pin.key);
    const label = node("span", pin.key, pin.label);
    const at = (100 * pin.x) / 340 + "%";
    point.style.left = at;
    point.style.setProperty("--level", (100 * pin.y) / 106 + "%");
    const start = `clamp(${edge}, ${at} - var(--slot) / 2, 100% - var(--slot) * ${pins.length - i})`;
    label.style.left = start;
    edge = `calc(${start} + var(--slot))`;
    root.append(point, label);
  }
}

function lossGraph(job, comparison) {
  let { id, losses, steps, training_steps, loss_steps, scales = [], loss_curve } = job;
  // Keep the worker's most recent iteration separate from the mean line.
  const latest = losses.at(-1);
  const ranges = loss_curve?.length > 1 ? loss_curve : null;
  if (ranges) {
    losses = ranges.map((row) => row[2]);
    loss_steps = ranges.map((row) => row[1]);
  }
  const probe = $("lossProbe");
  if (probe.dataset.job !== id) {
    delete probe.dataset.axis;
    delete probe.dataset.band;
  }
  const clock = lossClock(job);
  const timed = Boolean(clock) && probe.dataset.axis !== "steps";
  const position = timed ? clock : byStep;
  const band = ranges && (probe.dataset.band ?? (clock ? "off" : "on")) === "on";
  $("lossAxes").hidden = !clock;
  for (const axis of ["time", "steps"]) {
    const toggle = $(axis === "time" ? "lossTime" : "lossSteps");
    toggle.setAttribute("aria-pressed", axis === "time" ? timed : !timed);
    toggle.onclick = () => {
      probe.dataset.axis = axis;
      lossGraph(job, comparison);
    };
  }
  const range = $("lossRange");
  range.checked = Boolean(band);
  range.onchange = () => {
    probe.dataset.band = range.checked ? "on" : "off";
    lossGraph(job, comparison);
  };
  const windows =
    loss_steps?.length === losses.length
      ? lossWindows(scales, training_steps, loss_steps, ranges, position)
      : [];
  offerGrowth(job, info);
  $("lossKey").hidden = !ranges && $("exploreLearner").hidden;
  $("lossInterval").hidden = $("lossBand").hidden = !ranges;
  $("lossGuide").onclick = () =>
    info(
      "Reading training loss",
      "Each iteration reports the average loss over its optimizer updates. Latest shows the most recent iteration. When zoomed in, Last mean shows the final interval for that model size.",
      ...(comparison ? [
        "The square marks the model being tested. The circle and diamond mark its recent and older opponents. Choose a different check above to move all three markers.",
      ] : []),
      "The line averages nearby iterations, weighted by their number of updates. Turn on Range to include each interval’s lowest and highest losses on the vertical axis. Select a point to see the exact values.",
      ...(clock
        ? [
            "Time starts at the first loss reading and includes pauses between readings. Each size change is marked at the final reading before the switch. Choose Steps to compare optimizer updates.",
          ]
        : []),
      "Each color represents a model size. Intervals stop at a scale change. A lower loss means the network fits its training examples more closely. Playing strength is measured separately.",
      ...(windows.length
        ? [
            "Select a size to see its first reading and share of the chart. Zoom fits the line to that size. With Range on, the vertical scale stays fixed for comparison. Choose All sizes to return.",
          ]
        : []),
    );
  $("lossWrap").hidden = losses.length < 2;
  if (losses.length < 2) return;
  const svg = $("plot"),
    legend = $("lossLegend");
  const count = losses.length;
  const stride = steps || (training_steps ? training_steps / count : 1);
  const step = (i) => loss_steps?.[i] ?? Math.round((i + 1) * stride);
  const zoom = windows.find(
    (w) => probe.dataset.job === id && probe.dataset.zoom === w.tier && w.last > w.first,
  );
  probe.dataset.zoom = zoom?.tier ?? "";
  const firstPoint = zoom?.first ?? 0;
  const lastPoint = zoom?.last ?? count - 1;
  const end = step(lastPoint),
    origin = zoom?.start ?? (scales.length ? 0 : step(0));
  const visible = (rows) => rows.slice(firstPoint, lastPoint + 1);
  const means = ranges && zoom ? visible(losses) : losses;
  const min = Math.min(...(band ? ranges.map((row) => row[3]) : means)),
    max = Math.max(...(band ? ranges.map((row) => row[4]) : means));
  function changeView(next, n) {
    probe.dataset.zoom = next?.tier ?? "";
    probe.dataset.step = String(n);
    lossGraph(job, comparison);
    showLearnerTime(job, { button, info, shortTime }, next?.tier || "");
    probe.focus({ preventScroll: true });
  }
  const x = (n) => (338 * (position(n) - position(origin))) / (position(end) - position(origin) || 1);
  const y = (loss) => (min === max ? 52 : 98 - (92 * (loss - min)) / (max - min));
  const points = losses.map((loss, i) => [x(step(i)), y(loss)]);
  svg.replaceChildren();
  legend.hidden = scales.length < 2;
  while (legend.childElementCount > scales.length) legend.lastChild.remove();
  const ele = (tag, attrs, parent = svg) => svgPart(parent, tag, attrs);
  const ticks = $("lossTicks") || node("div", "chartTicks");
  ticks.id = "lossTicks";
  ticks.setAttribute("aria-hidden", "true");
  if (!ticks.parentNode) $("lossChart").prepend(ticks);
  const precision = min === max ? 3 : Math.min(7, Math.max(2, Math.ceil(-Math.log10((max - min) / 2))));
  const marks = min === max ? [min] : [max, (max + min) / 2, min];
  ticks.replaceChildren(...marks.map((n) => node("span", "", fmt(n, precision))));
  for (const y of min === max ? [52] : [6, 52, 98])
    ele("path", { d: `M0 ${y}H340`, stroke: "#c3c0b9", "stroke-dasharray": "3 4" });

  // Optimizer steps identify the model, even when time sets the plotted position.
  const palette = ["#156854", "#cc7016", "#4a5795", "#78395c", "#366b7e", "#746235", "#93473c"];
  const scaleAt = (n) => scales.findLastIndex((s) => n > s.after_step);
  const color = (i) => (i < 0 || i >= scales.length - 1 ? "#e74417" : palette[i % palette.length]);
  const gradient = ele("linearGradient", {
    id: "lossInk",
    gradientUnits: "userSpaceOnUse",
    x1: 0,
    x2: 338,
  });
  const updateLens = lossLens(windows, zoom, color, changeView, position);
  const changes = [];
  scales.forEach(({ tier, after_step, channels, blocks }, i) => {
    // Reuse the controls so polling never steals focus.
    const label = legend.children[i] || node("span");
    const jump = label.firstChild || button(tier);
    if (!jump.parentNode) label.append(jump);
    if (!label.parentNode) legend.append(label);
    label.style.setProperty("--trace", color(i));
    const at = integer(after_step);
    const first = losses.findIndex((_, index) => step(index) > after_step);
    jump.disabled = first === -1 || step(first) > (scales[i + 1]?.after_step ?? step(count - 1));
    jump.classList.toggle("zoomed", zoom?.tier === tier);
    jump.title = [
      tier,
      i && `after step ${at}`,
      i && clock && lossTime(clock(after_step)) + " elapsed",
      channels && `${channels} channels`,
      blocks && `${blocks} residual blocks`,
    ]
      .filter(Boolean)
      .join(" · ");
    jump.setAttribute("aria-label", "Inspect " + jump.title);
    label.title = jump.title;
    jump.replaceChildren(tier);
    jump.onclick = () => {
      if (zoom && zoom.tier !== tier) {
        return changeView(windows[i].last > first ? windows[i] : null, step(first));
      }
      probe.focus({ preventScroll: true });
      show(first);
      showLearnerTime(job, { button, info, shortTime }, tier);
    };
    if (i) {
      jump.append(node("small", "", "↗ " + (timed ? lossTime(position(after_step)) : at)));
      if (zoom) return;
      changes.push(`${tier} after step ${at}`);
      const offset = Math.min(1, x(after_step) / 338);
      for (const ink of [color(i - 1), color(i)]) ele("stop", { offset, "stop-color": ink }, gradient);
    }
  });
  const series = visible(points)
    .map((a) => a.map((v) => v.toFixed(2)).join(","))
    .join(" ");
  const ink = zoom ? color(scaleAt(end)) : scales.length > 1 ? "url(#lossInk)" : "#e74417";
  if (band) {
    const edge = (column) =>
      visible(ranges).map(
        (row, i) => points[i + firstPoint][0].toFixed(2) + "," + y(row[column]).toFixed(2),
      );
    ele("polygon", {
      points: [...edge(4), ...edge(3).reverse()].join(" "),
      fill: ink,
      "fill-opacity": 0.155,
    });
  } else if (!ranges) {
    ele("polygon", {
      points: `${points[firstPoint][0]},102 ${series} 338,102`,
      fill: ink,
      "fill-opacity": 0.085,
    });
  }
  ele("polyline", {
    points: series,
    fill: "none",
    stroke: ink,
    "stroke-width": 1.8,
    "stroke-linejoin": "round",
  });
  for (const { after_step } of zoom ? [] : scales.slice(1)) {
    const at = x(after_step);
    ele("path", { d: `M${at} 1V102`, stroke: "#302e26", "stroke-width": 1.2, "stroke-dasharray": "3 3" });
    ele("path", { d: `M${at - 4} 0h8l-4 5z`, fill: "#302e26" });
  }
  ele("circle", { cx: 338, cy: points[lastPoint][1], r: 3.3, fill: color(scaleAt(end)) });
  const pins = lossPins(comparison, {
    origin, end, clock: timed ? clock : null, points: visible(points), tier: zoom?.tier,
  });
  markVersions(pins);
  const spec = node("span", "networkSpec");
  $("plotLabels").replaceChildren(
    node("span", "", timed ? lossTime(position(origin)) : "Step " + integer(origin)),
    spec,
    node("span", "", timed ? lossTime(position(end)) : integer(end)),
  );
  svg.setAttribute(
    "aria-label",
    [
      `${ranges ? "Mean training loss" : "Training loss"} from ${fmt(losses[firstPoint])} to ${fmt(losses[lastPoint])} over ${integer(zoom?.count ?? end)} updates`,
      ...(timed ? [shortTime(position(end) - position(origin)) + " elapsed"] : []),
      ...(zoom ? [zoom.tier + " only"] : []),
      ...changes,
      ...pins.map((v) => v.label + " at step " + integer(v.step)),
    ].join(". "),
  );

  const guide = ele("g", { visibility: "hidden" });
  ele("path", { d: "M0 0V104", stroke: "#24241d", "stroke-width": 1 }, guide);
  const mark = ele(
    "circle",
    { cx: 0, r: 4.5, stroke: "#f8f7ef", "stroke-width": 2, fill: "#24241d" },
    guide,
  );
  function show(index, reading = true) {
    const n = step(index);
    const scale = scales[scaleAt(n)];
    updateLens(scaleAt(n), n, reading);
    const number = (v) => fmt(v, Math.max(3, precision));
    const label = ["Step " + integer(n), number(losses[index])].join(" · ");
    const row = ranges?.[index];
    const interval = row && `Steps ${integer(row[0])}–${integer(n)}`;
    const spread = row && `${number(row[3])}–${number(row[4])}`;
    $("exploreLearner").dataset.tier = scale?.tier || "";
    spec.textContent =
      scale?.channels && scale.blocks
        ? `${scale.tier} · ${scale.channels} channels · ${scale.blocks} blocks`
        : scale?.tier || "";
    probe.value = String(index);
    probe.dataset.step = reading ? String(n) : "";
    const detail = $("lossReading");
    detail.hidden = !row || !reading;
    $("plotLabels").classList.toggle("inspecting", !detail.hidden);
    if (row) {
      const mean = "Mean " + number(row[2]);
      const time = timed ? lossTime(position(n)) : "";
      $("lossNumber").textContent = reading
        ? [time, mean].filter(Boolean).join(" · ")
        : zoom
          ? "Last mean " + number(row[2])
          : "Latest " + number(latest);
      if (reading)
        detail.replaceChildren(
          node("span", "", interval),
          node("span", "", "Low " + number(row[3])),
          node("span", "", "High " + number(row[4])),
        );
      probe.setAttribute(
        "aria-valuetext",
        [scale?.tier, interval, time, mean, "Range " + spread].filter(Boolean).join(" · "),
      );
    } else {
      probe.setAttribute("aria-valuetext", [scale?.tier, label].filter(Boolean).join(" · "));
      $("lossNumber").textContent = reading ? label : number(losses[lastPoint]);
    }
    guide.setAttribute("visibility", reading ? "visible" : "hidden");
    guide.setAttribute("transform", `translate(${points[index][0]} 0)`);
    mark.setAttribute("cy", points[index][1]);
  }
  function nearest(n, coordinate = step) {
    let choice = firstPoint;
    for (let i = firstPoint + 1; i <= lastPoint; i++)
      if (Math.abs(coordinate(i) - n) < Math.abs(coordinate(choice) - n)) choice = i;
    return choice;
  }
  const retained = probe.dataset.job === id && probe.dataset.step;
  probe.dataset.job = id;
  probe.setAttribute(
    "aria-label",
    timed ? "Inspect training loss over time" : "Inspect training loss by step",
  );
  probe.min = firstPoint;
  probe.max = lastPoint;
  bindProbe(probe, {
    nearest: (e, rect) => nearest((338 * (e.clientX - rect.left)) / rect.width, (i) => points[i][0]),
    show,
    reset: (event) => {
      if (event?.relatedTarget !== $("lossZoom")) show(lastPoint, false);
    },
  });
  show(retained ? nearest(+retained) : lastPoint, Boolean(retained));
}

export function engineReading(engine) {
  if (!engine) return "";
  if (engine.reason === "native") return "Built-in fast path";
  if (engine.reason === "mismatch") return "Standard settings · input mismatch";
  if (engine.reason === "budget") return "Standard settings · timing limit reached";
  if (!engine.samples) return "Standard settings · timing unavailable";
  if (engine.mode === "packed_cached") return "Packed board + cache";
  if (engine.mode === "packed") return "Packed board";
  return engine.mode === "cached" ? "Position cache on" : "Standard encoding retained";
}

export function engineTiming(engine) {
  const times = engine?.timings_us;
  if (!times || !Number.isFinite(times[engine.mode])) return "";
  const baseline = fmt(times.standard, 2);
  const selected = fmt(times[engine.mode], 2);
  const cost = engine.mode === "standard" ? baseline : `${baseline} → ${selected}`;
  return `${integer(engine.positions)} sampled positions · ${cost} µs per position to encode.`;
}

export function engineDetails(engine) {
  const rows = [["Engine choice", engineReading(engine)]];
  if (engine.searches) {
    rows.push(
      ["Neutral searches", `${integer(engine.searches)} × ${integer(engine.simulations)} simulations`],
      ["CPU searches per second", integer(Math.round(engine.searches_per_second))],
      ["Positions sampled", integer(engine.positions)],
    );
  }
  if (engine.samples) {
    rows.push(["Repeat inputs", integer(engine.hits)]);
    for (const [mode, title] of [
      ["standard", "Standard encoding"],
      ["cached", "With position cache"],
      ["packed", "Packed board"],
      ["packed_cached", "Packed board + cache"],
    ]) {
      const time = engine.timings_us?.[mode];
      if (Number.isFinite(time)) rows.push([title, fmt(time, 2) + " µs / position"]);
    }
  }
  const split = engine.parallel;
  if (split) {
    const tiers = Object.entries(split.widths || {}).map(([tier, width]) => `${tier} · 2 × ${width / 2}`);
    rows.push(
      ["Two CPU workers vs one", split.cpu_ratio ? fmt(split.cpu_ratio, 2) + "×" : "Unavailable"],
      ["Staged training", tiers.join(", ") || "Standard worker count"],
    );
  }
  const parts = [
    facts(rows),
    "Studio tests the rules locally with equal move probabilities. These timings exclude model inference and training. No AI service is involved.",
  ];
  const forecast = engine.check_plan;
  if (forecast?.tiers) {
    parts.push(
      node("h3", "", "First check at each size"),
      facts(Object.entries(forecast.tiers).map(([tier, row]) =>
        [tier, "About " + integer(row.preview_estimate ?? row.estimated_games) + " self-play games"])),
      `Based on ${integer(forecast.sample_games)} random games` +
        (forecast.preview_games ? ` and ${integer(forecast.preview_games)} preview games` : "") +
        ". The full curriculum probes again before training. Later checks can take up to four buffers if comparisons are expensive.",
    );
  }
  if (engine.samples)
    parts.push(
      (engine.timings_us?.packed ? "Packing converts a whole board at once. " : "") +
        "The cache reuses inputs for repeated positions. Studio requires identical bytes, a median speedup of at least 1.10× and a win in four of five trials.",
    );
  if (split)
    parts.push(
      "Studio tests a second worker when memory allows two smaller batches. It requires a 1.25× CPU speedup. Actual training speed also depends on the GPU.",
    );
  return parts;
}

export function showDetails(job) {
  const plan = job.recipe;
  const m = job.metrics || {};
  const details = [
    ["Plan", runPlan(job)],
    ["Implementation", methods[job.method] || "Saved run"],
    [job.retest_of || job.retest ? "Original training" : "Training", m.training_device || job.device],
    ["Training seed", job.training_seed ?? job.seed ?? m.seed],
    ["Evaluation seed", job.seed ?? m.seed],
    ["Search", m.search_device || job.search_device],
    ["Self-play games", integer(job.games)],
    ["Optimizer updates", integer(job.training_steps ?? m.training_steps)],
    ["Training simulations", job.simulations ?? m.training_simulations],
    ["Evaluation simulations", job.evaluation_simulations ?? m.mcts_simulations],
    ["Evaluation games", job.evaluation_games],
  ];
  const runtime = m.accelerator_runtime || job.accelerator_runtime;
  if (runtime) details.push(["GPU runtime", runtime]);
  if (job.value_guard === 2 || job.value_guard === 3) {
    details.push(["New layers", "Gradual cosine warm-up"]);
    if (job.value_guard === 3) {
      details.push(["Value head", "Both layers protected"], ["Replay", "Rolling game reserve"]);
    } else {
      details.push(["Value layer", "Gradient protection"]);
    }
  }
  if (m.evaluation_backend) details.push(["Evaluation engine", m.evaluation_backend]);
  const widths = job.actor_widths || m.actor_widths;
  if (widths) {
    const processes = job.actor_processes || m.actor_processes;
    for (const [tier, width] of Object.entries(widths)) {
      const count = processes?.[tier] || 1;
      const split = count > 1 ? ` (${count} × ${width / count})` : "";
      details.push([tier + " · concurrent games", integer(width) + split]);
    }
  } else if (plan?.self_play_workers) details.push(["Concurrent games", integer(plan.self_play_workers)]);
  if (m.python_version) details.push(["Python", m.python_version]);
  if (m.torch_version) details.push(["PyTorch", m.torch_version]);
  if (m.numpy_version) details.push(["NumPy", m.numpy_version]);
  if (job.model) details.push(["Model", job.model]);
  if (job.requests) details.push(["Plan requests", job.requests]);
  if (plan)
    details.push(
      ["Start tier", job.tiers[0]],
      ["Maximum tier", plan.max_tier],
      ...(["games_and_decisions", "rolling_buffers"].includes(job.check_schedule)
        ? [
            ["Check progress", "½ games · ½ decisions"],
            ...(job.check_schedule === "rolling_buffers" ? [
              ["Between checks", "1–4 buffers based on match time"],
              ["Earlier versions", "Up to 2 and 4 buffers ago"],
            ] : [["Earlier versions", "Halfway and start"]]),
            ...(job.check_window?.game_target ? [
              ["Game target", integer(job.check_window.game_target)],
              ["Decision target", integer(job.check_window.decision_target)],
              ["Decisions per game", "Up to " + integer(job.check_window.decision_cap)],
            ] : []),
          ]
        : job.position_checks
          ? [["New positions per check", "4 × replay capacity"], ["Earlier versions", "Halfway and start"]]
          : [
              ["Minimum time per tier", plan.minimum_dwell_minutes + " min"],
              ["Time between checks", plan.chunk_minutes + " min"],
            ]),
      ["Games per comparison", plan.lag_games],
      ["Plateau threshold", "≤ " + fmt(plan.plateau_expected_score_threshold, 2)],
      ...(plan.post_transfer_warmup_checks
        ? [["After each promotion", plan.post_transfer_warmup_checks + " warm-up checks"]]
        : []),
      ["Consecutive checks needed", plan.plateau_confirmations_required],
      ["Training budget", job.max_minutes ? budgetLabel(job.max_minutes) : "Until final plateau"],
      ...(Number.isFinite(job.replay_games)
        ? [["Games in replay buffer", integer(job.replay_games)]]
        : []),
      ["Current replay positions", integer(job.replay_examples)],
      ...(Number.isFinite(job.mean_games_per_batch) && Number.isFinite(job.min_games_per_batch)
        ? [["Games per batch · last iteration", fmt(job.mean_games_per_batch, 1) + " avg · " +
            integer(job.min_games_per_batch) + " min"]]
        : []),
      ["Network", job.channels ? `${job.channels} channels · ${job.blocks} blocks` : "Preparing"],
    );
  const parts = [facts(details)];
  if (job.check_plan?.tiers) {
    parts.push(
      node("h3", "", "First check at each size"),
      facts(Object.entries(job.check_plan.tiers).map(([tier, row]) =>
        [tier, "About " + integer(row.estimated_games) + " self-play games"])),
      `The probe sampled ${integer(job.check_plan.sample_games)} random games. Actual checks follow the number of games and decisions in self-play.`,
    );
  }
  const engine = job.engine || m.engine;
  if (engine)
    parts.push(node("h3", "", "Local engine check"), ...engineDetails(
      job.check_plan ? { ...engine, check_plan: null } : engine,
    ));
  if (job.notes && job.game === "designed") parts.push(node("h3", "", "Implementation notes"), job.notes);
  if (job.checks?.length) {
    parts.push(node("h3", "", "Checkpoint comparisons"));
    if (job.checks.some((c) => c.short != null))
      parts.push(
        "Scores are points per game against two earlier checkpoints, the more recent one first. A win earns 1, a draw ½ and a loss 0.",
      );
    const first = firstCheckpointWarning(job.checks);
    if (first) parts.push(first);
    const list = [];
    for (const c of job.checks.slice().reverse()) {
      const reason = c.reason === "transfer_warmup" ? "warm-up" : c.reason.replaceAll("_", " ");
      const result = c.short != null ? `${fmt(c.short, 2)} / ${fmt(c.long, 2)} · ${reason}` : reason;
      list.push([
        c.tier + " · " + Math.round(c.stage_elapsed_minutes) + " min",
        [result, checkpointCaution(c)].filter(Boolean).join(" · "),
      ]);
    }
    parts.push(facts(list));
  }
  if (m.inference)
    parts.push(
      node("h3", "", "Network inference"),
      facts([
        ["Measured during", m.inference_scope === "evaluation" ? "Evaluation" : "Self-play and evaluation"],
        ["Searches", integer(m.inference.searches)],
        ["Searches reused", integer(m.inference.reused)],
        ["Positions requested", integer(m.inference.positions)],
        ["Positions computed", integer(m.inference.unique)],
        ["Network calls", integer(m.inference.calls)],
      ]),
    );
  info("Run details", ...parts);
}

// A lag sample only describes the candidate at this iteration.
function checkpointCaution(comparison) {
  const check = comparison.prediction_check;
  if (check?.source !== "search" || !Number.isInteger(comparison.iteration)) return "";
  const note = predictionNote(check);
  return note ? `Iteration ${integer(comparison.iteration)}. ${note}` : "";
}

// Checks are in controller order. Time and iteration can start over at a new tier.
export function firstCheckpointWarning(checks) {
  const first = checks.find((c) => c.short != null && c.tier && checkpointCaution(c));
  if (!first) return "";
  return (
    `First observed warning · ${first.tier} · ${checkpointCaution(first)} ` +
    "The model was playing its more recent opponent. The pattern could have started earlier."
  );
}

export function renderTraining(job) {
  const active = running(job),
    done = job.status === "completed",
    evaluation = job.stage === "Evaluation",
    retest = job.retest_of || job.retest;
  const seconds = job.elapsed_training || 0;
  const budget = job.max_minutes * 60;
  const match = job.controller;
  const checks = job.checks || [];
  const m = job.metrics || {};
  const updates = job.training_steps ?? m.training_steps ?? job.losses.length * job.steps;
  let title = job.detail,
    note = "",
    progress = null;
  if (job.unreadable) {
    title = active ? "Worker still active" : "Run details unavailable";
    note = active
      ? "Studio will check again while the worker is running."
      : job.artifacts?.length
        ? "Choose Export to recover the files that remain in this run."
        : "Check the run folder for a backup of status.json.";
  } else if (done) {
    title = retest
      ? "Evaluation complete"
      : job.curriculum
        ? job.tier +
          " · " +
          (job.stop_reason === "final_plateau_confirmed" ? "Plateau confirmed" : "Time limit reached")
        : "Training complete";
    note = `${countLabel(job.evaluated, "game")} evaluated in ${shortTime(job.timing?.evaluation) || "the final pass"}.`;
    progress = 1;
  } else if (job.stopping) {
    title = "Stopping run";
    note = job.curriculum ? "Saving the latest training state." : "Waiting for the local worker to exit.";
  } else if (job.status === "stopped" && job.stop_reason === "flat_values") {
    title = "Paused for model review";
    note = job.detail;
  } else if (!active) {
    title = stateLabel(job);
    note = job.can_resume
      ? "A checkpoint is available."
      : job.sample
        ? "Recorded games are still available."
        : "Self-play did not finish.";
  } else if (match) {
    title = job.detail;
    note = `${match.progress?.completed_games || 0} of ${job.recipe.lag_games} comparison games`;
    progress = (match.progress?.completed_games || 0) / job.recipe.lag_games;
  } else if (evaluation) {
    title = job.mastery_progress
      ? (job.mastery_progress.adaptive ? "Opening check · " : "Mastery curve · ") + job.mastery_progress.tier
      : "Calculating metrics";
    const completed = job.mastery_progress?.completed ?? job.evaluated;
    note = `${integer(completed)} of ${integer(job.evaluation_games)} games finished`;
    progress = completed / job.evaluation_games;
  } else if (job.stage === "Training") {
    if (job.curriculum) {
      if (job.tier)
        title = job.position_checks ? job.tier + " · Self-play" : job.tier + " · Chunk " + job.chunk;
      note = budget
        ? `${shortTime(seconds)} elapsed · ${budgetLabel(job.max_minutes)} budget`
        : "Training until the final tier plateaus";
      if (budget) progress = seconds / budget;
    } else {
      progress = job.games / job.training_games;
      note = `${job.games} of ${job.training_games} self-play games finished`;
    }
  } else if (job.method === "chatgpt") note = "Generating and validating local rules.";
  const status = $("trainingStatus");
  if (status.firstChild?.textContent !== title || status.lastChild?.textContent !== note)
    status.replaceChildren(node("h3", "", title), node("p", "", note));
  const fraction = Math.max(0, Math.min(1, progress || 0));
  $("progressFill").style.transform = "scaleX(" + fraction + ")";
  $("progress").setAttribute("role", "progressbar");
  $("progress").setAttribute("aria-valuenow", Math.round(100 * fraction));
  $("progress").setAttribute("aria-label", title);
  $("progress").setAttribute("aria-valuetext", note);
  $("progress").hidden = !active || !Number.isFinite(progress);
  const rows = retest
    ? [
        fact("Original training games", integer(job.games)),
        fact("Original optimizer steps", integer(updates)),
        fact("Simulations per move", integer(job.evaluation_simulations ?? m.mcts_simulations)),
        fact("Evaluation seed", String(job.seed ?? m.seed)),
        fact("Search device", m.search_device || job.search_device),
      ]
    : [
        fact("Self-play games", integer(job.games)),
        fact("Optimizer steps", integer(updates)),
        fact("Training time", shortTime(seconds) || "—"),
      ];
  if (!retest && job.device) rows.push(fact("Compute", computeLabel(job)));
  if (!retest && seconds > 0 && job.games > 0)
    rows.push(fact("Games / minute", fmt((job.games * 60) / seconds, 1)));
  $("trainingFacts").hidden = beforeTraining(job) || Boolean(job.unreadable);
  $("trainingFacts").replaceChildren(...rows);
  const onPick = (selection) => {
    const probe = $("lossProbe");
    if (probe.dataset.zoom && probe.dataset.zoom !== selection?.tier) delete probe.dataset.zoom;
    delete probe.dataset.step;
    lossGraph(job, selection);
  };
  lossGraph(job, showChecks(job, { button, info, onPick }));
  $("firstMoves").hidden = !canInspectOpenings(job);
  showLearnerTime(job, { button, info, shortTime });
  $("ladder").hidden = !job.stages;
  $("showSettings").onclick = () => showDetails(job);
  if (job.stages) {
    const earliest = new Map();
    for (let i = 0; i < (job.sample || 0); i++) {
      const sample = job.samples?.[i];
      if (sample?.stage !== "Training" || !sample.tier) continue;
      const prior = earliest.get(sample.tier);
      // A stage can finish in the middle of a sampled game. Prefer the
      // first complete recording and retain a partial replay if it's all we have.
      if (!prior || (job.samples[prior - 1].done === false && sample.done !== false))
        earliest.set(sample.tier, i + 1);
    }
    const latest = checks.findLast((c) => c.short != null && c.long != null);
    // Keep keyboard focus while the worker is publishing new losses and moves.
    const caution =
      (active || job.stop_reason === "flat_values") &&
      job.stage === "Training" && latest && latest.tier === job.tier
        ? checkpointCaution(latest)
        : "";
    const stamp = JSON.stringify([
      job.id,
      job.status,
      evaluation,
      job.stages,
      job.value_repairs,
      latest,
      caution,
      [...earliest],
    ]);
    if ($("ladder").dataset.stamp === stamp) return;
    $("ladder").dataset.stamp = stamp;
    const ul = node("ol", "stages");
    for (const stage of job.stages) {
      const closed = done || evaluation;
      const status = stageStatus(job, stage);
      const item = node(
        "li",
        closed && stage.status === "running" ? "completed" : stage.status,
        stage.tier,
      );
      const replay = earliest.get(stage.tier);
      item.append(node("span", "", status));
      if (replay) {
        const action = button("Replay", null, "tierReplay");
        action.prepend(icon("play"));
        action.dataset.replay = "s" + replay;
        action.title = `Play the first ${stage.tier} self-play replay`;
        action.setAttribute("aria-label", action.title);
        item.append(action);
      }
      ul.append(item);
    }
    $("ladder").replaceChildren(node("h3", "", "Curriculum"), ul);
    for (const repair of job.value_repairs || []) {
      $("ladder").append(
        node(
          "p", "hint",
          `${repair.tier} · Iteration ${integer(repair.iteration)}. ` +
            (repair.guard_loss != null
              ? "The value layer stopped responding. Studio applied an extra learning signal."
              : "Studio adjusted the inactive value layer so it could learn again."),
        ),
      );
    }
    if (caution) {
      const sample = button(
        "",
        () => info(
          "Model check",
          caution,
          ...predictionDetails(latest.prediction_check, true, latest.reason === "flat_values"),
        ),
        "checkpointCaution",
      );
      sample.setAttribute("aria-haspopup", "dialog");
      sample.append(
        node("strong", "", `${latest.tier} · Model check`),
        node("span", "", predictionNote(latest.prediction_check)),
        icon("arrow"),
      );
      $("ladder").append(sample);
    }
  }
}
function renderStrength(report, id) {
  const el = $("strength"),
    base = report.baseline;
  if (!base) {
    el.replaceChildren(node("p", "hint", "Waiting for checkpoint scores."));
    return;
  }
  // Keep the focus, the inspected checkpoint and the open explanation across live updates.
  if (el.dataset.job !== id || !$("checkpointProbe")) {
    el.dataset.job = id;
    const plot = node("div", "checkpointPlot");
    const probe = node("input");
    probe.id = "checkpointProbe";
    probe.type = "range";
    probe.min = 0;
    probe.setAttribute("aria-label", "Inspect bot scores by checkpoint");
    const details = node("details");
    details.append(node("summary", "", "How to read the scores"), node("div"));
    plot.append(
      node("div", "chartTicks"),
      document.createElementNS("http://www.w3.org/2000/svg", "svg"),
      probe,
      node("div", "chartTimes"),
    );
    el.replaceChildren(
      node("h3", "", "Against the depth-5 bot"),
      node("div", "strengthOverview"),
      plot,
      node("div", "checkpointReading"),
      details,
    );
  }
  const finished = Number.isFinite(report.normalized_auc);
  let progress;
  if (report.pending) progress = "Training saves checkpoints. The bot tests them after the Bushnell games.";
  else if (report.outside_horizon)
    progress = "A checkpoint finished after the time limit. Its score is excluded from this comparison.";
  else if (finished)
    progress = `${countLabel(report.points.length, "checkpoint")} over ${budgetLabel(report.minutes)}. Wins score 1 and draws score ½.`;
  else if (report.total_games)
    progress = `${integer(report.evaluated_games)} of ${integer(report.total_games)} games · ${report.checked} of ${report.total} checkpoints scored.`;
  else
    progress = `Tested ${report.checked} of ${report.total} checkpoints. Scores update as each match finishes.`;
  const overview = el.querySelector(".strengthOverview");
  overview.replaceChildren(node("p", "hint", progress));
  // A longer custom budget keeps its full trace beyond the historical endpoint.
  const notes = (report.comparison_notes || []).map((note) =>
    report.minutes > base.minutes
      ? note.replace(
          "The chart shows only the overlapping minutes.",
          `The March trace ends at ${base.minutes} minutes.`,
        )
      : note,
  );
  if (notes.length) overview.append(node("p", "comparisonNote", "For context only. " + notes.join(" ")));
  else if (report.minutes !== base.minutes)
    overview.append(
      node("p", "comparisonNote", `The March run had a different time limit (${base.minutes} minutes).`),
    );

  const grid = node("table", "comparison");
  grid.setAttribute("aria-label", "Scores against the depth-5 bot");
  const header = grid.createTHead().insertRow();
  header.append(node("td"));
  for (const [label, key] of [
    ["This run", "measuredKey"],
    ["March 30", "historicalKey"],
  ]) {
    const th = node("th");
    th.scope = "col";
    th.append(node("small", key, label));
    header.append(th);
  }
  const body = grid.createTBody();
  for (const [key, label] of [
    ["final_expected_score", "Final score"],
    ["normalized_auc", "Normalized AUC"],
    ["final_match", "W / D / L"],
  ]) {
    const tally = key === "final_match";
    if (tally && !base[key] && !report[key]) continue;
    const row = body.insertRow();
    const th = node("th", "label", label);
    th.scope = "row";
    if (tally) {
      th.title = "Wins, draws and losses in the final match";
      th.setAttribute("aria-label", th.title);
    }
    row.append(th);
    for (const m of [report[key], base[key]])
      row
        .insertCell()
        .append(
          tally
            ? node("span", "tally", m ? `${m.wins} / ${m.draws} / ${m.losses}` : "—")
            : node("b", "", fmt(m, 4)),
        );
  }
  overview.append(grid);
  if (Number.isFinite(report.final_match?.standard_error))
    overview.append(
      node("p", "hint", `Final score standard error ${fmt(report.final_match.standard_error, 3)}.`),
    );
  drawCheckpoints(report, finished);

  const explanation = el.querySelector("details div");
  explanation.replaceChildren(
    node(
      "p",
      "hint",
      "The dot for each checkpoint shows the average result against the bot. A win counts as 1, a draw as ½ and a loss as 0. Use the arrow keys to inspect both runs in time order.",
    ),
    node(
      "p",
      "hint",
      `Normalized AUC averages the last measured score over elapsed time, including checkpoint comparisons. The March 30 run had a budget of ${base.minutes} minutes and played ${base.games} final games.`,
    ),
    node(
      "p",
      "hint",
      "These scores measure how well the model plays Four in a Row. The Bushnell index describes the games it played against itself.",
    ),
  );
  if (Number.isFinite(report.final_match?.standard_error))
    explanation.append(
      node(
        "p",
        "hint",
        "The standard error estimates variation between games in the final match. Training on a different seed adds uncertainty.",
      ),
    );
}

function drawCheckpoints({ minutes: horizon, points, baseline: base }, finished) {
  const probe = $("checkpointProbe"),
    chart = probe.parentElement;
  const plot = chart.querySelector("svg"),
    reading = chart.nextElementSibling;
  const series = [];
  plot.replaceChildren();
  plot.setAttribute("viewBox", "0 0 300 128");
  plot.setAttribute("preserveAspectRatio", "none");
  plot.setAttribute("role", "img");
  plot.setAttribute(
    "aria-label",
    "Expected score by elapsed time. The gray line is the March 30 run. Orange marks show this run.",
  );
  const x = (t) => (300 * t) / horizon,
    y = (score) => 121 - 114 * score;
  const ticks = [1, 0.75, 0.5, 0.25, 0];
  const unit = (t) => (horizon < 1.0 ? `${Number((t * 60).toFixed(2))}s` : `${Number(t.toFixed(2))} min`);
  chart.querySelector(".chartTicks").replaceChildren(...ticks.map((n) => node("span", "", fmt(n, 2))));
  chart
    .querySelector(".chartTimes")
    .replaceChildren(...[0, horizon / 2, horizon].map((t) => node("span", "", unit(t))));
  for (const n of ticks)
    svgPart(plot, "line", {
      x1: 0,
      x2: 300,
      y1: y(n),
      y2: y(n),
      stroke: "#c3c0b3",
      "stroke-dasharray": "2 3",
    });

  const elapsed = (p) => p.wall_elapsed_minutes ?? p.target_wall_minutes;
  function trace(rows, ink, minutes, complete, name) {
    if (!rows?.length) return;
    const dots = rows.map((row) => ({
      row,
      name,
      ink,
      t: elapsed(row),
      x: x(elapsed(row)),
      y: y(row.reference_score),
    }));
    // A partial series has no implied score between checkpoints.
    if (complete) {
      const shape =
        `M${dots[0].x} ${dots[0].y}` +
        dots
          .slice(1)
          .map((p) => `H${p.x}V${p.y}`)
          .join("") +
        `H${x(minutes)}`;
      svgPart(plot, "path", {
        d: shape,
        fill: "none",
        stroke: ink,
        "stroke-width": 1.6,
        "stroke-linejoin": "round",
      });
    }
    for (const dot of dots) {
      const marker = svgPart(plot, "circle", { cx: dot.x, cy: dot.y, r: complete ? 2.45 : 3.3, fill: ink });
      dot.key = `${name} / ${dot.t} / ${dot.row.iteration}`;
      dot.context = [
        dot.row.stage_tier,
        Number.isFinite(dot.row.iteration) && `Iteration ${integer(dot.row.iteration)}`,
        dot.row.games && countLabel(dot.row.games, "game"),
      ]
        .filter(Boolean)
        .join(" · ");
      dot.label = `${name} · ${unit(dot.t)} · ${fmt(dot.row.reference_score, 4)} · ${dot.context}`;
      svgPart(marker, "title", {}).textContent = dot.label;
      series.push(dot);
    }
  }
  trace(
    base.points?.filter((p) => elapsed(p) <= horizon),
    "#77776e",
    Math.min(horizon, base.minutes),
    true,
    "March 30",
  );
  trace(points, "#e74417", horizon, finished, "This run");
  probe.hidden = reading.hidden = !series.length;
  if (!series.length) return;
  const latest = series.at(-1);
  series.sort((a, b) => a.t - b.t);
  probe.max = series.length - 1;
  const guide = svgPart(plot, "line", { y1: 0, y2: 128, stroke: "#24241d", "stroke-width": 1 });
  const ring = svgPart(plot, "ellipse", {
    rx: 5.3,
    ry: 5.3,
    stroke: "#24241d",
    "stroke-width": 1.4,
    fill: "none",
  });
  function show(index, inspecting = true) {
    const dot = series[index];
    probe.value = index;
    probe.dataset.key = inspecting ? dot.key : "";
    probe.setAttribute("aria-valuetext", dot.label);
    guide.setAttribute("visibility", inspecting ? "visible" : "hidden");
    guide.setAttribute("x1", dot.x);
    guide.setAttribute("x2", dot.x);
    ring.setAttribute("cx", dot.x);
    ring.setAttribute("cy", dot.y);
    reading.style.setProperty("--trace", dot.ink);
    reading.replaceChildren(
      node("strong", "", `${dot.name} · ${unit(dot.t)}`),
      node("b", "", fmt(dot.row.reference_score, 4)),
      node("span", "", dot.context),
    );
  }
  const reset = () => show(series.indexOf(latest), false);
  bindProbe(probe, {
    show,
    reset,
    nearest(event, rect) {
      let best = 0,
        distance = Infinity;
      series.forEach((point, i) => {
        const d = Math.hypot(
          event.clientX - rect.left - (point.x * rect.width) / 300,
          event.clientY - rect.top - (point.y * rect.height) / 128,
        );
        if (d <= distance) {
          distance = d;
          best = i;
        }
      });
      return best;
    },
  });
  const retained = series.findIndex((point) => point.key === probe.dataset.key);
  if (retained >= 0) show(retained);
  else reset();
}
export function tab(which) {
  for (const name of ["training", "results", "strength"]) {
    $(name).hidden = which !== name;
    $(name + "Tab").setAttribute("aria-pressed", String(name === which));
  }
}

export function renderHeader(job, viewer, prepareTraining) {
  if (viewer && !viewer.focusReading) bindFocusRun(viewer);
  viewer?.focusReading?.(job);
  $("title").textContent = job.title;
  offerLesson(job, viewer, info);
  $("title").dataset.length = job.title.length > 35 ? "long" : job.title.length > 16 ? "medium" : "short";
  $("experiment").dataset.phase = job.status;
  document.title = job.title + " · Selfplay Studio";
  $("state").className = job.id === "demo" ? "example" : job.status;
  $("state").replaceChildren(
    node("i", "dot" + (running(job) || job.scoring?.active ? " live" : "")),
    stateLabel(job),
  );
  const building = beforeTraining(job);
  $("planName").textContent = building ? "" : job.id === "demo" ? plans[job.profile] : runPlan(job);
  const start = job.train_started || job.created;
  $("elapsed").textContent =
    start && job.status !== "ready" ? shortTime((job.ended || Date.now() / 1000) - start) : "";
  $("viewDesign").hidden = job.unreadable && !job.artifacts?.includes("design.md");
  $("showSettings").hidden = building || Boolean(job.unreadable);
  $("download").hidden = job.unreadable && !job.artifacts?.length;
  $("stop").hidden = job.unreadable || !running(job) || (job.stopping && !job.can_force_stop);
  $("stop").textContent = job.stopping ? "Force stop" : "Stop run";
  $("resume").hidden = !job.can_resume;
  $("resume").disabled = Boolean(job.resumeBlocked);
  $("stageTrack").hidden = !running(job) || job.unreadable || Boolean(job.retest_of);
  if (!$("stageTrack").hidden) {
    const track = building && job.pause_after_build ? ["Implementation", "Validation", "Playtest"] : stages;
    const at = track.indexOf(job.stage);
    $("stageTrack").replaceChildren(
      ...track.map((s, i) => node("li", i < at ? "past" : i === at ? "current" : "", s)),
    );
  }
  $("awaitingRuling").hidden = job.status !== "needs_input";
  if (job.status === "needs_input") $("awaitingRuling").querySelector("p").textContent = job.detail;
  $("runError").hidden = job.status !== "failed" && job.status !== "stopped";
  $("legacyRules").hidden = !(
    job.metrics &&
    job.game === "go9x9" &&
    !job.method &&
    !job.artifacts?.includes("evaluations.json")
  );
  $("editFailed").hidden =
    job.retest_of ||
    job.can_resume ||
    job.unreadable ||
    !plans[job.profile] ||
    !job.artifacts?.includes("design.md");
  $("failureDetail").replaceChildren(node("strong", "", job.detail));
  if (job.detail?.includes("usage limit")) {
    const a = node("a", "", "Manage usage ↗");
    a.href = "https://chatgpt.com/settings/usage";
    a.target = "_blank";
    a.rel = "noreferrer";
    $("failureDetail").append(a);
  }
  if (job.can_resume)
    $("failureDetail").append(
      job.resumeBlocked
        ? "Another run is active. Resume here when it finishes."
        : "Resume from the last local checkpoint. The saved rules will be reused.",
    );
  $("resultsTab").hidden = !job.metrics;
  $("strengthTab").hidden = !job.strength;
  $("strengthTab").textContent = job.scoring
    ? `Strength · ${job.scoring.checked}/${job.scoring.total}`
    : "Strength";
  if (job.strength) renderStrength(job.strength, job.id);
  $("strengthTab").onclick = () => tab("strength");
  $("trainingTab").textContent = job.unreadable
    ? "Recovery"
    : building
      ? "Game build"
      : running(job)
        ? "Run progress"
        : job.retest_of || job.retest
          ? "Evaluation"
          : "Training";
  $("resultsTab").onclick = () => tab("results");
  $("trainingTab").onclick = () => tab("training");
  if (job.metrics) renderResults(job.metrics, viewer, prepareTraining, job);
  if (job.status !== "needs_input" && job.status !== "ready") renderTraining(job);
}

function extent(max, count) {
  const approx = (max || 1) / count;
  const scale = 10 ** Math.floor(Math.log10(approx));
  const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((i) => scale * i >= approx) * scale;
  return step * count;
}

function tick(n) {
  return n >= 1000 ? fmt(n / 1000, 1) + "k" : n && n < 0.01 ? n.toPrecision(2) : String(+n.toFixed(3));
}

// Keep one keyboard stop and native game picker, even for thousands of points.
// The expanded table has no report column. During training keep a small
// trace here. Its ticks coincide with the loss chart's tiers.
function focusTrace(job) {
  const ranges = job.loss_curve?.length > 1 ? job.loss_curve : null;
  const values = ranges ? ranges.map((r) => r[2]) : job.losses;
  if (!values || values.length < 2 || !values.every(Number.isFinite)) return;
  const steps = ranges ? ranges.map((r) => r[1]) : job.loss_steps;
  const timeline = steps?.length === values.length && steps.at(-1) > 0;
  const end = timeline ? steps.at(-1) : values.length - 1;
  const min = Math.min(...values),
    max = Math.max(...values);
  const probe = $("lossProbe");
  const position =
    probe.dataset.job === job.id && probe.dataset.axis === "steps" ? byStep : lossClock(job) || byStep;
  const x = (n) => 3 + (76 * position(n)) / position(end);
  const y = (v) => (max === min ? 11 : 19 - (16 * (v - min)) / (max - min));
  const points = values.map((v, i) => [x(timeline ? steps[i] : i), y(v)]);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 82 22");
  svg.setAttribute("class", "focusTrace");
  svg.setAttribute("aria-hidden", "true");
  svgPart(svg, "polyline", {
    points: points.join(" "),
    stroke: "currentColor",
    "stroke-width": 1.4,
    fill: "none",
  });
  if (timeline)
    for (const { after_step } of job.scales || []) {
      if (after_step > 0 && after_step <= end)
        svgPart(svg, "path", {
          d: "M" + x(after_step) + " 0v22",
          stroke: "var(--red)",
          "stroke-dasharray": "2 1",
        });
    }
  svgPart(svg, "circle", { cx: x(end), cy: points.at(-1)[1], r: 2.6, fill: "var(--red)" });
  return svg;
}

function bindFocusRun(viewer) {
  const button = $("focusRun");
  const state = button.querySelector(".focusState");
  const reading = button.querySelector(".focusReading");
  const updates = node("span", "visuallyHidden");
  updates.setAttribute("role", "status");
  $("viewer").append(updates);
  button.onclick = () => {
    viewer.focusMode(false);
    const pane = viewer.job.metrics ? "results" : "training";
    tab(pane);
    $("sheet").scrollTop = 0;
    $(pane + "Tab").focus({ preventScroll: true });
    if (matchMedia("(max-width: 860px)").matches) $("sheet").scrollIntoView({ block: "start" });
  };
  viewer.focusReading = (job) => {
    if (!job || !document.body.classList.contains("focus")) return;
    const finished = !!job.metrics;
    const live = running(job);
    const training = live && job.stage === "Training" && !job.controller && !job.stopping;
    const evaluating = live && job.stage === "Evaluation";
    const previous = button.dataset.phase;
    button.dataset.phase = finished ? "complete" : live ? "live" : "closed";
    const stateName = finished
      ? "Results"
      : training && job.tier
        ? "Training · " + job.tier
        : job.controller && live
          ? "Scale check"
          : stateLabel(job);
    const label = finished
      ? Number.isFinite(job.metrics.bushnell_index)
        ? "Bushnell " + scoreText(job.metrics.bushnell_index)
        : countLabel(job.metrics.games, "game")
      : evaluating
        ? integer(job.mastery_progress?.completed ?? job.evaluated) + " / " + integer(job.evaluation_games) + " games"
        : live && job.controller
          ? integer(job.controller.progress?.completed_games || 0) +
            " / " +
            integer(job.recipe.lag_games) +
            " games"
          : training && Number.isFinite(job.games)
            ? countLabel(job.games, "game")
            : "Run details";
    if (state.textContent !== stateName) {
      state.replaceChildren(finished ? icon("check") : node("i", "dot" + (live ? " live" : "")), stateName);
    }
    const loss = training ? focusTrace(job) : null;
    reading.replaceChildren(...(loss ? [loss] : []), label);
    const detail = loss ? ". Latest loss " + fmt(job.losses.at(-1)) : "";
    button.title = (finished ? "Open results" : "Open run progress") + detail;
    button.setAttribute("aria-label", button.title + ". " + stateName + ". " + label);
    if (previous === "live" && !live) {
      updates.textContent = finished
        ? "Results ready. " + label + ". Open Results above the board."
        : stateName + ". Open run details above the board.";
    } else if (live) updates.textContent = "";
  };
}

export function bindAnalysis(viewer) {
  $("firstMoves").onclick = () => inspectOpenings(viewer, { button, info });
  $("ladder").onclick = async (event) => {
    const key = event.target.closest("button[data-replay]")?.dataset.replay;
    if (!key || viewer.loading === key) return;
    const job = viewer.job.id;
    viewer.follow = false;
    viewer.followState();
    await viewer.load(key, false);
    if (viewer.job.id !== job || viewer.last !== key || viewer.loading || viewer.follow) return;
    viewer.jump(0);
    viewer.toggle();
    if (matchMedia("(max-width: 860px)").matches) $("viewer").scrollIntoView({ block: "start" });
    if (event.detail === 0) $("play").focus({ preventScroll: true });
  };
  const scatter = $("scatter");
  const surface = node("canvas");
  const tension = node("b", "axisReading"),
    volume = node("b", "axisReading");
  scatter.previousElementSibling.firstElementChild.append(tension);
  scatter.nextElementSibling.append(volume);
  scatter.append(surface);
  const note = node("div", "overlapNote");
  const shared = node("span"),
    hint = node("span");
  note.append(shared, hint);
  $("distribution").append(note);
  const byGame = new Map();
  let rows = [],
    available = [],
    metrics,
    xMax = 1,
    ticks = [],
    current = null,
    hover = null,
    groups = [],
    largest;
  function gameLabel(row) {
    return `Game ${String(row.game).padStart(rows.length > 99 ? 3 : 2, "0")} · ${countLabel(row.turns, "turn")}`;
  }
  function coordinate(n) {
    return n && Math.abs(n) < 0.01 ? n.toPrecision(2) : fmt(n, 2);
  }
  function overlap({ row, group }) {
    const { replays, count } = group;
    if (replays.length !== count)
      return `${countLabel(count, "game")} · ${integer(replays.length)} playable`;
    return `${integer(replays.indexOf(row.game) + 1)} of ${integer(count)} games here`;
  }
  function plot() {
    if (!rows.length || surface.clientWidth < 1) return;
    const w = surface.clientWidth,
      h = surface.clientHeight,
      scale = Math.max(2, devicePixelRatio);
    const ctx = surface.getContext("2d");
    surface.width = w * scale;
    surface.height = h * scale;
    ctx.scale(scale, scale);
    ctx.font = "500 11px Plex, monospace";
    const labels = ticks.map((n) => (n < 0 ? "−" + tick(-n) : tick(n)));
    const pad = largest ? 12 : 9;
    const left = Math.ceil(Math.max(...labels.map((s) => ctx.measureText(s).width))) + pad,
      right = w - Math.max(pad + 1, Math.ceil(ctx.measureText(tick(xMax)).width / 2) + 1),
      top = pad,
      foot = h - pad - 13;
    const X = (x) => left + ((right - left) * x) / xMax,
      Y = (y) => foot - ((foot - top) * (y - ticks[0])) / (ticks.at(-1) - ticks[0]);
    ctx.fillStyle = "#62635b";
    function line(x1, y1, x2, y2, stroke, dash = []) {
      ctx.beginPath();
      ctx.setLineDash(dash);
      ctx.strokeStyle = stroke;
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.lineWidth = 0.85;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ticks.forEach((n, i) => {
      const y = Y(n);
      ctx.fillText(labels[i], left - pad, y);
      line(left, y, right, y, n === 0 ? "#a09f95" : "#cac9bd", n ? [2, 3] : []);
    });
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i < 6; i++) {
      const n = (xMax * i) / 5,
        x = X(n);
      ctx.fillText(tick(n), x, foot + pad + 1);
      line(x, foot, x, top, i === 0 ? "#a09f95" : "#cac9bd", i ? [2, 3] : []);
    }
    const a = X(metrics.Mean_Effective_Decision_Volume),
      b = Y(metrics.Mean_Tension);
    line(a, top, a, foot, "#e1451985", [4, 3]);
    line(left, b, right, b, "#e1451985", [4, 3]);
    ctx.setLineDash([]);
    const r = rows.length > 1000 ? 1.65 : rows.length > 100 ? 2.45 : 3.35;
    for (const group of groups) {
      group.x = X(group.volume);
      group.y = Y(group.tension);
      const { x, y } = group;
      const repeated = group.count > 1;
      const ink = group.replays.length ? "#292a23" : "#b4b1a7";
      ctx.fillStyle =
        repeated || !group.replays.length
          ? ink
          : rows.length > 90
            ? "rgba(45,45,38,.44)"
            : "rgba(38,39,33,.79)";
      const radius = Math.min(5, r + Math.log2(group.count) * 0.45);
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
      if (repeated) {
        ctx.beginPath();
        ctx.arc(x, y, radius + 1.9, 0, Math.PI * 2);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
    ctx.fillStyle = "#fe4718";
    ctx.strokeStyle = "#f8f6ec";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(a, b, 5.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    const selection = byGame.get(hover ?? current);
    const grouped = selection?.group.count > 1;
    if (largest) {
      const total = countLabel(largest.count, "game");
      shared.textContent = grouped
        ? overlap(selection)
        : largest.volume === 0 && largest.tension === 0
          ? `${total} at (0, 0)`
          : `Largest group · ${total}`;
      const keyboard = surface.matches(":focus-visible");
      hint.textContent = "";
      if (grouped && selection.group.replays.length > 1)
        hint.textContent = keyboard ? "Enter to cycle" : "Select again to cycle";
      if (!grouped && largest.replays.length > 1)
        hint.textContent = keyboard ? "Arrows to move" : "Select a group to cycle";
    }
    if (selection) {
      const {
        row,
        group: { x, y },
      } = selection;
      if (hover || surface.matches(":focus-visible")) {
        line(left, y, x, y, "#25261c77", [1, 3]);
        line(x, y, x, foot, "#25261c77", [1, 3]);
        ctx.setLineDash([]);
      }
      // A light keyline keeps the selected game legible in a dense cluster.
      ctx.beginPath();
      ctx.arc(x, y, grouped ? 9.7 : 7, 0, Math.PI * 2);
      ctx.strokeStyle = "#f8f6ec";
      ctx.lineWidth = 4;
      ctx.stroke();
      ctx.strokeStyle = "#1a1b17";
      ctx.lineWidth = 1.8;
      ctx.stroke();
      $("hoverGame").textContent = gameLabel(row);
      tension.textContent = coordinate(row.tension);
      volume.textContent = coordinate(row.volume);
    } else {
      $("hoverGame").textContent = available.length ? "Choose a game" : "";
      tension.textContent = volume.textContent = "";
    }
  }
  viewer.onPlot = (points, m) => {
    rows = points;
    available = rows.filter((row) => row.available);
    metrics = m;
    if (m) showDecisive(m, points, viewer);
    hover = current = null;
    $("distribution").hidden = !points.length;
    byGame.clear();
    groups = [];
    largest = null;
    if (!rows.length) return;
    // Group exact coordinates, never rounded labels or neighbouring pixels.
    const distinct = new Map();
    for (const row of rows) {
      const { volume, tension } = row;
      const key = `${volume}/${tension}`;
      if (!distinct.has(key)) distinct.set(key, { volume, tension, count: 0, replays: [] });
      const group = distinct.get(key);
      group.count++;
      if (row.available) group.replays.push(row.game);
      byGame.set(row.game, { row, group });
      if (group.count > (largest?.count ?? 1)) largest = group;
    }
    groups = [...distinct.values()];
    note.hidden = !largest;
    xMax = extent(Math.max(...rows.map((p) => p.volume)), 5);
    // Zero is a grid line even with all-negative or all-zero tension.
    const ys = rows.map((p) => p.tension);
    const lo = Math.min(0, ...ys),
      hi = Math.max(0, ...ys);
    const step = extent(hi - lo, 4) / 4;
    const first = Math.floor(lo / step),
      last = hi === lo ? 4 : Math.ceil(hi / step);
    ticks = Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step);
    surface.tabIndex = available.length ? 0 : -1;
    surface.setAttribute("role", available.length ? "slider" : "img");
    surface.setAttribute(
      "aria-label",
      available.length
        ? "Evaluation game. Use arrow keys to replay." +
            (largest ? " Enter cycles games at the same point." : "")
        : "Tension and decision volume for each game",
    );
    if (available.length) {
      surface.setAttribute("aria-valuemin", available[0].game);
      surface.setAttribute("aria-valuemax", available.at(-1).game);
      surface.setAttribute("aria-valuenow", available[0].game);
      surface.setAttribute("aria-valuetext", "Choose a game");
    } else {
      for (const attr of ["aria-valuemin", "aria-valuemax", "aria-valuenow", "aria-valuetext"])
        surface.removeAttribute(attr);
    }
    plot();
  };
  viewer.onSelect = (n) => {
    current = n;
    hover = null;
    if (available.length) {
      const selected = byGame.get(n);
      const row = selected?.row ?? available[0];
      surface.setAttribute("aria-valuenow", row.game);
      surface.setAttribute(
        "aria-valuetext",
        selected
          ? `${gameLabel(row)} · Tension ${coordinate(row.tension)} · Decision volume ${coordinate(row.volume)}` +
              (selected.group.count > 1 ? " · " + overlap(selected) : "")
          : "Choose a game",
      );
    }
    plot();
  };
  const nearest = (event) => {
    const rect = surface.getBoundingClientRect();
    let closest = null,
      d = event.pointerType === "touch" ? 32 : 19;
    for (const group of groups) {
      const { x, y, replays } = group;
      const dist = Math.hypot(event.clientX - rect.left - x, event.clientY - rect.top - y);
      if (dist < d && replays.length) {
        d = dist;
        closest = group;
      }
    }
    return closest;
  };
  function nextIn({ replays }) {
    return replays[(replays.indexOf(current) + 1) % replays.length];
  }
  surface.onpointermove = (e) => {
    const group = nearest(e);
    const n = group === byGame.get(current)?.group ? current : (group?.replays[0] ?? null);
    surface.style.cursor = n ? "pointer" : "crosshair";
    if (n !== hover) {
      hover = n;
      plot();
    }
  };
  surface.onpointerleave = () => {
    hover = null;
    plot();
  };
  surface.onclick = (e) => {
    const group = nearest(e);
    if (!group) return;
    viewer.select("g" + nextIn(group));
    if (matchMedia("(max-width: 860px)").matches) $("viewer").scrollIntoView({ block: "start" });
  };
  surface.onfocus = surface.onblur = plot;
  surface.onkeydown = (e) => {
    if (!available.length || e.altKey || e.ctrlKey || e.metaKey) return;
    const group = byGame.get(current)?.group;
    if (e.key === "Enter" && group?.replays.length > 1) {
      e.preventDefault();
      e.stopPropagation();
      viewer.select("g" + nextIn(group));
      return;
    }
    const count = available.length;
    const i = available.findIndex((r) => r.game === current);
    const next = {
      ArrowRight: (i + 1) % count,
      ArrowUp: (i + 1) % count,
      ArrowLeft: (Math.max(0, i) + count - 1) % count,
      ArrowDown: (Math.max(0, i) + count - 1) % count,
      Home: 0,
      End: count - 1,
      PageUp: Math.min(i + 10, count - 1),
      PageDown: Math.max(i - 10, 0),
    }[e.key];
    if (!Number.isInteger(next)) return;
    e.preventDefault();
    e.stopPropagation();
    viewer.select("g" + available[next].game);
  };
  new ResizeObserver(plot).observe(surface);
  document.fonts.ready.then(plot);
  $("highlights").onclick = () => showHighlights(viewer, info);
  viewer.inspectMove = (_f, selected, playing) => inspectSearch(viewer, info, selected, playing);
}
