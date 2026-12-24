export function searchDetails(report) {
  const parts = [];
  if (typeof report.native_tree_available === "boolean") {
    parts.push(report.native_tree_available ? "Native tree search available" : "Python tree search");
    if (report.native_tree_available && typeof report.native_connect4_available === "boolean")
      parts.push(
        report.native_connect4_available
          ? "Native Four in a Row available"
          : "Python board encoding for Four in a Row",
      );
    if (typeof report.native_othello_available === "boolean")
      parts.push(report.native_othello_available ? "Native Othello available" : "Python Othello rules");
  }
  if (report.native_grid_available) parts.push("Native grid groups available");
  if (report.winograd_support === "available") parts.push("FP32 Winograd available for eligible models");
  if (report.winograd_support === "missing") parts.push("FP32 Winograd missing from this build");
  if (report.winograd_support === "runtime") parts.push("FP32 Winograd needs PyTorch 2.10.0");
  if (report.winograd_support === "disabled") parts.push("FP32 Winograd disabled");
  if (report.search_upload === "pinned") parts.push("Pinned GPU uploads");
  if (report.search_upload === "blocking") parts.push("Blocking GPU uploads (pinned memory unavailable)");
  if (report.search_upload === "unverified") parts.push("GPU upload mode unverified");
  return parts.join(" · ");
}

// The server supplies FP32 byte counts from the active tier configuration.
// This is a subtotal. Live tensors, workspaces and device overhead vary by backend.
export function coreBytes(spec, rows, columns, shared) {
  return (
    spec.learner_fixed_bytes +
    rows * columns * spec.learner_bytes_per_cell +
    (shared ? spec.search_copy_bytes : 0)
  );
}

export function formatMemory(bytes) {
  const mib = bytes / 2 ** 20;
  if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GiB`;
  if (mib < 0.1) return `${Math.round(mib * 1024)} KiB`;
  return `${mib.toFixed(mib < 10 ? 1 : 0)} MiB`;
}

export function exampleShape(board, builtin, draft, examples = {}) {
  const size = { canopy: [3, 3], gobblet: [4, 4], connect4: [6, 7], tictactoe: [3, 3], othello: [8, 8], go9x9: [9, 9] };
  if (draft != null) {
    if (
      ["orrery", "orrery-ii", "orrery-offline", "orrery-ii-offline"].some((key) => draft === examples[key])
    )
      return [3, 12];
    if (draft === examples["lanterns-offline"]) return [5, 5];
    if (draft === examples["four-in-a-row"]) return [6, 7];
    return size[builtin] || [9, 9];
  }
  const h = board?.length;
  const w = board?.[0]?.length;
  if (h && w && h <= 19 && w <= 19 && board.every((row) => row.length === w)) return [h, w];
  return [9, 9];
}

export function bindTierGuide($, node, resolveDevice) {
  const guide = $("modelGuide");
  const max = $("maxTier");
  const rows = $("guideRows");
  const cols = $("guideCols");
  const table = $("sizeBars");
  const buttons = new Map();
  let specs;
  let tiers;

  for (const select of [rows, cols]) {
    for (let n = 1; n <= 19; n++) select.add(new Option(String(n), String(n)));
    select.onchange = draw;
  }
  max.onchange = draw;

  function addTier(tier) {
    const button = node("button");
    button.type = "button";
    const memory = node("span", "sizeAmount");
    const sims = node("span");
    const batch = node("span");
    button.append(node("strong", "", tier), sims, batch, memory);
    button.onclick = () => {
      max.value = tier === max.value ? "" : tier;
      max.dispatchEvent(new Event("change", { bubbles: true }));
    };
    buttons.set(tier, { button, memory, sims, batch });
    table.append(button);
  }

  function draw() {
    if (guide.hidden) return;
    const train = resolveDevice($("device").value);
    const search = $("searchDevice").value === "same" ? train : resolveDevice($("searchDevice").value);
    const shared = !!train && train.id === search?.id;
    const bytes = tiers.map((tier) => coreBytes(specs[tier], +rows.value, +cols.value, shared));
    const largest = Math.max(...bytes);
    $("sizeTitle").textContent = shared ? "Core memory" : "Training";
    for (const [i, tier] of tiers.entries()) {
      if (!buttons.has(tier)) addTier(tier);
      const { button, memory, sims, batch } = buttons.get(tier);
      const spec = specs[tier];
      sims.textContent = spec.simulations;
      batch.textContent = spec.batch_size;
      memory.textContent = formatMemory(bytes[i]);
      memory.style.setProperty("--amount", `${(100 * bytes[i]) / largest}%`);
      button.setAttribute("aria-pressed", String(tier === max.value));
      button.setAttribute(
        "aria-label",
        `${tier} maximum, ${spec.simulations} simulations per move, batch of ${spec.batch_size}, ${memory.textContent} ${shared ? "core" : "training"} estimate`,
      );
    }
    const selected = specs[max.value];
    const searchNote = shared ? "Includes one copy of the search weights." : "Search weights are separate.";
    $("sizeDetail").textContent = selected
      ? `${max.value} · ${selected.residual_blocks} residual blocks · ${selected.channels} channels` +
        (shared ? "" : ` · ${formatMemory(selected.search_copy_bytes)} search weights`)
      : $("settingsPlan").value === "extended"
        ? "Studio chooses up to three tiers after testing the game."
        : "The default plan can grow to XLarge.";
    $("sizeExplanation").textContent =
      `FP32 estimate for residual blocks at full batch. ${searchNote} Peak use can be much higher with gradients, other layers and GPU workspaces.`;
  }

  return function refresh(system, shape) {
    if (shape) [rows.value, cols.value] = shape;
    tiers = system?.tiers;
    specs = system?.tier_specs;
    guide.hidden =
      $("settingsPlan").value === "preview" || !tiers?.length || !tiers.every((tier) => specs?.[tier]);
    draw();
  };
}

// The starting tier is unknown until Studio probes the game. With no benchmark
// cap, illustrate a Small → Medium → Large plan, never a guaranteed requirement.
export function storageHint(report, plan, maximum = "") {
  if (report === undefined) return null;
  const free = report?.free_mib;
  const known = Number.isSafeInteger(free) && free >= 0;
  const available = known
    ? (free ? formatMemory(free * 2 ** 20) : "Under 1 MiB") + " free on disk."
    : "Free disk space unavailable.";
  const reserve = report?.guard_mib;
  if (plan === "preview") {
    if (!known || !Number.isSafeInteger(reserve) || free >= reserve) return null;
    return { warning: true, text: available + " Make room for the model and saved games." };
  }
  const automatic = plan === "extended" && !maximum;
  const cap = maximum || (automatic ? "Large" : "XLarge");
  const sample = report?.estimates?.[plan]?.[cap];
  if (!sample || !Number.isSafeInteger(sample.bytes) || !Number.isSafeInteger(reserve))
    return { warning: false, text: available };
  const warning = known && free < reserve + sample.bytes / 2 ** 20;
  const size = formatMemory(sample.bytes);
  const scope = automatic ? "With a Large cap, " : "";
  const sampleText = scope + sample.tier + " checkpoints can use about " + size + ".";
  const advice = warning
    ? free <= reserve
      ? " Free up space before training."
      : " Choose a smaller model or free up space."
    : "";
  return {
    warning,
    text: available + " " + sampleText + advice,
    detail:
      "This disk estimate covers temporary model files. Allow extra room for replays and logs." +
      (automatic ? " Automatic sizing can go above Large." : "") +
      " Training can stop below " +
      reserve +
      " MiB free.",
  };
}

export function bindStorageGuide($, request, currentPlan) {
  let report;
  let revision = 0;
  function draw() {
    const plan = currentPlan();
    const settings = storageHint(report, $("settingsPlan").value, $("maxTier").value);
    const draft = storageHint(report, plan.profile, plan.max_tier);
    const info = $("diskGuide");
    info.hidden = !settings;
    info.className = settings?.warning ? "notice" : "hint";
    info.textContent = settings?.text || "";
    const detail = $("diskDetail");
    detail.textContent = settings?.detail || "";
    detail.hidden = !settings?.detail;
    const note = $("diskNote");
    note.hidden = !draft?.warning;
    note.textContent = draft?.warning ? draft.text : "";
  }
  async function refresh() {
    const id = ++revision;
    report = undefined;
    draw();
    const next = await request("/storage").catch(() => null);
    if (revision !== id) return;
    report = next;
    draw();
  }
  $("maxTier").addEventListener("change", draw);
  return { draw, refresh };
}
