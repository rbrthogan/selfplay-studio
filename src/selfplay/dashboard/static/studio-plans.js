import { storageHint } from "./studio-tiers.js";

export function firstCheckHint(plan) {
  const first = Object.entries(plan?.tiers || {})[0];
  if (!first || !Number.isFinite(first[1]?.estimated_games)) return "";
  const [tier, row] = first;
  const games = row.preview_estimate ?? row.estimated_games;
  return `Expect the first ${tier} check after about ${games.toLocaleString("en-US")} self-play games. Studio estimates time once training starts.`;
}

// Only an explicit change replaces a checked build's saved budget. In particular,
// opening it must preserve custom tier limits and evaluation counts from the API.
export function planPicker(select, warning, request) {
  let choices,
    storage,
    revision = 0;
  function current() {
    return choices?.[select.selectedIndex];
  }
  function draw() {
    const plan = current()?.plan;
    const hint = plan && storageHint(storage, plan.profile, plan.max_tier);
    warning.hidden = !hint?.warning;
    warning.textContent = hint?.warning ? hint.text : "";
  }
  function reset(saved, savedLabel) {
    choices = [];
    function add(value, label, action, plan, body = plan) {
      const evaluations = plan.evaluation_games || (plan.profile === "preview" ? 32 : 500);
      const time =
        plan.profile === "preview"
          ? "120 training games"
          : plan.max_minutes
            ? "Allow extra time for evaluation"
            : "No time limit. Training can take hours or days";
      choices.push({ value, label, action, plan, body, detail: `${time} · ${evaluations} evaluation games` });
    }
    if (saved) {
      const preview = saved.profile === "preview";
      add("saved", savedLabel, preview ? "Start preview" : "Start training", saved, {});
      if (!preview) add("preview", "Preview", "Start preview", { profile: "preview" });
    }
    for (const minutes of [15, 30, 60, 120]) {
      if (saved?.profile === "extended" && !saved.custom_budget && saved.max_minutes === minutes) continue;
      const unit = minutes < 60 ? "minute" : "hour";
      const n = minutes < 60 ? minutes : minutes / 60;
      add(String(minutes), `${n} ${unit}${n === 1 ? "" : "s"}`, `Start ${n}-${unit} run`, {
        profile: "extended",
        max_minutes: minutes,
      });
    }
    if (saved?.profile !== "curriculum" || saved.custom_budget)
      add("curriculum", "Full curriculum · until progress stalls", "Start full curriculum", {
        profile: "curriculum",
      });
    select.replaceChildren(...choices.map(({ label, value }) => new Option(label, value)));
    select.value = saved ? "saved" : "120";
    storage = undefined;
    draw();
    const id = ++revision;
    request("/storage")
      .then((report) => {
        if (id !== revision) return;
        storage = report;
        draw();
      })
      .catch(() => {});
  }
  select.addEventListener("change", draw);
  return { current, reset };
}

export function bindLongTraining({
  $,
  request,
  show,
  choose,
  alertText,
  deviceOptions,
  deviceName,
  resolveDevice,
  read,
}) {
  const box = $("longTraining"),
    start = $("longStart");
  const select = $("longPlan"),
    device = $("longDevice"),
    search = $("longSearch");
  const picker = planPicker(select, $("longSpace"), request);
  let source,
    sending = false,
    busy = false;

  function update() {
    const target = search.value === "same" ? device.value : search.value;
    const valid = resolveDevice(device.value) && resolveDevice(target);
    const training = deviceName(device.value);
    const inference = deviceName(target);
    $("longCompute").textContent =
      (training === inference ? training : training + " · Search on " + inference) + " · Local training";
    if (!valid) $("longDevices").open = true;
    const choice = picker.current();
    const forecast = source?.run.engine?.check_plan || source?.run.metrics?.engine?.check_plan;
    const hint = choice.plan.profile === "curriculum" && firstCheckHint(forecast);
    $("longBudget").textContent = [choice.detail + ".", hint, "You can stop and resume from a checkpoint."]
      .filter(Boolean)
      .join(" ");
    start.disabled = sending || busy || !valid;
    start.textContent = sending ? "Starting…" : busy ? "Another run is active" : choice.action;
    select.disabled = device.disabled = search.disabled = sending;
    for (const close of box.querySelectorAll(".dismiss")) close.disabled = sending;
  }

  box.oncancel = (event) => {
    if (sending) event.preventDefault();
  };
  $("longForm").onchange = () => {
    alertText("longError");
    update();
  };
  $("longForm").onsubmit = async (event) => {
    event.preventDefault();
    if (sending || !source || start.disabled) return;
    sending = true;
    update();
    alertText("longError");
    const { run, file } = source;
    const ref = run.metrics.reference?.reference_run;
    try {
      const row = await request("", {
        ...picker.current().body,
        compare_with: run.id,
        seed: run.training_seed ?? run.seed ?? run.metrics.seed ?? 7,
        reference_id: /^[0-9a-f]{32}$/.test(ref) ? ref : undefined,
        device: device.value,
        search_device: search.value,
        markdown: await read(run.id, file),
      });
      box.close();
      choose(row.id);
    } catch (e) {
      alertText(box.open ? "longError" : "notice", e.message);
    } finally {
      sending = false;
      update();
    }
  };

  return (run, file, preferences, occupied) => {
    busy = occupied;
    if (box.open) update();
    $("previewNext").hidden = !file;
    if (!file) return;
    $("previewWork").textContent = [
      run.games != null && run.games.toLocaleString() + " self-play games",
      run.training_steps != null && run.training_steps.toLocaleString() + " updates",
    ]
      .filter(Boolean)
      .join(" · ");
    $("trainLonger").onclick = () => {
      if (sending) return;
      source = { run, file };
      $("longGame").textContent = run.title;
      $("longDevices").open = false;
      deviceOptions(device, preferences?.device || run.requested_device || run.device || "auto");
      deviceOptions(
        search,
        preferences?.search_device || run.requested_search_device || run.search_device || "same",
      );
      picker.reset();
      alertText("longError");
      update();
      show(box);
      select.focus({ preventScroll: true });
    };
  };
}
