import { $, node } from "./studio-board.js";
import { checkHistory } from "./studio-checks.js";

const parts = [
  [
    "Waiting for self-play",
    "The learner needed more game results before it could update the model. Self-play also runs during training.",
  ],
  ["Training", "The learner draws examples, predicts moves and values, then updates its weights."],
  ["Saving", "The learner prepares checkpoints and publishes policies for new games."],
  ["Other", "The rest of the iteration includes collecting games and updating the replay buffer."],
];

export function stageStatus(job, stage) {
  const closed = job.status === "completed" || job.stage === "Evaluation";
  const interrupted = job.status === "failed" || job.status === "stopped";
  if (stage.status === "completed") return "Completed";
  if (stage.status === "pending") return closed || interrupted ? "Not reached" : "Waiting";
  if (closed) return job.stop_reason === "final_plateau_confirmed" ? "Plateau confirmed" : "Time limit reached";
  if (job.status === "stopped" && job.stop_reason === "flat_values") return "Review model";
  if (interrupted) return job.status === "failed" ? "Interrupted" : "Stopped";
  // A timed run uses its remaining budget at the ceiling without another match.
  if (job.profile === "extended" && stage === job.stages.at(-1)) return "Training to time limit";
  const { checks, warmup } = checkHistory(job, stage.tier);
  if (checks.at(-1)?.reason === "flat_values") return "Plateau streak reset";
  if (checks.length < warmup) return `Warm-up ${checks.length} / ${warmup}`;
  if (warmup && checks.length === warmup) return "Warm-up complete";
  if (!checks.length && !stage.confirmations) return "No checks yet";
  return `${stage.confirmations || 0} / ${job.recipe.plateau_confirmations_required} in a row`;
}

export function learnerBreakdown(stage) {
  const { seconds, training, waiting, checkpoint, games, updates } = stage;
  if (
    ![seconds, training, waiting, checkpoint, games, updates].every((n) => Number.isFinite(n) && n >= 0) ||
    !seconds ||
    !updates ||
    seconds + 1e-8 < training + waiting + checkpoint
  )
    return null;
  const times = [waiting, training, checkpoint, Math.max(0, seconds - waiting - training - checkpoint)];
  return {
    ...stage,
    times,
    shares: times.map((t) => t / seconds),
    gameRate: games / seconds,
    stepRate: updates / seconds,
  };
}

export function searchBreakdown({ games, search_backends: counts }) {
  if (!counts || !Number.isSafeInteger(games) || games <= 0) return "";
  const parts = [];
  let remaining = games;
  for (const name of ["Metal Winograd FP32", "Metal hybrid FP32", "Metal FP16", "MPSGraph", "PyTorch"]) {
    const n = counts[name] ?? 0;
    if (!Number.isSafeInteger(n) || n < 0 || n > remaining) return "";
    if (n) parts.push(`${n.toLocaleString()} on ${name}`);
    remaining -= n;
  }
  if (!parts.length) return "";
  if (remaining) parts.push(`${remaining.toLocaleString()} unreported`);
  return "Self-play games finished · " + parts.join(" · ");
}

function percent(v) {
  if (v > 0 && v < 0.0005) return "<0.1%";
  if (v < 1 && v > 0.9995) return ">99.9%";
  return (v * 100).toFixed(1) + "%";
}

function rate(n) {
  if (n > 0 && n < 0.01) return "<0.01";
  return n.toFixed(n >= 10 ? 1 : 2);
}

function build(root, { button, info }) {
  const head = node("div", "reportHead");
  const help = button("?", () =>
    info(
      "Reading learner time",
      "Each row covers one model size. Select it to see the rates and percentages for that size. Choose a color below to compare the same activity across sizes.",
      "The clock runs during completed learner iterations. Startup, promotion matches, final evaluation and games that arrive after the last update are outside this view.",
      "Waiting for self-play counts only the time the learner waits for game results. The GPU can be busy playing those games. When self-play and weight updates overlap, that time counts as training.",
      "Checkpoint time includes publishing weights. Other covers the remaining work, including replay bookkeeping. All rates use the same iteration clock. Positions count new examples added to replay.",
      "When available, self-play counts show the search engine used at the end of each game. A game can switch engines partway through. The final evaluation chooses its own engine.",
    ),
  );
  help.setAttribute("aria-label", "How to read learner time");
  head.append(node("h3", "", "Learner time"), help);
  const rows = node("div", "paceRows");
  rows.setAttribute("role", "group");
  rows.setAttribute("aria-label", "Choose model size to inspect");
  const picks = node("div", "paceKeys");
  picks.setAttribute("role", "group");
  picks.setAttribute("aria-label", "Compare the same activity across model sizes");
  for (const [i, [name]] of parts.entries()) {
    const key = button("", null);
    key.append(node("i", "pace" + i), node("span", "", name), node("b"));
    key.setAttribute("aria-controls", "paceDetail");
    picks.append(key);
  }
  const note = node("p", "hint");
  note.id = "paceDetail";
  root.replaceChildren(head, rows, picks, note);
}

// Keep buttons mounted through live refreshes so keyboard focus and the
// selected activity survive a new iteration, including a change of scale.
export function showLearnerTime(job, helpers, focusTier) {
  const root = $("learnerTime");
  if (!root) return;
  const stages = job.learner_times?.map(learnerBreakdown);
  root.hidden =
    !stages?.length ||
    stages.some((s) => !s) ||
    stages.reduce((total, t) => total + t.updates, 0) !== job.training_steps;
  if (root.hidden) return;
  const { button, shortTime } = helpers;
  if (root.dataset.run !== job.id || !root.children.length) {
    build(root, helpers);
    root.dataset.run = job.id;
    root.dataset.tier = "";
    root.dataset.activity = "";
  }
  if (focusTier !== undefined) root.dataset.tier = focusTier || "";
  const [, rows, keys, detail] = root.children;
  const chosen = stages.find((s) => s.tier === root.dataset.tier) || stages.at(-1);
  const index = root.dataset.activity === "" ? -1 : Number(root.dataset.activity);
  while (rows.children.length > stages.length) rows.lastElementChild.remove();
  for (const [n, stage] of stages.entries()) {
    let choice = rows.children[n];
    if (!choice) {
      choice = button("", null, "paceChoice");
      const strip = node("span", "paceTrack");
      strip.setAttribute("aria-hidden", "true");
      for (const i of parts.keys()) strip.append(node("i", "pace" + i));
      choice.append(node("strong"), strip, node("span", "paceReadout"));
      rows.append(choice);
    }
    const [label, track, value] = choice.children;
    label.textContent = stage.tier;
    value.textContent = index < 0 ? shortTime(stage.seconds) : percent(stage.shares[index]);
    choice.setAttribute("aria-pressed", String(chosen === stage));
    const reading = index < 0 ? "learner time" : parts[index][0].toLowerCase();
    choice.setAttribute("aria-label", `${stage.tier}, ${value.textContent} ${reading}`);
    for (const [i, share] of stage.shares.entries()) {
      const meter = track.children[i];
      meter.style.width = share * 100 + "%";
      meter.classList.toggle("muted", index >= 0 && index !== i);
    }
    choice.onclick = () => showLearnerTime(job, helpers, stage.tier);
  }
  for (const [i, [name]] of parts.entries()) {
    const key = keys.children[i];
    key.lastChild.textContent = percent(chosen.shares[i]);
    key.setAttribute("aria-pressed", String(index === i));
    key.setAttribute(
      "aria-label",
      `${name} · ${chosen.tier} ${key.lastChild.textContent} · ${shortTime(chosen.times[i])}`,
    );
    key.onclick = () => {
      root.dataset.activity = index === i ? "" : String(i);
      showLearnerTime(job, helpers);
    };
  }
  const positions =
    Number.isSafeInteger(chosen.examples) && chosen.examples > 0
      ? ` · ${rate(chosen.examples / chosen.seconds)} positions/s`
      : "";
  const tagline =
    index < 0
      ? `${rate(chosen.gameRate)} games/s · ${rate(chosen.stepRate)} updates/s${positions}`
      : `${parts[index][0]} · ${shortTime(chosen.times[index])} of ${shortTime(chosen.seconds)}`;
  detail.replaceChildren(
    node("strong", "", `${chosen.tier} · ${tagline}`),
    index >= 0
      ? parts[index][1]
      : searchBreakdown(chosen) ||
          (stages.length > 1
            ? "Choose an activity to compare model sizes."
            : "Choose an activity to see how long it took."),
  );
}
