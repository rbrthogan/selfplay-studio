// Public, pre-recorded examples only. Neither viewer executes a design here.
import { $, node, icon, palettes, targetCell, cellName } from "./studio-board.js";
import { paintLesson } from "./studio-print.js";
import { contact } from "./studio-tempo.js";

export function offerLesson(job, viewer, info) {
  const button = $("howToPlay");
  button.hidden = !job.lesson;
  button.onclick = job.lesson ? () => explain(job.lesson, job.game, viewer, info) : null;
}

function positionWords(frame, game) {
  const pieces = [[], [], []];
  frame.board.forEach((row, i) =>
    row.forEach((n, j) => {
      if (n) pieces[n === 1 ? 0 : n === -1 ? 1 : 2].push(cellName(game, { row: i, col: j }, frame));
    }),
  );
  return pieces
    .map((s, i) =>
      s.length ? (i === 2 ? "Blocked" : "Player " + (i + 1)) + " at " + s.join(", ") + "." : "",
    )
    .join(" ")
    .trim();
}

function explain(card, game, viewer, info) {
  if (viewer.frames.length) viewer.pause();
  const finish = viewer.finish in palettes ? viewer.finish : "ink";
  const colors = palettes[finish];
  const base = { game, frame: card.frame, finish, colors };
  const page = node("section", "lesson");
  const rule = node("p", "lessonRule", card.rule);
  const surface = node("div", "lessonSurface");
  const canvas = node("canvas");
  canvas.width = canvas.height = 860;
  canvas.setAttribute("role", "img");
  const targets = node("div", "lessonTargets");
  targets.setAttribute("aria-hidden", "true");
  surface.append(canvas, targets);
  const panel = node("div", "lessonTurn");
  const prompt = node("h3", "", card.question);
  const player = node("div", "lessonPlayer");
  const chip = node("i");
  chip.style.backgroundColor = colors[card.player];
  player.append(chip, "Play as Player " + (card.player + 1));
  const options = node("div", "lessonOptions");
  options.setAttribute("role", "group");
  options.setAttribute("aria-label", card.question);
  const response = node("div", "lessonResult");
  response.setAttribute("role", "status");
  response.setAttribute("aria-atomic", "true");
  const back = node("button", "link lessonReset", "Start over");
  back.type = "button";
  back.prepend(icon("reset"));
  const footer = node("div", "lessonNote");
  footer.append(node("span", "", card.note), back);
  panel.append(player, prompt, options, response);
  page.append(rule, surface, panel, footer);
  info("How to play " + card.name, page);
  const buttons = [];
  let tick;
  const drawBefore = () => {
    canvas.setAttribute("aria-label", positionWords(card.frame, game));
    return paintLesson(canvas, base);
  };
  const project = drawBefore();
  const choices = card.choices
    .map((choice) => {
      const cell = targetCell(game, card.frame, choice.action);
      return { ...choice, cell, ...project(cell) };
    })
    .sort((a, b) => a.x - b.x || a.y - b.y);
  const select = (choice) => {
    cancelAnimationFrame(tick);
    back.disabled = false;
    targets.hidden = true;
    const frame = { ...choice.frame, action_id: choice.action, player: card.player };
    const after = { ...base, prior: card.frame, frame };
    const won = Boolean(frame.outcome);
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const duration = still ? 0 : frame.rotation ? 930 : game === "connect4" ? 525 : 160;
    buttons.forEach(([b, c]) => b.setAttribute("aria-pressed", String(c === choice)));
    response.removeAttribute("data-win");
    response.replaceChildren();
    drawBefore();
    const start = performance.now();
    const delay = (duration * (frame.rotation ? 0.19 : game === "connect4" ? 0.82 : 0.75)) / 1000;
    viewer.sound.place({
      ...contact(game, frame, choice.cell, 1, false, false),
      delay,
      rotation: frame.rotation ? duration / 1000 : 0,
    });
    const advance = (now) => {
      if (!page.isConnected || !$("info").open) return;
      const phase = duration ? Math.min(1, Math.max(0, (now - start) / duration)) : 1;
      if (frame.rotation || game === "connect4" || phase === 1) paintLesson(canvas, after, phase);
      if (phase < 1) {
        tick = requestAnimationFrame(advance);
        return;
      }
      canvas.setAttribute("aria-label", positionWords(frame, game));
      response.dataset.win = String(won);
      response.replaceChildren(node("strong", "", choice.headline), node("span", "", choice.feedback));
      const dialog = $("info");
      // On short screens reveal the result while keeping the board in sight.
      const dy = response.getBoundingClientRect().bottom - dialog.getBoundingClientRect().bottom;
      if (dy > 0) dialog.scrollBy({ top: dy + 10, behavior: still ? "instant" : "smooth" });
    };
    advance(start);
  };
  choices.forEach((choice) => {
    const b = node("button", "lessonAnswer", choice.label);
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => select(choice);
    const t = node("span", "lessonTarget", choice.label.replace("Inner ", ""));
    t.style.left = 100 * choice.x + "%";
    t.style.top = 100 * choice.y + "%";
    t.style.width = 100 * choice.diameter + "%";
    t.onpointerenter = () => b.classList.add("examining");
    t.onpointerleave = () => b.classList.remove("examining");
    t.onclick = () => {
      b.classList.remove("examining");
      b.click();
    };
    b.onpointerenter = b.onfocus = () => t.classList.add("examining");
    b.onpointerleave = b.onblur = () => t.classList.remove("examining");
    options.append(b);
    targets.append(t);
    buttons.push([b, choice]);
  });
  const reset = () => {
    cancelAnimationFrame(tick);
    viewer.sound.cancel();
    drawBefore();
    response.removeAttribute("data-win");
    response.replaceChildren(node("span", "", "Try both moves from the same position."));
    buttons.forEach(([b]) => b.setAttribute("aria-pressed", "false"));
    targets.hidden = false;
    back.disabled = true;
  };
  back.onclick = () => {
    reset();
    buttons[0][0].focus({ preventScroll: true });
    $("info").scrollTop = 0;
  };
  reset();
  $("info").addEventListener(
    "close",
    () => {
      cancelAnimationFrame(tick);
      viewer.sound.cancel();
    },
    { once: true },
  );
}
