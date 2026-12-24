// A recorded game can be played through both sets of local rules.
// Opening the comparison alone never executes either ruleset.
import { visibleBoard } from "./studio-pieces.js";
import { node, icon, actionName } from "./studio-board.js";
import { button, integer } from "./studio-report.js";
import { paintPairBoard } from "./studio-pair-board.js";

export function pairResult(frame) {
  if (frame.limit) return "Move limit";
  if (frame.outcome === 0) return "Draw";
  if (frame.outcome === 1 || frame.outcome === -1)
    return "Player " + (frame.outcome === 1 ? 1 : 2) + " wins";
  return integer(frame.legal) + (frame.legal === 1 ? " legal move" : " legal moves");
}

export function pairedNote(data, i) {
  const [a, b] = data.pairs[i];
  const same = visibleBoard(a) === visibleBoard(b);
  if (i === data.actions.length) {
    if (data.stop === "illegal") return "The next recorded move is illegal under the other rules.";
    if (data.stop === "player") return "A different player moves next. The shared replay ends here.";
    if (!a.legal && b.legal)
      return same
        ? "Same board. The other rules let play continue."
        : "The other rules leave the game open.";
    if (a.legal && !b.legal)
      return "The other rules end the game here. The original continued to move " + data.recorded + ".";
    if (!a.legal && !b.legal) {
      const diff = pairResult(a) !== pairResult(b);
      return same
        ? diff
          ? "Same board, different result."
          : "Same board and result at the end."
        : diff
          ? "Different boards and results."
          : "Different boards, same result.";
    }
  }
  if (!same) return "The boards differ here.";
  if (a.legal !== b.legal) return "Same board, different numbers of legal moves.";
  if (a.different_choices) return "Same board, different choices.";
  return i ? "The boards still match." : "Both games start on the same board.";
}

function key(label, symbol, run) {
  const b = button("", run, "ruleKey");
  b.append(icon(symbol));
  b.title = label;
  b.setAttribute("aria-label", label);
  return b;
}

export function ruleReplay(selected, peer, initial, request, continueLine, target) {
  const saved = selected.id === "offline" ? target?.boards : null;
  const box = node("details", "ruleReplay");
  const heading = node("summary");
  const caption = node("span", "", "Replay a game under both rules");
  heading.append(caption);
  const bar = node("div", "ruleBar");
  const from = node("select");
  from.setAttribute("aria-label", "Recorded moves from");
  const num = node("input");
  num.type = "number";
  num.min = "1";
  num.required = true;
  num.step = "1";
  num.inputMode = "numeric";
  const gameLabel = node("label", "", "Game");
  gameLabel.append(num);
  const max = node("span");
  const before = key("Previous game", "prev", () => change(-1));
  const next = key("Next game", "next", () => change(1));
  const line = node("div", "ruleNumber");
  line.append(before, gameLabel, max, next);
  const source = node("label", "", "Moves from");
  from.title = "Replay a game recorded under these rules on both boards.";
  source.append(from);
  bar.append(source, line);
  const order = saved ? [selected, peer] : [selected, peer].sort((a, b) => a.created - b.created);
  // When opened on an evaluation replay, keep its moves as the source.
  const names = new Map(
    order.map((p, i) => [
      p,
      p.label +
        (peer.label !== selected.label
          ? ""
          : saved
            ? i
              ? " · Other run"
              : " · This run"
            : i
              ? " · Later"
              : " · Earlier"),
    ]),
  );
  for (const p of order) from.add(new Option(names.get(p), p.id));
  if (initial) from.value = selected.id;
  const lastGame = new Map([
    [selected, initial || 1],
    [peer, 1],
  ]);
  const recorded = order.find((p) => p.id === target?.id);
  const cue = node("span", "ruleCue");
  cue.hidden = true;
  if (recorded) {
    cue.hidden = false;
    if (target.game <= recorded.games) {
      from.value = recorded.id;
      lastGame.set(recorded, target.game);
      cue.textContent = `${names.get(recorded)} · Game ${target.game} · Move ${target.move}`;
    } else {
      cue.textContent = "The linked game is unavailable. Select another game to replay.";
    }
    caption.append(cue);
  }
  const message = node("p", "ruleMessage");
  message.setAttribute("role", "status");
  const stage = node("div", "ruleStage");
  stage.hidden = true;
  const mapping = node("p", "ruleMessage");
  mapping.hidden = true;
  mapping.textContent = "Matched by action number only. A number can mean a different move in each game.";
  const faces = node("div", "ruleFaces");
  const panels = [0, 1].map(() => {
    const fig = node("figure"),
      label = node("figcaption"),
      result = node("strong");
    const canvas = node("canvas");
    canvas.width = canvas.height = 512;
    canvas.setAttribute("aria-hidden", "true");
    fig.append(label, canvas, result);
    faces.append(fig);
    return { canvas, label, result, fig };
  });
  const control = node("div", "ruleTransport");
  const play = key("Replay both boards", "play", () => (playing ? pause() : start()));
  const prev = key("Previous move in shared replay", "prev", () => jump(at - 1));
  const step = key("Next move in shared replay", "next", () => jump(at + 1));
  const seek = node("input");
  seek.type = "range";
  seek.min = "0";
  seek.step = "1";
  seek.setAttribute("aria-label", "Shared replay move");
  const count = node("output");
  const note = node("p", "ruleReading");
  note.setAttribute("aria-live", "polite");
  const footer = node("div", "ruleEnd");
  const action = button(
    "Play on",
    () => {
      pause();
      const a = data.pairs[at][0];
      continueLine({
        number: data.number,
        moves: data.actions.slice(0, at),
        board: visibleBoard(a),
        outcome: a.limit ? "limit" : { 1: "p1", "-1": "p2", 0: "draw" }[a.outcome] || null,
        comparison: right.id,
      });
    },
    "link",
  );
  action.setAttribute("aria-haspopup", "dialog");
  action.append(icon("arrow"));
  footer.append(note);
  if (continueLine) footer.append(action);
  control.append(play, prev, seek, step, count);
  stage.append(mapping, faces, control, footer);
  box.append(heading, bar, message, stage);

  let left,
    right,
    data,
    at = 0,
    playing = false,
    timer,
    animation,
    seq = 0,
    pending;
  const active = () => box.open && box.isConnected && box.closest("dialog")?.open;
  function paint(progress = 1) {
    for (const [side, p] of panels.entries()) {
      paintPairBoard(p.canvas, data.pairs[at][side], data.pairs[at - 1]?.[side], progress);
    }
  }
  function show(i, tween = false) {
    cancelAnimationFrame(animation);
    at = Math.max(0, Math.min(i, data.actions.length));
    seek.value = String(at);
    if (saved) cue.textContent = `${names.get(left)} · Game ${data.number} · Move ${at}`;
    count.textContent = `${at} / ${data.actions.length}`;
    const applied = at && data.pairs[at][0];
    const label = applied ? actionName("designed", data.pairs[at - 1][0], applied.action_id) : "";
    seek.setAttribute(
      "aria-valuetext",
      at ? "Move " + at + " of " + data.actions.length + " · " + label : "Starting position",
    );
    count.title = seek.getAttribute("aria-valuetext");
    prev.disabled = !at;
    step.disabled = at === data.actions.length;
    play.disabled = seek.disabled = !data.actions.length;
    for (const [side, p] of panels.entries()) {
      const f = data.pairs[at][side];
      p.result.textContent = pairResult(f);
      p.fig.dataset.done = String(!f.legal);
    }
    const canPlay = data.pairs[at][1].legal > 0;
    action.hidden = !canPlay || !step.disabled || playing || !continueLine;
    action.title = "Try the next move in " + names.get(right);
    note.textContent = playing ? "Move " + at + " · " + label : pairedNote(data, at);
    if (!tween || !at || matchMedia("(prefers-reduced-motion: reduce)").matches) return paint();
    const begin = performance.now();
    function draw(now) {
      if (!active()) return;
      const t = Math.min(1, Math.max(0, (now - begin) / 390));
      paint(t);
      if (t < 1) animation = requestAnimationFrame(draw);
    }
    animation = requestAnimationFrame(draw);
  }
  function pause() {
    playing = false;
    clearTimeout(timer);
    cancelAnimationFrame(animation);
    play.replaceChildren(icon("play"));
    play.title = at && at < data?.actions.length ? "Resume both boards" : "Replay both boards";
    play.setAttribute("aria-label", play.title);
    if (data && active()) show(at);
  }
  function jump(i) {
    pause();
    show(i, i === at + 1);
  }
  function start() {
    if (!data || playing) return;
    if (at === data.actions.length) show(0);
    playing = true;
    action.hidden = true;
    play.replaceChildren(icon("pause"));
    play.title = "Pause both boards";
    play.setAttribute("aria-label", play.title);
    function tick() {
      if (!active() || !playing || at >= data.actions.length) return pause();
      show(at + 1, true);
      timer = setTimeout(tick, 620);
    }
    tick();
  }
  seek.oninput = () => {
    const v = Number(seek.value);
    pause();
    show(v);
  };
  function change(delta) {
    const value = num.valueAsNumber + delta;
    if (Number.isInteger(value) && value >= 1 && value <= left.games) {
      num.value = String(value);
      load();
    }
  }
  function present(r, requested) {
    message.textContent = "";
    data = r;
    mapping.hidden = r.mapping === "cells";
    for (const [side, p] of panels.entries()) p.label.textContent = names.get(side ? right : left);
    seek.max = String(r.actions.length);
    show(requested);
    if (requested > r.actions.length) {
      message.textContent =
        "The shared replay ends before move " + requested + ". Showing the last shared position.";
    }
    stage.hidden = false;
    cue.hidden = !saved;
  }
  if (saved) {
    // All pixels come from the verified frame pairs in the file. There is
    // no rules interpreter, model, or connection to a running Studio here.
    left = recorded;
    right = order.find((p) => p !== left);
    bar.remove();
    box.classList.add("savedRuleReplay");
    box.open = true;
    box.ontoggle = () => (box.open ? show(at) : pause());
    present(saved, target.move);
    return { box };
  }
  async function load() {
    if (!active()) return;
    if (!num.value || !num.validity.valid) {
      num.reportValidity();
      num.value = String(lastGame.get(left) || 1);
      return;
    }
    const n = num.valueAsNumber;
    pause();
    data = null;
    const token = ++seq;
    pending?.abort();
    pending = new AbortController();
    lastGame.set(left, n);
    before.disabled = n === 1;
    next.disabled = n === left.games;
    message.textContent = "Replaying both rules locally…";
    stage.hidden = true;
    try {
      const r = await request(`/${left.id}/games/${n}/compare/${right.id}`, {}, {}, pending.signal);
      if (token !== seq || !active()) return;
      if (r.number !== n || r.actions.length + 1 !== r.pairs.length)
        throw Error("The shared replay is incomplete.");
      present(r, left === recorded && n === target.game ? target.move : r.actions.length);
    } catch (e) {
      if (active() && seq === token) {
        message.textContent = e.message || "Unable to check these rules.";
        data = null;
      }
    }
  }
  function sourceChanged() {
    left = order.find((p) => p.id === from.value);
    right = order.find((p) => p !== left);
    num.max = String(left.games);
    num.value = String(lastGame.get(left) || 1);
    max.textContent = "/ " + integer(left.games);
    load();
  }
  num.onchange = load;
  num.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      num.blur();
    }
  };
  from.onchange = sourceChanged;
  box.ontoggle = () => {
    if (!box.open) {
      pending?.abort();
      seq++;
      pause();
      return;
    }
    if (data) show(at);
    else sourceChanged();
  };
  return {
    box,
    position: () =>
      active() && data
        ? { id: left.id, game: data.number, move: at, fingerprint: data.fingerprint }
        : undefined,
  };
}
