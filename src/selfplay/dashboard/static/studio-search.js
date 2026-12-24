import { $, node, palettes, actionName, targetCell } from "./studio-board.js";
import { printPosition } from "./studio-delight.js";
import {
  legalVisits,
  predictions,
  rankedVisits,
  selectionEvidence,
  visitPercent,
} from "./studio-visits.js";

const count = (n) => (Number.isFinite(n) ? n.toLocaleString("en") : "—");
const qValue = (n, k = 3) => (Number.isFinite(n) ? (n < 0 ? "−" : "+") + Math.abs(n).toFixed(k) : "—");
const pad = (n) => String(n).padStart(2, "0");
const action = (label, run, classes = "") => {
  const b = node("button", classes, label);
  b.type = "button";
  b.onclick = run;
  return b;
};

function diagram(prior, game, colors, rows, expanded, options = []) {
  const block = node("figure", "choicePosition");
  const box = node("div", "choiceMap");
  const board = node("canvas");
  const project = printPosition(board, prior, null, game, colors, 4);
  block.hidden = !project;
  if (!project) return { block, pins: new Map() };
  box.style.setProperty("--w", Math.min(1, board.width / board.height));
  box.style.aspectRatio = board.width + " / " + board.height;
  box.append(board);
  board.setAttribute("role", "img");
  board.setAttribute("aria-label", "Position before this move");
  const pins = new Map();
  const peak = expanded ? Math.max(1, ...rows.map((row) => row.visits)) : 0;
  const unseen = expanded ? [] : options.filter((item) => !rows.some((r) => r.id === item.id));
  for (const row of [...rows, ...unseen]) {
    const cell = targetCell(game, prior, row.id);
    if (!cell) continue;
    const point = project(cell);
    const pin = node("span", "choicePin", expanded ? "" : row.symbol || "");
    if (!expanded && !row.symbol) pin.classList.add("drawOnly");
    if (expanded) {
      pin.dataset.action = String(row.id);
      // The area of the ink circle encodes visits. The permanent thin rim
      // identifies an available action even when the network never visited it.
      pin.style.setProperty("--size", String(Math.sqrt(row.visits / peak)));
      pin.title = row.name + " · " + count(row.visits) + (row.visits === 1 ? " visit" : " visits");
    }
    pin.style.left = 100 * point.x + "%";
    pin.style.top = 100 * point.y + "%";
    pin.style.width = point.diameter * 100 + "%";
    pin.style.setProperty("--pin", String(point.diameter));
    pin.setAttribute("aria-hidden", "true");
    box.append(pin);
    pins.set(row.id, pin);
  }
  block.append(box);
  return { block, pins };
}

// Hold the diagram still while the selection moves through a long ranking.
// Pointer targets keep their full cell diameter, even at zero visits.
function exploreMap(block, pins, rows, total, pick, restore) {
  if (!pins.size || block.hidden) return;
  const caption = node("figcaption", "choiceReadout");
  caption.setAttribute("aria-hidden", "true");
  const name = node("b"),
    hits = node("span");
  caption.append(name, hits);
  const known = rows.filter((r) => r.visits > 0).length;
  const rule = node("div", "choiceScale");
  rule.append(
    node("span", "", count(known) + " of " + count(rows.length) + " explored"),
    node("span", "", "Played"),
  );
  block.append(caption, rule);
  const map = block.querySelector(".choiceMap");
  let owner = null;
  function point(e) {
    if (owner !== null && e.pointerId !== owner) return;
    const pin = document.elementFromPoint(e.clientX, e.clientY)?.closest(".choicePin");
    if (!pin || !map.contains(pin)) return;
    const row = rows.find((r) => r.id === Number(pin.dataset.action));
    if (row) pick(row);
  }
  map.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    owner = e.pointerId;
    map.setPointerCapture(owner);
    point(e);
  };
  map.onpointermove = (e) => {
    if (owner !== null) point(e);
  };
  map.onlostpointercapture = () => {
    owner = null;
    restore();
  };
  return (row) => {
    if (!row) return;
    name.textContent = row.name;
    hits.textContent = `${count(row.visits)} / ${count(total)} · ${visitPercent(row.visits, total)}`;
  };
}

function summary(rows, total, evidence) {
  const lead = rows[0],
    played = rows.find((r) => r.played);
  if (!lead || !played) return "Search visits by move";
  if (evidence?.kind === "sample")
    return played.visits < lead.visits
      ? `${lead.name} got more visits. The draw picked ${played.name}.`
      : `The opening draw picked ${played.name}.`;
  if (evidence?.kind === "tie")
    return `${evidence.size} moves tied. ${played.name} had the lowest move ID.`;
  const tied = rows.filter((r) => r.visits === lead.visits).length > 1;
  if (played.visits === lead.visits) {
    if (tied) return `${played.name} was played after a tie for first.`;
    if (total === 1) return `The only visit went to ${lead.name}.`;
    if (lead.visits === total) return `All ${count(total)} visits went to ${lead.name}.`;
    return `${played.name} led the search and was played.`;
  }
  return tied
    ? `${played.name} was played. ${lead.name} tied for the most visits.`
    : `${lead.name} led the search. ${played.name} was played.`;
}

function openingDraw(evidence, total, nameFor, exampleDraw, inspect) {
  const panel = node("div", "choiceDraw");
  const controls = node("div", "drawControls");
  const readout = node("output", "drawResult");
  const again = action("Draw again", () => render(Math.random(), true), "link drawAgain");
  const reset = action(
    "Reset",
    () => {
      render(evidence.draw, false);
      again.focus({ preventScroll: true });
    },
    "link drawReset",
  );
  controls.append(readout, reset, again);
  const track = node("div", "drawTrack");
  track.setAttribute("aria-hidden", "true");
  for (const band of evidence.bands) {
    const name = nameFor(band.id);
    const part = node("span", "drawBand");
    if (name.length <= 2) part.append(node("b", "", name));
    part.classList.toggle("drawPlayed", band.played);
    part.style.left = 100 * band.start + "%";
    part.style.right = 100 * (1 - band.end) + "%";
    part.title = name + " · " + visitPercent(band.visits, total);
    track.append(part);
  }
  const pointer = node("i", "drawPointer");
  track.append(pointer);
  function render(value, example) {
    const chosen = evidence.bands.find((band) => value < band.end);
    const name = nameFor(chosen.id);
    const pct = visitPercent(chosen.visits, total);
    pointer.style.left = 100 * value + "%";
    panel.classList.toggle("drawExample", example);
    reset.hidden = !example;
    readout.replaceChildren(
      node("span", "", example ? "Example draw" : "Opening draw"),
      node("b", "", name + " · " + pct),
    );
    for (const [i, band] of evidence.bands.entries())
      track.children[i].classList.toggle("drawChosen", example && band.id === chosen.id);
    inspect(example ? value : null, example ? chosen.id : null);
  }
  panel.append(track, controls);
  render(exampleDraw ?? evidence.draw, exampleDraw !== null);
  return panel;
}

function winningRows(frames, after, game) {
  // Include only boards whose alternatives can be located. Never invite guesses
  // about a raw code from a rule set with no action-to-cell mapping.
  return predictions(frames, after)
    .filter((index) => {
      const prior = frames[index - 1],
        rows = rankedVisits(frames[index]);
      return (
        prior?.board?.length &&
        !prior.hex &&
        rows.every(
          ({ id }) =>
            targetCell(game, prior, id) ||
            (["go9x9", "othello"].includes(game) && id === prior.board.length ** 2),
        )
      );
    })
    .slice(0, 5);
}

export function inspectSearch(viewer, info, selected, playing = !viewer.paused) {
  const initial = viewer.cursor;
  const frames = viewer.frames;
  if (!initial || !frames[initial]) return;
  const game = viewer.job.game,
    key = viewer.last,
    run = viewer.job.id;
  const following = viewer.follow && viewer.job.status === "running";
  viewer.follow = false;
  viewer.pause();
  let jumped = false;
  if (following)
    $("info").addEventListener(
      "close",
      () => {
        if (!jumped && viewer.job?.id === run && viewer.last === key && viewer.job.status === "running") {
          viewer.follow = true;
          viewer.followState();
          if (playing && viewer.paused && viewer.cursor < viewer.frames.length - 1) viewer.toggle();
        }
      },
      { once: true },
    );
  const colors = palettes[viewer.finish] || palettes.clay;
  const sample = key?.startsWith("s") && viewer.job.samples?.[Number(key.slice(1)) - 1];
  const challenges = winningRows(frames, initial, game);
  let correct = 0;
  let exampleDraw = null;
  let showAll = false,
    selectedId = selected;
  const marks = [];
  // A live sample can grow or become its full evaluation replay.
  // Its recorded prefix must still describe the game we opened.
  const valid = (index) => {
    const sameGame =
      viewer.last === key || (sample?.stage === "Evaluation" && viewer.last === "g" + sample.game);
    if (!sameGame || viewer.job?.id !== run || !viewer.frames[index]) return false;
    return (
      frames === viewer.frames ||
      frames.slice(1, index + 1).every((f, i) => {
        const other = viewer.frames[i + 1];
        return f.action_id === other.action_id && f.player === other.player && f.visits === other.visits;
      })
    );
  };
  function draw(round = -1, guess = null) {
    const quiz = round >= 0,
      hidden = quiz && guess === null;
    const index = quiz ? challenges[round] : initial,
      f = frames[index],
      prior = frames[index - 1];
    const complete = quiz ? [] : legalVisits(f),
      compact = rankedVisits(f);
    const evidence = !quiz && /^g[1-9]\d*$/.test(key) ? selectionEvidence(f, complete) : null;
    const extend = complete.length > compact.length;
    const expanded = showAll && extend;
    const rows = (expanded ? complete : compact).map((c) => ({
      ...c,
      value: c.value ?? complete.find((item) => item.id === c.id)?.value ?? null,
      name: actionName(game, prior, c.id, c.played ? f.action : undefined),
    }));
    const lead = rows[0],
      played = rows.find((r) => r.played);
    const answer = rows.find((r) => r.id === guess),
      matched = answer && answer === lead;
    const shown = hidden ? [...rows].sort((a, b) => a.id - b.id) : rows;
    const sequence = [...rows].sort((a, b) => a.id - b.id);
    for (const [i, row] of sequence.entries()) {
      row.symbol = expanded || game === "connect4" ? row.name : String.fromCharCode(65 + i);
    }
    const tray = node("section", "choiceStudy");
    tray.classList.toggle("allMoves", expanded);
    const intro = node("div", "choiceIntro");
    const eyebrow = node("span", "choiceMeta");
    eyebrow.append(
      node("span", "chip p" + (f.player + 1)),
      node("b", "", "Player " + (f.player + 1)),
      node("span", "", `Before move ${pad(index)}`),
    );
    intro.append(eyebrow);
    const tally = node("span", "choiceTally");
    if (quiz) {
      for (let i = 0; i < challenges.length; i++) {
        const mark = node(
          "i",
          i === round && hidden ? "current" : i < marks.length ? (marks[i] ? "hit" : "miss") : "",
        );
        mark.setAttribute("aria-hidden", "true");
        tally.append(mark);
      }
      tally.append(node("b", "", `${correct} / ${challenges.length} right`));
    } else {
      tally.append(node("b", "", count(f.total_visits) + " visits"));
      if (extend) {
        const toggle = action(
          expanded ? "Top moves" : `All ${complete.length} moves`,
          () => {
            showAll = !showAll;
            draw();
            $("info").querySelector(".choiceExpand")?.focus({ preventScroll: true });
          },
          "link choiceExpand",
        );
        toggle.setAttribute("aria-expanded", String(expanded));
        tally.append(toggle);
      }
    }
    intro.append(tally);
    const title = node(
      "h3",
      "choiceHeadline",
      hidden ? "Which move got the most visits?" : summary(rows, f.total_visits, evidence),
    );
    title.tabIndex = -1;
    if (answer) {
      const given = matched ? "You called it. " : `Your pick was ${answer.name}. `;
      title.prepend(node("span", matched ? "match" : "", given));
    }
    const columns = node("div", "choiceGrid");
    const { block, pins } = diagram(prior, game, colors, sequence, expanded, evidence?.bands);
    const list = node("div", "choiceList");
    const buttons = new Map();
    const selectedRow = rows.find((r) => r.id === selectedId && !quiz) || answer || played || lead;
    let fixed = hidden ? null : selectedRow;
    let renderReading, displayed;
    function center(row) {
      const target = buttons.get(row?.id);
      if (!target || !expanded || !target.isConnected) return;
      const y = target.offsetTop,
        h = target.offsetHeight;
      if (y < list.scrollTop || y + h > list.scrollTop + list.clientHeight)
        list.scrollTop = y - Math.floor((list.clientHeight / h - 1) / 2) * h;
    }
    function mark(row) {
      if (displayed === row) return;
      displayed = row;
      renderReading?.(row);
      for (const [id, pin] of pins) pin.classList.toggle("focused", id === row?.id);
      for (const [id, el] of buttons) el.classList.toggle("focused", id === row?.id);
    }
    let locked = false;
    for (const row of shown) {
      const choose = () => {
        if (!hidden) {
          fixed = row;
          if (!quiz) selectedId = row.id;
          for (const [id, other] of buttons) other.setAttribute("aria-pressed", String(id === fixed.id));
          mark(fixed);
          return;
        }
        if (locked) return;
        locked = true;
        if (row === lead) correct++;
        marks.push(row === lead);
        draw(round, row.id);
      };
      const btn = action("", choose, "choiceRow");
      btn.dataset.action = String(row.id);
      const name = node("b", "choiceName");
      if (row.symbol !== row.name && pins.has(row.id)) name.append(node("i", "", row.symbol));
      name.append(node("span", "", row.name));
      btn.append(name);
      const pin = pins.get(row.id);
      if (!hidden) {
        const pct = visitPercent(row.visits, f.total_visits);
        btn.classList.toggle("unvisited", row.visits === 0);
        btn.setAttribute("aria-pressed", String(fixed === row));
        btn.setAttribute(
          "aria-label",
          `${row.name}${row.played ? ", played" : ""}${row === answer ? ", your pick" : ""}. ${count(row.visits)} visits, ${pct}. ${Number.isFinite(row.value) ? "Q " + qValue(row.value) : "Q unavailable"}`,
        );
        btn.classList.toggle("wasPlayed", row.played);
        pin?.classList.toggle("wasPlayed", row.played);
        const bar = node("span", "choiceBar");
        bar.style.setProperty("--fraction", String(row.visits / f.total_visits));
        const tag = node("small", "choiceTag");
        if (row.played) tag.append(node("span", "", "Played"));
        if (row === answer) tag.append(node("span", "yourGuess", "You"));
        const numbers = node("small", "choiceNumbers");
        numbers.append(
          node("span", "", count(row.visits) + (row.visits === 1 ? " visit" : " visits")),
          node("span", "", "Q " + qValue(row.value)),
        );
        btn.append(tag, node("strong", "choicePct", pct), bar, numbers);
      } else btn.append(node("span", "choicePick", "Pick →"));
      for (const el of [btn, pin].filter(Boolean)) {
        el.onpointerenter = (event) => {
          if (event.pointerType !== "touch") mark(row);
        };
        el.onpointerleave = () => mark(fixed);
      }
      btn.onfocus = () => mark(row);
      btn.onblur = () => mark(fixed);
      if (pin && !expanded) pin.onclick = choose;
      if (expanded) {
        btn.onkeydown = (e) => {
          if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
          const i = shown.indexOf(row);
          const target = { ArrowUp: i - 1, ArrowDown: i + 1, Home: 0, End: shown.length - 1 }[e.key];
          if (!Number.isInteger(target)) return;
          e.preventDefault();
          buttons.get(shown[target]?.id)?.focus();
        };
      }
      buttons.set(row.id, btn);
      list.append(btn);
    }
    if (expanded) {
      const pick = (row) => {
        if (fixed !== row) buttons.get(row.id).click();
        center(row);
      };
      renderReading = exploreMap(block, pins, rows, f.total_visits, pick, () => mark(fixed));
      if (renderReading) {
        for (const row of rows) {
          const pin = pins.get(row.id);
          if (!pin) continue;
          pin.onclick = () => pick(row);
          pin.onpointerenter = (e) => {
            if (e.pointerType !== "touch") mark(row);
          };
        }
      }
    }
    mark(fixed);
    const other = f.total_visits - rows.reduce((n, r) => n + r.visits, 0);
    if (other > 0 && !hidden)
      list.append(
        node(
          "p",
          "choiceOther",
          `Other moves · ${count(other)} visits (${visitPercent(other, f.total_visits)})`,
        ),
      );
    columns.append(block, list);
    const foot = node("div", "choiceActions");
    const goBack = () => {
      correct = 0;
      marks.length = 0;
      draw();
    };
    if (quiz) {
      if (hidden) foot.append(action("Back to search", goBack, "link"));
      else {
        foot.append(
          action(
            "Show in replay",
            () => {
              if (!valid(index))
                return info("Replay changed", "Open the search again to see the current game.");
              jumped = true;
              viewer.jump(index);
              $("info").close();
            },
            "link",
          ),
        );
        foot.append(
          round + 1 < challenges.length
            ? action("Next position →", () => draw(round + 1), "primary")
            : action("Back to search", goBack, "primary"),
        );
      }
    } else {
      if (viewer.tryAlternative)
        foot.append(
          action(
            "Try a different move for Player " + (f.player + 1),
            () => {
              if (valid(index)) viewer.tryAlternative?.();
              else info("Replay changed", "Open the search again to see the current game.");
            },
            "link choiceBranch",
          ),
        );
      if (challenges.length) foot.append(action("Predict the search →", () => draw(0), "primary predict"));
    }
    tray.append(intro, title);
    if (evidence?.kind === "sample") {
      const nameFor = (id) => actionName(game, prior, id, f.action_id === id ? f.action : undefined);
      tray.append(
        openingDraw(evidence, f.total_visits, nameFor, exampleDraw, (value, id) => {
          exampleDraw = value;
          for (const [move, pin] of pins) pin.classList.toggle("drawTarget", id === move);
          for (const [move, btn] of buttons) btn.classList.toggle("drawTarget", id === move);
          if (value !== null) center(rows.find((row) => row.id === id));
        }),
      );
    }
    tray.append(columns);
    if (foot.childElementCount) tray.append(foot);
    if (!quiz) {
      const stats = node("div", "choiceStats");
      stats.append(node("span", "", "Root value"), node("b", "", qValue(f.value, 4)));
      if (Number.isFinite(f.turn_stakes))
        stats.append(node("span", "", "Turn stakes"), node("b", "", qValue(f.turn_stakes, 4)));
      tray.append(stats);
      const note = node("details", "choiceNote");
      note.append(
        node("summary", "", "How to read this search"),
        node(
          "p",
          "",
          "Visit share shows how often search explored a move. A played move can differ from the leader when the player samples from those visits. Each percentage uses the full count, including moves outside the top five.",
        ),
        node(
          "p",
          "",
          "The root value estimates the position for the player about to move. Q estimates the result after choosing an action, from that same player’s perspective. Both range from −1 to +1. The replay timeline always shows Player 1’s view.",
        ),
      );
      if (evidence?.kind === "sample")
        note.append(
          node(
            "p",
            "",
            "In the opening, each move gets a slice of the strip in proportion to its visits. The marker shows the draw reconstructed from this game’s seed. Draw again samples another move from the same visits and leaves the replay unchanged.",
          ),
        );
      if (evidence?.kind === "tie")
        note.append(
          node(
            "p",
            "",
            "After the opening the model plays a move with the most visits. If several moves tie, the game’s lowest action number among them comes first.",
          ),
        );
      if (expanded)
        note.append(
          node(
            "p",
            "",
            (pins.size ? "Larger dots mean more visits. Drag across the board to inspect a move. " : "") +
              "A legal move with no visits has no recorded Q value. Use the up and down arrows in the list to move between choices.",
          ),
        );
      if (Number.isFinite(f.turn_stakes))
        note.append(
          node(
            "p",
            "",
            "Stakes equal the most visited move’s Q value minus the visit-weighted average across all moves. If a turn has several decisions, their stakes add up.",
          ),
        );
      tray.append(note);
      if (sample?.tier && Number.isInteger(sample.source_iteration)) {
        tray.append(
          node(
            "p",
            "choiceSample",
            `Training replay · ${sample.tier} · Chunk ${count(sample.chunk)} · Policy iteration ${count(sample.source_iteration)} · Game seed ${sample.game_seed}`,
          ),
        );
      }
    }
    const transitioning = $("info").open;
    info(
      quiz ? `Position ${pad(round + 1)} / ${pad(challenges.length)}` : `Turn ${f.turn ?? index} · Search`,
      tray,
    );
    if (transitioning) title.focus({ preventScroll: true });
    if (expanded && (selected != null || exampleDraw !== null))
      center(rows.find((row) => buttons.get(row.id).classList.contains("drawTarget")) ?? fixed);
  }
  draw();
}
