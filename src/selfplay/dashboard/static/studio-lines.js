// Count full action sequences, including repeated plays. A path is one game.
// No board, rules or policy needs to be reconstructed to explore a branch.
import { $, node, icon, actionName } from "./studio-board.js";
import { legalVisits, rankedVisits } from "./studio-visits.js";

const count = (n) => n.toLocaleString("en");
const plural = (n, label = "game") => count(n) + " " + label + (n === 1 ? "" : "s");

function branch(parent, move) {
  return {
    parent,
    move,
    games: [],
    children: new Map(),
    finished: 0,
    depth: parent ? parent.depth + 1 : 0,
  };
}

export function lineTree(lines, sampled) {
  const root = branch(null, null);
  const levels = [[root]];
  let distinct = 0,
    lastSplit = 0,
    mostCommon = 0;
  const paths = lines.map((moves, index) => {
    const path = [root];
    root.games.push(index);
    let at = root;
    for (const move of moves) {
      const [id] = move;
      if (!Number.isInteger(id)) throw new Error("Missing action ID in this replay.");
      if (!at.children.has(id)) {
        const child = branch(at, move);
        at.children.set(id, child);
        (levels[child.depth] ??= []).push(child);
      }
      at = at.children.get(id);
      // A seeded start can change the label or the mover behind an action ID.
      if (at.move[1] !== move[1] || at.move[2] !== move[2]) at.varies = true;
      at.games.push(index);
      path.push(at);
    }
    if (at.finished++ === 0) distinct++;
    mostCommon = Math.max(mostCommon, at.finished);
    return path;
  });
  // Each game has an equal share of the height. Keep siblings together so
  // branches never cross and preserve distinct action IDs even for equal labels.
  root.top = 0;
  const counts = [];
  let ended = 0;
  for (const [k, level] of levels.entries()) {
    counts.push(ended + level.length);
    for (const at of level) {
      if (at.finished) ended++;
      let start = at.top + at.finished;
      at.mid = (at.top + at.games.length / 2) / lines.length;
      if (at.children.size + (at.finished > 0) > 1) lastSplit = k + 1;
      for (const child of [...at.children.values()].sort((a, b) => a.move[0] - b.move[0])) {
        child.top = start;
        start += child.games.length;
      }
    }
  }
  const span = Math.min(levels.length - 1, Math.max(1, lastSplit, sampled || 0));
  return { root, paths, levels, counts, distinct, span, mostCommon };
}

function rate(n, total) {
  const pct = (n / total) * 100;
  const figure = n > 0 && pct < 0.1 ? "<0.1" : pct > 99.9 && n < total ? ">99.9" : Number(pct.toFixed(1));
  return figure + "%";
}

// Only compare with this replay's own search. Matching action sequences may
// still have different starting states, legal moves or visit distributions.
export function lineSearch(path, frames, depth) {
  const frame = frames?.[depth + 1];
  if (!frame || depth < 0 || frames.length !== path.length || !Number.isInteger(frame.total_visits))
    return null;
  for (let k = 1; k <= depth + 1; k++) if (path[k].move[0] !== frames[k]?.action_id) return null;
  const complete = legalVisits(frame);
  const rows = complete.length ? complete : rankedVisits(frame);
  const total = frame.total_visits;
  if (
    !rows.some((r) => r.played && r.visits === frame.visits) ||
    rows.reduce((sum, r) => sum + r.visits, 0) > total
  )
    return null;
  const first = rows[0];
  return {
    total,
    legal: complete.length,
    counts: new Map(rows.map((r) => [r.id, r.visits])),
    unplayed:
      !path[depth].children.has(first.id) && rows.length > 1 && first.visits > rows[1].visits
        ? first
        : null,
  };
}

function button(name, action, className = "link") {
  const b = node("button", className, name);
  b.type = "button";
  b.onclick = action;
  return b;
}

function measured(tree, shell) {
  const { root, levels, span } = tree;
  const image = node("canvas"),
    guide = node("canvas");
  const source = node("div", "linePlot");
  const picker = node("input");
  picker.type = "range";
  picker.min = 0;
  picker.max = span;
  picker.step = 1;
  picker.setAttribute("aria-label", "Move in the opening");
  picker.id = "lineDepth";
  source.append(image, guide, picker);
  shell.append(source);
  const w = 1480,
    h = 328;
  image.width = guide.width = w;
  image.height = guide.height = h;
  const ctx = image.getContext("2d"),
    selected = guide.getContext("2d");
  const x = (k) => 24 + ((w - 48) * k) / Math.max(1, span);
  const y = (at) => 26 + (h - 52) * at.mid;
  function edge(g, at) {
    const from = x(at.depth - 1),
      to = x(at.depth);
    g.moveTo(from, y(at.parent));
    g.bezierCurveTo((from + to) / 2, y(at.parent), (from + to) / 2, y(at), to, y(at));
  }
  function dot(g, at, r, fill) {
    g.beginPath();
    g.arc(x(at.depth), y(at), r, 0, Math.PI * 2);
    g.fillStyle = fill;
    g.fill();
  }
  ctx.lineCap = "round";
  for (let k = 1; k <= span; k++) {
    ctx.strokeStyle = "#c5c4ba";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(k), 8);
    ctx.lineTo(x(k), h - 8);
    ctx.stroke();
    for (const at of levels[k]) {
      ctx.lineWidth = Math.min(11, 1.8 + (22 * at.games.length) / root.games.length);
      ctx.strokeStyle = at.games.length > root.games.length * 0.04 ? "#4d5049" : "#4d50496b";
      ctx.beginPath();
      edge(ctx, at);
      ctx.stroke();
    }
  }
  return {
    picker,
    paint(path, depth) {
      const at = path[Math.min(depth, path.length - 1)];
      picker.value = depth;
      picker.setAttribute(
        "aria-valuetext",
        `After ${plural(depth, "move")} · ${plural(at.games.length)} on this line`,
      );
      const g = selected;
      g.clearRect(0, 0, w, h);
      g.lineCap = "round";
      g.lineWidth = 6;
      g.strokeStyle = "#f74711";
      g.beginPath();
      for (let i = 1; i <= Math.min(span, path.length - 1); i++) edge(g, path[i]);
      g.stroke();
      g.beginPath();
      g.lineWidth = 2;
      g.moveTo(x(depth), 5);
      g.lineTo(x(depth), h - 5);
      g.stroke();
      dot(g, at, 15, "#fff9e9");
      dot(g, at, 10, "#ed3c0e");
    },
  };
}

async function records(viewer, job) {
  if (job.evaluations)
    return job.evaluations.map((tape) => {
      if (!tape?.frames)
        throw new Error("Some games in this file have no move record. View the original run in Studio.");
      return tape.frames.slice(1).map((f) => [f.action_id, f.action, f.player]);
    });
  return viewer.request(`/${job.id}/lines`);
}

export async function exploreLines(viewer, m, info) {
  const job = viewer.job;
  viewer.pause();
  const panel = node("section", "openingBook");
  const status = node("p", "muted", "Reading the evaluation games…");
  panel.append(status);
  info("Opening explorer", panel);
  try {
    const rows = await records(viewer, job);
    if (!panel.isConnected || !$("info").open || viewer.job?.id !== job.id) return;
    const tree = lineTree(rows, m.opening_moves);
    if (rows.length !== m.games || tree.distinct !== m.distinct_lines || !tree.span)
      throw new Error("The recorded moves and the result disagree. Check the original game records.");
    panel.replaceChildren();
    fill(panel, viewer, tree, m, rows);
  } catch (e) {
    panel.replaceChildren(node("p", "muted", e.message));
  }
}

function fill(panel, viewer, tree, m, lines) {
  const { paths, span, counts } = tree;
  const final = viewer.last?.startsWith("g") ? Number(viewer.last.slice(1)) - 1 : -1;
  let index = paths[final] ? final : 0;
  let depth = index === final ? Math.min(viewer.cursor - 1, span - 1, paths[index].length - 1) : 0;
  while (depth > 0 && paths[index][depth].children.size <= 1) depth--;
  depth = Math.max(0, depth);
  const job = viewer.job,
    original = viewer.frames;
  let frames = job.evaluations?.[index]?.frames ?? (index === final ? original : null);
  const pending = new Set();
  let annotate;
  // The initial comparison reuses the visible replay. Following a different
  // game loads just that recording. Scrubbing needs no additional requests.
  function selectGame(next) {
    index = next;
    frames = job.evaluations?.[index]?.frames ?? (index === final ? original : null);
    if (frames || job.evaluations || !points[index]?.available || pending.has(index)) return;
    pending.add(index);
    viewer
      .request(`/${job.id}/games/${index + 1}`)
      .then((tape) => {
        if (index !== next || !panel.isConnected || viewer.job?.id !== job.id || tape.game !== next + 1)
          return;
        frames = tape.frames;
        annotate?.();
      })
      .catch(() => {
        // The move tree still works when a replay is unavailable.
      })
      .finally(() => pending.delete(next));
  }
  const frame = original?.[0];
  const moveLabel = ([id, label]) => actionName(viewer.job.game, frame, id, label);
  const points = viewer.points;
  const number = (i) => String(i + 1).padStart(m.games > 99 ? 3 : 2, "0");
  const heading = node("div", "lineHeadline");
  const headline = node("div", "lineReading");
  async function replay(i) {
    const key = "g" + (i + 1),
      move = Math.min(depth, paths[i].length - 1);
    const id = viewer.job?.id;
    $("info").close();
    if (viewer.last !== key) await viewer.load(key, false);
    if (viewer.last === key && viewer.job?.id === id) {
      viewer.jump(move);
      $("seek").focus({ preventScroll: true });
      if ($("viewer").getBoundingClientRect().bottom < 64) $("viewer").scrollIntoView({ block: "start" });
    }
  }
  const jump = button("", () => replay(index), "primary");
  jump.id = "lineReplay";
  heading.append(headline, jump);
  const explanation = node("p", "muted lineSummary");
  const repeats =
    tree.mostCommon === 1
      ? "Every sequence was different."
      : "The most common sequence appeared in " +
        plural(tree.mostCommon) +
        " (" +
        rate(tree.mostCommon, m.games) +
        ").";
  const openingCount = counts[Math.min(counts.length - 1, m.opening_moves)];
  const opening =
    m.opening_moves > 0 && openingCount === tree.distinct && tree.distinct > 1
      ? " By move " +
        counts.indexOf(tree.distinct) +
        ", you can already tell all " +
        count(tree.distinct) +
        " sequences apart."
      : "";
  explanation.textContent =
    "A sequence counts the exact moves in order, from start to finish. " +
    repeats +
    opening +
    " Repetition alone cannot prove optimal play.";
  panel.append(explanation, heading);
  const { picker, paint } = measured(tree, panel);
  const ruler = node("div", "lineRuler");
  const back = button("Start", () => step(0));
  const readout = node("span");
  const end = button("Move " + span, () => step(span));
  ruler.append(back, readout, end);
  const trail = node("div", "lineTrack");
  const trailBack = button("", () => step(Math.min(depth, paths[index].length - 1) - 1), "link lineBack");
  trailBack.setAttribute("aria-label", "Back one move");
  trailBack.append(icon("prev"));
  const pathBar = node("div", "linePath");
  trail.append(trailBack, pathBar);
  const label = node("div", "lineLabel");
  label.setAttribute("aria-live", "polite");
  label.setAttribute("aria-atomic", "true");
  const list = node("div", "lineOptions");
  const legend = node("div", "lineLegend");
  const source = node("span");
  legend.append(source, node("span", "", "Count"), node("span", "", "Played"), node("span", "", "Visits"));
  const outcomes = node("div", "lineOutcomes");
  outcomes.setAttribute("role", "group");
  outcomes.setAttribute("aria-label", "Outcomes of games on this line");
  const caption = node("p", "lineCaption");
  const sampled = Number(m.opening_moves) || 0;
  const note =
    sampled === 1
      ? "The opening move was sampled from search visits."
      : sampled > 1
        ? `Up to ${sampled} opening moves were sampled from search visits.`
        : "";
  const directions = `Slide along the chart or choose a move. Select an outcome to replay a game. Repeats count. ${note}`;
  panel.append(ruler, trail, label, legend, list, outcomes, caption);
  function step(next, focus = false) {
    const path = paths[index];
    depth = Math.min(span, Math.max(0, next));
    const at = path[Math.min(depth, path.length - 1)];
    const sample = at.games.length;
    headline.replaceChildren(
      node("strong", "", count(counts[depth])),
      node("span", "", `${counts[depth] === 1 ? "line" : "lines"} across ${plural(m.games)}`),
    );
    jump.replaceChildren("Game " + number(index), icon("arrow"));
    jump.disabled = !points[index]?.available;
    jump.setAttribute("aria-label", `Replay game ${index + 1} from move ${at.depth}`);
    if (jump.disabled) jump.title = "This recording has no playable replay.";
    else jump.removeAttribute("title");
    paint(path, depth);
    readout.textContent = depth ? `After ${plural(depth, "move")}` : "Initial position";
    trailBack.disabled = !depth;
    const steps = lines[index].slice(0, depth).map((move, i) => {
      const tag = button(moveLabel(move), () => step(i + 1, true), "link lineMove");
      tag.dataset.p = move[2];
      tag.setAttribute("aria-label", `Move ${i + 1}, Player ${move[2] + 1}, ${tag.textContent}`);
      return tag;
    });
    pathBar.replaceChildren(...(steps.length ? steps : [node("span", "", "No moves yet")]));
    pathBar.scrollLeft = pathBar.scrollWidth;
    const done = depth === span || !at.children.size || depth >= path.length - 1;
    const follow = path[depth + 1];
    const title = done
      ? depth >= path.length - 1
        ? `Ended at move ${path.length - 1}`
        : "End of opening"
      : `Move ${depth + 1} · Player ${lines[index][depth][2] + 1}`;
    label.replaceChildren(node("b", "", title), node("span", "", plural(sample) + " on this line"));
    const options = [...at.children.values()].sort(
      (a, b) => b.games.length - a.games.length || a.move[0] - b.move[0],
    );
    const labels = options.map((item) => (item.varies ? "Action " + item.move[0] : moveLabel(item.move)));
    const rows = done
      ? []
      : options.map((child, i) => {
          const n = child.games.length,
            active = child === follow;
          const name =
            labels.indexOf(labels[i]) !== labels.lastIndexOf(labels[i])
              ? labels[i] + " · " + child.move[0]
              : labels[i];
          const b = button(
            "",
            () => {
              if (!active) selectGame(child.games.find((j) => points[j]?.available) ?? child.games[0]);
              else if (!frames) selectGame(index);
              step(depth + 1, true);
            },
            "lineOption",
          );
          b.dataset.action = child.move[0];
          if (active) b.setAttribute("aria-current", "true");
          b.setAttribute(
            "aria-label",
            `${name} · ${plural(n)} of ${count(sample)}. Follow move ${depth + 1}`,
          );
          const rail = node("span", "lineRail"),
            fill = node("i");
          fill.style.width = (100 * n) / sample + "%";
          rail.append(fill);
          b.append(
            node("strong", "", name),
            rail,
            node("b", "", count(n)),
            node("span", "", rate(n, sample)),
            node("span", "lineShare"),
            icon("next"),
          );
          return b;
        });
    if (!rows.length)
      rows.push(
        node(
          "p",
          "lineEnd",
          depth >= path.length - 1
            ? "This replay ends here. Go back to explore another move."
            : "Replay the rest of the game or go back to explore another move.",
        ),
      );
    list.replaceChildren(...rows);
    list.scrollTop = 0;
    legend.hidden = true;
    caption.textContent = directions;
    annotate = done
      ? null
      : () => {
          const search = lineSearch(path, frames, depth);
          if (!search || !legend.hidden) return;
          legend.hidden = false;
          const game = "Game " + number(index);
          const { total, counts, unplayed } = search;
          source.textContent = game;
          if (sampled > depth) source.append(node("small", "", " · Sampled"));
          rows.forEach((b, i) => {
            const visits = counts.get(options[i].move[0]);
            const share = b.querySelector(".lineShare");
            const detail =
              visits == null ? "visit count unavailable" : `${count(visits)} of ${count(total)} visits`;
            share.textContent = visits == null ? "—" : rate(visits, total);
            if (visits != null)
              b.querySelector(".lineRail").style.setProperty("--visit", (100 * visits) / total + "%");
            b.title = `${game} · ${detail}`;
            b.setAttribute("aria-label", b.getAttribute("aria-label") + ". " + b.title);
          });
          caption.textContent = "";
          if (unplayed) {
            const name = actionName(job.game, frames[depth], unplayed.id);
            caption.append(
              node(
                "strong",
                "",
                `${name} drew ${count(unplayed.visits)} of ${count(total)} visits in ${game}. No game on this line played it next. `,
              ),
            );
          }
          if (
            search.legal > 1 &&
            options.length === search.legal &&
            options.every((c) => counts.has(c.move[0]))
          ) {
            caption.append(
              node(
                "strong",
                "",
                "All " +
                  count(search.legal) +
                  " legal choices in " +
                  game +
                  " appeared across these " +
                  plural(sample) +
                  ". ",
              ),
            );
          }
          if (at.finished) caption.append(plural(at.finished) + " ended here. ");
          caption.append(
            `Bars count games with the same moves so far, including repeats. Dots show ${game}’s visit shares.`,
          );
          if (options.some((child) => !counts.has(child.move[0])))
            caption.append(" A dash marks an unavailable count.");
        };
    annotate?.();
    const groups = [
      ["P1 wins", 0],
      ["Draws", null],
      ["P2 wins", 1],
    ];
    if (at.games.some((i) => points[i].truncated)) groups.push(["Move limit", "limit"]);
    outcomes.replaceChildren(
      ...groups.map(([name, who]) => {
        const games = at.games.filter((i) => (points[i].truncated ? "limit" : points[i].winner) === who);
        const target = games.find((i) => points[i].available);
        const b = button(name, () => replay(target), "link");
        const total = plural(games.length);
        b.append(node("strong", "", count(games.length)));
        b.disabled = target == null;
        b.title = name + " · " + total + (target != null ? " · View Game " + number(target) : "");
        b.setAttribute("aria-label", b.title);
        return b;
      }),
    );
    if (focus) {
      const target = list.querySelector('[aria-current="true"]') || (!jump.disabled ? jump : picker);
      target.focus({ preventScroll: true });
      if (list.contains(target)) list.scrollTop = Math.max(0, target.offsetTop - list.clientHeight / 2);
    }
  }
  picker.oninput = () => step(Number(picker.value));
  step(depth);
}
