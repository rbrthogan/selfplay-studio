// The server plays the submitted moves. Only its public position reaches the board.
import { checkedDefense, checkedReplies, followWins, markReplies } from "./studio-replies.js";
import { mountPiece, visibleBoard } from "./studio-pieces.js";
import { playChess } from "./studio-chess.js";
import { firstCheckHint, planPicker } from "./studio-plans.js";
import { visitPercent } from "./studio-visits.js";
import { $, icon, node } from "./studio-board.js";
import { gobbletTable } from "./studio-gobblet.js";
import { canopyKey, canopyTable, flocks } from "./studio-canopy.js";
import { animateStone, columnBoard, defaultFinish, palettes, playerColors, transition, withLayout } from "./studio-position.js";
import { paintTray } from "./studio-print.js";
import { dialMarks, drawDial, ringBoard, ringName, ringSteps, shiftedColumn } from "./studio-rings.js";

const column = (n) => String.fromCharCode(65 + n);
const result = { p1: "Player 1 wins", p2: "Player 2 wins", draw: "Draw", limit: "Move limit reached" };

// A draft without a Markdown heading uses its first 80 characters as the title.
export function playTitle(title) {
  return /^(.{1,36}?) is (?:a|an) .{0,52}?\bgame\b/i.exec(title)?.[1] || title;
}

const color = (state, player) => (player === state.black_player ? "Black" : "White");

// Adapt a live turn to the same mover and action fields carried by the replay.
export function playTransition(previous, next) {
  if (!previous || next.moves.length !== previous.moves.length + 1) return;
  return transition(previous.frame, {
    ...next.frame, action_id: next.moves.at(-1), player: previous.player,
  }, next.game);
}

function moveFeedback(previous, next, layout, motion) {
  if (next.outcome || !previous || next.moves.length !== previous.moves.length + 1) return "";
  if (next.black_player != null && previous.black_player != null && previous.black_player !== next.black_player)
    return `Colors swapped. Player ${next.player + 1} now plays ${color(next, next.player)}.`;
  if (!motion?.slides.size && !motion?.exits.size) return "";
  const { slides, exits } = motion;
  const name = layout.location;
  const id = next.moves.at(-1);
  const move = tryLayout(previous).targets.has(id) ? name(id) : "This move";
  const total = slides.size + exits.size;
  if (layout.columns && exits.size) return `${move} shifted down. The bottom stone left the board.`;
  if (total > 1) return `${move} moved ${total} stones${exits.size ? ", " + exits.size + " off the board" : ""}.`;
  if (exits.size) return `${move} pushed ${name(exits.keys().next().value)} off the board.`;
  const [end, { start }] = slides.entries().next().value;
  return motion.pushed
    ? `${move} pushed the stone at ${name(start)} to ${name(end)}.`
    : `The stone at ${name(start)} moved to ${name(end)}.`;
}

// A numeric action is only a board coordinate if the game actually says so.
export function tryLayout({ game, frame, legal }) {
  const board = frame.board || [];
  const rows = board.length,
    cols = Math.max(0, ...board.map((r) => r.length));
  const dial = ringBoard(frame);
  const columns = columnBoard(game, frame);
  const cells = ["tictactoe", "othello", "go9x9"].includes(game) || frame.action_layout === "cells";
  const targets = new Set(
    legal.filter((id) => {
      if (columns) return id < cols;
      const piece = board[Math.floor(id / cols)]?.[id % cols];
      return cells && piece != null && piece !== 3;
    }),
  );
  // Keep the full set in a native picker on dense boards with tiny touch targets.
  const dense = dial ? 2 * dial.edge > 11 : Math.max(cols, rows) > 10;
  const menu = dense ? legal : legal.filter((id) => !targets.has(id));
  const location = (id) => {
    if (columns) return "Column " + column(id);
    const y = Math.floor(id / cols),
      x = id % cols;
    if (dial && cols === 12) {
      const row = ringName(rows, y) + (rows === 3 ? " ring" : "");
      return `${row} · ${x || 12} o’clock`;
    }
    const letter = game === "go9x9" ? "ABCDEFGHJ"[x] : column(x);
    return letter + (game === "tictactoe" || game === "othello" ? y + 1 : rows - y);
  };
  const grid = game === "designed" && cells && !dial && !dense;
  return { rows, cols, dial, columns, targets, menu, location, grid };
}

// Show the socket before and after the turn even when motion is reduced.
export function turnHint(state, layout) {
  const { moves, outcome, frame } = state;
  if (state.game === "gobblet") {
    if (outcome === "draw") return moves.length >= state.max_moves ? "Move limit reached." : "The same sequence was played three times.";
    if (outcome) return state.player === (outcome === "p1" ? 0 : 1)
      ? "Lifting that piece uncovered a winning line for your opponent."
      : "Four in a row. Undo to try a different finish.";
    return "Line up four to win. A board piece can cover any smaller piece. Play the front piece of a stack on an empty square unless you can cover one of your opponent’s three in a row.";
  }
  if (state.game === "canopy") {
    if (outcome === "draw") return "No line after 60 moves. Start over for a new game.";
    if (outcome) return state.player === (outcome === "p1" ? 0 : 1)
      ? "Moving the top owl uncovered a winning line for the other flock."
      : "Three visible owls in a row. Undo to try a different finish.";
    return "Pick an owl from your row or the board. Land on an empty nest or a smaller owl. Line up three to win. Only S and M fit the sun.";
  }
  if (outcome === "limit") return "The game reached the move limit.";
  if (outcome) return "Undo a move to try a different ending.";
  if (frame.selected_cell != null && layout.targets.size)
    return layout.location(frame.selected_cell) + " selected. Choose the next space.";
  if (state.black_player != null && state.labels.some((s) => /^swap colou?rs$/i.test(s))) {
    const side = color(state, state.player).toLowerCase();
    return `Place a ${side} stone or swap colors. Swapping gives Player ${2 - state.player} the next turn.`;
  }
  if (state.play_hint) return state.play_hint;
  if (state.black_player != null && layout.targets.size)
    return "Choose an empty space to place a stone. Play both sides.";
  if (frame.fen) return "Pick a piece, then a marked square. You can also choose a move below.";
  if ((frame.stacks || frame.piece_types) && state.notes) return state.notes;
  if (!layout.targets.size) return state.notes || "Choose a move. Play both sides.";
  const id = moves.at(-1),
    y = Math.floor(id / layout.cols);
  if (frame.action_layout === "cells" && layout.dial && y < layout.rows && ringSteps(frame, y)) {
    const x = id % layout.cols;
    const end = shiftedColumn(frame, y, x);
    if (layout.cols === 12)
      return layout.location(id).split(" · ")[0] + " · " + (x || 12) + " → " + (end || 12) + " o’clock";
    return layout.location(id) + " → " + layout.location(y * layout.cols + end);
  }
  return (
    (layout.columns ? "Pick a column." : layout.dial ? "Pick a socket." : "Choose a legal space.") +
    " Play both sides."
  );
}

// The labels are shares of the whole new search, even if only five moves are shown.
// Use the current position to label actions. A rotating board can move the piece
// away from the socket after the move.
export function hintRows(state, reply) {
  const { location, targets } = tryLayout(state);
  return (reply.candidates || [])
    .filter(({ id }) => state.legal.includes(id))
    .map(({ id, visits, value }) => ({
      id,
      name: targets.has(id) ? location(id) : state.labels[state.legal.indexOf(id)] || "Action " + id,
      picked: id === reply.action,
      visits,
      percent: visitPercent(visits, reply.total),
      value,
    }));
}

function markHints(board, list, guide, state, reply, play) {
  const { targets, menu, columns } = tryLayout(state);
  const rows = hintRows(state, reply);
  const best = rows.find((row) => row.picked);
  if (!best) {
    guide.textContent = "This search recorded no move visits.";
    return;
  }
  const tied = rows.some((row) => !row.picked && row.visits === best.visits);
  const label = (row) => `${row.name} · ${row.visits} of ${reply.total} visits`;
  const summary = label(best) + (tied ? " · tied for first" : " · most visited");
  guide.textContent = summary;
  const detail = (row) => {
    guide.textContent = label(row) + (Number.isFinite(row.value) ? ` · Q ${row.value.toFixed(2)}` : "");
  };
  const reset = () => {
    guide.textContent = summary;
  };
  // On dense boards and for non-spatial actions there is always a large
  // keyboard/touch target, even when the candidate cannot be drawn.
  const needsList = menu.length === state.legal.length || rows.some(({ id }) => !targets.has(id));
  list.hidden = !needsList;
  for (const [rank, row] of rows.entries()) {
    const button = board.querySelector(`[data-action="${row.id}"]`);
    const slot = columns
      ? [...(button?.querySelectorAll('[data-n="0"]') || [])].at(-1) || button?.querySelector(".trySlot")
      : button;
    const elements = [];
    if (slot) {
      const pin = node("span", "tryHintPin", row.percent);
      pin.setAttribute("aria-hidden", "true");
      pin.style.setProperty("--share", row.visits / reply.total + "turn");
      pin.style.setProperty("--rank", rank);
      if (row.picked) pin.classList.add("tryPick");
      slot.append(pin);
      elements.push(button);
    }
    if (needsList) {
      const action = node("button");
      action.type = "button";
      action.append(node("span", "", row.name), node("b", "", row.percent));
      action.style.setProperty("--share", (100 * row.visits) / reply.total + "%");
      action.onclick = () => play(row.id);
      list.append(action);
      elements.push(action);
    }
    for (const target of elements) {
      target.dataset.bare = target.getAttribute("aria-label") || row.name;
      target.title = label(row);
      target.setAttribute(
        "aria-label",
        target.dataset.bare +
          " · " +
          row.percent +
          " of search visits" +
          (row.picked ? " · model choice" : ""),
      );
      target.onfocus = () => detail(row);
      target.onpointerenter = (event) => {
        if (event.pointerType === "mouse") detail(row);
      };
      target.onblur = target.onpointerleave = reset;
    }
  }
}

function clearHints(board, list) {
  list.hidden = true;
  list.replaceChildren();
  for (const pin of board.querySelectorAll(".tryHintPin,.replyPin")) pin.remove();
  for (const button of board.querySelectorAll("[data-bare]")) {
    button.title = button.dataset.bare;
    button.setAttribute("aria-label", button.dataset.bare);
    delete button.dataset.bare;
    button.onfocus = button.onpointerenter = button.onblur = button.onpointerleave = null;
  }
}

function item(tag, id, label) {
  const element = node(tag, "", label);
  element.id = id;
  return element;
}

function control(id, label, action) {
  const button = item("button", id, label);
  button.type = "button";
  button.onclick = action;
  return button;
}

// The board takes one tab stop. Arrows skip occupied or otherwise unavailable moves.
export function nextTarget(layout, current, key) {
  const { targets, cols, columns } = layout;
  const ids = [...targets].sort((a, b) => a - b);
  if (key === "Home") return ids[0];
  if (key === "End") return ids.at(-1);
  const sign = key === "ArrowLeft" || key === "ArrowUp" ? -1 : 1;
  const radial = !columns && (key === "ArrowUp" || key === "ArrowDown");
  const group = radial ? ids.filter((n) => n % cols === current % cols) : ids;
  return group[(group.indexOf(current) + sign + group.length) % group.length];
}

function tabletop(holder, state, layout, previous, play, anchor, motion, marks, colors) {
  const { game, frame } = state;
  if (game === "canopy" || game === "gobblet") {
    const render = game === "gobblet" ? gobbletTable : canopyTable;
    return render(holder, { ...frame, action_id: state.moves.at(-1) }, {
      prior: previous && { ...previous.frame, action_id: previous.moves.at(-1) },
      animate: state.moves.length === previous?.moves.length + 1,
      undo: state.moves.length === previous?.moves.length - 1,
      legal: state.legal, player: state.player, play,
    });
  }
  const { cols, rows, dial, columns, targets, location, grid } = layout;
  if (frame.fen) return playChess(holder, state, play);
  if (!cols) {
    holder.replaceChildren(node("pre", "", frame.text));
    return;
  }
  const tray = node("div", dial ? "tryFace tryDial" : "tryFace");
  if (grid) tray.classList.add("tryGrid");
  if (columns) tray.classList.add("tryColumns");
  const width = dial ? 2 * dial.edge : cols;
  tray.style.setProperty("--units", width);
  tray.style.setProperty("--ratio", dial ? 1 : cols / rows);
  const forward = state.moves.length === previous?.moves.length + 1;
  const undo = state.moves.length === previous?.moves.length - 1;
  const win = new Set(frame.winning);
  const action = (id, name, className) => {
    const active = targets.has(id);
    const part = node(active ? "button" : "span", className);
    part.setAttribute("aria-label", name);
    if (!active) {
      part.setAttribute("role", "img");
      return part;
    }
    part.type = "button";
    part.dataset.action = id;
    part.tabIndex = id === anchor ? 0 : -1;
    part.title = name;
    part.onclick = () => play(id);
    return part;
  };
  const cell = (y, x) => {
    const n = frame.board[y][x],
      id = y * cols + x;
    const piece = n === 1 ? "Player 1" : n === -1 ? "Player 2" : n === 2 ? "Blocked" : "Empty";
    const side = state.black_player != null && Math.abs(n) === 1 ? color(state, n === 1 ? 0 : 1) + " · " : "";
    const name = location(id) + " · " + side + piece + (win.has(id) ? " · winning pattern" : "");
    const slot = columns ? node("span", "trySlot") : action(id, name, "trySlot");
    slot.dataset.n = n;
    if (win.has(id)) slot.classList.add("tryWinner");
    if (dial) {
      const p = dial.at(y, x);
      slot.style.left = 50 + (100 * p.x) / width + "%";
      slot.style.top = 50 - (100 * p.y) / width + "%";
    }
    let stone;
    if (n === 1 || n === -1) {
      if (frame.stacks || frame.piece_types) {
        mountPiece(slot, frame, id, colors, forward && state.moves.at(-1) === id, win.has(id));
        return slot;
      }
      stone = node("i", "tryStone");
      stone.setAttribute("aria-hidden", "true");
      if (frame.kings?.includes(id)) stone.textContent = "♛";
      if (marks?.has(id)) stone.classList.add("lastStone");
      if (motion?.mark.has(id)) {
        stone.classList.add("tryNew");
      }
      slot.append(stone);
    }
    if (motion) animateStone(slot, stone, motion, id, 0.84);
    return slot;
  };

  if (dial) {
    const canvas = node("canvas");
    canvas.setAttribute("aria-hidden", "true");
    canvas.width = canvas.height = 1024;
    const dialFrame = {
      ...frame,
      action_id: state.moves.at(-1),
      outcome: { p1: 1, p2: -1 }[state.outcome],
    };
    drawDial(canvas, dial, "#f5d296", "#a47d4a", dialMarks(dialFrame, dial, win), true);
    tray.append(canvas);
    frame.board.forEach((row, y) => {
      const ring = node("div", "tryRing");
      const steps = forward ? -ringSteps(frame, y) : undo ? ringSteps(previous.frame, y) : 0;
      if (steps) {
        ring.classList.add("tryTurn");
        ring.style.setProperty("--rotation", steps / cols + "turn");
      }
      row.forEach((_, x) => ring.append(cell(y, x)));
      tray.append(ring);
    });
  } else if (columns) {
    for (let x = 0; x < cols; x++) {
      const stones = frame.board
        .map((row) => row[x])
        .reverse()
        .filter(Boolean)
        .map((n) => (n === 1 ? "1" : "2"));
      const name =
        location(x) + (stones.length ? " · players from bottom " + stones.join(", ") : " · empty");
      const stack = action(x, name, "tryColumn");
      stack.append(node("b", "", column(x)));
      for (let y = 0; y < rows; y++) stack.append(cell(y, x));
      tray.append(stack);
    }
  } else {
    frame.board.forEach((row, y) => {
      const line = node("div", "tryRow");
      if (grid) line.dataset.rank = rows - y;
      row.forEach((_, x) => line.append(cell(y, x)));
      tray.append(line);
    });
    if (grid) {
      const files = node("div", "tryFiles");
      files.setAttribute("aria-hidden", "true");
      for (let x = 0; x < cols; x++) files.append(node("span", "", column(x)));
      tray.append(files);
    }
  }
  tray.onfocusin = (event) => {
    if (!event.target.hasAttribute("data-action")) return;
    for (const button of tray.querySelectorAll("button"))
      button.tabIndex = button === event.target ? 0 : -1;
  };
  tray.onkeydown = (event) => {
    if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const id = nextTarget(layout, Number(event.target.dataset.action), event.key);
    tray.querySelector(`[data-action="${id}"]`)?.focus();
  };
  holder.replaceChildren(tray);
}

const validAction = (n) => Number.isInteger(n) && n >= 0 && n < 2 ** 31;

// Retain the inspected action IDs only for this draft. A player may be
// watching a training sample or a different game while another file loads.
export function captureLine(viewer, id) {
  const { frames, cursor, last } = viewer;
  if (viewer.loading || viewer.job?.id !== id || !/^g[1-9]\d*$/.test(last)) return;
  if (!Number.isInteger(cursor) || cursor < 1 || cursor > 512 || cursor >= frames.length) return;
  const moves = frames.slice(1, cursor + 1).map((frame) => frame.action_id);
  if (!moves.every(validAction)) return;
  const frame = frames[cursor];
  if (!Array.isArray(frame.board)) return;
  const outcome =
    cursor === frames.length - 1 ? { 1: "p1", "-1": "p2", 0: "draw" }[frame.outcome] || "limit" : null;
  return { number: Number(last.slice(1)), moves, board: visibleBoard(frame), outcome };
}

// The rules worker returns the complete line, including the recorded prefix.
// Only a defense test on the recorded line should jump to the archived finish.
export function playtestRevision(viewer, { id, number, move, defense }) {
  const frames = viewer.frames;
  const current = () =>
    typeof viewer.revise === "function" &&
    !viewer.loading &&
    viewer.job?.id === id &&
    viewer.last === "g" + number &&
    viewer.frames === frames;
  if (!current() || !Number.isSafeInteger(number) || number < 1) return;
  if (!Number.isInteger(move) || move < 0 || move >= 512 || move >= frames.length - 1) return;
  return ({ game_number, start, moves, max_moves, frame, outcome }) => {
    if (
      !current() ||
      game_number !== number ||
      start !== move ||
      !Array.isArray(moves) ||
      moves.length < move ||
      moves.length > 512 ||
      !Number.isInteger(max_moves) ||
      moves.length > max_moves
    )
      return;
    let branchAt = 0;
    for (const [i, action] of moves.entries()) {
      if (!validAction(action)) return;
      if (branchAt) continue;
      const recorded = frames[i + 1]?.action_id;
      if (!validAction(recorded)) return;
      if (action !== recorded) branchAt = i + 1;
    }
    if (!branchAt) {
      if (!defense) return;
      return {
        apply() {
          if (!current()) return;
          viewer.jump(frames.length - 1);
          viewer.revise?.();
        },
      };
    }
    if (branchAt <= move || !Array.isArray(frame?.board)) return;
    if (outcome !== null && (typeof outcome !== "string" || !Object.hasOwn(result, outcome))) return;
    const line = { number, branchAt, moves: [...moves], board: visibleBoard(frame), outcome };
    return { branchAt, apply: () => current() && viewer.revise(line) };
  };
}

export function lineNote(line, position) {
  if (
    !line?.board ||
    position.moves.length !== line.moves.length ||
    !position.moves.every((move, i) => move === line.moves[i])
  )
    return "";
  if (visibleBoard(position.frame) !== line.board)
    return "These action IDs now leave a different board.";
  if (position.outcome === line.outcome)
    return line.outcome
      ? "Same board and result at this move."
      : "Same board. Play on or try another move.";
  if (line.outcome && !position.outcome) {
    const n = position.legal.length;
    const ended = line.branchAt ? "Your variation ended here. " : "The original ended here. ";
    return ended + (n === 1 ? "One legal move remains." : n + " legal moves remain.");
  }
  if (!line.outcome)
    return line.branchAt
      ? "Your variation was still in play here."
      : "The original continued past this move.";
  const source = line.branchAt ? "Your variation" : "Earlier game";
  return "Same board, different result. " + source + " · " + result[line.outcome];
}

export function tryRules(markdown, request, origin = null, line = null, editPlaytest = null) {
  const prior = document.getElementById("tryRules");
  if (prior?.open) return;
  prior?.remove();
  const controller = new AbortController();
  const box = item("dialog", "tryRules");
  box.setAttribute("aria-labelledby", "tryHeading tryTitle");
  const board = item("div", "tryBoard");
  board.setAttribute("role", "group");
  board.setAttribute("aria-label", "Test board. Use the arrow keys to choose a move and Enter to play.");
  const start = origin?.move ?? 0;
  // Retain the last-move marker through branching, undo and reset without
  // replaying an animation or shipping a private history back to the browser.
  const markers = new Map([[start, origin?.mark]]);
  const defense = origin?.defense;
  const initialHeading = defense
    ? `Game ${origin.number} · Before move ${start + 1}`
    : origin
      ? `Game ${origin.number} · From move ${start}`
      : line && !line.number
        ? line.moves.length
          ? `Playtest · Move ${line.moves.length}`
          : "Playtest"
        : line?.branchAt
          ? `Your variation · Move ${line.moves.length}`
          : line
            ? `Game ${line.number} · Testing move ${line.moves.length}`
            : "Try the rules";
  const heading = item("div", "tryHeading", initialHeading);
  heading.tabIndex = -1;
  heading.autofocus = true;
  const title = item("h2", "tryTitle");
  const close = control("tryClose", "", () => box.close());
  close.setAttribute("aria-label", "Close rules test");
  close.append(icon("close"));
  const head = node("div", "tryHeader");
  head.append(heading, title, close);

  const status = item("h3", "tryMoveStatus", "Opening the board…");
  status.setAttribute("role", "status");
  const count = item("div", "tryCount");
  const guide = item("p", "tryGuide");
  const hintList = item("div", "tryOptions");
  guide.setAttribute("aria-live", "polite");
  hintList.setAttribute("role", "group");
  hintList.setAttribute("aria-label", "Top moves by share of search visits");
  hintList.hidden = true;
  const turn = node("div", "trySide");
  turn.append(status, count, guide, hintList);
  const choice = item("div", "tryChoice");
  const select = item("select", "tryAction");
  select.setAttribute("aria-label", "Legal action");
  const submit = control("tryPlay", "Play", () => play(Number(select.value)));
  choice.append(select, submit);
  const error = item("p", "tryError");
  error.className = "notice";
  error.setAttribute("role", "alert");
  const tools = node("div", "tryActions");
  const undo = control("tryUndo", "Undo move", () => load(state.moves.slice(0, -1)));
  const reset = control("tryReset", origin ? "Reset line" : "Start over", () => load([]));
  reset.prepend(icon("reset"));
  const back = control(
    "tryReturn",
    origin
      ? "Back to replay"
      : line?.build
        ? "Done"
        : line?.comparison
          ? "Back to comparison"
          : "Back to draft",
    () => box.close(),
  );
  back.className = origin ? "link" : "primary";
  const inspect = control("tryScan", "", () => {
    if (busy || !state || state.outcome) return;
    if (inspect.getAttribute("aria-expanded") === "true") toggleHints(false);
    else if (scan && !scan.following) showScan();
    else load(state.moves, false, false, true);
  });
  const recorded = control("tryRecorded", "", () => {
    if (!busy && !recorded.hidden) play(Number(recorded.dataset.move));
  });
  recorded.hidden = true;
  const scanLabel = node("span", "", "Check replies");
  inspect.append(icon("find"), scanLabel);
  inspect.hidden = true;
  inspect.title = "Use the rules to check every move and every immediate reply. No model is needed.";
  inspect.setAttribute("aria-expanded", "false");
  inspect.setAttribute("aria-controls", "tryBoard tryCount tryGuide");
  const model = item("div", "tryModel");
  const hints = control("tryHints", "Show hints", () => {
    if (busy) return;
    if (!held) return load(state.moves, true, true);
    toggleHints(hints.getAttribute("aria-expanded") !== "true");
  });
  hints.title = "See the final model’s search visits before playing. This runs a fresh search on the CPU.";
  hints.setAttribute("aria-expanded", "false");
  hints.setAttribute("aria-controls", "tryBoard tryGuide tryOptions");
  const agent = control("tryAgent", "Let model play", () => {
    if (busy) return;
    if (held) show(held);
    else load(state.moves, true);
  });
  agent.className = "primary";
  agent.title = "The final model plays its most visited move after a fresh CPU search.";
  model.append(hints, agent);
  model.hidden = true;
  const record = item("details", "tryRecord");
  const text = node("textarea");
  text.readOnly = true;
  text.setAttribute("aria-label", "Example for spec.tests");
  text.onfocus = () => text.select();
  record.append(
    node("summary", "", "Test case"),
    node("p", "", "Copy this example into spec.tests to check the same outcome during validation."),
    text,
  );
  const footer = node("div", "tryFoot");
  let revision;
  const revise = control("tryRevise", "Edit and compare", () => {
    if (busy || !box.open || !revision) return;
    box.close();
    revision.apply();
  });
  revise.hidden = true;
  footer.append(record, back);
  if (origin?.revision || editPlaytest) footer.append(revise);
  tools.append(error, choice, inspect);
  if (defense) tools.append(recorded);
  tools.append(model, undo, reset, footer);
  choice.hidden = record.hidden = error.hidden = true;
  reset.disabled = undo.disabled = true;
  box.append(head, board, turn, tools);
  document.body.append(box);
  box.onclose = () => {
    controller.abort();
    box.remove();
  };
  box.onclick = (event) => {
    if (event.target !== box) return;
    const r = box.getBoundingClientRect();
    if (
      event.clientX < r.left ||
      event.clientX > r.right ||
      event.clientY < r.top ||
      event.clientY > r.bottom
    )
      box.close();
  };
  // Hold just this position’s answer. Showing the advice never advances
  // the displayed line, and applying it never asks for a second search.
  let busy = false,
    inspected = null,
    held = null,
    scan = null,
    clearMenu = null,
    instruction = "",
    countText = "",
    state;
  function showScan() {
    toggleHints(false);
    if (state.game === "canopy" || state.game === "gobblet") choice.hidden = false;
    inspect.setAttribute("aria-expanded", "true");
    scanLabel.textContent = scan.following ? "Hide wins" : "Hide replies";
    clearMenu = markReplies(
      board,
      guide,
      count,
      select,
      submit,
      tryLayout(state),
      scan,
      state === inspected,
    );
  }
  function toggleHints(visible) {
    if (state?.game === "canopy" || state?.game === "gobblet") choice.hidden = true;
    clearMenu?.();
    clearMenu = null;
    clearHints(board, hintList);
    inspect.setAttribute("aria-expanded", "false");
    scanLabel.textContent = "Check replies";
    guide.textContent = instruction;
    count.textContent = countText;
    hints.setAttribute("aria-expanded", String(visible));
    hints.textContent = visible ? "Hide hints" : "Show hints";
    if (visible) markHints(board, hintList, guide, state, held.reply, play);
  }
  function play(id) {
    if (busy || !state?.legal.includes(id) || state.outcome) return;
    if (held?.reply.action === id) show({ ...held, reply: null });
    else load([...state.moves, id]);
  }
  function show(next) {
    const { moves, game, player, outcome, legal, labels } = next;
    if (game === "canopy") {
      turn.querySelector(".canopyKey")?.remove();
      if (!outcome) turn.append(canopyKey(next.frame.stacks));
    }
    const follow = inspect.getAttribute("aria-expanded") === "true" ? followWins(state, next, scan) : null;
    next.frame = withLayout(next.frame, state?.frame ?? origin?.first ?? next.frame);
    const layout = tryLayout(next);
    const { targets, dial, menu } = layout;
    const focus = document.activeElement;
    const fromBoard = board.contains(focus) || hintList.contains(focus);
    const old = Number(focus?.dataset.action);
    const first = targets.has(old)
      ? old
      : ([...targets].find((id) => id > old) ?? targets.values().next().value);
    box.dataset.game = dial ? "rings" : game;
    box.dataset.player = outcome || "p" + (player + 1);
    box.classList.toggle("tryMapped", layout.grid || layout.columns);
    const finish = origin?.finish || defaultFinish(game, next.frame);
    box.dataset.finish = finish;
    const colors = playerColors(next.frame, palettes[finish]);
    for (const [key, index] of [["--p1", 0], ["--p2", 1], ["--tray", 3]]) {
      if (!dial && (game === "designed" || layout.columns)) box.style.setProperty(key, colors[index]);
      else box.style.removeProperty(key);
    }
    title.textContent = playTitle(next.title);
    title.title = next.title;
    if (next.black_player == null) delete box.dataset.black;
    else box.dataset.black = next.black_player;
    const actor = next.black_player == null ? `Player ${player + 1}` : color(next, player);
    status.textContent = result[outcome] || actor + " to move";
    if (game === "gobblet" && outcome !== "draw")
      status.textContent = outcome ? (outcome === "p1" ? "Black wins" : "White wins") : (player ? "White" : "Black") + " to move";
    if (game === "canopy" && outcome !== "draw")
      status.textContent = outcome ? flocks[outcome === "p1" ? 0 : 1] + " wins" : flocks[player] + " to move";
    count.removeAttribute("title");
    count.textContent =
      `${moves.length} / ${next.max_moves} ${game === "designed" ? "decisions" : "moves"}` +
      (outcome ? "" : ` · Turn ${next.turn}`);
    if (next.black_player != null) {
      count.title = count.textContent;
      const winner = { p1: 0, p2: 1 }[outcome];
      count.textContent = outcome
        ? (winner == null ? "" : color(next, winner) + " · ") + moves.length + " decisions"
        : `Player ${player + 1} · Turn ${next.turn}`;
    }
    const motion = playTransition(state, next);
    const hint = lineNote(line, next) || moveFeedback(state, next, layout, motion) || turnHint(next, layout);
    guide.textContent = hint;
    if (origin) {
      model.hidden = !!outcome;
      agent.textContent = "Let model play";
      if (next.reply) {
        const { player, action, label, visits, total } = next.reply;
        const where = tryLayout(state).targets.has(action)
          ? layout.location(action)
          : state.labels[state.legal.indexOf(action)] || label;
        guide.textContent = `Model played ${where} for P${player + 1}.\n${visits} of ${total} visits · most visited move`;
      } else if (moves.length === start) {
        guide.textContent = "Try a move for either side. Your results stay unchanged.";
      } else if (!outcome) {
        guide.textContent = hint.replace(" Play both sides.", "");
      }
    }
    instruction = guide.textContent;
    countText = count.textContent;
    held = null;
    scan = next === inspected ? inspected.scan : follow;
    if (defense && inspected) {
      // Only offer the recorded reply while the moves match the archived game.
      const suffix = moves.slice(start);
      const onLine =
        suffix.length <= 2 && suffix.every((id, i) => id === (i ? defense.reply : defense.played));
      const action = suffix.length ? defense.reply : defense.played;
      recorded.hidden = !onLine || suffix.length >= 2 || !!outcome || !legal.includes(action);
      if (!recorded.hidden) {
        recorded.dataset.move = String(action);
        recorded.replaceChildren(
          icon("play"),
          node("span", "", suffix.length ? "Play winning reply" : `Replay move ${start + 1}`),
        );
        recorded.title = "Play the recorded " + (targets.has(action) ? layout.location(action) : "move");
      }
      undo.hidden = reset.hidden = !suffix.length;
      model.hidden = !!outcome || onLine;
    }
    if (origin?.revision) {
      revision = origin.revision(next);
      revise.hidden = !revision;
      const branch = revision?.branchAt;
      heading.textContent = branch ? `Your variation · Move ${moves.length}` : initialHeading;
      revise.textContent = branch ? "Retest this variation" : "Edit and compare";
      revise.title = branch
        ? "Take your moves into the draft. The saved game and scores stay unchanged."
        : "Replay the original finish after changing a rule.";
    } else if (editPlaytest) {
      // Only a successful reply contributes a test sequence. Never carry the
      // previous build ID into the editor when asking to implement a change.
      const saved =
        moves.length && moves.length <= 512 && moves.every(validAction) && Array.isArray(next.frame?.board);
      revision = saved
        ? {
            apply: () =>
              editPlaytest({ moves: [...moves], outcome, board: visibleBoard(next.frame) }),
          }
        : null;
      revise.hidden = !revision;
      revise.textContent = "Edit and retest";
      revise.title = "Change the rules and play these moves again.";
      heading.textContent = moves.length ? `Playtest · Move ${moves.length}` : "Playtest";
      back.className = revision ? "link" : "primary";
    }
    inspect.hidden = !!outcome || !legal.length || (legal.length > 64 && !scan);
    toggleHints(false);
    if (motion) markers.set(moves.length, motion.mark);
    tabletop(board, next, layout, state, play, first, motion, markers.get(moves.length), colors);
    if (!recorded.hidden) {
      const match = board.querySelector(`[data-action="${recorded.dataset.move}"]`);
      match?.classList.add("tryRecordedTarget");
    }
    state = next;
    undo.disabled = reset.disabled = moves.length <= start;
    choice.hidden = !!outcome || !menu.length;
    if (!choice.hidden) {
      const byId = new Map(
        legal.map((id, i) => [
          id,
          labels[i] || (targets.has(id) ? layout.location(id) + " · " + id : "Action " + id),
        ]),
      );
      select.replaceChildren(...menu.map((id) => new Option(byId.get(id), String(id))));
      select.hidden = menu.length === 1;
      submit.textContent = select.hidden ? byId.get(menu[0]) : "Play";
    }
    if (scan) showScan();
    else if (game === "canopy" || game === "gobblet") choice.hidden = true;
    record.hidden = !!origin || game !== "designed" || !moves.length || outcome === "limit";
    if (!record.hidden) {
      text.value = JSON.stringify({ actions: moves, outcome: { p1: 0, p2: 1, draw: 2 }[outcome] ?? null });
    } else record.open = false;
    // Keep keyboard play on the board through a redraw, including after a pass.
    if (
      fromBoard ||
      choice.contains(focus) ||
      (focus === recorded && recorded.hidden) ||
      (focus === agent && outcome) ||
      ((focus === undo || focus === reset) && moves.length <= start)
    ) {
      const picker = !choice.hidden && (select.hidden ? submit : select);
      const target =
        (choice.contains(focus) && picker) ||
        board.querySelector('button[tabindex="0"]') ||
        picker ||
        (!undo.hidden && !undo.disabled ? undo : back);
      target.focus({ preventScroll: true });
    }
  }
  async function load(moves, ask = false, preview = false, check = false) {
    if (busy || !box.open) return;
    if (inspected && !ask && !check && moves.length <= start) {
      show(inspected);
      return;
    }
    busy = true;
    error.hidden = true;
    board.setAttribute("aria-busy", "true");
    tools.setAttribute("aria-busy", "true");
    const agentLabel = agent.textContent;
    if (check) scanLabel.textContent = "Checking replies…";
    if (check && !state) status.textContent = "Checking every defense…";
    if (preview) hints.textContent = "Thinking…";
    else if (ask) agent.textContent = "Thinking…";
    const timer = setTimeout(() => {
      if (state && box.open && !ask && !check) status.textContent = "Checking the move…";
    }, 550);
    const lastStatus = status.textContent;
    try {
      const data = origin
        ? await request(
            `/${origin.id}/games/${origin.number}/try`,
            { move: start, moves: moves.slice(start), agent: ask, ...(check ? { scan: true } : {}) },
            {},
            controller.signal,
          )
        : await request(
            line?.build || line?.comparison ? `/${line.build || line.comparison}/try` : "/try",
            { markdown, moves, ...(check ? { scan: true } : {}) },
            {},
            controller.signal,
          );
      if (!box.open) return;
      if (check && !state && defense) {
        checkedDefense(data, origin);
        inspected = data;
        show(inspected);
      } else if (check) {
        scan = checkedReplies(state, data);
        showScan();
      } else if (preview) {
        held = data;
        toggleHints(true);
      } else show(data);
    } catch (e) {
      if (!box.open) return;
      status.textContent = state ? lastStatus : "Couldn’t open the board";
      if (line && !state && moves.length) {
        status.textContent = "Couldn’t replay these moves";
        reset.disabled = false;
        guide.textContent =
          "The new rules may allow different moves. Start over to try them from the beginning.";
      }
      agent.textContent = agentLabel;
      if (check) scanLabel.textContent = "Check replies";
      if (preview) hints.textContent = "Show hints";
      error.textContent = e.message;
      error.hidden = false;
      error.scrollIntoView({ block: "nearest" });
    } finally {
      clearTimeout(timer);
      busy = false;
      board.removeAttribute("aria-busy");
      tools.removeAttribute("aria-busy");
    }
  }
  box.showModal();
  load(line?.moves || [], false, false, !!defense);
  return box;
}

// Client sends only a game number, a cursor and moves played in this dialog.
// A different screen (or report) can't set a file path or a board position.
export function bindPlaytest(viewer) {
  const button = control("playPosition", "", () => open(viewer.cursor));
  button.hidden = true;
  const title = node("span");
  button.append(icon("branch"), title);
  button.setAttribute("aria-haspopup", "dialog");
  document.querySelector(".gameGroup").append(button);
  function open(at, defense = null) {
    if (button.hidden || viewer.loading) return;
    viewer.pause();
    const move = Math.min(at, viewer.frames.length - 2);
    const number = Number(viewer.last.slice(1));
    document.getElementById("info").close();
    const id = viewer.job.id;
    const origin = {
      number, move, id, defense, finish: viewer.finish, first: viewer.frames[0],
      mark: transition(viewer.frames[move - 1], viewer.frames[move], viewer.job.game).mark,
    };
    origin.revision = playtestRevision(viewer, origin);
    tryRules(null, viewer.request, origin);
  }
  viewer.onPosition = () => {
    const files = viewer.job?.artifacts || [];
    const ready =
      viewer.job?.status === "completed" &&
      viewer.last?.startsWith("g") &&
      viewer.frames.length > 1 &&
      ["final.pt", "summary.json", "games.jsonl"].every((f) => files.includes(f));
    button.hidden = !ready;
    viewer.checkDefense = ready ? (defense) => open(defense.move, defense) : null;
    viewer.tryAlternative = ready ? () => open(Math.max(0, viewer.cursor - 1)) : null;
    if (!ready) return;
    const over = viewer.cursor === viewer.frames.length - 1;
    const label = over ? "Retry last move" : "Play from here";
    title.textContent = label;
    button.title = label + " with the final model";
    button.setAttribute("aria-label", label);
    button.dataset.short = over ? "Retry" : "Play";
  };
}

// Preserve comparison context within the tab. A reloaded build only has
// local action IDs. Never infer the original board or result from them.
export function checkedLine(job, prior) {
  const moves = job.playtest_moves ?? [];
  const matches = prior?.moves?.length === moves.length && moves.every((m, i) => m === prior.moves[i]);
  return { ...(matches ? prior : {}), moves, build: job.id };
}

// An edit must replay the new draft, never the saved implementation. Keep the
// request to pause even when the previous design is no longer in the library.
export function draftPlaytest(job, prior) {
  if (job.status !== "ready" && (!job.pause_after_build || job.status === "completed")) return;
  const { moves, number, outcome, board, branchAt } = checkedLine(job, prior);
  if (!moves.length) return { pause: true };
  const line = { moves };
  if (Number.isSafeInteger(number) && number > 0) {
    Object.assign(line, { number, outcome, board });
    if (branchAt !== undefined) line.branchAt = branchAt;
  } else if (typeof board === "string") Object.assign(line, { outcome, board });
  return { pause: true, line };
}

export function playtestFinding(line, position) {
  const note = lineNote(line, position);
  const title =
    result[position.outcome] ||
    (line.outcome && line.moves.length && line.board === visibleBoard(position.frame)
      ? "Play continues."
      : line.moves.length
        ? "Still in play."
        : "Take the first turn.");
  const n = position.legal.length;
  const detail =
    note ||
    (position.outcome
      ? "Try a different move or start over."
      : `Player ${position.player + 1} has ${n} legal ${n === 1 ? "move" : "moves"}.`);
  return { title, detail };
}

function paintPlaytest(canvas, { frame, game, moves, outcome }) {
  const { board } = frame;
  canvas.hidden = !board?.[0]?.length || !!frame.hex;
  if (canvas.hidden) return;
  const ratio = ringBoard(frame) ? 1 : (board[0].length + 0.98) / (board.length + 0.98);
  canvas.width = Math.round(1440 * Math.min(1, ratio));
  canvas.height = Math.round(1440 * Math.min(1, 1 / ratio));
  paintTray(canvas, game, { ...frame, action_id: moves.at(-1), outcome: { p1: 1, p2: -1 }[outcome] });
}

export function bindCheckedBuild(request, refresh, edit, runPlan, deviceLabel) {
  const select = $("checkPlan");
  const picker = planPicker(select, $("checkSpace"), request);
  select.onchange = updateButton;
  const earlier = new Map();
  let active, pending, selected, dialog;
  let checking = false,
    occupied = false;
  const art = $("checkBoard"),
    play = $("checkPlay"),
    retry = $("checkRetry"),
    start = $("checkStart");
  const ready = $("checkBuild"),
    error = $("checkError");
  const setError = (text = "") => {
    error.textContent = text;
    error.hidden = !text;
  };
  function updateButton() {
    select.disabled = !selected?.can_train || !!pending;
    start.disabled = select.disabled || occupied || checking;
    const choice = picker.current();
    if (selected && choice) {
      $("checkBudget").textContent = [
        choice.detail,
        choice.plan.profile === "curriculum" && !choice.plan.max_tier &&
          firstCheckHint(selected.engine?.check_plan),
        deviceLabel(selected, true),
        "No further ChatGPT requests",
      ]
        .filter(Boolean)
        .join(" · ");
    }
    start.textContent =
      selected && pending === selected.id
        ? "Starting…"
        : occupied
          ? "Another run is active"
          : choice?.action || "Start training";
  }
  start.onclick = async () => {
    if (pending || !selected || start.disabled) return;
    const id = selected.id;
    pending = id;
    updateButton();
    setError();
    try {
      await request(`/${id}/train`, picker.current().body);
      earlier.delete(id);
    } catch (e) {
      if (selected?.id === id) setError(e.message);
    } finally {
      try {
        await refresh();
      } finally {
        pending = null;
        updateButton();
      }
    }
  };
  $("checkEdit").onclick = () => edit();

  function openBoard(line, signal) {
    if (signal.aborted) return;
    dialog = tryRules(undefined, request, null, line, (position) => {
      if (!signal.aborted) edit(position);
    });
  }

  async function load(job, signal) {
    if (signal.aborted) return;
    const line = checkedLine(job, earlier.get(job.id));
    const n = line.moves.length;
    $("checkPosition").textContent = n
      ? (line.branchAt ? "Your variation" : line.number ? `Game ${line.number}` : "Playtest") +
        ` · Move ${n}`
      : "First position";
    const finding = (title, detail) => {
      $("checkTitle").textContent = title;
      $("checkDifference").textContent = detail;
    };
    art.hidden = true;
    setError();
    play.textContent = "Try the rules";
    retry.hidden = true;
    play.disabled = true;
    checking = !!job.can_train;
    updateButton();
    if (!job.can_train) {
      finding("Check the saved rules.", job.detail);
      return;
    }
    finding(n ? "Replaying moves…" : "Setting up…", "");
    try {
      const position = await request(`/${job.id}/try`, { moves: line.moves }, {}, signal);
      if (signal.aborted) return;
      const { title, detail } = playtestFinding(line, position);
      finding(title, detail);
      const canvas = art.querySelector("canvas");
      paintPlaytest(canvas, position);
      art.hidden = canvas.hidden;
      art.querySelector("span").textContent = play.textContent = position.outcome
        ? "Try another move"
        : n
          ? "Play from here"
          : "Try the rules";
      art.title = play.textContent;
      art.onclick = play.onclick = () => openBoard(line, signal);
    } catch (e) {
      if (signal.aborted) return;
      finding(n ? "Couldn’t replay these moves." : "Couldn’t open the board.", e.message);
      play.textContent = n ? "Try from the beginning" : "Try again";
      retry.hidden = !n;
      retry.onclick = () => load(job, signal);
      play.onclick = n ? () => openBoard({ build: job.id, moves: [] }, signal) : retry.onclick;
    } finally {
      if (!signal.aborted) {
        play.disabled = checking = false;
        updateButton();
      }
    }
  }

  return {
    remember(id, line) {
      if (!line) return;
      if (earlier.size >= 16) earlier.delete(earlier.keys().next().value);
      earlier.set(id, line);
    },
    prior: (job) => draftPlaytest(job, earlier.get(job.id)),
    render(job, busy) {
      const open = job.status === "ready";
      ready.hidden = !open;
      occupied = busy;
      const unchanged = open && selected?.id === job.id && selected.can_train === job.can_train;
      selected = open ? job : null;
      if (open && !unchanged) picker.reset(job, runPlan(job));
      updateButton();
      if (unchanged) return;
      active?.abort();
      if (dialog?.open) dialog.close();
      art.hidden = true;
      if (!open) return;
      active = new AbortController();
      load(job, active.signal);
    },
  };
}
