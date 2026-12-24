// Exact one-action replies. These are counts from the rules, never search visits.
import { node } from "./studio-board.js";

const count = (n, one, many = one + "s") => n + " " + (n === 1 ? one : many);
const badge = { win: "★", loss: "×", draw: "=", open: "○", again: "+", limit: "…" };
const labels = {
  win: "Wins now",
  loss: "Loses now",
  draw: "Draw",
  open: "No immediate win for either side",
  again: "Another action for this player",
  limit: "Move limit",
};

function explain(row) {
  return row.result === "exposed"
    ? count(row.wins.length, "winning reply", "winning replies") + " for the opponent"
    : labels[row.result];
}

// A scan is optional and belongs to a single position. A reply is only
// highlighted after the rules worker has actually played the chosen move.
export function followWins(state, next, scan) {
  if (
    !scan ||
    scan.following ||
    next.outcome ||
    next.player === state.player ||
    next.moves.length !== state.moves.length + 1 ||
    !state.moves.every((a, i) => a === next.moves[i])
  )
    return null;
  const row = scan.rows.find((r) => r.action === next.moves.at(-1));
  if (row?.result !== "exposed" || !row.wins.length || row.wins.some((a) => !next.legal.includes(a)))
    return null;
  return {
    following: true,
    player: next.player,
    rows: row.wins.map((action) => ({ action, result: "win", wins: [] })),
  };
}

export function checkedReplies(state, data) {
  const { scan } = data;
  if (
    !scan ||
    scan.player !== state.player ||
    data.player !== state.player ||
    state.moves.length !== data.moves.length ||
    !state.moves.every((a, i) => a === data.moves[i]) ||
    scan.rows.length !== state.legal.length ||
    scan.rows.some((r, i) => r.action !== state.legal[i])
  )
    throw new Error("The rules check returned a different position. Try the move again.");
  return scan;
}

// The last two recorded actions must be among the outcomes actually
// reproduced by the rules. Never label an unverified finish as forced.
export function checkedDefense(data, origin) {
  const { defense, number, move } = origin;
  const scan = checkedReplies(data, data);
  const played = scan.rows.find((row) => row.action === defense.played);
  if (
    data.game_number !== number ||
    data.start !== move ||
    data.moves.length !== move ||
    data.outcome ||
    scan.player !== defense.player ||
    scan.rows.length !== defense.choices ||
    played?.result !== "exposed" ||
    !played.wins.includes(defense.reply)
  ) {
    throw new Error("The rules could not reproduce this finish. Try a different game.");
  }
  return scan;
}

export function replySummary(scan) {
  const { rows, player } = scan;
  const wins = rows.filter((r) => r.result === "win").length;
  const lost = rows.filter((r) => r.result === "loss").length;
  const exposed = rows.filter((r) => r.result === "exposed").length;
  const total = rows.length;
  const other = "Player " + (2 - player);
  if (wins) return "Player " + (player + 1) + " has " + count(wins, "winning move") + ".";
  if (exposed === total) return "Every move lets " + other + " win next.";
  if (lost === total) return "Every move gives " + other + " an immediate win.";
  if (lost + exposed) {
    return lost + exposed + " of " + total + " moves lose now or allow an immediate win.";
  }
  if (rows.every((r) => r.result === "draw")) return "Every move ends in a draw.";
  if (rows.some((r) => r.result === "again" || r.result === "limit"))
    return "No win within the actions checked.";
  return "No move wins now or lets the opponent win straight away.";
}

// Answer only for the immediate reply. A player with another action or
// a turn cutoff can require a longer line than this local check explores.
export function defenseSummary(scan, layout) {
  const { rows } = scan;
  if (rows.some((r) => r.result === "again" || r.result === "limit")) return replySummary(scan);
  const blocks = rows.filter((r) => ["win", "draw", "open"].includes(r.result));
  if (!blocks.length) return "No escape. " + replySummary(scan);
  if (blocks.some((r) => r.result === "win")) return replySummary(scan);
  if (blocks.length === 1 && layout.targets.has(blocks[0].action)) {
    const name = layout.location(blocks[0].action);
    const where =
      layout.dial && name.includes(" · ") ? "the " + name.toLowerCase().replace(" · ", " at ") : name;
    return `Only ${where} blocks the immediate win.`;
  }
  return (
    count(blocks.length, "move") + (blocks.length === 1 ? " blocks " : " block ") + "the immediate win."
  );
}

export function markReplies(board, guide, countLabel, select, submit, layout, scan, defense = false) {
  const { rows } = scan;
  const marks = new Map(rows.map((row) => [row.action, row]));
  const sole = scan.following && rows.length === 1 && layout.targets.has(rows[0].action);
  const summary = defense
    ? defenseSummary(scan, layout)
    : sole
      ? layout.location(rows[0].action) + " wins now."
      : replySummary(scan);
  const number = rows.some((r) => r.result === "exposed");
  const star = rows.some((r) => r.result === "win" && layout.targets.has(r.action));
  const legend = number
    ? (star ? "★ wins. " : "") + "Numbers count winning replies."
    : star
      ? scan.following
        ? "Select ★ to play the finish."
        : "★ marks a winning move."
      : "";
  // Changing the guide on hover can move a small board between pointerdown and click.
  guide.textContent = summary + (legend ? "\n" + legend : "");
  const played = count(rows.length, "move");
  if (!scan.following)
    countLabel.textContent = played + " · " + count(scan.replies, "reply", "replies") + " checked";
  const options = [];
  for (const item of [...select.options]) {
    const row = marks.get(Number(item.value));
    if (!row) continue;
    const label = item.textContent;
    item.textContent = label + " · " + explain(row);
    if (select.hidden) submit.textContent = item.textContent;
    options.push([item, label]);
  }
  // Chess and other non-spatial actions keep named menu options. No guessing
  // where an arbitrary action ID belongs on a board.
  for (const [rank, row] of rows.entries()) {
    const button = board.querySelector(`[data-action="${row.action}"]`);
    if (!button) continue;
    const socket = layout.columns
      ? [...button.querySelectorAll('[data-n="0"]')].at(-1) || button.querySelector(".trySlot")
      : button;
    if (!socket) continue;
    const stamp = node("span", "replyPin", badge[row.result] || String(row.wins.length));
    stamp.dataset.result = row.result;
    if (defense && row.result === "open") stamp.dataset.block = "";
    stamp.style.setProperty("--rank", rank);
    stamp.setAttribute("aria-hidden", "true");
    socket.append(stamp);
    const text = layout.location(row.action) + " · " + explain(row);
    button.dataset.bare = button.getAttribute("aria-label");
    button.setAttribute("aria-label", button.dataset.bare + " · " + explain(row));
    button.title = text;
  }
  return () => {
    for (const [item, label] of options) {
      item.textContent = label;
      if (select.hidden) submit.textContent = label;
    }
  };
}
