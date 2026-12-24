import { columnBoard } from "./studio-position.js";
import { visitPercent } from "./studio-visits.js";

// A replay frame is the position *after* a move, paired with that move's
// pre-move search. Auto can hold the pre-move position and the result.
function p1(frame) {
  if (!Number.isFinite(frame?.value) || ![0, 1].includes(frame.player)) return null;
  return frame.player === 0 ? frame.value : -frame.value;
}

// The choice and the resulting board stay out of the preview, including
// sampled moves that would be added to the five recorded candidates.
export function pendingSearch(frame) {
  const { candidates, total_visits: n, player, value } = frame || {};
  if (!Number.isInteger(n) || n < 1 || ![0, 1].includes(player) || !Array.isArray(candidates)) return null;
  const [a, b] = candidates;
  if (
    !a ||
    !b ||
    a.id === b.id ||
    ![a, b].every((c) => Number.isInteger(c.id) && c.id >= 0 && Number.isInteger(c.visits) && c.visits > 0)
  )
    return null;
  const gap = a.visits - b.visits;
  if (gap < 0 || a.visits + b.visits > n || a.visits < 0.1 * n || b.visits < 0.6 * a.visits) return null;
  return {
    ms: gap <= 0.06 * n ? 1850 : 1350,
    note: gap === 0 ? "Tied for first" : gap === 1 ? "One visit apart" : `${gap} visits apart`,
    search: { candidates, total_visits: n, player, value },
  };
}

// A single-move replay works for every recorded move, even one-sided
// searches and older games with no visit data. Never include the chosen ID.
export function beforeMove(frame, showVisits) {
  const { candidates, total_visits, player, value } = frame;
  return {
    single: true,
    ms: showVisits && candidates?.length ? 1120 : 615,
    note: "Before the move",
    search: { candidates, total_visits, player, value },
  };
}

export function pace(speed, frame, previous) {
  if (speed !== "auto") return { ms: 720 / (Number(speed) || 1), note: "" };
  const a = p1(previous),
    b = p1(frame);
  if (a !== null && b !== null && Math.abs(b - a) >= 0.32) return { ms: 1850, note: "Value swing" };
  const [first, second] = frame?.candidates || [];
  const n = frame?.total_visits;
  if (first?.visits > 0 && first.visits <= n) {
    // Don't slow down repeatedly for dozens of actions with one visit each.
    const gap = first.visits - second?.visits;
    if (
      gap >= 0 &&
      second.visits > 0 &&
      second.id !== first.id &&
      first.visits + second.visits <= n &&
      first.visits >= 0.15 * n &&
      gap <= 0.06 * n
    ) {
      return {
        ms: 1580,
        note: gap === 0 ? "Tied for first" : gap === 1 ? "One visit apart" : `${gap} visits apart`,
      };
    }
    if (
      frame.action_id !== first.id &&
      frame.visits > 0 &&
      frame.visits < first.visits &&
      frame.visits <= 0.1 * n &&
      frame.visits + first.visits <= n
    )
      return { ms: 1450, note: `Played at ${visitPercent(frame.visits, n)}` };
  }
  return { ms: 450, note: "" };
}

// Keep a live result legible through the stone landing and the winning
// stroke. 4× and 8× already skip the table animation and need no wait.
export function finishHold(speed, frame, paceMs = 0) {
  if (!frame || !("outcome" in frame)) return 0;
  if (speed === "auto") return Math.max(1600, paceMs);
  if (+speed > 2) return 0;
  return +speed === 2 ? 1000 : +speed === 0.5 ? 2100 : 1500;
}

// Use the piece contact and ring-stop instants from the 3D table. The
// non-animated and reduced-motion boards change as soon as the user steps.
export function contact(game, frame, cell, speed, landing, spinning) {
  const ring = frame.board_layout === "rings";
  const cols = frame.board?.[0]?.length;
  const pan =
    cell && cols > 1
      ? ring
        ? Math.sin((2 * Math.PI * cell.col) / cols)
        : (2 * cell.col) / (cols - 1) - 1
      : 0;
  return {
    game,
    frame,
    pan,
    speed: speed === "auto" ? 1 : Number(speed) || 1,
    win: frame.outcome === 1 || frame.outcome === -1,
    delay: !landing ? 0 : game === "gobblet" ? 0.378 : spinning ? 0.087 : columnBoard(game, frame) ? 0.26 : game === "othello" ? 0.115 : 0.21,
    rotation: spinning && landing ? 0.324 : 0,
  };
}
