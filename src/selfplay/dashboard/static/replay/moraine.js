import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 8;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const DIR_COUNT = 4;
const CELL_SIZE = 64;
const LABEL_SIZE = 34;
const BOARD_PIXELS = BOARD_SIZE * CELL_SIZE;
const SVG_SIZE = BOARD_PIXELS + LABEL_SIZE * 2;
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("A".charCodeAt(0) + index),
);
const DIRECTIONS = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];
const DIRECTION_LABELS = ["N", "E", "S", "W"];

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidState(state)) {
    renderDefaultReplay(container, context);
    return;
  }

  const whiteLight = normalizeSquares(state.white_light);
  const blackLight = normalizeSquares(state.black_light);
  const whiteHeavy = normalizeSquares(state.white_heavy);
  const blackHeavy = normalizeSquares(state.black_heavy);
  const lastFrom = Number.isInteger(state.last_from) ? Number(state.last_from) : null;
  const lastTo = Number.isInteger(state.last_to) ? Number(state.last_to) : null;
  const lastStop = Number.isInteger(state.last_stop) ? Number(state.last_stop) : null;
  const lastCollision = Number.isInteger(state.last_collision) ? Number(state.last_collision) : null;
  const occupied = new Set([...whiteLight, ...blackLight, ...whiteHeavy, ...blackHeavy]);
  const ownLight = Number(state.current_player || 0) === 0 ? new Set(whiteLight) : new Set(blackLight);
  const legalMoves = resolveLegalMoves(position, context.interactiveActions, occupied, ownLight);
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";

  container.innerHTML = `
    <div class="replay-scene replay-scene-moraine ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame moraine-board-shell">
        ${buildBoardSvg({
          whiteLight,
          blackLight,
          whiteHeavy,
          blackHeavy,
          legalMoves,
          lastFrom,
          lastTo,
          lastStop,
          lastCollision,
          lastMerged: state.last_merged === true,
          currentPlayer: Number(state.current_player || 0),
          interactive: boardIsInteractive,
          disabled: context.interactiveDisabled === true,
        })}
      </div>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Position</div>
          <div class="status-chip-row">
            ${buildChip(`${formatSide(state.current_player, context.playerNames)} to move`, "accent")}
            ${buildChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${buildChip(`${legalMoves.length} legal slides`, legalMoves.length <= 4 ? "gold" : "neutral")}
            ${buildResultChip(context, state.winner)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("White Light", whiteLight.length, state.current_player === 0 ? "accent" : "neutral")}
            ${renderMaterialCard("White Heavy", whiteHeavy.length, "gold")}
            ${renderMaterialCard("Black Light", blackLight.length, state.current_player === 1 ? "accent" : "neutral")}
            ${renderMaterialCard("Black Heavy", blackHeavy.length, "gold")}
          </div>
        </div>
        ${
          lastFrom != null && lastTo != null
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Slide</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">${escapeHtml(squareName(lastFrom))}</div>
                  <div class="column-meter-value">${escapeHtml(squareName(lastTo))}</div>
                  <div class="material-breakdown">${escapeHtml(formatLastMove(state))}</div>
                </div>
              </div>
            `
            : ""
        }
        ${
          !liveBoard && legalMoves.length
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Legal Slides</div>
                <div class="legal-action-grid">
                  ${legalMoves
                    .slice(0, 28)
                    .map((entry) => `<span class="legal-action-chip">${escapeHtml(entry.label)}</span>`)
                    .join("")}
                  ${legalMoves.length > 28
                    ? `<span class="legal-action-chip">+${legalMoves.length - 28} more</span>`
                    : ""}
                </div>
              </div>
            `
            : ""
        }
        <details class="board-debug">
          <summary>ASCII snapshot</summary>
          <pre class="board board-fallback">${escapeHtml(position.rendered || "No ASCII snapshot saved.")}</pre>
        </details>
      </aside>
    </div>
  `;

  if (boardIsInteractive && !context.interactiveDisabled) {
    container.querySelectorAll("[data-moraine-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.moraineAction));
      });
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          context.onAction(Number(element.dataset.moraineAction));
        }
      });
    });
  }
}

function hasValidState(state) {
  return (
    state &&
    Array.isArray(state.white_light) &&
    Array.isArray(state.black_light) &&
    Array.isArray(state.white_heavy) &&
    Array.isArray(state.black_heavy)
  );
}

function normalizeSquares(values) {
  return (Array.isArray(values) ? values : [])
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 0 && value < BOARD_CELLS);
}

function resolveLegalMoves(position, interactiveActions, occupied, ownLight) {
  if (Array.isArray(interactiveActions) && interactiveActions.length) {
    return interactiveActions
      .map((entry) => {
        const decoded = decodeAction(entry.action);
        if (!decoded) {
          return null;
        }
        const outcome = slideOutcome(decoded.from, decoded.direction, occupied, ownLight);
        if (!outcome) {
          return null;
        }
        return {
          action: Number(entry.action),
          label: String(entry.label),
          from: decoded.from,
          direction: decoded.direction,
          ...outcome,
        };
      })
      .filter((entry) => entry && Number.isInteger(entry.to));
  }

  const labels = Array.isArray(position?.legal_actions) ? position.legal_actions : [];
  return labels
    .map((label) => parseActionLabel(label))
    .filter((entry) => entry && Number.isInteger(entry.to));
}

function decodeAction(action) {
  const value = Number(action);
  if (!Number.isInteger(value) || value < 0 || value >= BOARD_CELLS * DIR_COUNT) {
    return null;
  }
  return {
    from: Math.floor(value / DIR_COUNT),
    direction: value % DIR_COUNT,
  };
}

function parseActionLabel(label) {
  const normalized = String(label || "").trim().toUpperCase();
  const match = normalized.match(/^([A-H][1-8])\s+([NESW])\s+->\s+([A-H][1-8])(?:\s+MERGE)?$/);
  if (!match) {
    return null;
  }
  return {
    action: null,
    label: normalized,
    from: squareFromName(match[1]),
    direction: DIRECTION_LABELS.indexOf(match[2]),
    to: squareFromName(match[3]),
    stop: null,
    collision: null,
    merge: normalized.endsWith("MERGE"),
  };
}

function slideOutcome(from, direction, occupied, ownLight) {
  let adjacent = step(from, direction);
  if (adjacent == null || occupied.has(adjacent)) {
    return null;
  }
  let current = adjacent;
  while (true) {
    const next = step(current, direction);
    if (next == null) {
      return { to: current, stop: current, collision: null, merge: false };
    }
    if (occupied.has(next)) {
      const merge = ownLight.has(next);
      return {
        to: merge ? next : current,
        stop: current,
        collision: next,
        merge,
      };
    }
    current = next;
  }
}

function step(square, direction) {
  const rank = Math.floor(square / BOARD_SIZE);
  const file = square % BOARD_SIZE;
  const [rankDelta, fileDelta] = DIRECTIONS[direction];
  const nextRank = rank + rankDelta;
  const nextFile = file + fileDelta;
  if (nextRank < 0 || nextRank >= BOARD_SIZE || nextFile < 0 || nextFile >= BOARD_SIZE) {
    return null;
  }
  return nextRank * BOARD_SIZE + nextFile;
}

function squareFromName(name) {
  const text = String(name || "").trim().toUpperCase();
  const file = text.charCodeAt(0) - "A".charCodeAt(0);
  const rank = Number(text.slice(1)) - 1;
  if (file < 0 || file >= BOARD_SIZE || rank < 0 || rank >= BOARD_SIZE) {
    return null;
  }
  return rank * BOARD_SIZE + file;
}

function squareName(square) {
  const rank = Math.floor(square / BOARD_SIZE);
  const file = square % BOARD_SIZE;
  return `${FILES[file]}${rank + 1}`;
}

function squareCenter(square) {
  const rank = Math.floor(square / BOARD_SIZE);
  const file = square % BOARD_SIZE;
  return {
    x: LABEL_SIZE + file * CELL_SIZE + CELL_SIZE / 2,
    y: LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE + CELL_SIZE / 2,
  };
}

function buildBoardSvg({
  whiteLight,
  blackLight,
  whiteHeavy,
  blackHeavy,
  legalMoves,
  lastFrom,
  lastTo,
  lastStop,
  lastCollision,
  lastMerged,
  currentPlayer,
  interactive,
  disabled,
}) {
  return `
    <svg class="moraine-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Moraine board">
      <defs>
        <linearGradient id="moraine-board-bg" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#dce4df" />
          <stop offset="55%" stop-color="#b8c5bd" />
          <stop offset="100%" stop-color="#87978d" />
        </linearGradient>
        <radialGradient id="moraine-white-light" cx="34%" cy="26%" r="74%">
          <stop offset="0%" stop-color="#fffdf3" />
          <stop offset="68%" stop-color="#ede5cf" />
          <stop offset="100%" stop-color="#b9ab87" />
        </radialGradient>
        <radialGradient id="moraine-black-light" cx="34%" cy="26%" r="74%">
          <stop offset="0%" stop-color="#68726d" />
          <stop offset="68%" stop-color="#1b211e" />
          <stop offset="100%" stop-color="#050706" />
        </radialGradient>
        <filter id="moraine-piece-shadow" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="7" stdDeviation="5" flood-color="#1f2a25" flood-opacity="0.3" />
        </filter>
        <marker id="moraine-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(32, 105, 94, 0.66)" />
        </marker>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="18" fill="url(#moraine-board-bg)" stroke="rgba(50, 68, 60, 0.32)" stroke-width="4" />
      ${renderCells()}
      ${renderLegalMoves(legalMoves, interactive, disabled)}
      ${renderLastSlide(lastFrom, lastTo, lastStop, lastCollision, lastMerged)}
      ${whiteLight.map((square) => renderLight(square, "white", currentPlayer === 0, square === lastTo)).join("")}
      ${blackLight.map((square) => renderLight(square, "black", currentPlayer === 1, square === lastTo)).join("")}
      ${whiteHeavy.map((square) => renderHeavy(square, "white", currentPlayer === 0, square === lastTo)).join("")}
      ${blackHeavy.map((square) => renderHeavy(square, "black", currentPlayer === 1, square === lastTo)).join("")}
      ${renderLabels()}
    </svg>
  `;
}

function renderCells() {
  const cells = [];
  for (let rank = BOARD_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < BOARD_SIZE; file += 1) {
      const x = LABEL_SIZE + file * CELL_SIZE;
      const y = LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE;
      const parity = (rank + file) % 2 === 0;
      cells.push(`
        <rect
          x="${x}" y="${y}" width="${CELL_SIZE}" height="${CELL_SIZE}"
          fill="${parity ? "rgba(255,255,255,0.2)" : "rgba(28,46,39,0.08)"}"
          stroke="rgba(36, 55, 48, 0.18)"
          stroke-width="1"
        />
      `);
    }
  }
  return cells.join("");
}

function renderLegalMoves(legalMoves, interactive, disabled) {
  return legalMoves
    .map((move) => {
      const from = squareCenter(move.from);
      const to = squareCenter(move.to);
      const actionAttr =
        interactive && Number.isInteger(move.action) && !disabled
          ? `data-moraine-action="${move.action}" tabindex="0" role="button"`
          : "";
      return `
        <g class="moraine-action-target ${disabled ? "moraine-action-disabled" : ""}" ${actionAttr}>
          <line
            x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}"
            class="moraine-action-line ${move.merge ? "moraine-action-line-merge" : ""}"
            marker-end="url(#moraine-arrow)"
          />
          <circle cx="${from.x}" cy="${from.y}" r="5" class="moraine-action-source" />
          ${move.merge
            ? `<circle cx="${to.x}" cy="${to.y}" r="24" class="moraine-action-merge" />`
            : `<rect x="${to.x - 13}" y="${to.y - 13}" width="26" height="26" rx="5" transform="rotate(45 ${to.x} ${to.y})" class="moraine-action-destination" />`
          }
          <title>${escapeHtml(move.label)}</title>
        </g>
      `;
    })
    .join("");
}

function renderLastSlide(lastFrom, lastTo, lastStop, lastCollision, lastMerged) {
  if (lastFrom == null || lastTo == null) {
    return "";
  }
  const from = squareCenter(lastFrom);
  const to = squareCenter(lastTo);
  const stop = lastStop == null ? null : squareCenter(lastStop);
  const collision = lastCollision == null ? null : squareCenter(lastCollision);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="moraine-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="9" class="moraine-last-from" />
    ${stop && (stop.x !== to.x || stop.y !== to.y)
      ? `<circle cx="${stop.x}" cy="${stop.y}" r="12" class="moraine-last-stop" />`
      : ""}
    ${collision && !lastMerged
      ? `<circle cx="${collision.x}" cy="${collision.y}" r="18" class="moraine-last-collision" />`
      : ""}
    <circle cx="${to.x}" cy="${to.y}" r="${lastMerged ? 28 : 23}" class="${lastMerged ? "moraine-last-merge" : "moraine-last-to"}" />
  `;
}

function renderLight(square, tone, active, isLast) {
  const { x, y } = squareCenter(square);
  const fill = tone === "white" ? "url(#moraine-white-light)" : "url(#moraine-black-light)";
  const stroke = tone === "white" ? "rgba(90, 76, 42, 0.58)" : "rgba(0,0,0,0.7)";
  const shine = tone === "white" ? "rgba(255,255,255,0.78)" : "rgba(255,255,255,0.14)";
  return `
    <g filter="url(#moraine-piece-shadow)">
      <circle cx="${x}" cy="${y}" r="20" fill="${fill}" stroke="${stroke}" stroke-width="2" />
      <ellipse cx="${x}" cy="${y + 6}" rx="17" ry="5" fill="rgba(0,0,0,0.12)" />
      <circle cx="${x - 6}" cy="${y - 7}" r="5" fill="${shine}" />
    </g>
    ${active ? `<circle cx="${x}" cy="${y}" r="25" class="moraine-active-piece" />` : ""}
    ${isLast ? `<circle cx="${x}" cy="${y}" r="29" class="moraine-last-piece" />` : ""}
  `;
}

function renderHeavy(square, tone, active, isLast) {
  const { x, y } = squareCenter(square);
  const fill = tone === "white" ? "url(#moraine-white-light)" : "url(#moraine-black-light)";
  const stroke = tone === "white" ? "rgba(91, 73, 35, 0.68)" : "rgba(0,0,0,0.78)";
  const shine = tone === "white" ? "rgba(255,255,255,0.76)" : "rgba(255,255,255,0.14)";
  return `
    <g filter="url(#moraine-piece-shadow)">
      <ellipse cx="${x}" cy="${y + 11}" rx="22" ry="8" fill="rgba(0,0,0,0.2)" />
      <circle cx="${x}" cy="${y + 5}" r="21" fill="${fill}" stroke="${stroke}" stroke-width="2" />
      <circle cx="${x}" cy="${y - 5}" r="21" fill="${fill}" stroke="${stroke}" stroke-width="2" />
      <path d="M ${x - 17} ${y - 10} C ${x - 7} ${y - 18}, ${x + 9} ${y - 17}, ${x + 17} ${y - 8}" fill="none" stroke="${shine}" stroke-width="3" stroke-linecap="round" />
    </g>
    ${active ? `<circle cx="${x}" cy="${y}" r="28" class="moraine-active-piece" />` : ""}
    ${isLast ? `<circle cx="${x}" cy="${y}" r="32" class="moraine-last-piece" />` : ""}
  `;
}

function renderLabels() {
  const labels = [];
  for (let file = 0; file < BOARD_SIZE; file += 1) {
    const x = LABEL_SIZE + file * CELL_SIZE + CELL_SIZE / 2;
    labels.push(`<text x="${x}" y="22" text-anchor="middle" class="moraine-label">${FILES[file]}</text>`);
    labels.push(
      `<text x="${x}" y="${SVG_SIZE - 12}" text-anchor="middle" class="moraine-label">${FILES[file]}</text>`,
    );
  }
  for (let rank = 0; rank < BOARD_SIZE; rank += 1) {
    const y = LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE + CELL_SIZE / 2 + 5;
    const label = rank + 1;
    labels.push(`<text x="18" y="${y}" text-anchor="middle" class="moraine-label">${label}</text>`);
    labels.push(
      `<text x="${SVG_SIZE - 18}" y="${y}" text-anchor="middle" class="moraine-label">${label}</text>`,
    );
  }
  return labels.join("");
}

function formatLastMove(state) {
  if (state.last_merged === true) {
    return `Merged on ${squareName(state.last_to)} to form a heavy piece.`;
  }
  if (Number.isInteger(state.last_collision)) {
    return `Stopped at ${squareName(state.last_to)} before ${squareName(state.last_collision)}.`;
  }
  return `Stopped at ${squareName(state.last_to)} against the board edge.`;
}

function renderLiveHint(liveBoard, boardIsInteractive, legalMoves) {
  if (!liveBoard) {
    return "";
  }
  if (!legalMoves.length) {
    return `<p class="play-action-note">No light disc has a legal slide.</p>`;
  }
  return `<p class="play-action-note">${
    boardIsInteractive
      ? "Tap a highlighted slide lane or use the move list."
      : "Use the move list to choose a slide."
  }</p>`;
}

function renderMaterialCard(label, count, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${count}</div>
    </div>
  `;
}

function buildChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}

function buildResultChip(context, winner) {
  if (winner === 0 || winner === 1) {
    return buildChip(`${formatSide(winner, context.playerNames)} wins`, "accent");
  }
  if (context.positionIndex !== context.totalPositions - 1) return "";
  if (context.game?.complete === false) return "";
  if (context.game?.truncated) return buildChip("truncated", "warm");
  if (context.game?.winner === 0 || context.game?.winner === 1) {
    return buildChip(`${formatSide(context.game.winner, context.playerNames)} wins`, "accent");
  }
  return buildChip("draw", "neutral");
}
