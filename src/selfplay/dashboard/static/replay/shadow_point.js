import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 12;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const CELL_SIZE = 46;
const LABEL_SIZE = 32;
const BOARD_PIXELS = BOARD_SIZE * CELL_SIZE;
const SVG_SIZE = BOARD_PIXELS + LABEL_SIZE * 2;
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("A".charCodeAt(0) + index),
);

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidState(state)) {
    renderDefaultReplay(container, context);
    return;
  }

  const whiteStones = normalizeSquares(state.white_stones);
  const blackStones = normalizeSquares(state.black_stones);
  const occupied = new Set([...whiteStones, ...blackStones]);
  const shadowed = new Set(normalizeSquares(state.shadowed || computeShadows(occupied)));
  const legalMoves = resolveLegalMoves(position, context.interactiveActions);
  const lastAction = Number.isInteger(state.last_action) ? Number(state.last_action) : null;
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";

  container.innerHTML = `
    <div class="replay-scene replay-scene-shadow-point ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame shadow-point-board-shell">
        ${buildBoardSvg({
          whiteStones,
          blackStones,
          shadowed,
          legalMoves,
          lastAction,
          currentPlayer: Number(state.current_player || 0),
        })}
        ${boardIsInteractive ? renderHitTargets(legalMoves, context.interactiveDisabled === true) : ""}
      </div>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Position</div>
          <div class="status-chip-row">
            ${buildChip(`${formatSide(state.current_player, context.playerNames)} to move`, "accent")}
            ${buildChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${buildChip(`${legalMoves.length} legal`, legalMoves.length <= 4 ? "gold" : "neutral")}
            ${buildChip(`${occupied.size}/72 stones`, "neutral")}
            ${buildResultChip(context, state.winner)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Territory</div>
          <div class="material-grid">
            ${renderMaterialCard("White", whiteStones.length, state.current_player === 0)}
            ${renderMaterialCard("Black", blackStones.length, state.current_player === 1)}
            ${renderMaterialCard("Shadows", shadowed.size, false)}
          </div>
        </div>
        ${
          lastAction != null
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Placement</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">Stone</div>
                  <div class="column-meter-value">${escapeHtml(squareName(lastAction))}</div>
                  <div class="material-breakdown">Shadowed ${escapeHtml(squareName(reflectSquare(lastAction)))}.</div>
                </div>
              </div>
            `
            : ""
        }
        ${
          !liveBoard && legalMoves.length
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Legal Placements</div>
                <div class="legal-action-grid">
                  ${legalMoves
                    .slice(0, 36)
                    .map((entry) => `<span class="legal-action-chip">${escapeHtml(entry.label)}</span>`)
                    .join("")}
                  ${legalMoves.length > 36
                    ? `<span class="legal-action-chip">+${legalMoves.length - 36} more</span>`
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

  if (boardIsInteractive) {
    container.querySelectorAll("[data-shadow-point-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.shadowPointAction));
      });
    });
  }
}

function hasValidState(state) {
  return state && Array.isArray(state.white_stones) && Array.isArray(state.black_stones);
}

function normalizeSquares(values) {
  return (Array.isArray(values) ? values : [])
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 0 && value < BOARD_CELLS);
}

function resolveLegalMoves(position, interactiveActions) {
  if (Array.isArray(interactiveActions) && interactiveActions.length) {
    return interactiveActions
      .map((entry) => ({
        action: Number(entry.action),
        label: String(entry.label),
        square: Number.isInteger(Number(entry.action))
          ? Number(entry.action)
          : squareFromLabel(entry.label),
      }))
      .filter((entry) => Number.isInteger(entry.square));
  }

  const labels = Array.isArray(position?.legal_actions) ? position.legal_actions : [];
  return labels
    .map((label) => ({
      action: null,
      label: String(label),
      square: squareFromLabel(label),
    }))
    .filter((entry) => Number.isInteger(entry.square));
}

function squareFromLabel(label) {
  const normalized = String(label || "").trim().toUpperCase();
  const match = normalized.match(/^([A-L])([1-9]|1[0-2])$/);
  if (!match) {
    return null;
  }
  const file = match[1].charCodeAt(0) - "A".charCodeAt(0);
  const rank = Number(match[2]) - 1;
  return rank * BOARD_SIZE + file;
}

function computeShadows(occupied) {
  return Array.from(occupied, reflectSquare);
}

function reflectSquare(square) {
  return BOARD_CELLS - 1 - Number(square);
}

function buildBoardSvg({ whiteStones, blackStones, shadowed, legalMoves, lastAction, currentPlayer }) {
  const legalSquares = new Set(legalMoves.map((entry) => entry.square));
  return `
    <svg class="shadow-point-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Shadow-Point board">
      <defs>
        <linearGradient id="shadow-point-board-bg" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#efe2c3" />
          <stop offset="55%" stop-color="#d0bd91" />
          <stop offset="100%" stop-color="#9f8a62" />
        </linearGradient>
        <radialGradient id="shadow-point-white-stone" cx="35%" cy="25%" r="72%">
          <stop offset="0%" stop-color="#fffdf3" />
          <stop offset="68%" stop-color="#e8dfc6" />
          <stop offset="100%" stop-color="#b7a780" />
        </radialGradient>
        <radialGradient id="shadow-point-black-stone" cx="34%" cy="24%" r="72%">
          <stop offset="0%" stop-color="#5e6762" />
          <stop offset="65%" stop-color="#191f1c" />
          <stop offset="100%" stop-color="#050706" />
        </radialGradient>
        <pattern id="shadow-point-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(30, 39, 35, 0.34)" stroke-width="3" />
        </pattern>
        <filter id="shadow-point-piece-shadow" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="7" stdDeviation="5" flood-color="#2d2519" flood-opacity="0.28" />
        </filter>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="18" fill="url(#shadow-point-board-bg)" stroke="rgba(58, 45, 28, 0.28)" stroke-width="4" />
      ${renderCells(shadowed, legalSquares)}
      ${renderCenterDot()}
      ${lastAction == null ? "" : renderShadowLink(lastAction)}
      ${renderLegalHalos(legalSquares)}
      ${whiteStones.map((square) => renderStone(square, "white", square === lastAction, currentPlayer === 0)).join("")}
      ${blackStones.map((square) => renderStone(square, "black", square === lastAction, currentPlayer === 1)).join("")}
      ${renderLabels()}
    </svg>
  `;
}

function renderCells(shadowed, legalSquares) {
  const cells = [];
  for (let rank = BOARD_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < BOARD_SIZE; file += 1) {
      const square = rank * BOARD_SIZE + file;
      const { x, y } = squareRect(square);
      const parity = (rank + file) % 2 === 0;
      cells.push(`
        <rect x="${x}" y="${y}" width="${CELL_SIZE}" height="${CELL_SIZE}" fill="${parity ? "rgba(255,255,255,0.16)" : "rgba(54,42,27,0.08)"}" stroke="rgba(63,48,29,0.16)" stroke-width="1" />
        ${shadowed.has(square) ? `<rect x="${x + 5}" y="${y + 5}" width="${CELL_SIZE - 10}" height="${CELL_SIZE - 10}" rx="9" fill="url(#shadow-point-hatch)" opacity="0.72" />` : ""}
        ${legalSquares.has(square) ? `<circle cx="${x + CELL_SIZE / 2}" cy="${y + CELL_SIZE / 2}" r="5" fill="rgba(35, 108, 91, 0.54)" />` : ""}
      `);
    }
  }
  return cells.join("");
}

function renderCenterDot() {
  const center = LABEL_SIZE + BOARD_PIXELS / 2;
  return `
    <circle cx="${center}" cy="${center}" r="7" fill="rgba(42, 35, 25, 0.62)" />
    <circle cx="${center}" cy="${center}" r="15" fill="none" stroke="rgba(255, 241, 196, 0.42)" stroke-width="2" />
  `;
}

function renderShadowLink(square) {
  const from = squareCenter(square);
  const to = squareCenter(reflectSquare(square));
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" stroke="rgba(32, 105, 94, 0.42)" stroke-width="4" stroke-linecap="round" stroke-dasharray="9 8" />
    <circle cx="${to.x}" cy="${to.y}" r="17" fill="none" stroke="rgba(32, 105, 94, 0.64)" stroke-width="3" stroke-dasharray="5 5" />
  `;
}

function renderLegalHalos(legalSquares) {
  return Array.from(legalSquares)
    .map((square) => {
      const { x, y } = squareRect(square);
      return `<rect x="${x + 8}" y="${y + 8}" width="${CELL_SIZE - 16}" height="${CELL_SIZE - 16}" rx="11" fill="rgba(255,255,255,0.08)" stroke="rgba(32, 105, 94, 0.8)" stroke-width="2.5" stroke-dasharray="7 6" />`;
    })
    .join("");
}

function renderStone(square, tone, isLast, isActive) {
  const { cx, cy } = squareRect(square);
  const ring = isLast ? "#e4b34c" : isActive ? "#236c5b" : "rgba(255,255,255,0.12)";
  return `
    <g transform="translate(${cx} ${cy})" filter="url(#shadow-point-piece-shadow)">
      <ellipse cx="0" cy="10" rx="17" ry="5" fill="rgba(0,0,0,0.22)" />
      <circle cx="0" cy="0" r="18" fill="url(#shadow-point-${tone}-stone)" stroke="${tone === "white" ? "rgba(88,70,42,0.44)" : "rgba(245,232,196,0.24)"}" stroke-width="2" />
      <circle cx="-6" cy="-7" r="4.5" fill="rgba(255,255,255,0.42)" />
      <circle r="${isLast ? 25 : 22}" fill="none" stroke="${ring}" stroke-width="${isLast ? 3.4 : 2}" ${isLast ? "" : 'stroke-dasharray="7 7"'} />
    </g>
  `;
}

function renderLabels() {
  const labels = [];
  for (let file = 0; file < BOARD_SIZE; file += 1) {
    const x = LABEL_SIZE + file * CELL_SIZE + CELL_SIZE / 2;
    labels.push(`<text x="${x}" y="${LABEL_SIZE - 10}" text-anchor="middle" class="board-label shadow-point-label">${FILES[file]}</text>`);
    labels.push(`<text x="${x}" y="${LABEL_SIZE + BOARD_PIXELS + 23}" text-anchor="middle" class="board-label shadow-point-label">${FILES[file]}</text>`);
  }
  for (let rank = 0; rank < BOARD_SIZE; rank += 1) {
    const y = LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE + CELL_SIZE / 2 + 5;
    labels.push(`<text x="${LABEL_SIZE - 14}" y="${y}" text-anchor="middle" class="board-label shadow-point-label">${rank + 1}</text>`);
    labels.push(`<text x="${LABEL_SIZE + BOARD_PIXELS + 14}" y="${y}" text-anchor="middle" class="board-label shadow-point-label">${rank + 1}</text>`);
  }
  return labels.join("");
}

function renderHitTargets(legalMoves, disabled) {
  return legalMoves
    .filter((entry) => entry.action != null)
    .map((entry) => {
      const rect = squareRect(entry.square);
      const left = (rect.x / SVG_SIZE) * 100;
      const top = (rect.y / SVG_SIZE) * 100;
      const size = (CELL_SIZE / SVG_SIZE) * 100;
      return `
        <button
          type="button"
          class="shadow-point-hit-target"
          data-shadow-point-action="${entry.action}"
          style="left:${left}%;top:${top}%;width:${size}%;height:${size}%;"
          aria-label="Place stone on ${escapeHtml(entry.label)}"
          ${disabled ? "disabled" : ""}
        ></button>
      `;
    })
    .join("");
}

function squareCoords(square) {
  return [Math.floor(Number(square) / BOARD_SIZE), Number(square) % BOARD_SIZE];
}

function squareRect(square) {
  const [rank, file] = squareCoords(square);
  const row = BOARD_SIZE - 1 - rank;
  const x = LABEL_SIZE + file * CELL_SIZE;
  const y = LABEL_SIZE + row * CELL_SIZE;
  return {
    x,
    y,
    cx: x + CELL_SIZE / 2,
    cy: y + CELL_SIZE / 2,
  };
}

function squareCenter(square) {
  const rect = squareRect(square);
  return { x: rect.cx, y: rect.cy };
}

function squareName(square) {
  const [rank, file] = squareCoords(square);
  return `${FILES[file]}${rank + 1}`;
}

function renderMaterialCard(label, count, active) {
  return `
    <div class="material-card ${active ? "material-accent" : "material-neutral"}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${count}</div>
      <div class="material-breakdown">${label === "Shadows" ? "blocked mirror squares" : "connected stones"}</div>
    </div>
  `;
}

function renderLiveHint(liveBoard, boardIsInteractive, legalMoves) {
  if (!liveBoard) {
    return "";
  }
  if (boardIsInteractive && legalMoves.length) {
    return `
      <div class="othello-callout">
        Board is live. Place a stone on any marked square.
      </div>
    `;
  }
  return "";
}

function buildChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}

function buildResultChip(context, winner) {
  if (context.positionIndex !== context.totalPositions - 1) {
    return "";
  }
  if (context.game?.complete === false) {
    return "";
  }
  if (context.game?.truncated) {
    return buildChip("truncated", "warm");
  }
  if (winner === 0 || winner === 1 || context.game?.winner === 0 || context.game?.winner === 1) {
    const player = winner === 0 || winner === 1 ? winner : context.game.winner;
    return buildChip(`${formatSide(player, context.playerNames)} wins`, "accent");
  }
  return buildChip("draw", "neutral");
}
