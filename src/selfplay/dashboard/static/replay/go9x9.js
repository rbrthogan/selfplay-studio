import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 9;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const PASS_ACTION = BOARD_CELLS;
const CELL = 48;
const MARGIN = 36;
const BOARD_PX = (BOARD_SIZE - 1) * CELL;
const SVG_SIZE = BOARD_PX + MARGIN * 2;
const STONE_R = 20;
const COL_LABELS = "ABCDEFGHJ";
// Star points for 9x9 (0-indexed sq = row*9 + col)
const STAR_POINTS = new Set([2 * 9 + 2, 2 * 9 + 6, 6 * 9 + 2, 6 * 9 + 6, 4 * 9 + 4]);

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidBoard(state?.board)) {
    renderDefaultReplay(container, context);
    return;
  }

  const board = state.board.map((row) => row.map(Number));
  const flat = board.flat();
  const legalActions = Array.isArray(position.legal_actions) ? position.legal_actions : [];
  const lastAction = state.last_action != null ? Number(state.last_action) : null;
  const koSquare = state.ko_square != null ? Number(state.ko_square) : null;
  const counts = countStones(flat);
  const blackCap = Number(state.captured_by_black || 0);
  const whiteCap = Number(state.captured_by_white || 0);
  const passes = Number(state.consecutive_passes || 0);

  const blackScore = counts.black;
  const whiteScore = counts.white;

  container.innerHTML = `
    <div class="replay-scene replay-scene-go9x9">
      <div class="replay-board-frame">
        ${buildBoardSvg(flat, lastAction, koSquare)}
      </div>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Position</div>
          <div class="status-chip-row">
            ${buildChip(`${formatSide(state.current_player, context.playerNames)} to move`, "accent")}
            ${buildChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${passes > 0 ? buildChip(`${passes} pass${passes === 1 ? "" : "es"}`, "warm") : ""}
            ${koSquare != null ? buildChip("ko", "gold") : ""}
            ${buildResultChip(context)}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Stones on board</div>
          <div class="material-grid">
            ${buildStoneCard("Black", blackScore, "neutral")}
            ${buildStoneCard("White", whiteScore, "neutral")}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Captured</div>
          <div class="material-grid">
            ${buildStoneCard("By black", blackCap, blackCap > 0 ? "accent" : "neutral")}
            ${buildStoneCard("By white", whiteCap, whiteCap > 0 ? "warm" : "neutral")}
          </div>
        </div>
        ${legalActions.length ? `
          <div class="replay-aside-block">
            <div class="replay-aside-label">Legal moves (${legalActions.length})</div>
            <div class="legal-action-grid">
              ${legalActions.slice(0, 20).map((a) => `<span class="legal-action-chip">${escapeHtml(a)}</span>`).join("")}
              ${legalActions.length > 20 ? `<span class="legal-action-chip">+${legalActions.length - 20} more</span>` : ""}
            </div>
          </div>
        ` : ""}
        <details class="board-debug">
          <summary>ASCII snapshot</summary>
          <pre class="board board-fallback">${escapeHtml(position.rendered || "No ASCII snapshot saved.")}</pre>
        </details>
      </aside>
    </div>
  `;
}

function hasValidBoard(board) {
  return (
    Array.isArray(board) &&
    board.length === BOARD_SIZE &&
    board.every((row) => Array.isArray(row) && row.length === BOARD_SIZE)
  );
}

function countStones(flat) {
  return {
    black: flat.filter((v) => v === 1).length,
    white: flat.filter((v) => v === -1).length,
  };
}

function sqToXY(sq) {
  const r = Math.floor(sq / BOARD_SIZE);
  const c = sq % BOARD_SIZE;
  return { x: MARGIN + c * CELL, y: MARGIN + r * CELL };
}

function buildBoardSvg(flat, lastAction, koSquare) {
  // Board background
  const bg = `<rect x="0" y="0" width="${SVG_SIZE}" height="${SVG_SIZE}" rx="6" fill="#c8a96e" />`;

  // Grid lines
  const gridLines = [];
  for (let i = 0; i < BOARD_SIZE; i++) {
    const x = MARGIN + i * CELL;
    const y = MARGIN + i * CELL;
    gridLines.push(`<line x1="${x}" y1="${MARGIN}" x2="${x}" y2="${MARGIN + BOARD_PX}" class="go-grid-line" />`);
    gridLines.push(`<line x1="${MARGIN}" y1="${y}" x2="${MARGIN + BOARD_PX}" y2="${y}" class="go-grid-line" />`);
  }

  // Star points
  const stars = [...STAR_POINTS].map((sq) => {
    const { x, y } = sqToXY(sq);
    return `<circle cx="${x}" cy="${y}" r="4" fill="#5c3d11" />`;
  });

  // Column labels
  const colLabels = Array.from({ length: BOARD_SIZE }, (_, c) => {
    const x = MARGIN + c * CELL;
    return `
      <text x="${x}" y="${MARGIN - 14}" text-anchor="middle" class="board-label">${COL_LABELS[c]}</text>
      <text x="${x}" y="${MARGIN + BOARD_PX + 22}" text-anchor="middle" class="board-label">${COL_LABELS[c]}</text>
    `;
  });

  // Row labels
  const rowLabels = Array.from({ length: BOARD_SIZE }, (_, r) => {
    const y = MARGIN + r * CELL;
    const label = BOARD_SIZE - r;
    return `
      <text x="${MARGIN - 16}" y="${y + 5}" text-anchor="middle" class="board-label">${label}</text>
      <text x="${MARGIN + BOARD_PX + 16}" y="${y + 5}" text-anchor="middle" class="board-label">${label}</text>
    `;
  });

  // Ko marker
  const koMark = koSquare != null ? (() => {
    const { x, y } = sqToXY(koSquare);
    return `<rect x="${x - 12}" y="${y - 12}" width="24" height="24" rx="4" fill="none" stroke="#e8b800" stroke-width="2.5" stroke-dasharray="4,3" />`;
  })() : "";

  // Stones
  const stones = [];
  for (let sq = 0; sq < BOARD_CELLS; sq++) {
    const cell = flat[sq];
    if (cell === 0) continue;
    const { x, y } = sqToXY(sq);
    const isLast = sq === lastAction;
    stones.push(renderStone(x, y, cell, isLast));
  }

  return `
    <svg class="go9x9-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="9x9 Go replay board">
      <defs>
        <radialGradient id="go-black-stone" cx="38%" cy="32%" r="72%">
          <stop offset="0%" stop-color="#5a5a5a" />
          <stop offset="100%" stop-color="#111" />
        </radialGradient>
        <radialGradient id="go-white-stone" cx="38%" cy="32%" r="72%">
          <stop offset="0%" stop-color="#ffffff" />
          <stop offset="100%" stop-color="#c8c8c8" />
        </radialGradient>
        <filter id="go-stone-shadow" x="-30%" y="-30%" width="160%" height="160%">
          <feDropShadow dx="1" dy="2" stdDeviation="3" flood-color="#000" flood-opacity="0.4" />
        </filter>
      </defs>
      ${bg}
      ${gridLines.join("")}
      ${stars.join("")}
      ${colLabels.join("")}
      ${rowLabels.join("")}
      ${koMark}
      ${stones.join("")}
    </svg>
  `;
}

function renderStone(cx, cy, color, isLast) {
  const fill = color === 1 ? "url(#go-black-stone)" : "url(#go-white-stone)";
  const stroke = color === 1 ? "rgba(0,0,0,0.6)" : "rgba(80,60,20,0.4)";
  const marker = isLast
    ? `<circle cx="${cx}" cy="${cy}" r="${STONE_R * 0.38}" fill="${color === 1 ? "rgba(255,255,255,0.7)" : "rgba(0,0,0,0.5)"}" />`
    : "";
  return `
    <g filter="url(#go-stone-shadow)">
      <circle cx="${cx}" cy="${cy}" r="${STONE_R}" fill="${fill}" stroke="${stroke}" stroke-width="1.5" />
    </g>
    ${marker}
  `;
}

function buildStoneCard(label, count, tone) {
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

function buildResultChip(context) {
  if (context.positionIndex !== context.totalPositions - 1) return "";
  if (context.game?.complete === false) return "";
  if (context.game?.truncated) return buildChip("truncated", "warm");
  if (context.game?.winner === 0 || context.game?.winner === 1) {
    return buildChip(`${formatSide(context.game.winner, context.playerNames)} wins`, "accent");
  }
  return buildChip("draw", "neutral");
}
