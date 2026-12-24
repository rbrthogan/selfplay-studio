import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 3;
const CELL = 120;
const PAD = 24;
const BOARD_PX = BOARD_SIZE * CELL;
const SVG_SIZE = BOARD_PX + PAD * 2;

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidBoard(state?.board)) {
    renderDefaultReplay(container, context);
    return;
  }

  const board = state.board.map((row) => row.map(Number));
  const flatBoard = board.flat();
  const winningCells = new Set((state.winning_cells || []).map(Number));
  const legalActions = Array.isArray(position.legal_actions) ? position.legal_actions : [];
  const counts = countMarks(flatBoard);

  container.innerHTML = `
    <div class="replay-scene replay-scene-tictactoe">
      <div class="replay-board-frame">
        ${buildBoardSvg(flatBoard, winningCells, state.last_action)}
      </div>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Position</div>
          <div class="status-chip-row">
            ${buildChip(`${formatSide(state.current_player, context.playerNames)} to move`, "accent")}
            ${buildChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${buildChip(`${legalActions.length} open`, legalActions.length <= 3 ? "gold" : "neutral")}
            ${buildResultChip(context)}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Marks</div>
          <div class="material-grid">
            ${buildMarkCard("X", counts.x, "warm")}
            ${buildMarkCard("O", counts.o, "cool")}
          </div>
        </div>
        ${legalActions.length ? `
          <div class="replay-aside-block">
            <div class="replay-aside-label">Legal Moves</div>
            <div class="legal-action-grid">
              ${legalActions.map((a) => `<span class="legal-action-chip">${escapeHtml(a)}</span>`).join("")}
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

function countMarks(flat) {
  return { x: flat.filter((v) => v === 1).length, o: flat.filter((v) => v === -1).length };
}

function buildBoardSvg(flat, winningCells, lastAction) {
  const colLabels = ["A", "B", "C"];
  const rowLabels = ["1", "2", "3"];

  // Grid lines
  const lines = [];
  for (let i = 1; i < BOARD_SIZE; i++) {
    const pos = PAD + i * CELL;
    lines.push(`<line x1="${pos}" y1="${PAD}" x2="${pos}" y2="${PAD + BOARD_PX}" class="ttt-grid-line" />`);
    lines.push(`<line x1="${PAD}" y1="${pos}" x2="${PAD + BOARD_PX}" y2="${pos}" class="ttt-grid-line" />`);
  }

  // Column labels (top)
  const colLabelEls = colLabels.map(
    (label, c) =>
      `<text x="${PAD + c * CELL + CELL / 2}" y="${PAD - 8}" text-anchor="middle" class="board-label">${label}</text>`,
  );
  // Row labels (left)
  const rowLabelEls = rowLabels.map(
    (label, r) =>
      `<text x="${PAD - 10}" y="${PAD + r * CELL + CELL / 2 + 5}" text-anchor="middle" class="board-label">${label}</text>`,
  );

  const marks = [];
  for (let sq = 0; sq < BOARD_SIZE * BOARD_SIZE; sq++) {
    const r = Math.floor(sq / BOARD_SIZE);
    const c = sq % BOARD_SIZE;
    const cx = PAD + c * CELL + CELL / 2;
    const cy = PAD + r * CELL + CELL / 2;
    const isWinning = winningCells.has(sq);
    const isLast = sq === Number(lastAction);

    if (isWinning) {
      marks.push(`<rect x="${PAD + c * CELL + 8}" y="${PAD + r * CELL + 8}" width="${CELL - 16}" height="${CELL - 16}" rx="12" fill="rgba(139,198,138,0.22)" stroke="rgba(139,198,138,0.6)" stroke-width="2" />`);
    } else if (isLast) {
      marks.push(`<rect x="${PAD + c * CELL + 8}" y="${PAD + r * CELL + 8}" width="${CELL - 16}" height="${CELL - 16}" rx="12" fill="rgba(255,255,255,0.1)" />`);
    }

    if (flat[sq] === 1) {
      marks.push(renderX(cx, cy));
    } else if (flat[sq] === -1) {
      marks.push(renderO(cx, cy));
    }
  }

  return `
    <svg class="tictactoe-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Tic-tac-toe replay board">
      <defs>
        <filter id="ttt-mark-shadow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#000" flood-opacity="0.3" />
        </filter>
      </defs>
      <rect x="${PAD}" y="${PAD}" width="${BOARD_PX}" height="${BOARD_PX}" rx="12" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.1)" stroke-width="1" />
      ${lines.join("")}
      ${colLabelEls.join("")}
      ${rowLabelEls.join("")}
      ${marks.join("")}
    </svg>
  `;
}

function renderX(cx, cy) {
  const r = 34;
  return `
    <g filter="url(#ttt-mark-shadow)">
      <line x1="${cx - r}" y1="${cy - r}" x2="${cx + r}" y2="${cy + r}" stroke="#e05a3a" stroke-width="10" stroke-linecap="round" />
      <line x1="${cx + r}" y1="${cy - r}" x2="${cx - r}" y2="${cy + r}" stroke="#e05a3a" stroke-width="10" stroke-linecap="round" />
    </g>
  `;
}

function renderO(cx, cy) {
  return `
    <g filter="url(#ttt-mark-shadow)">
      <circle cx="${cx}" cy="${cy}" r="36" fill="none" stroke="#4a9edd" stroke-width="10" />
    </g>
  `;
}

function buildMarkCard(label, count, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${count}</div>
      <div class="material-breakdown">${count} mark${count === 1 ? "" : "s"}</div>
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
