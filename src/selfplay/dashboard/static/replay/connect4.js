import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const ROWS = 6;
const COLUMNS = 7;
const CELL_SIZE = 80;
const LABEL_SIZE = 34;
const BOARD_WIDTH = COLUMNS * CELL_SIZE;
const BOARD_HEIGHT = ROWS * CELL_SIZE;
const SVG_WIDTH = BOARD_WIDTH + LABEL_SIZE * 2;
const SVG_HEIGHT = BOARD_HEIGHT + LABEL_SIZE * 2;
const COLUMN_NAMES = Array.from({ length: COLUMNS }, (_, column) =>
  String.fromCharCode("A".charCodeAt(0) + column),
);

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidBoard(state?.board)) {
    renderDefaultReplay(container, context);
    return;
  }

  const board = state.board.map((row) => row.map((value) => Number(value)));
  const legalActions = Array.isArray(position.legal_actions) ? position.legal_actions : [];
  const heights = Array.isArray(state.column_heights)
    ? state.column_heights.map((value) => Number(value))
    : inferColumnHeights(board);
  const counts = countDiscs(board);
  const winningCells = new Set((state.winning_cells || []).map((value) => Number(value)));

  container.innerHTML = `
    <div class="replay-scene replay-scene-connect4">
      <div class="replay-board-frame">
        ${buildBoardSvg(board, heights, winningCells, state.last_action)}
      </div>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Position</div>
          <div class="status-chip-row">
            ${buildStatusChip(
              `${formatSide(state.current_player, context.playerNames)} to move`,
              "accent",
            )}
            ${buildStatusChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${buildStatusChip(
              `occupied ${counts.total}/${ROWS * COLUMNS}`,
              counts.total > 28 ? "warm" : "neutral",
            )}
            ${buildStatusChip(
              `${legalActions.length} legal column${legalActions.length === 1 ? "" : "s"}`,
              legalActions.length <= 2 ? "gold" : "neutral",
            )}
            ${buildResultChip(context)}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("Red", counts.red, "warm")}
            ${renderMaterialCard("Yellow", counts.yellow, "gold")}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Columns</div>
          <div class="column-meter-grid">
            ${COLUMN_NAMES.map((label, column) =>
              renderColumnCard(label, heights[column], heights[column] < ROWS),
            ).join("")}
          </div>
        </div>
        ${
          legalActions.length
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Legal Actions</div>
                <div class="legal-action-grid">
                  ${legalActions
                    .map((action) => `<span class="legal-action-chip">${escapeHtml(action)}</span>`)
                    .join("")}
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
}

function hasValidBoard(board) {
  return (
    Array.isArray(board) &&
    board.length === ROWS &&
    board.every((row) => Array.isArray(row) && row.length === COLUMNS)
  );
}

function countDiscs(board) {
  const counts = { red: 0, yellow: 0, total: 0 };
  board.flat().forEach((cell) => {
    if (cell === 1) {
      counts.red += 1;
      counts.total += 1;
    } else if (cell === -1) {
      counts.yellow += 1;
      counts.total += 1;
    }
  });
  return counts;
}

function inferColumnHeights(board) {
  return Array.from({ length: COLUMNS }, (_, column) =>
    board.reduce((height, row) => height + (row[column] !== 0 ? 1 : 0), 0),
  );
}

function buildBoardSvg(board, heights, winningCells, lastAction) {
  const highlights = [];
  const lastMoveCell = lastMoveIndex(lastAction, heights);
  if (lastMoveCell !== null) {
    highlights.push(renderHighlight(lastMoveCell, "last"));
  }
  winningCells.forEach((cell) => {
    highlights.push(renderHighlight(cell, "winning"));
  });

  const columns = COLUMN_NAMES.map((label, column) => {
    const x = LABEL_SIZE + column * CELL_SIZE + CELL_SIZE / 2;
    return `
      <text x="${x}" y="${LABEL_SIZE - 10}" text-anchor="middle" class="board-label">${label}</text>
      <text x="${x}" y="${LABEL_SIZE + BOARD_HEIGHT + 24}" text-anchor="middle" class="board-label">${label}</text>
    `;
  }).join("");

  const slots = [];
  for (let row = 0; row < ROWS; row += 1) {
    for (let column = 0; column < COLUMNS; column += 1) {
      const x = LABEL_SIZE + column * CELL_SIZE + CELL_SIZE / 2;
      const y = LABEL_SIZE + row * CELL_SIZE + CELL_SIZE / 2;
      slots.push(renderSlot(x, y, board[row][column]));
    }
  }

  return `
    <svg class="connect4-board-svg" viewBox="0 0 ${SVG_WIDTH} ${SVG_HEIGHT}" role="img" aria-label="Connect 4 replay board">
      <defs>
        <linearGradient id="connect4-board-shell" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#2f5fb5" />
          <stop offset="100%" stop-color="#18366c" />
        </linearGradient>
        <radialGradient id="connect4-red-disc" cx="34%" cy="30%" r="74%">
          <stop offset="0%" stop-color="#ff8d73" />
          <stop offset="100%" stop-color="#b63b1a" />
        </radialGradient>
        <radialGradient id="connect4-yellow-disc" cx="34%" cy="30%" r="74%">
          <stop offset="0%" stop-color="#fff2ad" />
          <stop offset="100%" stop-color="#d6a323" />
        </radialGradient>
        <filter id="connect4-disc-shadow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="8" stdDeviation="6" flood-color="#0c1630" flood-opacity="0.26" />
        </filter>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_WIDTH}" height="${BOARD_HEIGHT}" rx="32" fill="url(#connect4-board-shell)" />
      ${highlights.join("")}
      ${slots.join("")}
      ${columns}
    </svg>
  `;
}

function renderSlot(centerX, centerY, piece) {
  const disc =
    piece === 1 ? renderDisc("red") : piece === -1 ? renderDisc("yellow") : "";
  return `
    <g transform="translate(${centerX} ${centerY})">
      <circle r="28" fill="rgba(233, 243, 255, 0.18)" stroke="rgba(233, 243, 255, 0.24)" stroke-width="2" />
      ${disc}
    </g>
  `;
}

function renderDisc(tone) {
  return `
    <g filter="url(#connect4-disc-shadow)">
      <circle r="25" fill="url(#connect4-${tone}-disc)" stroke="rgba(12, 22, 48, 0.22)" stroke-width="3" />
      <circle r="18" fill="none" stroke="rgba(255, 255, 255, 0.18)" stroke-width="2" />
    </g>
  `;
}

function renderHighlight(cell, tone) {
  const row = Math.floor(cell / COLUMNS);
  const column = cell % COLUMNS;
  const x = LABEL_SIZE + column * CELL_SIZE + 8;
  const y = LABEL_SIZE + row * CELL_SIZE + 8;
  const colors = {
    last: "rgba(255, 255, 255, 0.18)",
    winning: "rgba(255, 215, 64, 0.22)",
  };
  return `
    <rect
      x="${x}"
      y="${y}"
      width="${CELL_SIZE - 16}"
      height="${CELL_SIZE - 16}"
      rx="20"
      fill="${colors[tone] || colors.last}"
      stroke="rgba(255, 255, 255, 0.2)"
      stroke-width="2"
    />
  `;
}

function lastMoveIndex(lastAction, heights) {
  if (!Number.isInteger(lastAction)) {
    return null;
  }
  const height = Number(heights[lastAction]);
  if (!Number.isInteger(height) || height <= 0) {
    return null;
  }
  const row = ROWS - height;
  return row * COLUMNS + lastAction;
}

function renderMaterialCard(label, count, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${count}</div>
      <div class="material-breakdown">${count} disc${count === 1 ? "" : "s"}</div>
    </div>
  `;
}

function renderColumnCard(label, height, legal) {
  return `
    <div class="column-meter-card ${legal ? "column-meter-card-legal" : "column-meter-card-full"}">
      <div class="column-meter-label">${escapeHtml(label)}</div>
      <div class="column-meter-value">${height}/${ROWS}</div>
      <div class="column-meter-meta">${legal ? "open" : "full"}</div>
    </div>
  `;
}

function buildResultChip(context) {
  if (context.positionIndex !== context.totalPositions - 1) {
    return "";
  }
  if (context.game?.complete === false) {
    return "";
  }
  if (context.game?.truncated) {
    return buildStatusChip("truncated", "warm");
  }
  if (context.game?.winner === 0 || context.game?.winner === 1) {
    return buildStatusChip(
      `${formatSide(context.game.winner, context.playerNames)} wins`,
      "accent",
    );
  }
  return buildStatusChip("draw", "neutral");
}

function buildStatusChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}
