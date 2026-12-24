import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 8;
const CELL_SIZE = 68;
const LABEL_SIZE = 34;
const WRAP_BAND = 68;
const BOARD_PIXELS = BOARD_SIZE * CELL_SIZE;
const BOARD_ORIGIN = LABEL_SIZE + WRAP_BAND;
const SVG_SIZE = BOARD_PIXELS + 2 * (LABEL_SIZE + WRAP_BAND);
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("a".charCodeAt(0) + index),
);

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidState(state)) {
    renderDefaultReplay(container, context);
    return;
  }

  const legalActions = Array.isArray(position.legal_actions) ? position.legal_actions : [];
  const obstacleCount = Number(state.obstacle_count || state.obstacles.length);
  const whiteSquares = normalizeSquareNames(state.white_squares, state.white_positions);
  const blackSquares = normalizeSquareNames(state.black_squares, state.black_positions);
  const lastMove = state.last_move && typeof state.last_move === "object" ? state.last_move : null;
  const currentSeat = formatSide(state.current_player, context.playerNames);
  const currentColor = String(state.current_color || "");

  container.innerHTML = `
    <div class="replay-scene replay-scene-continuum">
      <div class="replay-board-frame">
        ${buildBoardSvg(state)}
      </div>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Position</div>
          <div class="status-chip-row">
            ${buildStatusChip(`${currentSeat} to move`, "accent")}
            ${buildStatusChip(`${currentColor} control`, currentColor === "white" ? "gold" : "cool")}
            ${buildStatusChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${buildStatusChip(`${obstacleCount}/60 obstacles`, obstacleCount > 40 ? "warm" : "neutral")}
            ${buildStatusChip(`${legalActions.length} legal choices`, legalActions.length <= 4 ? "gold" : "neutral")}
            ${state.swap_available ? buildStatusChip("pie live", "gold") : ""}
            ${lastMove?.kind === "swap" ? buildStatusChip("pie used", "warm") : ""}
            ${buildResultChip(context)}
          </div>
          <p class="replay-aside-copy">
            The outer ghost band mirrors the opposite edge, so every side of the board visibly feeds back into the field.
          </p>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Control</div>
          <div class="material-grid">
            ${renderSummaryCard(
              "Opener",
              state.opener_color,
              state.current_player === 0 ? "accent" : "neutral",
              state.current_player === 0 ? "moves now" : "waiting",
            )}
            ${renderSummaryCard(
              "Responder",
              state.responder_color,
              state.current_player === 1 ? "accent" : "neutral",
              state.current_player === 1 ? "moves now" : "waiting",
            )}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Coordinates</div>
          <div class="material-grid">
            ${renderCoordinateCard("White", whiteSquares, "gold")}
            ${renderCoordinateCard("Black", blackSquares, "cool")}
          </div>
        </div>
        ${
          lastMove
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Move</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">${escapeHtml(lastMove.kind === "swap" ? "Pie rule" : "Slide")}</div>
                  <div class="column-meter-value">${escapeHtml(lastMove.label || "unknown")}</div>
                  <div class="material-breakdown">
                    ${
                      lastMove.kind === "swap"
                        ? "The responder exchanged colors and handed the next standard move back to the opener."
                        : `Path ${escapeHtml((lastMove.path_names || []).join(" -> "))}. Obstacle dropped on ${escapeHtml(lastMove.placed_obstacle_square || "")}.`
                    }
                  </div>
                </div>
              </div>
            `
            : ""
        }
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

function hasValidState(state) {
  return (
    state &&
    Array.isArray(state.white_positions) &&
    state.white_positions.length === 2 &&
    Array.isArray(state.black_positions) &&
    state.black_positions.length === 2 &&
    Array.isArray(state.obstacles)
  );
}

function buildBoardSvg(state) {
  const lastMove = state.last_move && typeof state.last_move === "object" ? state.last_move : null;
  const overlays = [];
  if (lastMove?.kind === "slide") {
    overlays.push(renderSquareHalo(lastMove.from_square, "source"));
    overlays.push(renderSquareHalo(lastMove.to_square, "destination"));
    (lastMove.path || []).forEach((square, index, path) => {
      overlays.push(renderPathMarker(square, index === path.length - 1));
    });
  }
  if (lastMove?.kind === "swap") {
    overlays.push(renderSwapAura(state.white_positions));
    overlays.push(renderSwapAura(state.black_positions));
  }

  const tokens = buildTokenMap(state);
  const ghostCells = [
    ...renderGhostRow(tokens, 0, LABEL_SIZE),
    ...renderGhostRow(tokens, BOARD_SIZE - 1, BOARD_ORIGIN + BOARD_PIXELS),
    ...renderGhostColumn(tokens, BOARD_SIZE - 1, LABEL_SIZE),
    ...renderGhostColumn(tokens, 0, BOARD_ORIGIN + BOARD_PIXELS),
  ];

  const boardCells = [];
  const labels = [];
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let column = 0; column < BOARD_SIZE; column += 1) {
      const x = BOARD_ORIGIN + column * CELL_SIZE;
      const y = BOARD_ORIGIN + row * CELL_SIZE;
      boardCells.push(renderMainCell(x, y, row, column));
    }
  }

  for (let index = 0; index < BOARD_SIZE; index += 1) {
    const x = BOARD_ORIGIN + index * CELL_SIZE + CELL_SIZE / 2;
    const y = BOARD_ORIGIN + index * CELL_SIZE + CELL_SIZE / 2;
    labels.push(
      `<text x="${x}" y="${BOARD_ORIGIN - 16}" text-anchor="middle" class="board-label">${FILES[index]}</text>`,
    );
    labels.push(
      `<text x="${x}" y="${BOARD_ORIGIN + BOARD_PIXELS + 26}" text-anchor="middle" class="board-label">${FILES[index]}</text>`,
    );
    labels.push(
      `<text x="${BOARD_ORIGIN - 16}" y="${y + 5}" text-anchor="middle" class="board-label">${BOARD_SIZE - index}</text>`,
    );
    labels.push(
      `<text x="${BOARD_ORIGIN + BOARD_PIXELS + 16}" y="${y + 5}" text-anchor="middle" class="board-label">${BOARD_SIZE - index}</text>`,
    );
  }

  const pieces = Array.from(tokens.entries())
    .map(([square, token]) => renderToken(Number(square), token, state.current_color))
    .join("");

  return `
    <svg class="continuum-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Continuum toroidal board">
      <defs>
        <linearGradient id="continuum-board-bg" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#0f2331" />
          <stop offset="55%" stop-color="#173d4e" />
          <stop offset="100%" stop-color="#1f5b58" />
        </linearGradient>
        <radialGradient id="continuum-white-piece" cx="32%" cy="28%" r="72%">
          <stop offset="0%" stop-color="#fffef8" />
          <stop offset="100%" stop-color="#d9c8a4" />
        </radialGradient>
        <radialGradient id="continuum-black-piece" cx="32%" cy="28%" r="72%">
          <stop offset="0%" stop-color="#4f646c" />
          <stop offset="100%" stop-color="#121a1d" />
        </radialGradient>
        <filter id="continuum-shadow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="8" stdDeviation="6" flood-color="#07131a" flood-opacity="0.28" />
        </filter>
        <marker id="continuum-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(232, 242, 244, 0.72)" />
        </marker>
      </defs>
      <rect x="${BOARD_ORIGIN}" y="${BOARD_ORIGIN}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="30" fill="url(#continuum-board-bg)" stroke="rgba(232, 242, 244, 0.18)" stroke-width="4" />
      ${renderWrapGuide()}
      ${ghostCells.join("")}
      ${boardCells.join("")}
      ${overlays.join("")}
      ${pieces}
      ${labels.join("")}
    </svg>
  `;
}

function renderWrapGuide() {
  const topY = BOARD_ORIGIN - WRAP_BAND / 2;
  const leftX = BOARD_ORIGIN - WRAP_BAND / 2;
  const bottomY = BOARD_ORIGIN + BOARD_PIXELS + WRAP_BAND / 2;
  const rightX = BOARD_ORIGIN + BOARD_PIXELS + WRAP_BAND / 2;
  return `
    <line
      x1="${BOARD_ORIGIN + 18}"
      y1="${topY}"
      x2="${BOARD_ORIGIN + BOARD_PIXELS - 18}"
      y2="${topY}"
      stroke="rgba(232, 242, 244, 0.34)"
      stroke-width="3"
      stroke-dasharray="10 8"
      marker-start="url(#continuum-arrow)"
      marker-end="url(#continuum-arrow)"
    />
    <line
      x1="${leftX}"
      y1="${BOARD_ORIGIN + 18}"
      x2="${leftX}"
      y2="${BOARD_ORIGIN + BOARD_PIXELS - 18}"
      stroke="rgba(232, 242, 244, 0.34)"
      stroke-width="3"
      stroke-dasharray="10 8"
      marker-start="url(#continuum-arrow)"
      marker-end="url(#continuum-arrow)"
    />
    <text x="${BOARD_ORIGIN + BOARD_PIXELS / 2}" y="${topY - 10}" text-anchor="middle" class="board-label">wrap</text>
    <text x="${rightX + 8}" y="${BOARD_ORIGIN + BOARD_PIXELS / 2}" text-anchor="middle" class="board-label" transform="rotate(90 ${rightX + 8} ${BOARD_ORIGIN + BOARD_PIXELS / 2})">wrap</text>
    <text x="${BOARD_ORIGIN + BOARD_PIXELS / 2}" y="${bottomY + 24}" text-anchor="middle" class="board-label">row 8 reconnects to row 1</text>
  `;
}

function renderGhostRow(tokens, rankIndex, y) {
  return Array.from({ length: BOARD_SIZE }, (_, fileIndex) => {
    const square = rankIndex * BOARD_SIZE + fileIndex;
    const x = BOARD_ORIGIN + fileIndex * CELL_SIZE;
    return renderGhostCell(x, y, square, tokens.get(square));
  });
}

function renderGhostColumn(tokens, fileIndex, x) {
  return Array.from({ length: BOARD_SIZE }, (_, row) => {
    const rankIndex = BOARD_SIZE - 1 - row;
    const square = rankIndex * BOARD_SIZE + fileIndex;
    const y = BOARD_ORIGIN + row * CELL_SIZE;
    return renderGhostCell(x, y, square, tokens.get(square));
  });
}

function renderMainCell(x, y, row, column) {
  const fill = (row + column) % 2 === 0 ? "rgba(255, 255, 255, 0.055)" : "rgba(0, 0, 0, 0.06)";
  return `
    <rect
      x="${x}"
      y="${y}"
      width="${CELL_SIZE}"
      height="${CELL_SIZE}"
      fill="${fill}"
      stroke="rgba(232, 242, 244, 0.08)"
      stroke-width="1.5"
    />
  `;
}

function renderGhostCell(x, y, square, token) {
  return `
    <g opacity="0.26">
      <rect
        x="${x}"
        y="${y}"
        width="${CELL_SIZE}"
        height="${CELL_SIZE}"
        rx="14"
        fill="rgba(255, 255, 255, 0.055)"
        stroke="rgba(232, 242, 244, 0.08)"
        stroke-width="1.5"
      />
      ${token ? renderToken(square, token, null, 0.48) : ""}
    </g>
  `;
}

function buildTokenMap(state) {
  const tokens = new Map();
  state.obstacles.forEach((square) => {
    tokens.set(Number(square), "obstacle");
  });
  state.white_positions.forEach((square) => {
    tokens.set(Number(square), "white");
  });
  state.black_positions.forEach((square) => {
    tokens.set(Number(square), "black");
  });
  return tokens;
}

function renderToken(square, token, currentColor = null, opacity = 1) {
  const coord = squareRect(square);
  const active =
    currentColor && ((currentColor === "white" && token === "white") || (currentColor === "black" && token === "black"));
  if (token === "obstacle") {
    return `
      <g transform="translate(${coord.cx} ${coord.cy})" opacity="${opacity}" filter="url(#continuum-shadow)">
        <circle r="21" fill="#0a1114" stroke="rgba(233, 243, 245, 0.12)" stroke-width="2.5" />
        <path d="M -12 -7 L 12 9 M -8 11 L 10 -12" stroke="rgba(233, 243, 245, 0.18)" stroke-width="2.5" stroke-linecap="round" />
      </g>
    `;
  }
  const tone = token === "white" ? "white" : "black";
  const ring = active ? "#e7be53" : token === "white" ? "#f7f2df" : "#6b8590";
  return `
    <g transform="translate(${coord.cx} ${coord.cy})" opacity="${opacity}" filter="url(#continuum-shadow)">
      <circle r="24" fill="url(#continuum-${tone}-piece)" stroke="${ring}" stroke-width="${active ? 4 : 3}" />
      <circle r="16" fill="none" stroke="rgba(255, 255, 255, 0.18)" stroke-width="2" />
    </g>
  `;
}

function renderSquareHalo(square, tone) {
  if (!Number.isInteger(square)) {
    return "";
  }
  const coord = squareRect(square);
  const fill = tone === "source" ? "rgba(184, 92, 56, 0.18)" : "rgba(231, 190, 83, 0.18)";
  const stroke = tone === "source" ? "#b85c38" : "#e7be53";
  return `
    <rect
      x="${coord.x + 8}"
      y="${coord.y + 8}"
      width="${CELL_SIZE - 16}"
      height="${CELL_SIZE - 16}"
      rx="18"
      fill="${fill}"
      stroke="${stroke}"
      stroke-width="3"
    />
  `;
}

function renderPathMarker(square, terminal) {
  if (!Number.isInteger(square)) {
    return "";
  }
  const coord = squareRect(square);
  return `
    <circle
      cx="${coord.cx}"
      cy="${coord.cy}"
      r="${terminal ? 10 : 7}"
      fill="${terminal ? "rgba(231, 190, 83, 0.68)" : "rgba(232, 242, 244, 0.38)"}"
      stroke="rgba(12, 19, 26, 0.32)"
      stroke-width="2"
    />
  `;
}

function renderSwapAura(squares) {
  return (Array.isArray(squares) ? squares : [])
    .map((square) => {
      if (!Number.isInteger(square)) {
        return "";
      }
      const coord = squareRect(square);
      return `
        <circle
          cx="${coord.cx}"
          cy="${coord.cy}"
          r="30"
          fill="none"
          stroke="rgba(231, 190, 83, 0.34)"
          stroke-width="3"
          stroke-dasharray="10 8"
        />
      `;
    })
    .join("");
}

function squareRect(square) {
  const fileIndex = Number(square) % BOARD_SIZE;
  const rankIndex = Math.floor(Number(square) / BOARD_SIZE);
  const row = BOARD_SIZE - 1 - rankIndex;
  const x = BOARD_ORIGIN + fileIndex * CELL_SIZE;
  const y = BOARD_ORIGIN + row * CELL_SIZE;
  return {
    x,
    y,
    cx: x + CELL_SIZE / 2,
    cy: y + CELL_SIZE / 2,
  };
}

function normalizeSquareNames(names, positions) {
  if (Array.isArray(names) && names.every((value) => typeof value === "string")) {
    return names;
  }
  return (Array.isArray(positions) ? positions : []).map(squareName);
}

function squareName(square) {
  const numeric = Number(square);
  if (!Number.isInteger(numeric) || numeric < 0 || numeric >= BOARD_SIZE * BOARD_SIZE) {
    return "?";
  }
  const fileIndex = numeric % BOARD_SIZE;
  const rankIndex = Math.floor(numeric / BOARD_SIZE);
  return `${FILES[fileIndex]}${rankIndex + 1}`;
}

function renderSummaryCard(label, color, tone, meta) {
  return `
    <div class="material-card material-${tone === "neutral" ? "accent" : tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${escapeHtml(String(color || "unknown"))}</div>
      <div class="material-breakdown">${escapeHtml(meta)}</div>
    </div>
  `;
}

function renderCoordinateCard(label, squares, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">2</div>
      <div class="material-breakdown">${escapeHtml((squares || []).join(" · "))}</div>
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
  return "";
}

function buildStatusChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}
