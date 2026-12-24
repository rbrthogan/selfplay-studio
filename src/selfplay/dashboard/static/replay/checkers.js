import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 8;
const PLAYABLE_SQUARES = 32;
const MAX_NO_PROGRESS_PLIES = 80;
const BLACK_MAN = 1;
const BLACK_KING = 2;
const WHITE_MAN = -1;
const WHITE_KING = -2;
const LABEL_SIZE = 32;
const CELL_SIZE = 72;
const BOARD_PIXELS = CELL_SIZE * BOARD_SIZE;
const SVG_SIZE = BOARD_PIXELS + LABEL_SIZE * 2;
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("a".charCodeAt(0) + index),
);
const PLAYABLE_COORDS = [];

for (let row = 0; row < BOARD_SIZE; row += 1) {
  for (let col = 0; col < BOARD_SIZE; col += 1) {
    if ((row + col) % 2 === 1) {
      PLAYABLE_COORDS.push({ row, col });
    }
  }
}

export function renderCheckersReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!state || !Array.isArray(state.board) || state.board.length !== PLAYABLE_SQUARES) {
    renderDefaultReplay(container, context);
    return;
  }

  const pending = new Set((state.pending_captures || []).map((square) => Number(square)));
  const material = summarizeMaterial(state.board, pending);
  const legalActions = Array.isArray(position.legal_actions) ? position.legal_actions : [];
  const move = context.move;

  container.innerHTML = `
    <div class="replay-scene replay-scene-checkers">
      <div class="replay-board-frame">
        ${buildBoardSvg(state, move)}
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
              `no progress ${Number(state.no_progress_count || 0)}/${MAX_NO_PROGRESS_PLIES}`,
              Number(state.no_progress_count || 0) > 60 ? "warm" : "neutral",
            )}
            ${
              Number.isInteger(state.forced_piece)
                ? buildStatusChip(`forced ${squareName(state.forced_piece)}`, "gold")
                : ""
            }
            ${
              pending.size
                ? buildStatusChip(
                    `${pending.size} pending capture${pending.size === 1 ? "" : "s"}`,
                    "warm",
                  )
                : ""
            }
            ${buildResultChip(context)}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("Black", material.blackMen, material.blackKings, "accent")}
            ${renderMaterialCard("White", material.whiteMen, material.whiteKings, "cool")}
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

export function renderGameReplay(container, context) {
  renderCheckersReplay(container, context);
}

function buildBoardSvg(state, move) {
  const pending = new Set((state.pending_captures || []).map((square) => Number(square)));
  const lastMove = decodeAction(move?.action);
  const highlights = [];
  if (lastMove) {
    highlights.push(highlightSquare(lastMove.fromSquare, "source"));
    highlights.push(highlightSquare(lastMove.toSquare, "destination"));
    if (lastMove.jumpedSquare != null) {
      highlights.push(highlightSquare(lastMove.jumpedSquare, "capture"));
    }
  }
  if (Number.isInteger(state.forced_piece)) {
    highlights.push(highlightSquare(state.forced_piece, "forced"));
  }

  const squares = [];
  const labels = [];
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      const x = LABEL_SIZE + col * CELL_SIZE;
      const y = LABEL_SIZE + row * CELL_SIZE;
      const dark = (row + col) % 2 === 1;
      squares.push(
        `<rect x="${x}" y="${y}" width="${CELL_SIZE}" height="${CELL_SIZE}" fill="${
          dark ? "#76513a" : "#ecd6b6"
        }" />`,
      );
    }
  }

  for (let file = 0; file < BOARD_SIZE; file += 1) {
    const x = LABEL_SIZE + file * CELL_SIZE + CELL_SIZE / 2;
    const fileLabel = FILES[file];
    labels.push(
      `<text x="${x}" y="${LABEL_SIZE - 10}" text-anchor="middle" class="board-label">${fileLabel}</text>`,
    );
    labels.push(
      `<text x="${x}" y="${LABEL_SIZE + BOARD_PIXELS + 22}" text-anchor="middle" class="board-label">${fileLabel}</text>`,
    );
  }

  for (let rank = 0; rank < BOARD_SIZE; rank += 1) {
    const y = LABEL_SIZE + rank * CELL_SIZE + CELL_SIZE / 2 + 4;
    const rankLabel = String(BOARD_SIZE - rank);
    labels.push(
      `<text x="${LABEL_SIZE - 12}" y="${y}" text-anchor="middle" class="board-label">${rankLabel}</text>`,
    );
    labels.push(
      `<text x="${LABEL_SIZE + BOARD_PIXELS + 12}" y="${y}" text-anchor="middle" class="board-label">${rankLabel}</text>`,
    );
  }

  const pieces = state.board
    .map((piece, square) => renderPiece(square, Number(piece), pending, state.forced_piece))
    .join("");

  const moveGuide = lastMove ? renderMoveGuide(lastMove) : "";
  return `
    <svg class="checkers-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Checkers replay board">
      <defs>
        <radialGradient id="checkers-piece-black" cx="32%" cy="28%" r="72%">
          <stop offset="0%" stop-color="#56635d" />
          <stop offset="100%" stop-color="#101715" />
        </radialGradient>
        <radialGradient id="checkers-piece-white" cx="32%" cy="28%" r="72%">
          <stop offset="0%" stop-color="#fffaf1" />
          <stop offset="100%" stop-color="#d7c2a1" />
        </radialGradient>
        <filter id="checkers-piece-shadow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="8" stdDeviation="6" flood-color="#0c110f" flood-opacity="0.28" />
        </filter>
        <marker id="checkers-move-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#2a526f" />
        </marker>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="26" fill="#efe5d0" stroke="#9b775e" stroke-width="6" />
      ${squares.join("")}
      ${moveGuide}
      ${highlights.join("")}
      ${pieces}
      ${labels.join("")}
    </svg>
  `;
}

function renderMoveGuide(move) {
  const from = squareCenter(move.fromSquare);
  const to = squareCenter(move.toSquare);
  if (!from || !to) {
    return "";
  }
  return `
    <line
      x1="${from.x}"
      y1="${from.y}"
      x2="${to.x}"
      y2="${to.y}"
      stroke="#2a526f"
      stroke-width="8"
      stroke-linecap="round"
      stroke-dasharray="14 12"
      opacity="0.48"
      marker-end="url(#checkers-move-arrow)"
    />
  `;
}

function highlightSquare(square, tone) {
  const coord = PLAYABLE_COORDS[square];
  if (!coord) {
    return "";
  }

  const fills = {
    source: "rgba(42, 82, 111, 0.2)",
    destination: "rgba(25, 103, 77, 0.22)",
    capture: "rgba(184, 92, 56, 0.24)",
    forced: "rgba(193, 143, 47, 0.14)",
  };
  const strokes = {
    source: "#2a526f",
    destination: "#19674d",
    capture: "#b85c38",
    forced: "#c18f2f",
  };
  const x = LABEL_SIZE + coord.col * CELL_SIZE + 8;
  const y = LABEL_SIZE + coord.row * CELL_SIZE + 8;

  return `
    <rect
      x="${x}"
      y="${y}"
      width="${CELL_SIZE - 16}"
      height="${CELL_SIZE - 16}"
      rx="16"
      fill="${fills[tone]}"
      stroke="${strokes[tone]}"
      stroke-width="${tone === "forced" ? 4 : 3}"
      ${tone === "forced" ? 'stroke-dasharray="10 8"' : ""}
    />
  `;
}

function renderPiece(square, piece, pending, forcedSquare) {
  if (!piece) {
    return "";
  }

  const center = squareCenter(square);
  if (!center) {
    return "";
  }

  const isPending = pending.has(square);
  const isKing = Math.abs(piece) === BLACK_KING;
  const variant = piece > 0 ? "black" : "white";
  const rim = piece > 0 ? "#223029" : "#ead9bd";
  const innerRim = piece > 0 ? "rgba(255, 255, 255, 0.18)" : "rgba(255, 255, 255, 0.68)";
  const crownFill = piece > 0 ? "#f0d481" : "#8f6335";

  return `
    <g transform="translate(${center.x} ${center.y})" filter="url(#checkers-piece-shadow)" opacity="${isPending ? 0.38 : 1}">
      ${square === forcedSquare ? '<circle r="31" fill="none" stroke="#c18f2f" stroke-width="4" stroke-dasharray="8 6" />' : ""}
      <circle r="25" fill="url(#checkers-piece-${variant})" stroke="${rim}" stroke-width="3.5" />
      <circle r="18.5" fill="none" stroke="${innerRim}" stroke-width="2.5" />
      ${isKing ? renderCrown(crownFill) : ""}
      ${
        isPending
          ? '<path d="M -16 16 L 16 -16" stroke="#b85c38" stroke-width="5" stroke-linecap="round" />'
          : ""
      }
    </g>
  `;
}

function renderCrown(fill) {
  return `
    <path
      d="M -14 8 L -10 -10 L -2 -1 L 0 -13 L 6 -1 L 14 -10 L 18 8 Z"
      fill="${fill}"
      stroke="rgba(23, 37, 29, 0.22)"
      stroke-width="1.5"
      stroke-linejoin="round"
    />
    <circle cx="-10" cy="-10" r="2.2" fill="${fill}" />
    <circle cx="0" cy="-13" r="2.2" fill="${fill}" />
    <circle cx="14" cy="-10" r="2.2" fill="${fill}" />
  `;
}

function renderMaterialCard(label, men, kings, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${men + kings}</div>
      <div class="material-breakdown">${men} men · ${kings} kings</div>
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

function summarizeMaterial(board, pending) {
  const summary = {
    blackMen: 0,
    blackKings: 0,
    whiteMen: 0,
    whiteKings: 0,
  };

  board.forEach((piece, square) => {
    if (pending.has(square)) {
      return;
    }
    if (piece === BLACK_MAN) {
      summary.blackMen += 1;
    } else if (piece === BLACK_KING) {
      summary.blackKings += 1;
    } else if (piece === WHITE_MAN) {
      summary.whiteMen += 1;
    } else if (piece === WHITE_KING) {
      summary.whiteKings += 1;
    }
  });

  return summary;
}

function decodeAction(action) {
  if (!Number.isInteger(action)) {
    return null;
  }
  const fromSquare = Math.floor(action / PLAYABLE_SQUARES);
  const toSquare = action % PLAYABLE_SQUARES;
  const from = PLAYABLE_COORDS[fromSquare];
  const to = PLAYABLE_COORDS[toSquare];
  if (!from || !to) {
    return null;
  }

  let jumpedSquare = null;
  if (Math.abs(from.row - to.row) === 2 && Math.abs(from.col - to.col) === 2) {
    const jumpedRow = (from.row + to.row) / 2;
    const jumpedCol = (from.col + to.col) / 2;
    jumpedSquare = PLAYABLE_COORDS.findIndex(
      (coord) => coord.row === jumpedRow && coord.col === jumpedCol,
    );
  }

  return { fromSquare, toSquare, jumpedSquare };
}

function squareCenter(square) {
  const coord = PLAYABLE_COORDS[square];
  if (!coord) {
    return null;
  }
  return {
    x: LABEL_SIZE + coord.col * CELL_SIZE + CELL_SIZE / 2,
    y: LABEL_SIZE + coord.row * CELL_SIZE + CELL_SIZE / 2,
  };
}

function squareName(square) {
  const coord = PLAYABLE_COORDS[square];
  if (!coord) {
    return "?";
  }
  return `${FILES[coord.col]}${BOARD_SIZE - coord.row}`;
}
