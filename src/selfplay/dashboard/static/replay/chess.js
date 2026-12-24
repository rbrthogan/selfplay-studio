import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 8;
const CELL_SIZE = 64;
const LABEL_SIZE = 34;
const BOARD_PIXELS = BOARD_SIZE * CELL_SIZE;
const SVG_SIZE = BOARD_PIXELS + LABEL_SIZE * 2;
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("A".charCodeAt(0) + index),
);
const PIECE_KEYS = ["pawns", "knights", "bishops", "rooks", "queens", "kings"];
const PIECE_LABELS = {
  pawns: "Pawns",
  knights: "Knights",
  bishops: "Bishops",
  rooks: "Rooks",
  queens: "Queens",
  kings: "Kings",
};
const PIECE_GLYPHS = {
  white: {
    pawns: "♙",
    knights: "♘",
    bishops: "♗",
    rooks: "♖",
    queens: "♕",
    kings: "♔",
  },
  black: {
    pawns: "♟",
    knights: "♞",
    bishops: "♝",
    rooks: "♜",
    queens: "♛",
    kings: "♚",
  },
};

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidState(state)) {
    renderDefaultReplay(container, context);
    return;
  }

  const pieces = collectPieces(state);
  const lastMove = normalizeLastMove(state.last_move);
  const legalMoves = resolveLegalMoves(position, context.interactiveActions);
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";
  const result = String(state.result || "*");

  container.innerHTML = `
    <div class="replay-scene replay-scene-chess ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame chess-board-shell">
        ${buildBoardSvg({
          pieces,
          legalMoves,
          lastMove,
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
            ${buildChip(`${legalMoves.length} legal moves`, legalMoves.length <= 8 ? "gold" : "neutral")}
            ${result !== "*" ? buildChip(result, result === "1/2-1/2" ? "warm" : "gold") : ""}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("White", countPieces(state.white), state.current_player === 0 ? "accent" : "neutral")}
            ${renderMaterialCard("Black", countPieces(state.black), state.current_player === 1 ? "accent" : "neutral")}
          </div>
          <p class="material-breakdown chess-material-line">
            ${escapeHtml(materialBreakdown(state.white, "White"))}<br>
            ${escapeHtml(materialBreakdown(state.black, "Black"))}
          </p>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Rights</div>
          <div class="status-chip-row">
            ${buildChip(`castles ${state.castling_rights || "-"}`, "neutral")}
            ${buildChip(`ep ${state.en_passant || "-"}`, "cool")}
            ${buildChip(`clock ${Number(state.halfmove_clock || 0)}`, "neutral")}
          </div>
          ${
            state.draw_reason
              ? `<p class="material-breakdown">Draw reason: ${escapeHtml(String(state.draw_reason))}</p>`
              : ""
          }
        </div>
        ${
          lastMove
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Move</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">${escapeHtml(lastMove.from.toUpperCase())}</div>
                  <div class="column-meter-value">${escapeHtml(lastMove.to.toUpperCase())}</div>
                  <div class="material-breakdown">${escapeHtml(lastMove.uci)}</div>
                </div>
              </div>
            `
            : ""
        }
        ${
          !liveBoard && legalMoves.length
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Legal Moves</div>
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
          <summary>FEN / ASCII snapshot</summary>
          <pre class="board board-fallback">${escapeHtml(`${state.fen || ""}\n\n${position.rendered || ""}`)}</pre>
        </details>
      </aside>
    </div>
  `;

  if (boardIsInteractive && !context.interactiveDisabled) {
    container.querySelectorAll("[data-chess-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.chessAction));
      });
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          context.onAction(Number(element.dataset.chessAction));
        }
      });
    });
  }
}

function hasValidState(state) {
  return (
    state &&
    state.white &&
    state.black &&
    typeof state.white === "object" &&
    typeof state.black === "object"
  );
}

function collectPieces(state) {
  const pieces = [];
  for (const color of ["white", "black"]) {
    const side = state[color] || {};
    for (const key of PIECE_KEYS) {
      for (const square of normalizeSquareNames(side[key])) {
        pieces.push({ color, key, square });
      }
    }
  }
  return pieces;
}

function normalizeSquareNames(values) {
  return (Array.isArray(values) ? values : [])
    .map((value) => String(value || "").trim().toLowerCase())
    .filter((value) => /^[a-h][1-8]$/.test(value));
}

function normalizeLastMove(value) {
  const uci = typeof value === "string" ? value : value && typeof value.uci === "string" ? value.uci : "";
  return parseUci(uci);
}

function resolveLegalMoves(position, interactiveActions) {
  const rawActions =
    Array.isArray(interactiveActions) && interactiveActions.length
      ? interactiveActions
      : (Array.isArray(position?.legal_actions) ? position.legal_actions : []).map((label) => ({
          action: null,
          label,
        }));
  return rawActions
    .map((entry) => {
      const label = typeof entry === "string" ? entry : String(entry.label || "");
      const parsed = parseUci(label);
      if (!parsed) {
        return null;
      }
      return {
        action: Number.isInteger(entry.action) ? Number(entry.action) : null,
        label,
        ...parsed,
      };
    })
    .filter((entry) => entry !== null);
}

function parseUci(value) {
  const normalized = String(value || "").trim().toLowerCase();
  const match = normalized.match(/^([a-h][1-8])([a-h][1-8])([qrbn])?$/);
  if (!match) {
    return null;
  }
  return {
    uci: normalized,
    from: match[1],
    to: match[2],
    promotion: match[3] || null,
  };
}

function buildBoardSvg({ pieces, legalMoves, lastMove, interactive, disabled }) {
  const pieceBySquare = new Map(pieces.map((piece) => [piece.square, piece]));
  return `
    <svg class="chess-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Chess board">
      <defs>
        <linearGradient id="chess-light" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#e9d7ae" />
          <stop offset="100%" stop-color="#cfa86e" />
        </linearGradient>
        <linearGradient id="chess-dark" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#81613b" />
          <stop offset="100%" stop-color="#4d3828" />
        </linearGradient>
        <marker id="chess-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" class="chess-arrow-head" />
        </marker>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="18" class="chess-board-backdrop" />
      ${renderSquares(lastMove)}
      ${renderLabels()}
      ${lastMove ? renderLastMove(lastMove) : ""}
      ${
        interactive
          ? legalMoves.map((move) => renderLegalMove(move, disabled)).join("")
          : ""
      }
      ${Array.from(pieceBySquare.values()).map(renderPiece).join("")}
    </svg>
  `;
}

function renderSquares(lastMove) {
  const lastSquares = new Set(lastMove ? [lastMove.from, lastMove.to] : []);
  const squares = [];
  for (let rank = BOARD_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < BOARD_SIZE; file += 1) {
      const square = `${String.fromCharCode("a".charCodeAt(0) + file)}${rank + 1}`;
      const point = squareRect(square);
      const tone = (rank + file) % 2 === 0 ? "dark" : "light";
      squares.push(
        `<rect x="${point.x}" y="${point.y}" width="${CELL_SIZE}" height="${CELL_SIZE}" class="chess-square chess-square-${tone} ${lastSquares.has(square) ? "chess-square-last" : ""}" />`,
      );
    }
  }
  return squares.join("");
}

function renderLabels() {
  const labels = [];
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    const file = FILES[index];
    const x = LABEL_SIZE + index * CELL_SIZE + CELL_SIZE / 2;
    labels.push(`<text x="${x}" y="24" text-anchor="middle" class="chess-label">${file}</text>`);
    labels.push(`<text x="${x}" y="${SVG_SIZE - 10}" text-anchor="middle" class="chess-label">${file}</text>`);
    const rank = BOARD_SIZE - index;
    const y = LABEL_SIZE + index * CELL_SIZE + CELL_SIZE / 2 + 5;
    labels.push(`<text x="18" y="${y}" text-anchor="middle" class="chess-label">${rank}</text>`);
    labels.push(`<text x="${SVG_SIZE - 18}" y="${y}" text-anchor="middle" class="chess-label">${rank}</text>`);
  }
  return labels.join("");
}

function renderLastMove(move) {
  const from = squarePoint(move.from);
  const to = squarePoint(move.to);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="chess-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="10" class="chess-last-from" />
    <circle cx="${to.x}" cy="${to.y}" r="18" class="chess-last-to" />
  `;
}

function renderLegalMove(move, disabled) {
  const from = squarePoint(move.from);
  const to = squarePoint(move.to);
  const promotion = move.promotion ? `<text x="${to.x}" y="${to.y + 5}" text-anchor="middle" class="chess-promotion-label">${move.promotion.toUpperCase()}</text>` : "";
  return `
    <g class="chess-action-target ${disabled ? "chess-action-disabled" : ""}" data-chess-action="${move.action}" tabindex="0" role="button" aria-label="${escapeHtml(move.label)}">
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="chess-action-line" marker-end="url(#chess-arrow)" />
      <circle cx="${from.x}" cy="${from.y}" r="5" class="chess-action-source" />
      <circle cx="${to.x}" cy="${to.y}" r="15" class="chess-action-destination" />
      ${promotion}
    </g>
  `;
}

function renderPiece(piece) {
  const point = squarePoint(piece.square);
  const glyph = PIECE_GLYPHS[piece.color][piece.key];
  return `
    <g class="chess-piece chess-piece-${piece.color}">
      <ellipse cx="${point.x}" cy="${point.y + 16}" rx="21" ry="7" class="chess-piece-shadow" />
      <circle cx="${point.x}" cy="${point.y + 3}" r="24" class="chess-piece-disc" />
      <text x="${point.x}" y="${point.y + 12}" text-anchor="middle" class="chess-piece-glyph">${glyph}</text>
    </g>
  `;
}

function squareRect(square) {
  const file = square.charCodeAt(0) - "a".charCodeAt(0);
  const rank = Number(square[1]) - 1;
  return {
    x: LABEL_SIZE + file * CELL_SIZE,
    y: LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE,
  };
}

function squarePoint(square) {
  const rect = squareRect(square);
  return {
    x: rect.x + CELL_SIZE / 2,
    y: rect.y + CELL_SIZE / 2,
  };
}

function countPieces(side) {
  return PIECE_KEYS.reduce((total, key) => total + normalizeSquareNames(side?.[key]).length, 0);
}

function materialBreakdown(side, label) {
  const parts = PIECE_KEYS
    .filter((key) => key !== "kings")
    .map((key) => `${PIECE_LABELS[key][0]}${normalizeSquareNames(side?.[key]).length}`);
  return `${label}: ${parts.join(" ")}`;
}

function renderLiveHint(liveBoard, boardIsInteractive, legalMoves) {
  if (!liveBoard) {
    return "";
  }
  if (!boardIsInteractive) {
    return `<p class="material-breakdown">Use the move list to choose a legal chess move.</p>`;
  }
  if (!legalMoves.length) {
    return `<p class="material-breakdown">No legal moves are available.</p>`;
  }
  return `<p class="material-breakdown">Choose a highlighted move line or use the move list.</p>`;
}

function renderMaterialCard(label, value, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-card-label">${escapeHtml(label)}</div>
      <div class="material-card-value">${Number(value || 0)}</div>
    </div>
  `;
}

function buildChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}
