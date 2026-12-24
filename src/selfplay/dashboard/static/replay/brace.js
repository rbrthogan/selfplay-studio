import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 9;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const DIR_COUNT = 4;
const CELL_SIZE = 58;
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

  const whiteStones = normalizeSquares(state.white_stones);
  const blackStones = normalizeSquares(state.black_stones);
  const pillars = normalizeSquares(state.pillars);
  const captured = normalizeSquares(state.captured);
  const lastFrom = Number.isInteger(state.last_from) ? Number(state.last_from) : null;
  const lastTo = Number.isInteger(state.last_to) ? Number(state.last_to) : null;
  const occupied = new Set([...whiteStones, ...blackStones, ...pillars]);
  const legalMoves = resolveLegalMoves(position, context.interactiveActions, occupied);
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";

  container.innerHTML = `
    <div class="replay-scene replay-scene-brace ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame brace-board-shell">
        ${buildBoardSvg({
          whiteStones,
          blackStones,
          pillars,
          captured,
          legalMoves,
          lastFrom,
          lastTo,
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
            ${buildResultChip(context)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("White", whiteStones.length, state.current_player === 0 ? "accent" : "neutral")}
            ${renderMaterialCard("Black", blackStones.length, state.current_player === 1 ? "accent" : "neutral")}
            ${renderMaterialCard("Pillars", pillars.length, "gold")}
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
                  <div class="material-breakdown">
                    ${captured.length
                      ? `Captured ${captured.map((square) => escapeHtml(squareName(square))).join(", ")}`
                      : "No custodian capture on this slide."}
                  </div>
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
    container.querySelectorAll("[data-brace-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.braceAction));
      });
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          context.onAction(Number(element.dataset.braceAction));
        }
      });
    });
  }
}

function hasValidState(state) {
  return (
    state &&
    Array.isArray(state.white_stones) &&
    Array.isArray(state.black_stones) &&
    Array.isArray(state.pillars)
  );
}

function normalizeSquares(values) {
  return (Array.isArray(values) ? values : [])
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 0 && value < BOARD_CELLS);
}

function resolveLegalMoves(position, interactiveActions, occupied) {
  if (Array.isArray(interactiveActions) && interactiveActions.length) {
    return interactiveActions
      .map((entry) => {
        const decoded = decodeAction(entry.action);
        if (!decoded) {
          return null;
        }
        return {
          action: Number(entry.action),
          label: String(entry.label),
          from: decoded.from,
          direction: decoded.direction,
          to: slideDestination(decoded.from, decoded.direction, occupied),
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
  const match = normalized.match(/^([A-I][1-9])\s+([NESW])\s+->\s+([A-I][1-9])$/);
  if (!match) {
    return null;
  }
  return {
    action: null,
    label: normalized,
    from: squareFromName(match[1]),
    direction: DIRECTION_LABELS.indexOf(match[2]),
    to: squareFromName(match[3]),
  };
}

function slideDestination(from, direction, occupied) {
  let next = step(from, direction);
  if (next == null || occupied.has(next)) {
    return null;
  }
  let destination = next;
  while (true) {
    next = step(destination, direction);
    if (next == null || occupied.has(next)) {
      return destination;
    }
    destination = next;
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
  whiteStones,
  blackStones,
  pillars,
  captured,
  legalMoves,
  lastFrom,
  lastTo,
  currentPlayer,
  interactive,
  disabled,
}) {
  const capturedSet = new Set(captured);
  const pieces = [
    ...whiteStones.map((square) => renderStone(square, "white", square === lastTo, currentPlayer === 0)),
    ...blackStones.map((square) => renderStone(square, "black", square === lastTo, currentPlayer === 1)),
    ...pillars.map((square) => renderPillar(square, square === lastTo)),
  ].join("");

  return `
    <svg class="brace-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Brace board">
      <defs>
        <linearGradient id="brace-board-bg" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#d9d0b8" />
          <stop offset="56%" stop-color="#b8b098" />
          <stop offset="100%" stop-color="#8c846f" />
        </linearGradient>
        <radialGradient id="brace-white-stone" cx="34%" cy="26%" r="72%">
          <stop offset="0%" stop-color="#fffaf0" />
          <stop offset="62%" stop-color="#f4ead4" />
          <stop offset="100%" stop-color="#d0bf98" />
        </radialGradient>
        <radialGradient id="brace-black-stone" cx="34%" cy="26%" r="72%">
          <stop offset="0%" stop-color="#68716a" />
          <stop offset="66%" stop-color="#222820" />
          <stop offset="100%" stop-color="#0d100d" />
        </radialGradient>
        <linearGradient id="brace-pillar" x1="18%" y1="8%" x2="82%" y2="100%">
          <stop offset="0%" stop-color="#d8bd82" />
          <stop offset="58%" stop-color="#9f7c3d" />
          <stop offset="100%" stop-color="#5d4624" />
        </linearGradient>
        <filter id="brace-piece-shadow" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="7" stdDeviation="5" flood-color="#2d281d" flood-opacity="0.32" />
        </filter>
        <marker id="brace-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(46, 101, 94, 0.58)" />
        </marker>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="18" fill="url(#brace-board-bg)" stroke="rgba(81, 72, 50, 0.28)" stroke-width="4" />
      ${renderCells(capturedSet)}
      ${renderLastSlide(lastFrom, lastTo)}
      ${renderLegalMoves(legalMoves, interactive, disabled)}
      ${pieces}
      ${renderCapturedMarkers(captured)}
      ${renderLabels()}
    </svg>
  `;
}

function renderCells(capturedSet) {
  const cells = [];
  for (let rank = BOARD_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < BOARD_SIZE; file += 1) {
      const square = rank * BOARD_SIZE + file;
      const x = LABEL_SIZE + file * CELL_SIZE;
      const y = LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE;
      const parity = (rank + file) % 2 === 0;
      cells.push(`
        <rect
          x="${x}" y="${y}" width="${CELL_SIZE}" height="${CELL_SIZE}"
          fill="${parity ? "rgba(255,255,255,0.16)" : "rgba(49,44,31,0.08)"}"
          stroke="rgba(67, 58, 39, 0.18)"
          stroke-width="1"
        />
        ${capturedSet.has(square)
          ? `<rect x="${x + 7}" y="${y + 7}" width="${CELL_SIZE - 14}" height="${CELL_SIZE - 14}" rx="12" fill="rgba(150, 38, 28, 0.18)" />`
          : ""}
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
          ? `data-brace-action="${move.action}" tabindex="0" role="button"`
          : "";
      return `
        <g class="brace-action-target ${disabled ? "brace-action-disabled" : ""}" ${actionAttr}>
          <line
            x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}"
            class="brace-action-line"
            marker-end="url(#brace-arrow)"
            stroke="rgba(29, 111, 98, 0.48)"
            stroke-width="5"
            stroke-linecap="round"
            stroke-dasharray="10 9"
          />
          <circle
            cx="${from.x}" cy="${from.y}" r="5"
            class="brace-action-source"
            fill="rgba(29, 111, 98, 0.54)"
          />
          <rect
            x="${to.x - 13}" y="${to.y - 13}" width="26" height="26" rx="5"
            transform="rotate(45 ${to.x} ${to.y})"
            class="brace-action-destination"
            fill="rgba(245, 255, 249, 0.06)"
            stroke="rgba(15, 107, 95, 0.82)"
            stroke-width="3"
            stroke-dasharray="7 5"
          />
          <title>${escapeHtml(move.label)}</title>
        </g>
      `;
    })
    .join("");
}

function renderLastSlide(lastFrom, lastTo) {
  if (lastFrom == null || lastTo == null) {
    return "";
  }
  const from = squareCenter(lastFrom);
  const to = squareCenter(lastTo);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="brace-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="9" class="brace-last-from" />
    <circle cx="${to.x}" cy="${to.y}" r="24" class="brace-last-to" />
  `;
}

function renderStone(square, tone, isLast, active) {
  const { x, y } = squareCenter(square);
  const fill = tone === "white" ? "#f7edd7" : "#101510";
  const stroke = tone === "white" ? "rgba(89, 73, 38, 0.66)" : "rgba(0, 0, 0, 0.72)";
  const innerStroke = tone === "white" ? "rgba(123, 102, 57, 0.28)" : "rgba(255,255,255,0.08)";
  const shine = tone === "white" ? "rgba(255,255,255,0.76)" : "rgba(255,255,255,0.16)";
  return `
    <g filter="url(#brace-piece-shadow)">
      <circle cx="${x}" cy="${y}" r="20" fill="${fill}" stroke="${stroke}" stroke-width="2" />
      <circle cx="${x}" cy="${y}" r="13" fill="none" stroke="${innerStroke}" stroke-width="2" />
      <circle cx="${x - 6}" cy="${y - 7}" r="5" fill="${shine}" />
    </g>
    ${active ? `<circle cx="${x}" cy="${y}" r="25" class="brace-active-piece" />` : ""}
    ${isLast ? `<circle cx="${x}" cy="${y}" r="29" class="brace-last-piece" />` : ""}
  `;
}

function renderPillar(square, isLast) {
  const { x, y } = squareCenter(square);
  return `
    <g filter="url(#brace-piece-shadow)">
      <rect x="${x - 19}" y="${y - 19}" width="38" height="38" rx="7" fill="url(#brace-pillar)" stroke="rgba(64, 44, 20, 0.45)" stroke-width="2.2" />
      <path d="M ${x - 15} ${y - 10} L ${x + 15} ${y - 15} L ${x + 10} ${y + 14} L ${x - 14} ${y + 12} Z" fill="rgba(255, 239, 178, 0.13)" />
    </g>
    ${isLast ? `<rect x="${x - 25}" y="${y - 25}" width="50" height="50" rx="11" class="brace-last-piece" />` : ""}
  `;
}

function renderCapturedMarkers(captured) {
  return captured
    .map((square) => {
      const { x, y } = squareCenter(square);
      return `
        <g class="brace-captured-marker">
          <circle cx="${x}" cy="${y}" r="20" />
          <path d="M ${x - 10} ${y - 10} L ${x + 10} ${y + 10} M ${x + 10} ${y - 10} L ${x - 10} ${y + 10}" />
        </g>
      `;
    })
    .join("");
}

function renderLabels() {
  const labels = [];
  for (let file = 0; file < BOARD_SIZE; file += 1) {
    const x = LABEL_SIZE + file * CELL_SIZE + CELL_SIZE / 2;
    labels.push(`<text x="${x}" y="22" text-anchor="middle" class="brace-label">${FILES[file]}</text>`);
    labels.push(
      `<text x="${x}" y="${SVG_SIZE - 12}" text-anchor="middle" class="brace-label">${FILES[file]}</text>`,
    );
  }
  for (let rank = 0; rank < BOARD_SIZE; rank += 1) {
    const y = LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE + CELL_SIZE / 2 + 5;
    const label = rank + 1;
    labels.push(`<text x="18" y="${y}" text-anchor="middle" class="brace-label">${label}</text>`);
    labels.push(
      `<text x="${SVG_SIZE - 18}" y="${y}" text-anchor="middle" class="brace-label">${label}</text>`,
    );
  }
  return labels.join("");
}

function renderLiveHint(liveBoard, boardIsInteractive, legalMoves) {
  if (!liveBoard) {
    return "";
  }
  if (!legalMoves.length) {
    return `<p class="play-action-note">No slide is available from the current position.</p>`;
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

function buildResultChip(context) {
  if (context.positionIndex !== context.totalPositions - 1) return "";
  if (context.game?.complete === false) return "";
  if (context.game?.truncated) return buildChip("truncated", "warm");
  if (context.game?.winner === 0 || context.game?.winner === 1) {
    return buildChip(`${formatSide(context.game.winner, context.playerNames)} wins`, "accent");
  }
  return buildChip("draw", "neutral");
}
