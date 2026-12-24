import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const RADIUS = 4;
const DIAMETER = RADIUS * 2 + 1;
const BOARD_CELLS = DIAMETER * DIAMETER;
const DIR_COUNT = 6;
const SPACING = 42;
const SVG_WIDTH = 690;
const SVG_HEIGHT = 620;
const CENTER_X = SVG_WIDTH / 2;
const CENTER_Y = SVG_HEIGHT / 2;
const DIRECTIONS = [
  [1, 0],
  [1, -1],
  [0, -1],
  [-1, 0],
  [-1, 1],
  [0, 1],
];
const DIRECTION_LABELS = ["E", "NE", "NW", "W", "SW", "SE"];
const FORWARD_GRID_DIRECTIONS = [0, 4, 5];
const FILES = Array.from({ length: DIAMETER }, (_, index) =>
  String.fromCharCode("A".charCodeAt(0) + index),
);

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidState(state)) {
    renderDefaultReplay(container, context);
    return;
  }

  const blackStones = normalizeSquares(state.black_stones);
  const whiteStones = normalizeSquares(state.white_stones);
  const validSquares = normalizeSquares(state.valid_squares).length
    ? normalizeSquares(state.valid_squares)
    : buildValidSquares();
  const perimeterSquares = normalizeSquares(state.perimeter_squares).length
    ? normalizeSquares(state.perimeter_squares)
    : validSquares.filter((square) => hexRadius(...squareToAxial(square)) === RADIUS);
  const lastEntry = Number.isInteger(state.last_entry) ? Number(state.last_entry) : null;
  const lastTo = Number.isInteger(state.last_to) ? Number(state.last_to) : null;
  const occupied = new Set([...blackStones, ...whiteStones]);
  const legalMoves = resolveLegalMoves(position, context.interactiveActions, occupied);
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";

  container.innerHTML = `
    <div class="replay-scene replay-scene-vector5 ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame vector5-board-shell">
        ${buildBoardSvg({
          blackStones,
          whiteStones,
          validSquares,
          perimeterSquares,
          legalMoves,
          lastEntry,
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
            ${buildChip(`${legalMoves.length} legal vectors`, legalMoves.length <= 5 ? "gold" : "neutral")}
            ${buildResultChip(context)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("Black", blackStones.length, state.current_player === 0 ? "accent" : "neutral")}
            ${renderMaterialCard("White", whiteStones.length, state.current_player === 1 ? "accent" : "neutral")}
            ${renderMaterialCard("Empty", validSquares.length - blackStones.length - whiteStones.length, "cool")}
          </div>
        </div>
        ${
          lastEntry != null && lastTo != null
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Vector</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">${escapeHtml(squareName(lastEntry))}</div>
                  <div class="column-meter-value">${escapeHtml(squareName(lastTo))}</div>
                  <div class="material-breakdown">The stone entered from the perimeter and stopped at the marked vertex.</div>
                </div>
              </div>
            `
            : ""
        }
        ${
          !liveBoard && legalMoves.length
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Legal Vectors</div>
                <div class="legal-action-grid">
                  ${legalMoves
                    .slice(0, 30)
                    .map((entry) => `<span class="legal-action-chip">${escapeHtml(entry.label)}</span>`)
                    .join("")}
                  ${legalMoves.length > 30
                    ? `<span class="legal-action-chip">+${legalMoves.length - 30} more</span>`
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
    container.querySelectorAll("[data-vector5-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.vector5Action));
      });
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          context.onAction(Number(element.dataset.vector5Action));
        }
      });
    });
  }
}

function hasValidState(state) {
  return state && Array.isArray(state.black_stones) && Array.isArray(state.white_stones);
}

function normalizeSquares(values) {
  return (Array.isArray(values) ? values : [])
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 0 && value < BOARD_CELLS);
}

function buildValidSquares() {
  const squares = [];
  for (let r = -RADIUS; r <= RADIUS; r += 1) {
    for (let q = -RADIUS; q <= RADIUS; q += 1) {
      if (isValidAxial(q, r)) {
        squares.push(axialToSquare(q, r));
      }
    }
  }
  return squares;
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
          entry: decoded.entry,
          direction: decoded.direction,
          to: slideDestination(decoded.entry, decoded.direction, occupied),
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
    entry: Math.floor(value / DIR_COUNT),
    direction: value % DIR_COUNT,
  };
}

function parseActionLabel(label) {
  const normalized = String(label || "").trim().toUpperCase();
  const match = normalized.match(/^([A-I][1-9])\s+([A-Z]+)\s+->\s+([A-I][1-9])$/);
  if (!match) {
    return null;
  }
  return {
    action: null,
    label: normalized,
    entry: squareFromName(match[1]),
    direction: DIRECTION_LABELS.indexOf(match[2]),
    to: squareFromName(match[3]),
  };
}

function slideDestination(entry, direction, occupied) {
  if (!isPerimeter(entry) || !isInwardDirection(entry, direction) || occupied.has(entry)) {
    return null;
  }
  const adjacent = step(entry, direction);
  if (adjacent == null) {
    return null;
  }
  if (occupied.has(adjacent)) {
    return entry;
  }
  let destination = adjacent;
  while (true) {
    const next = step(destination, direction);
    if (next == null || occupied.has(next)) {
      return destination;
    }
    destination = next;
  }
}

function isInwardDirection(square, direction) {
  const adjacent = step(square, direction);
  return adjacent != null && hexRadius(...squareToAxial(adjacent)) < RADIUS;
}

function step(square, direction) {
  const [q, r] = squareToAxial(square);
  const [dq, dr] = DIRECTIONS[direction];
  const nextQ = q + dq;
  const nextR = r + dr;
  if (!isValidAxial(nextQ, nextR)) {
    return null;
  }
  return axialToSquare(nextQ, nextR);
}

function isPerimeter(square) {
  return hexRadius(...squareToAxial(square)) === RADIUS;
}

function isValidAxial(q, r) {
  return hexRadius(q, r) <= RADIUS;
}

function hexRadius(q, r) {
  return Math.max(Math.abs(q), Math.abs(r), Math.abs(-q - r));
}

function axialToSquare(q, r) {
  return (r + RADIUS) * DIAMETER + (q + RADIUS);
}

function squareToAxial(square) {
  const row = Math.floor(square / DIAMETER);
  const column = square % DIAMETER;
  return [column - RADIUS, row - RADIUS];
}

function squareFromName(name) {
  const text = String(name || "").trim().toUpperCase();
  const q = text.charCodeAt(0) - "A".charCodeAt(0) - RADIUS;
  const r = Number(text.slice(1)) - 1 - RADIUS;
  if (!isValidAxial(q, r)) {
    return null;
  }
  return axialToSquare(q, r);
}

function squareName(square) {
  const [q, r] = squareToAxial(square);
  return `${FILES[q + RADIUS]}${r + RADIUS + 1}`;
}

function pointForSquare(square) {
  const [q, r] = squareToAxial(square);
  return {
    x: CENTER_X + Math.sqrt(3) * (q + r / 2) * SPACING,
    y: CENTER_Y - 1.5 * r * SPACING,
  };
}

function buildBoardSvg({
  blackStones,
  whiteStones,
  validSquares,
  perimeterSquares,
  legalMoves,
  lastEntry,
  lastTo,
  currentPlayer,
  interactive,
  disabled,
}) {
  const blackSet = new Set(blackStones);
  const whiteSet = new Set(whiteStones);
  return `
    <svg class="vector5-board-svg" viewBox="0 0 ${SVG_WIDTH} ${SVG_HEIGHT}" role="img" aria-label="Vector 5 board">
      <defs>
        <radialGradient id="vector5-board-bg" cx="48%" cy="38%" r="72%">
          <stop offset="0%" stop-color="#ebe0bf" />
          <stop offset="72%" stop-color="#c3af7b" />
          <stop offset="100%" stop-color="#947a4c" />
        </radialGradient>
        <radialGradient id="vector5-black-stone" cx="34%" cy="26%" r="76%">
          <stop offset="0%" stop-color="#5e6761" />
          <stop offset="62%" stop-color="#171d19" />
          <stop offset="100%" stop-color="#050706" />
        </radialGradient>
        <radialGradient id="vector5-white-stone" cx="34%" cy="26%" r="76%">
          <stop offset="0%" stop-color="#fffdf4" />
          <stop offset="68%" stop-color="#f0e8d2" />
          <stop offset="100%" stop-color="#c2b48f" />
        </radialGradient>
        <filter id="vector5-stone-shadow" x="-28%" y="-28%" width="156%" height="156%">
          <feDropShadow dx="0" dy="6" stdDeviation="5" flood-color="#302719" flood-opacity="0.32" />
        </filter>
        <marker id="vector5-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(125, 74, 25, 0.7)" />
        </marker>
      </defs>
      ${renderBoardBackground(perimeterSquares)}
      ${renderGridLines(validSquares)}
      ${renderPerimeterLabels(perimeterSquares)}
      ${renderLastVector(lastEntry, lastTo)}
      ${renderLegalVectors(legalMoves, interactive, disabled)}
      ${renderPoints(validSquares, blackSet, whiteSet, lastTo, currentPlayer)}
    </svg>
  `;
}

function renderBoardBackground(perimeterSquares) {
  const points = perimeterSquares
    .filter((square) => isCorner(square))
    .sort((a, b) => cornerAngle(a) - cornerAngle(b))
    .map((square) => {
      const point = pointForSquare(square);
      return `${point.x},${point.y}`;
    })
    .join(" ");
  return `
    <polygon points="${points}" fill="url(#vector5-board-bg)" stroke="rgba(77, 56, 30, 0.32)" stroke-width="5" />
  `;
}

function renderGridLines(validSquares) {
  const valid = new Set(validSquares);
  const lines = [];
  for (const square of validSquares) {
    const from = pointForSquare(square);
    for (const direction of FORWARD_GRID_DIRECTIONS) {
      const neighbor = step(square, direction);
      if (neighbor == null || !valid.has(neighbor)) {
        continue;
      }
      const to = pointForSquare(neighbor);
      lines.push(
        `<line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" stroke="rgba(67, 49, 25, 0.24)" stroke-width="1.5" />`,
      );
    }
  }
  return lines.join("");
}

function renderPerimeterLabels(perimeterSquares) {
  return perimeterSquares
    .map((square) => {
      const point = pointForSquare(square);
      const dx = point.x - CENTER_X;
      const dy = point.y - CENTER_Y;
      const length = Math.max(Math.hypot(dx, dy), 1);
      const x = point.x + (dx / length) * 24;
      const y = point.y + (dy / length) * 24 + 4;
      return `<text x="${x}" y="${y}" text-anchor="middle" class="vector5-label">${escapeHtml(squareName(square).toUpperCase())}</text>`;
    })
    .join("");
}

function renderLastVector(lastEntry, lastTo) {
  if (lastEntry == null || lastTo == null) {
    return "";
  }
  const entry = pointForSquare(lastEntry);
  const stop = pointForSquare(lastTo);
  return `
    <line x1="${entry.x}" y1="${entry.y}" x2="${stop.x}" y2="${stop.y}" class="vector5-last-line" />
    <circle cx="${entry.x}" cy="${entry.y}" r="9" class="vector5-last-entry" />
    <circle cx="${stop.x}" cy="${stop.y}" r="23" class="vector5-last-stop" />
  `;
}

function renderLegalVectors(legalMoves, interactive, disabled) {
  return legalMoves
    .map((move) => {
      const entry = pointForSquare(move.entry);
      const stop = pointForSquare(move.to);
      const actionAttr =
        interactive && Number.isInteger(move.action) && !disabled
          ? `data-vector5-action="${move.action}" tabindex="0" role="button"`
          : "";
      const immediate = move.entry === move.to;
      return `
        <g class="vector5-action-target ${disabled ? "vector5-action-disabled" : ""}" ${actionAttr}>
          ${
            immediate
              ? ""
              : `<line x1="${entry.x}" y1="${entry.y}" x2="${stop.x}" y2="${stop.y}" class="vector5-action-line" marker-end="url(#vector5-arrow)" />`
          }
          <circle cx="${entry.x}" cy="${entry.y}" r="5" class="vector5-action-entry" />
          <rect
            x="${stop.x - 12}" y="${stop.y - 12}" width="24" height="24" rx="5"
            transform="rotate(45 ${stop.x} ${stop.y})"
            class="vector5-action-stop"
          />
          <title>${escapeHtml(move.label)}</title>
        </g>
      `;
    })
    .join("");
}

function renderPoints(validSquares, blackSet, whiteSet, lastTo, currentPlayer) {
  return validSquares
    .map((square) => {
      const point = pointForSquare(square);
      if (blackSet.has(square)) {
        return renderStone(point, "black", square === lastTo, currentPlayer === 0);
      }
      if (whiteSet.has(square)) {
        return renderStone(point, "white", square === lastTo, currentPlayer === 1);
      }
      return `<circle cx="${point.x}" cy="${point.y}" r="4" fill="rgba(71, 51, 25, 0.28)" />`;
    })
    .join("");
}

function renderStone(point, tone, isLast, active) {
  const fill = tone === "black" ? "url(#vector5-black-stone)" : "url(#vector5-white-stone)";
  const stroke = tone === "black" ? "rgba(0,0,0,0.68)" : "rgba(103, 82, 42, 0.48)";
  const shine = tone === "black" ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.76)";
  return `
    <g filter="url(#vector5-stone-shadow)">
      <circle cx="${point.x}" cy="${point.y}" r="18" fill="${fill}" stroke="${stroke}" stroke-width="2" />
      <circle cx="${point.x - 5}" cy="${point.y - 6}" r="4.8" fill="${shine}" />
    </g>
    ${active ? `<circle cx="${point.x}" cy="${point.y}" r="23" class="vector5-active-stone" />` : ""}
    ${isLast ? `<circle cx="${point.x}" cy="${point.y}" r="27" class="vector5-last-stone" />` : ""}
  `;
}

function isCorner(square) {
  const [q, r] = squareToAxial(square);
  return [Math.abs(q), Math.abs(r), Math.abs(-q - r)].filter((value) => value === RADIUS).length >= 2;
}

function cornerAngle(square) {
  const point = pointForSquare(square);
  return Math.atan2(point.y - CENTER_Y, point.x - CENTER_X);
}

function renderLiveHint(liveBoard, boardIsInteractive, legalMoves) {
  if (!liveBoard) {
    return "";
  }
  if (!legalMoves.length) {
    return `<p class="play-action-note">No perimeter vector is available from the current position.</p>`;
  }
  return `<p class="play-action-note">${
    boardIsInteractive
      ? "Tap a highlighted vector or use the move list."
      : "Use the move list to choose an entry vector."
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
