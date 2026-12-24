import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 8;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const CELL_SIZE = 68;
const LABEL_SIZE = 34;
const BOARD_PIXELS = BOARD_SIZE * CELL_SIZE;
const SVG_SIZE = BOARD_PIXELS + LABEL_SIZE * 2;
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("A".charCodeAt(0) + index),
);
const DIRECTIONS = [
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
  [0, 1],
  [1, -1],
  [1, 0],
  [1, 1],
];

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidState(state)) {
    renderDefaultReplay(container, context);
    return;
  }

  const legalMoves = resolveLegalMoves(position, context.interactiveActions);
  const whiteIllumination = normalizeSquares(state.white_illumination);
  const blackIllumination = normalizeSquares(state.black_illumination);
  const whiteObelisks = normalizeSquares(state.white_obelisks);
  const blackObelisks = normalizeSquares(state.black_obelisks);
  const lastAction = Number.isInteger(state.last_action) ? Number(state.last_action) : null;
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";

  container.innerHTML = `
    <div class="replay-scene replay-scene-ecliptic ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame ecliptic-board-shell">
        ${buildBoardSvg({
          whiteObelisks,
          blackObelisks,
          whiteIllumination,
          blackIllumination,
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
            ${buildChip(`${whiteObelisks.length + blackObelisks.length}/64 occupied`, "neutral")}
            ${buildResultChip(context)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Projection</div>
          <div class="material-grid">
            ${renderProjectionCard("White", whiteObelisks.length, whiteIllumination.length, state.current_player === 0)}
            ${renderProjectionCard("Black", blackObelisks.length, blackIllumination.length, state.current_player === 1)}
          </div>
        </div>
        ${
          lastAction != null
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Placement</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">Obelisk</div>
                  <div class="column-meter-value">${escapeHtml(squareName(lastAction))}</div>
                  <div class="material-breakdown">The new piece immediately becomes an opaque blocker for both players.</div>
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
                    .map((entry) => `<span class="legal-action-chip">${escapeHtml(entry.label)}</span>`)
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

  if (boardIsInteractive) {
    container.querySelectorAll("[data-ecliptic-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.eclipticAction));
      });
    });
  }
}

function hasValidState(state) {
  return (
    state &&
    Array.isArray(state.white_obelisks) &&
    Array.isArray(state.black_obelisks) &&
    Array.isArray(state.white_illumination) &&
    Array.isArray(state.black_illumination)
  );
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
  const match = normalized.match(/^([A-H])([1-8])$/);
  if (!match) {
    return null;
  }
  const file = match[1].charCodeAt(0) - "A".charCodeAt(0);
  const rank = Number(match[2]) - 1;
  return rank * BOARD_SIZE + file;
}

function buildBoardSvg({
  whiteObelisks,
  blackObelisks,
  whiteIllumination,
  blackIllumination,
  legalMoves,
  lastAction,
  currentPlayer,
}) {
  const legalSquares = new Set(legalMoves.map((entry) => entry.square));
  const occupied = new Set([...whiteObelisks, ...blackObelisks]);
  const whiteLight = new Set(whiteIllumination);
  const blackLight = new Set(blackIllumination);
  const pieces = [
    ...whiteObelisks.map((square) => renderObelisk(square, "white", square === lastAction, currentPlayer === 0)),
    ...blackObelisks.map((square) => renderObelisk(square, "black", square === lastAction, currentPlayer === 1)),
  ].join("");

  return `
    <svg class="ecliptic-board-svg" viewBox="0 0 ${SVG_SIZE} ${SVG_SIZE}" role="img" aria-label="Ecliptic board">
      <defs>
        <linearGradient id="ecliptic-board-bg" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#25312b" />
          <stop offset="58%" stop-color="#303a31" />
          <stop offset="100%" stop-color="#463c2d" />
        </linearGradient>
        <radialGradient id="ecliptic-white-obelisk" cx="34%" cy="18%" r="78%">
          <stop offset="0%" stop-color="#fff8dd" />
          <stop offset="64%" stop-color="#ead79a" />
          <stop offset="100%" stop-color="#b39855" />
        </radialGradient>
        <radialGradient id="ecliptic-black-obelisk" cx="35%" cy="18%" r="78%">
          <stop offset="0%" stop-color="#5c6965" />
          <stop offset="62%" stop-color="#1a211f" />
          <stop offset="100%" stop-color="#090c0b" />
        </radialGradient>
        <filter id="ecliptic-shadow" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="9" stdDeviation="6" flood-color="#08100d" flood-opacity="0.34" />
        </filter>
      </defs>
      <rect x="${LABEL_SIZE}" y="${LABEL_SIZE}" width="${BOARD_PIXELS}" height="${BOARD_PIXELS}" rx="26" fill="url(#ecliptic-board-bg)" stroke="rgba(247, 229, 166, 0.2)" stroke-width="4" />
      ${renderCells(whiteLight, blackLight, legalSquares)}
      ${renderBeamLines(whiteObelisks, occupied, "white")}
      ${renderBeamLines(blackObelisks, occupied, "black")}
      ${renderLegalHalos(legalSquares)}
      ${pieces}
      ${renderLabels()}
      ${renderCornerTicks()}
    </svg>
  `;
}

function renderCells(whiteLight, blackLight, legalSquares) {
  const cells = [];
  for (let rank = BOARD_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < BOARD_SIZE; file += 1) {
      const square = rank * BOARD_SIZE + file;
      const row = BOARD_SIZE - 1 - rank;
      const x = LABEL_SIZE + file * CELL_SIZE;
      const y = LABEL_SIZE + row * CELL_SIZE;
      const parity = (rank + file) % 2 === 0;
      const litWhite = whiteLight.has(square);
      const litBlack = blackLight.has(square);
      const fill = parity ? "rgba(255,255,255,0.045)" : "rgba(0,0,0,0.07)";
      const overlays = [
        `<rect x="${x}" y="${y}" width="${CELL_SIZE}" height="${CELL_SIZE}" fill="${fill}" stroke="rgba(247,229,166,0.08)" stroke-width="1.2" />`,
      ];
      if (litBlack) {
        overlays.push(`<rect x="${x + 6}" y="${y + 6}" width="${CELL_SIZE - 12}" height="${CELL_SIZE - 12}" rx="14" fill="rgba(74, 189, 186, 0.12)" />`);
      }
      if (litWhite) {
        overlays.push(`<rect x="${x + 10}" y="${y + 10}" width="${CELL_SIZE - 20}" height="${CELL_SIZE - 20}" rx="12" fill="rgba(241, 196, 87, 0.15)" />`);
      }
      if (litWhite && litBlack && !legalSquares.has(square)) {
        overlays.push(`<circle cx="${x + CELL_SIZE / 2}" cy="${y + CELL_SIZE / 2}" r="6" fill="rgba(255,255,255,0.22)" />`);
      }
      cells.push(overlays.join(""));
    }
  }
  return cells.join("");
}

function renderBeamLines(obelisks, occupied, tone) {
  const lines = [];
  for (const source of obelisks) {
    const [sourceRank, sourceFile] = squareCoords(source);
    const sourceCenter = squareCenter(source);
    for (const [rankDelta, fileDelta] of DIRECTIONS) {
      let rank = sourceRank + rankDelta;
      let file = sourceFile + fileDelta;
      let lastEmpty = null;
      while (rank >= 0 && rank < BOARD_SIZE && file >= 0 && file < BOARD_SIZE) {
        const square = rank * BOARD_SIZE + file;
        if (occupied.has(square)) {
          break;
        }
        lastEmpty = square;
        rank += rankDelta;
        file += fileDelta;
      }
      if (lastEmpty != null) {
        const target = squareCenter(lastEmpty);
        lines.push(`
          <line
            x1="${sourceCenter.x}"
            y1="${sourceCenter.y}"
            x2="${target.x}"
            y2="${target.y}"
            stroke="${tone === "white" ? "rgba(241, 196, 87, 0.34)" : "rgba(74, 189, 186, 0.3)"}"
            stroke-width="5"
            stroke-linecap="round"
          />
        `);
      }
    }
  }
  return lines.join("");
}

function renderLegalHalos(legalSquares) {
  return Array.from(legalSquares)
    .map((square) => {
      const { x, y } = squareRect(square);
      return `
        <rect
          x="${x + 12}"
          y="${y + 12}"
          width="${CELL_SIZE - 24}"
          height="${CELL_SIZE - 24}"
          rx="15"
          fill="rgba(255,255,255,0.06)"
          stroke="rgba(255, 229, 139, 0.82)"
          stroke-width="3"
          stroke-dasharray="9 7"
        />
      `;
    })
    .join("");
}

function renderObelisk(square, tone, isLast, isActive) {
  const { cx, cy } = squareRect(square);
  const fill = `url(#ecliptic-${tone}-obelisk)`;
  const stroke = tone === "white" ? "#fff0b5" : "#89b8b4";
  const ring = isLast ? "#f1c457" : isActive ? "#7dd2cc" : "rgba(255,255,255,0.18)";
  return `
    <g transform="translate(${cx} ${cy})" filter="url(#ecliptic-shadow)">
      <ellipse cx="0" cy="18" rx="23" ry="8" fill="rgba(0,0,0,0.28)" />
      <path d="M 0 -31 L 18 -10 L 13 20 L -13 20 L -18 -10 Z" fill="${fill}" stroke="${stroke}" stroke-width="2.4" />
      <path d="M 0 -31 L 0 20" stroke="rgba(255,255,255,0.18)" stroke-width="2" />
      <ellipse cx="0" cy="20" rx="14" ry="5" fill="rgba(255,255,255,0.12)" />
      <circle r="${isLast ? 31 : 28}" fill="none" stroke="${ring}" stroke-width="${isLast ? 4 : 2.5}" ${isLast ? "" : 'stroke-dasharray="8 8"'} />
    </g>
  `;
}

function renderLabels() {
  const labels = [];
  for (let file = 0; file < BOARD_SIZE; file += 1) {
    const x = LABEL_SIZE + file * CELL_SIZE + CELL_SIZE / 2;
    labels.push(`<text x="${x}" y="${LABEL_SIZE - 11}" text-anchor="middle" class="board-label ecliptic-label">${FILES[file]}</text>`);
    labels.push(`<text x="${x}" y="${LABEL_SIZE + BOARD_PIXELS + 24}" text-anchor="middle" class="board-label ecliptic-label">${FILES[file]}</text>`);
  }
  for (let rank = 0; rank < BOARD_SIZE; rank += 1) {
    const y = LABEL_SIZE + (BOARD_SIZE - 1 - rank) * CELL_SIZE + CELL_SIZE / 2 + 5;
    labels.push(`<text x="${LABEL_SIZE - 14}" y="${y}" text-anchor="middle" class="board-label ecliptic-label">${rank + 1}</text>`);
    labels.push(`<text x="${LABEL_SIZE + BOARD_PIXELS + 14}" y="${y}" text-anchor="middle" class="board-label ecliptic-label">${rank + 1}</text>`);
  }
  return labels.join("");
}

function renderCornerTicks() {
  const ticks = [];
  const coords = [
    [LABEL_SIZE, LABEL_SIZE],
    [LABEL_SIZE + BOARD_PIXELS, LABEL_SIZE],
    [LABEL_SIZE + BOARD_PIXELS, LABEL_SIZE + BOARD_PIXELS],
    [LABEL_SIZE, LABEL_SIZE + BOARD_PIXELS],
  ];
  for (const [x, y] of coords) {
    ticks.push(`<circle cx="${x}" cy="${y}" r="4" fill="rgba(241, 196, 87, 0.62)" />`);
  }
  return ticks.join("");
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
          class="ecliptic-hit-target"
          data-ecliptic-action="${entry.action}"
          style="left:${left}%;top:${top}%;width:${size}%;height:${size}%;"
          aria-label="Place obelisk on ${escapeHtml(entry.label)}"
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

function renderProjectionCard(label, obelisks, illumination, active) {
  return `
    <div class="material-card ${active ? "material-accent" : "material-neutral"}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${obelisks}</div>
      <div class="material-breakdown">${illumination} lit square${illumination === 1 ? "" : "s"}</div>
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
        Board is live. Place an obelisk on any marked square.
      </div>
    `;
  }
  return "";
}

function buildChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}

function buildResultChip(context) {
  if (context.positionIndex !== context.totalPositions - 1) {
    return "";
  }
  if (context.game?.complete === false) {
    return "";
  }
  if (context.game?.truncated) {
    return buildChip("truncated", "warm");
  }
  if (context.game?.winner === 0 || context.game?.winner === 1) {
    return buildChip(`${formatSide(context.game.winner, context.playerNames)} wins`, "accent");
  }
  return buildChip("draw", "neutral");
}
