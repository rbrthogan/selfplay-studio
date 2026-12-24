import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const RADIUS = 4;
const DIAMETER = RADIUS * 2 + 1;
const BOARD_SLOTS = DIAMETER * DIAMETER;
const DIR_COUNT = 6;
const DEPLOY_ACTION_SIZE = BOARD_SLOTS * DIR_COUNT;
const ACTION_SIZE = DEPLOY_ACTION_SIZE + BOARD_SLOTS * DIR_COUNT * DIR_COUNT;
const MAX_TILES_PER_PLAYER = 10;
const HEX_SIZE = 31;
const SVG_WIDTH = 700;
const SVG_HEIGHT = 630;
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
const GRID_DIRECTIONS = [0, 4, 5];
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

  const onyxTiles = normalizeTiles(state.onyx_tiles);
  const alabasterTiles = normalizeTiles(state.alabaster_tiles);
  const onyxHexes = tileHexes(onyxTiles);
  const alabasterHexes = tileHexes(alabasterTiles);
  const blockedSquares = normalizeSquares(state.blocked_squares);
  const validSquares = normalizeSquares(state.valid_squares).length
    ? normalizeSquares(state.valid_squares)
    : buildValidSquares();
  const boardSquares = normalizeSquares(state.board_squares).length
    ? normalizeSquares(state.board_squares)
    : buildValidSquares();
  const perimeterSquares = normalizeSquares(state.perimeter_squares).length
    ? normalizeSquares(state.perimeter_squares)
    : validSquares.filter((square) => hexRadius(...squareToAxial(square)) === RADIUS);
  const boardPerimeterSquares = boardSquares.filter(
    (square) => hexRadius(...squareToAxial(square)) === RADIUS,
  );
  const lastAnchor = Number.isInteger(state.last_anchor) ? Number(state.last_anchor) : null;
  const lastFrom = Number.isInteger(state.last_from) ? Number(state.last_from) : null;
  const lastTo = Number.isInteger(state.last_to) ? Number(state.last_to) : null;
  const legalMoves = resolveLegalMoves(position, context.interactiveActions);
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";
  const winner = Number.isInteger(state.winner) ? Number(state.winner) : null;

  container.innerHTML = `
    <div class="replay-scene replay-scene-gyre ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame gyre-board-shell">
        ${buildBoardSvg({
          onyxTiles,
          alabasterTiles,
          validSquares,
          blockedSquares,
          boardPerimeterSquares,
          perimeterSquares,
          legalMoves,
          lastActionType: state.last_action_type,
          lastAnchor,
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
            ${buildChip(`${legalMoves.length} legal moves`, legalMoves.length <= 8 ? "gold" : "neutral")}
            ${blockedSquares.length ? buildChip(`${blockedSquares.length} blocked corners`, "warm") : ""}
            ${buildResultChip(context, winner)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, legalMoves)}
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Material</div>
          <div class="material-grid">
            ${renderMaterialCard("Onyx", `${onyxTiles.length}/10`, state.current_player === 0 ? "accent" : "neutral")}
            ${renderMaterialCard("Alabaster", `${alabasterTiles.length}/10`, state.current_player === 1 ? "accent" : "neutral")}
            ${renderMaterialCard("Empty Hexes", validSquares.length - onyxHexes.length - alabasterHexes.length, "cool")}
            ${blockedSquares.length ? renderMaterialCard("Obstacles", blockedSquares.length, "warm") : ""}
            ${renderMaterialCard("Supply", `${Number(state.onyx_supply ?? MAX_TILES_PER_PLAYER - onyxTiles.length)} / ${Number(state.alabaster_supply ?? MAX_TILES_PER_PLAYER - alabasterTiles.length)}`, "gold")}
          </div>
        </div>
        ${
          state.edge_contacts
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Edge Reach</div>
                <div class="status-chip-row">
                  ${buildChip(`onyx ${edgeCount(state.edge_contacts.onyx)}/6`, "neutral")}
                  ${buildChip(`alabaster ${edgeCount(state.edge_contacts.alabaster)}/6`, "neutral")}
                </div>
              </div>
            `
            : ""
        }
        ${
          lastFrom != null && lastTo != null
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Last Move</div>
                <div class="column-meter-card column-meter-card-legal">
                  <div class="column-meter-label">${escapeHtml(formatLastMoveLabel(state.last_move))}</div>
                  <div class="column-meter-value">${escapeHtml(squareName(lastTo))}</div>
                  <div class="material-breakdown">${escapeHtml(formatLastMoveCopy(state.last_move))}</div>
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
    container.querySelectorAll("[data-gyre-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.gyreAction));
      });
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          context.onAction(Number(element.dataset.gyreAction));
        }
      });
    });
  }
}

function hasValidState(state) {
  return state && Array.isArray(state.onyx_tiles) && Array.isArray(state.alabaster_tiles);
}

function normalizeSquares(values) {
  return (Array.isArray(values) ? values : [])
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 0 && value < BOARD_SLOTS);
}

function normalizeTiles(values) {
  return (Array.isArray(values) ? values : [])
    .map((tile) => normalizeSquares(tile).slice(0, 2))
    .filter((tile) => tile.length === 2 && tile[0] !== tile[1]);
}

function tileHexes(tiles) {
  return tiles.flatMap((tile) => tile);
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

function resolveLegalMoves(position, interactiveActions) {
  if (Array.isArray(interactiveActions) && interactiveActions.length) {
    return interactiveActions
      .map((entry) => {
        const decoded = decodeAction(entry.action);
        if (!decoded) {
          return null;
        }
        return {
          ...decoded,
          action: Number(entry.action),
          label: String(entry.label),
        };
      })
      .filter((entry) => entry && Number.isInteger(entry.to));
  }

  const labels = Array.isArray(position?.legal_actions) ? position.legal_actions : [];
  return labels.map((label) => parseActionLabel(label)).filter(Boolean);
}

function decodeAction(action) {
  const value = Number(action);
  if (!Number.isInteger(value) || value < 0 || value >= ACTION_SIZE) {
    return null;
  }
  if (value < DEPLOY_ACTION_SIZE) {
    const from = Math.floor(value / DIR_COUNT);
    const direction = value % DIR_COUNT;
    const to = step(from, direction);
    if (to == null) {
      return null;
    }
    return { type: "deploy", from, to, direction };
  }
  const offset = value - DEPLOY_ACTION_SIZE;
  const anchorAndStart = Math.floor(offset / DIR_COUNT);
  const targetDirection = offset % DIR_COUNT;
  const anchor = Math.floor(anchorAndStart / DIR_COUNT);
  const startDirection = anchorAndStart % DIR_COUNT;
  const from = step(anchor, startDirection);
  const to = step(anchor, targetDirection);
  if (from == null || to == null) {
    return null;
  }
  return {
    type: "pivot",
    anchor,
    from,
    to,
    startDirection,
    targetDirection,
  };
}

function parseActionLabel(label) {
  const text = String(label || "").trim().toUpperCase();
  const deploy = text.match(/^DEPLOY\s+([A-I][1-9])-([A-I][1-9])$/);
  if (deploy) {
    return {
      type: "deploy",
      action: null,
      label: text,
      from: squareFromName(deploy[1]),
      to: squareFromName(deploy[2]),
    };
  }
  const pivot = text.match(/^PIVOT\s+([A-I][1-9]):\s+([A-I][1-9])\s+->\s+([A-I][1-9])/);
  if (pivot) {
    return {
      type: "pivot",
      action: null,
      label: text,
      anchor: squareFromName(pivot[1]),
      from: squareFromName(pivot[2]),
      to: squareFromName(pivot[3]),
    };
  }
  return null;
}

function buildBoardSvg({
  onyxTiles,
  alabasterTiles,
  validSquares,
  blockedSquares,
  boardPerimeterSquares,
  perimeterSquares,
  legalMoves,
  lastActionType,
  lastAnchor,
  lastFrom,
  lastTo,
  currentPlayer,
  interactive,
  disabled,
}) {
  return `
    <svg class="gyre-board-svg" viewBox="0 0 ${SVG_WIDTH} ${SVG_HEIGHT}" role="img" aria-label="Gyre board">
      <defs>
        <radialGradient id="gyre-board-bg" cx="45%" cy="36%" r="74%">
          <stop offset="0%" stop-color="#d9dfd0" />
          <stop offset="64%" stop-color="#9daf99" />
          <stop offset="100%" stop-color="#677b6f" />
        </radialGradient>
        <radialGradient id="gyre-onyx" cx="34%" cy="24%" r="76%">
          <stop offset="0%" stop-color="#69746e" />
          <stop offset="58%" stop-color="#16201c" />
          <stop offset="100%" stop-color="#050807" />
        </radialGradient>
        <radialGradient id="gyre-alabaster" cx="34%" cy="24%" r="76%">
          <stop offset="0%" stop-color="#fffdf3" />
          <stop offset="66%" stop-color="#efe3c4" />
          <stop offset="100%" stop-color="#b7a57c" />
        </radialGradient>
        <filter id="gyre-piece-shadow" x="-24%" y="-24%" width="148%" height="148%">
          <feDropShadow dx="0" dy="7" stdDeviation="5" flood-color="#18221d" flood-opacity="0.32" />
        </filter>
      </defs>
      ${renderBoardBackground(boardPerimeterSquares.length ? boardPerimeterSquares : perimeterSquares)}
      ${renderCells(validSquares)}
      ${renderGridLines(validSquares)}
      ${renderBlockedCells(blockedSquares)}
      ${renderLegalMoves(legalMoves, interactive, disabled)}
      ${renderLastMove(lastActionType, lastAnchor, lastFrom, lastTo)}
      ${onyxTiles.map((tile) => renderTile(tile, "onyx", currentPlayer === 0, tile.includes(lastTo))).join("")}
      ${alabasterTiles.map((tile) => renderTile(tile, "alabaster", currentPlayer === 1, tile.includes(lastTo))).join("")}
      ${renderPerimeterLabels(perimeterSquares)}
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
  return `<polygon points="${points}" fill="url(#gyre-board-bg)" stroke="rgba(35, 54, 44, 0.36)" stroke-width="5" />`;
}

function renderCells(validSquares) {
  return validSquares
    .map((square) => {
      const point = pointForSquare(square);
      const [q, r] = squareToAxial(square);
      const tone = (q - r + 24) % 3;
      const fill =
        tone === 0
          ? "rgba(255,255,255,0.16)"
          : tone === 1
            ? "rgba(21,41,32,0.08)"
            : "rgba(193,143,47,0.08)";
      return `
        <polygon
          points="${hexPoints(point, HEX_SIZE * 0.96)}"
          fill="${fill}"
          stroke="rgba(30, 47, 39, 0.22)"
          stroke-width="1.2"
        />
      `;
    })
    .join("");
}

function renderBlockedCells(blockedSquares) {
  return blockedSquares
    .map((square) => {
      const point = pointForSquare(square);
      const label = `${squareName(square).toUpperCase()} blocked corner`;
      return `
        <g class="gyre-blocked-cell" aria-label="${escapeHtml(label)}">
          <polygon points="${hexPoints(point, HEX_SIZE * 0.97)}" class="gyre-blocked-plate" />
          <polygon points="${hexPoints(point, HEX_SIZE * 0.64)}" class="gyre-blocked-core" />
          <line x1="${point.x - 16}" y1="${point.y - 10}" x2="${point.x + 16}" y2="${point.y + 10}" class="gyre-blocked-score" />
          <line x1="${point.x - 16}" y1="${point.y + 10}" x2="${point.x + 16}" y2="${point.y - 10}" class="gyre-blocked-score" />
          <title>${escapeHtml(label)}</title>
        </g>
      `;
    })
    .join("");
}

function renderGridLines(validSquares) {
  const valid = new Set(validSquares);
  const lines = [];
  for (const square of validSquares) {
    const from = pointForSquare(square);
    for (const direction of GRID_DIRECTIONS) {
      const neighbor = step(square, direction);
      if (neighbor == null || !valid.has(neighbor)) {
        continue;
      }
      const to = pointForSquare(neighbor);
      lines.push(
        `<line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" stroke="rgba(18, 37, 30, 0.15)" stroke-width="1" />`,
      );
    }
  }
  return lines.join("");
}

function renderLegalMoves(legalMoves, interactive, disabled) {
  return legalMoves
    .map((move) => {
      const actionAttr =
        interactive && Number.isInteger(move.action) && !disabled
          ? `data-gyre-action="${move.action}" tabindex="0" role="button"`
          : "";
      const title = `<title>${escapeHtml(move.label)}</title>`;
      if (move.type === "deploy") {
        const from = pointForSquare(move.from);
        const to = pointForSquare(move.to);
        return `
          <g class="gyre-action-target gyre-deploy-target ${disabled ? "gyre-action-disabled" : ""}" ${actionAttr}>
            <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="gyre-deploy-line" />
            <circle cx="${from.x}" cy="${from.y}" r="5" class="gyre-action-dot" />
            <circle cx="${to.x}" cy="${to.y}" r="5" class="gyre-action-dot" />
            ${title}
          </g>
        `;
      }
      const anchor = pointForSquare(move.anchor);
      const from = pointForSquare(move.from);
      const to = pointForSquare(move.to);
      return `
        <g class="gyre-action-target gyre-pivot-target ${disabled ? "gyre-action-disabled" : ""}" ${actionAttr}>
          <path d="M ${from.x} ${from.y} Q ${anchor.x} ${anchor.y} ${to.x} ${to.y}" class="gyre-pivot-arc" />
          <circle cx="${anchor.x}" cy="${anchor.y}" r="8" class="gyre-anchor-dot" />
          <polygon points="${hexPoints(to, HEX_SIZE * 0.46)}" class="gyre-pivot-destination" />
          ${title}
        </g>
      `;
    })
    .join("");
}

function renderLastMove(lastActionType, lastAnchor, lastFrom, lastTo) {
  if (lastFrom == null || lastTo == null) {
    return "";
  }
  const from = pointForSquare(lastFrom);
  const to = pointForSquare(lastTo);
  if (lastActionType === "pivot" && lastAnchor != null) {
    const anchor = pointForSquare(lastAnchor);
    return `
      <path d="M ${from.x} ${from.y} Q ${anchor.x} ${anchor.y} ${to.x} ${to.y}" class="gyre-last-arc" />
      <circle cx="${anchor.x}" cy="${anchor.y}" r="13" class="gyre-last-anchor" />
      <circle cx="${to.x}" cy="${to.y}" r="22" class="gyre-last-point" />
    `;
  }
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="gyre-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="11" class="gyre-last-anchor" />
    <circle cx="${to.x}" cy="${to.y}" r="22" class="gyre-last-point" />
  `;
}

function renderTile(tile, tone, active, isLast) {
  const [a, b] = tile;
  const from = pointForSquare(a);
  const to = pointForSquare(b);
  const fill = tone === "onyx" ? "url(#gyre-onyx)" : "url(#gyre-alabaster)";
  const stroke = tone === "onyx" ? "rgba(0,0,0,0.7)" : "rgba(98, 80, 43, 0.6)";
  const shine = tone === "onyx" ? "rgba(255,255,255,0.15)" : "rgba(255,255,255,0.72)";
  return `
    <g filter="url(#gyre-piece-shadow)">
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" stroke="${tone === "onyx" ? "#121b17" : "#eadfc1"}" stroke-width="${HEX_SIZE * 1.18}" stroke-linecap="round" />
      <polygon points="${hexPoints(from, HEX_SIZE * 0.82)}" fill="${fill}" stroke="${stroke}" stroke-width="2.2" />
      <polygon points="${hexPoints(to, HEX_SIZE * 0.82)}" fill="${fill}" stroke="${stroke}" stroke-width="2.2" />
      <circle cx="${from.x - 7}" cy="${from.y - 8}" r="4.7" fill="${shine}" />
      <circle cx="${to.x - 7}" cy="${to.y - 8}" r="4.7" fill="${shine}" />
    </g>
    ${active ? `<path d="M ${from.x} ${from.y} L ${to.x} ${to.y}" class="gyre-active-tile" />` : ""}
    ${isLast ? `<path d="M ${from.x} ${from.y} L ${to.x} ${to.y}" class="gyre-last-tile" />` : ""}
  `;
}

function renderPerimeterLabels(perimeterSquares) {
  return perimeterSquares
    .map((square) => {
      const point = pointForSquare(square);
      const dx = point.x - CENTER_X;
      const dy = point.y - CENTER_Y;
      const length = Math.max(Math.hypot(dx, dy), 1);
      const x = point.x + (dx / length) * 29;
      const y = point.y + (dy / length) * 29 + 4;
      return `<text x="${x}" y="${y}" text-anchor="middle" class="gyre-label">${escapeHtml(squareName(square).toUpperCase())}</text>`;
    })
    .join("");
}

function pointForSquare(square) {
  const [q, r] = squareToAxial(square);
  return {
    x: CENTER_X + Math.sqrt(3) * (q + r / 2) * HEX_SIZE,
    y: CENTER_Y - 1.5 * r * HEX_SIZE,
  };
}

function hexPoints(point, radius) {
  const points = [];
  for (let index = 0; index < 6; index += 1) {
    const angle = ((30 + index * 60) * Math.PI) / 180;
    points.push(`${point.x + Math.cos(angle) * radius},${point.y + Math.sin(angle) * radius}`);
  }
  return points.join(" ");
}

function step(square, direction) {
  if (!Number.isInteger(square) || !Number.isInteger(direction)) {
    return null;
  }
  const [q, r] = squareToAxial(square);
  const [dq, dr] = DIRECTIONS[direction];
  const nextQ = q + dq;
  const nextR = r + dr;
  if (!isValidAxial(nextQ, nextR)) {
    return null;
  }
  return axialToSquare(nextQ, nextR);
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

function isCorner(square) {
  const [q, r] = squareToAxial(square);
  return [Math.abs(q), Math.abs(r), Math.abs(-q - r)].filter((value) => value === RADIUS).length >= 2;
}

function cornerAngle(square) {
  const point = pointForSquare(square);
  return Math.atan2(point.y - CENTER_Y, point.x - CENTER_X);
}

function edgeCount(values) {
  return Array.isArray(values) ? values.length : 0;
}

function formatLastMoveLabel(lastMove) {
  if (!lastMove) {
    return "move";
  }
  if (lastMove.type === "pivot") {
    return `${lastMove.anchor || ""} anchor`;
  }
  return `${lastMove.from || ""} deploy`;
}

function formatLastMoveCopy(lastMove) {
  if (!lastMove) {
    return "The last tile movement is highlighted on the board.";
  }
  if (lastMove.type === "pivot") {
    const routes = Array.isArray(lastMove.routes) && lastMove.routes.length
      ? ` via ${lastMove.routes.join("/")}`
      : "";
    return `Swing ${lastMove.from} to ${lastMove.to}${routes}.`;
  }
  return `Place a new hinged tile from ${lastMove.from} to ${lastMove.to}.`;
}

function renderLiveHint(liveBoard, boardIsInteractive, legalMoves) {
  if (!liveBoard) {
    return "";
  }
  if (!legalMoves.length) {
    return `<p class="play-action-note">No deploy or pivot is available from the current position.</p>`;
  }
  return `<p class="play-action-note">${
    boardIsInteractive
      ? "Tap a highlighted deploy link, pivot arc, or use the move list."
      : "Use the move list to choose a deploy or pivot."
  }</p>`;
}

function renderMaterialCard(label, count, tone) {
  return `
    <div class="material-card material-${tone}">
      <div class="material-label">${escapeHtml(label)}</div>
      <div class="material-count">${escapeHtml(count)}</div>
    </div>
  `;
}

function buildChip(label, tone) {
  return `<span class="status-chip status-chip-${tone}">${escapeHtml(label)}</span>`;
}

function buildResultChip(context, winner) {
  if (winner === 0 || winner === 1) {
    return buildChip(`${formatSide(winner, context.playerNames)} wins`, "accent");
  }
  if (context.positionIndex !== context.totalPositions - 1) return "";
  if (context.game?.complete === false) return "";
  if (context.game?.truncated) return buildChip("truncated", "warm");
  if (context.game?.winner === 0 || context.game?.winner === 1) {
    return buildChip(`${formatSide(context.game.winner, context.playerNames)} wins`, "accent");
  }
  return buildChip("draw", "neutral");
}
