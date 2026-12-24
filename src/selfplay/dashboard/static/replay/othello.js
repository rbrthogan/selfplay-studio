import { renderDefaultReplay } from "./default.js";
import { escapeHtml, formatSide } from "./shared.js";

const BOARD_SIZE = 8;
const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE;
const EMPTY = 0;
const BLACK = 1;
const WHITE = -1;
const CORNERS = new Set([0, BOARD_SIZE - 1, BOARD_CELLS - BOARD_SIZE, BOARD_CELLS - 1]);
const FILES = Array.from({ length: BOARD_SIZE }, (_, index) =>
  String.fromCharCode("A".charCodeAt(0) + index),
);

export function renderGameReplay(container, context) {
  const position = context.position;
  const state = position?.state;
  if (!hasValidBoard(state?.board)) {
    renderDefaultReplay(container, context);
    return;
  }

  const board = state.board.map((row) => row.map(Number));
  const legalMoves = resolveLegalMoves(position, context.interactiveActions);
  const discSummary = summarizeBoard(board);
  const cornerSummary = summarizeCorners(board);
  const lastAction = Number.isInteger(state.last_action) ? Number(state.last_action) : null;
  const lastFlips = new Set((state.last_flips || []).map((value) => Number(value)));
  const passMove = legalMoves.find((entry) => entry.isPass) || null;
  const boardMoves = legalMoves.filter((entry) => Number.isInteger(entry.square));
  const liveBoard = context.liveMode === true;
  const boardIsInteractive = liveBoard && typeof context.onAction === "function";

  container.innerHTML = `
    <div class="replay-scene replay-scene-othello ${liveBoard ? "replay-scene-live" : ""}">
      <div class="replay-board-frame othello-board-shell">
        <div class="othello-board-grid" role="grid" aria-label="Othello board">
          <div class="othello-axis-corner" aria-hidden="true"></div>
          ${FILES.map(
            (label) => `<div class="board-label othello-axis-label">${escapeHtml(label)}</div>`,
          ).join("")}
          ${board
            .map((row, rowIndex) => renderBoardRow(row, rowIndex, boardMoves, {
              boardIsInteractive,
              interactiveDisabled: context.interactiveDisabled === true,
              lastAction,
              lastFlips,
            }))
            .join("")}
        </div>
      </div>
      <aside class="replay-aside othello-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Board State</div>
          <div class="status-chip-row">
            ${buildChip(`${formatSide(state.current_player, context.playerNames)} to move`, "accent")}
            ${buildChip(`ply ${Number(state.ply_count || 0)}`, "cool")}
            ${buildChip(
              `${boardMoves.length}${passMove ? " + pass" : ""} legal`,
              boardMoves.length <= 4 ? "gold" : "neutral",
            )}
            ${
              Number(state.consecutive_passes || 0) > 0
                ? buildChip(`${Number(state.consecutive_passes)} pass`, "warm")
                : ""
            }
            ${buildResultChip(context)}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Disc Count</div>
          <div class="othello-scoreboard">
            ${renderScoreCard("black", discSummary.black, cornerSummary.black, state.current_player === 0)}
            ${renderScoreCard("white", discSummary.white, cornerSummary.white, state.current_player === 1)}
          </div>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">${liveBoard ? "Live Read" : "Position Read"}</div>
          <div class="othello-detail-list">
            ${renderDetailRow("Last move", formatMoveLabel(lastAction))}
            ${renderDetailRow(
              "Flipped",
              lastFlips.size ? `${lastFlips.size} disc${lastFlips.size === 1 ? "" : "s"}` : "none",
            )}
            ${renderDetailRow("Open corners", String(cornerSummary.open))}
            ${renderDetailRow("Board fill", `${discSummary.total}/${BOARD_CELLS}`)}
          </div>
          ${renderLiveHint(liveBoard, boardIsInteractive, boardMoves, passMove)}
        </div>
        ${
          !liveBoard && legalMoves.length
            ? `
              <div class="replay-aside-block">
                <div class="replay-aside-label">Legal Moves</div>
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
    container.querySelectorAll("[data-othello-action]").forEach((element) => {
      element.addEventListener("click", () => {
        context.onAction(Number(element.dataset.othelloAction));
      });
    });
  }
}

function hasValidBoard(board) {
  return (
    Array.isArray(board) &&
    board.length === BOARD_SIZE &&
    board.every((row) => Array.isArray(row) && row.length === BOARD_SIZE)
  );
}

function resolveLegalMoves(position, interactiveActions) {
  if (Array.isArray(interactiveActions) && interactiveActions.length) {
    return interactiveActions.map((entry) => ({
      action: Number(entry.action),
      label: String(entry.label),
      square: squareFromLabel(entry.label),
      isPass: String(entry.label).toLowerCase() === "pass",
    }));
  }

  const labels = Array.isArray(position?.legal_actions) ? position.legal_actions : [];
  return labels.map((label) => ({
    action: null,
    label: String(label),
    square: squareFromLabel(label),
    isPass: String(label).toLowerCase() === "pass",
  }));
}

function squareFromLabel(label) {
  const normalized = String(label || "").trim().toUpperCase();
  const match = normalized.match(/^([A-H])([1-8])$/);
  if (!match) {
    return null;
  }
  const column = match[1].charCodeAt(0) - "A".charCodeAt(0);
  const row = Number(match[2]) - 1;
  return row * BOARD_SIZE + column;
}

function summarizeBoard(board) {
  let black = 0;
  let white = 0;
  board.flat().forEach((piece) => {
    if (piece === BLACK) {
      black += 1;
    } else if (piece === WHITE) {
      white += 1;
    }
  });
  return {
    black,
    white,
    total: black + white,
  };
}

function summarizeCorners(board) {
  let black = 0;
  let white = 0;
  let open = 0;
  CORNERS.forEach((square) => {
    const row = Math.floor(square / BOARD_SIZE);
    const column = square % BOARD_SIZE;
    const piece = Number(board[row][column]);
    if (piece === BLACK) {
      black += 1;
    } else if (piece === WHITE) {
      white += 1;
    } else {
      open += 1;
    }
  });
  return { black, white, open };
}

function renderBoardRow(row, rowIndex, legalMoves, options) {
  const legalMoveMap = new Map(legalMoves.map((entry) => [entry.square, entry]));
  const rowLabel = `<div class="board-label othello-axis-label">${rowIndex + 1}</div>`;
  const cells = row
    .map((piece, columnIndex) => {
      const square = rowIndex * BOARD_SIZE + columnIndex;
      const legalMove = legalMoveMap.get(square);
      return renderCell(square, Number(piece), legalMove, options);
    })
    .join("");
  return `${rowLabel}${cells}`;
}

function renderCell(square, piece, legalMove, options) {
  const classes = ["othello-cell"];
  if (CORNERS.has(square)) {
    classes.push("is-corner");
  }
  if (square === options.lastAction) {
    classes.push("is-last");
  }
  if (options.lastFlips.has(square)) {
    classes.push("is-flipped");
  }
  if (legalMove) {
    classes.push("is-legal");
  }
  const isInteractive = Boolean(options.boardIsInteractive && legalMove?.action != null);
  if (isInteractive) {
    classes.push("othello-cell-button");
  }
  const pieceName = piece === BLACK ? "black disc" : piece === WHITE ? "white disc" : "empty";
  const label = legalMove
    ? `${legalMove.label}, legal move`
    : `${FILES[square % BOARD_SIZE]}${Math.floor(square / BOARD_SIZE) + 1}, ${pieceName}`;

  const content = `
    ${piece === BLACK ? '<span class="othello-disc othello-disc-black"></span>' : ""}
    ${piece === WHITE ? '<span class="othello-disc othello-disc-white"></span>' : ""}
    ${piece === EMPTY && legalMove ? '<span class="othello-legal-dot"></span>' : ""}
    ${piece === EMPTY && legalMove ? `<span class="othello-cell-label">${escapeHtml(legalMove.label)}</span>` : ""}
  `;

  if (!isInteractive) {
    return `<div class="${classes.join(" ")}" role="gridcell" aria-label="${escapeHtml(label)}">${content}</div>`;
  }

  return `
    <button
      type="button"
      class="${classes.join(" ")}"
      data-othello-action="${legalMove.action}"
      aria-label="Play ${escapeHtml(legalMove.label)}"
      ${options.interactiveDisabled ? "disabled" : ""}
    >
      ${content}
    </button>
  `;
}

function renderScoreCard(side, count, corners, active) {
  return `
    <div class="othello-score-card othello-score-card-${side} ${active ? "is-active" : ""}">
      <div class="othello-score-head">
        <span class="othello-score-disc othello-score-disc-${side}"></span>
        <span>${escapeHtml(side)}</span>
      </div>
      <div class="othello-score-value">${count}</div>
      <div class="othello-score-meta">${corners} corner${corners === 1 ? "" : "s"}</div>
    </div>
  `;
}

function renderDetailRow(label, value) {
  return `
    <div class="othello-detail-row">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(value)}</strong>
    </div>
  `;
}

function renderLiveHint(liveBoard, boardIsInteractive, boardMoves, passMove) {
  if (!liveBoard) {
    return "";
  }
  if (boardIsInteractive && boardMoves.length) {
    return `
      <div class="othello-callout">
        Board is live. Tap a glowing square here or use the coordinate deck below.
      </div>
    `;
  }
  if (boardIsInteractive && passMove) {
    return `
      <div class="othello-callout">
        No placement is available. Use the forced <strong>${escapeHtml(passMove.label)}</strong> action.
      </div>
    `;
  }
  return "";
}

function formatMoveLabel(action) {
  if (action === BOARD_CELLS) {
    return "pass";
  }
  if (!Number.isInteger(action) || action < 0 || action >= BOARD_CELLS) {
    return "opening position";
  }
  return `${FILES[action % BOARD_SIZE]}${Math.floor(action / BOARD_SIZE) + 1}`;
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
