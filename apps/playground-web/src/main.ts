import "./styles.css";
import {
  applyNovelAction,
  canRenderNovelBoard,
  renderNovelBoard,
  type GyreControlState,
  type TwinFlamesControlState,
} from "./novelBoards";

type GameMetadata = {
  name: string;
  player_names: string[];
  default_human_player: number;
  default_human_side: string;
  replay_renderer: string;
};

type CheckpointRecord = {
  relative_path: string;
  file: string;
  iteration: number | null;
  global_iteration?: number | null;
  stage_tier?: string | null;
};

type BotRecord = {
  bot_id: string;
  game: string;
  experiment_name: string;
  label: string;
  caption: string;
  compute: string;
  checkpoint: CheckpointRecord;
};

type GameRecord = {
  game: string;
  title: string;
  available: boolean;
  run_count: number;
  bot_count: number;
  game_metadata: GameMetadata;
  featured_bot: BotRecord | null;
  featured_bot_id: string | null;
  bots: BotRecord[];
};

type OthelloState = {
  board: number[][];
  current_player: number;
  consecutive_passes: number;
  last_action: number | null;
  last_flips: number[];
  ply_count: number;
};

type CheckersState = {
  board: number[];
  current_player: number;
  forced_piece: number | null;
  pending_captures: number[];
  ply_count: number;
  no_progress_count: number;
};

type Connect4State = {
  board: number[][];
  current_player: number;
  column_heights: number[];
  winner: number | null;
  winning_cells: number[];
  last_action: number | null;
  ply_count: number;
};

type TicTacToeState = {
  board: number[][];
  current_player: number;
  winner: number | null;
  winning_cells: number[];
  last_action: number | null;
  ply_count: number;
};

type GoState = {
  board: number[][];
  current_player: number;
  ko_square: number | null;
  consecutive_passes: number;
  captured_by_black: number;
  captured_by_white: number;
  ply_count: number;
  last_action: number | null;
};

type SessionMove = {
  move_index: number;
  player: number;
  side: string;
  source: string;
  action: number;
  action_label: string;
  root_value: number | null;
};

type DragState = {
  game: "checkers" | "othello";
  fromSquare: number;
  pointerId: number;
  ghost: HTMLElement | null;
  pieceEl: HTMLElement | null;
  validTargets: Set<number>;
  originCell: HTMLElement | null;
  moveDestinations: Map<number, number>; // toSquare -> action
  pointerStartX: number;
  pointerStartY: number;
  moved: boolean;
};

type ActionDragState = {
  action: number;
  label: string;
  pointerId: number;
  pointerStartX: number;
  pointerStartY: number;
  ghost: HTMLElement | null;
  moved: boolean;
};

type SessionPayload = {
  session_id: string;
  game: string;
  game_metadata: GameMetadata;
  checkpoint: {
    file: string;
    relative_path: string;
    iteration: number | null;
    label: string;
  };
  human_player: number;
  human_side: string;
  ai_player: number;
  ai_side: string;
  current_player: number;
  current_side: string;
  status: string;
  winner: number | null;
  truncated: boolean;
  move_count: number;
  max_moves: number;
  position: {
    player: number;
    state: OthelloState | CheckersState | Record<string, unknown>;
    rendered: string;
    legal_actions: string[];
  };
  legal_actions: Array<{ action: number; label: string }>;
  last_move: SessionMove | null;
  turn_moves?: SessionMove[];
  selected_bot_id?: string;
  selected_bot?: BotRecord;
};

type BotAnimation = {
  moveSquare: number | null;
  changedSquares: number[];
};

type CheckersSlide = {
  fromSquare: number;
  toSquare: number;
  jumpedSquare: number | null;
};

type Connect4AnimationStep = {
  beforeState: Connect4State;
  afterState: Connect4State;
  column: number;
  row: number;
  piece: number;
  source: string;
};

type CheckersAnimationStep = {
  beforeState: CheckersState;
  afterState: CheckersState;
  move: CheckersSlide;
  hops: CheckersSlide[];
  piece: number;
};

type CheckersMoveOption = {
  action: number;
  label: string;
  fromSquare: number;
  toSquare: number;
  jumpedSquare: number | null;
};

type CheckersMoveGroups = {
  byFrom: Map<number, CheckersMoveOption[]>;
  destinationActions: Map<string, CheckersMoveOption>;
};

type AppState = {
  games: GameRecord[];
  selectedGame: string | null;
  selectedBotId: string | null;
  selectedSide: string | null;
  selectedCheckersOrigin: number | null;
  gyreControl: GyreControlState | null;
  session: SessionPayload | null;
  optimisticSession: SessionPayload | null;
  loadingGames: boolean;
  startingMatch: boolean;
  resettingMatch: boolean;
  movePending: boolean;
  humanMovePreviewing: boolean;
  error: string | null;
  botAnimation: BotAnimation | null;
  checkersSlides: CheckersSlide[];
  othelloHover: number | null;
  showBotPicker: boolean;
  isAnimating: boolean;
  twinFlamesControl: TwinFlamesControlState | null;
};

type Refs = {
  boardStage: HTMLElement;
  controlRail: HTMLElement;
  gameList: HTMLDivElement;
  turnPill: HTMLDivElement;
  scoreStrip: HTMLDivElement;
  boardFrame: HTMLDivElement;
  boardGrid: HTMLDivElement;
  boardHtml: HTMLDivElement;
  boardPlaceholder: HTMLDivElement;
  thinkingCard: HTMLDivElement;
  thinkingCopy: HTMLSpanElement;
  stageCaption: HTMLDivElement;
  passButton: HTMLButtonElement;
  currentGame: HTMLDivElement;
  botBadge: HTMLDivElement;
  sidePicker: HTMLDivElement;
  startButton: HTMLButtonElement;
  resetButton: HTMLButtonElement;
  statusCard: HTMLDivElement;
  errorBox: HTMLDivElement;
  errorText: HTMLSpanElement;
  errorClose: HTMLButtonElement;
  boardButtons: HTMLButtonElement[];
  endOverlay: HTMLDivElement;
  endHeadline: HTMLDivElement;
  endSub: HTMLDivElement;
  endRematch: HTMLButtonElement;
  endClose: HTMLButtonElement;
};

const FILES = ["A", "B", "C", "D", "E", "F", "G", "H"];
const DIRECTIONS = [
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
  [0, 1],
  [1, -1],
  [1, 0],
  [1, 1],
] as const;
const PASS_ACTION = 64;
const EMPTY = 0;
const BLACK = 1;
const WHITE = -1;
const CHECKERS_BOARD_SIZE = 8;
const CHECKERS_PLAYABLE_SQUARES = 32;
const CHECKERS_BLACK_KING = 2;
const CHECKERS_WHITE_KING = -2;
const CHECKERS_FILES = ["A", "B", "C", "D", "E", "F", "G", "H"];
const CHECKERS_PLAYABLE_COORDS = Array.from({ length: CHECKERS_BOARD_SIZE }, (_, row) =>
  Array.from({ length: CHECKERS_BOARD_SIZE }, (_, column) => ({ row, column })),
)
  .flat()
  .filter(({ row, column }) => (row + column) % 2 === 1)
  .map(({ row, column }) => ({
    row,
    column,
    name: `${CHECKERS_FILES[column]}${CHECKERS_BOARD_SIZE - row}`,
  }));
const CHECKERS_COORD_TO_SQUARE = new Map(
  CHECKERS_PLAYABLE_COORDS.map(({ row, column }, square) => [`${row},${column}`, square]),
);
const C4_ROWS = 6;
const C4_COLUMNS = 7;
const C4_COLUMN_NAMES = ["A", "B", "C", "D", "E", "F", "G"];
const TTT_SIZE = 3;
const TTT_FILES = ["A", "B", "C"];
const GO_SIZE = 9;
const GO_PASS_ACTION = 81;
const GO_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "J"];
const GO_DIRECTIONS = [
  [-1, 0],
  [0, -1],
  [0, 1],
  [1, 0],
] as const;
const HUMAN_MOVE_PREVIEW_MS = 260;

const appRoot = requireAppRoot();
const refs = buildShell();
const state: AppState = {
  games: [],
  selectedGame: null,
  selectedBotId: null,
  selectedSide: null,
  selectedCheckersOrigin: null,
  gyreControl: null,
  session: null,
  optimisticSession: null,
  loadingGames: true,
  startingMatch: false,
  resettingMatch: false,
  movePending: false,
  humanMovePreviewing: false,
  error: null,
  botAnimation: null,
  checkersSlides: [],
  othelloHover: null,
  showBotPicker: false,
  isAnimating: false,
  twinFlamesControl: null,
};

let botAnimationTimer: number | null = null;
let botAnimationToken = 0;
let dragState: DragState | null = null;
let actionDragState: ActionDragState | null = null;
let suppressNextClick = false;
let boardAnimationToken = 0;
let connect4BoardOverride: Connect4State | null = null;
let checkersBoardOverride: CheckersState | null = null;
let checkersAnimatedLastMove: CheckersSlide | null = null;

void bootstrap();

async function bootstrap(): Promise<void> {
  render();
  await loadGames();
}

function buildShell(): Refs {
  appRoot.innerHTML = `
    <div class="app-shell">
      <aside class="library-rail" aria-label="Game picker">
        <div class="rail-label">Games</div>
        <div class="game-list" id="game-list"></div>
      </aside>

      <main class="board-stage" id="board-stage" aria-label="Play board">
        <div class="stage-top">
          <div class="turn-pill" id="turn-pill"></div>
          <div class="score-strip" id="score-strip"></div>
        </div>

        <div class="board-wrap">
          <div class="board-placeholder" id="board-placeholder" hidden></div>
          <div class="othello-frame" id="board-frame">
            <div class="othello-grid" id="board-grid" role="grid" aria-label="Othello board"></div>
          </div>
          <div class="board-html" id="board-html" hidden></div>
          <div class="thinking-card" id="thinking-card" aria-live="polite" aria-atomic="true" hidden>
            <span class="thinking-pulse" aria-hidden="true"></span>
            <span class="thinking-copy" id="thinking-copy">Bot thinking</span>
          </div>
          <div class="end-overlay" id="end-overlay" hidden>
            <div class="end-card">
              <div class="end-headline" id="end-headline"></div>
              <div class="end-sub" id="end-sub"></div>
              <div class="end-actions">
                <button type="button" class="action-button" id="end-rematch">Rematch</button>
                <button type="button" class="ghost-button" id="end-close">Close</button>
              </div>
            </div>
          </div>
        </div>

        <div class="stage-bottom">
          <div class="stage-caption" id="stage-caption"></div>
          <button type="button" class="pass-button" id="pass-button" hidden>Pass</button>
        </div>
      </main>

      <aside class="control-rail" id="control-rail">
        <div class="rail-head">
          <div class="current-game" id="current-game"></div>
          <div class="bot-badge" id="bot-badge"></div>
        </div>

        <div class="side-picker" id="side-picker" role="radiogroup" aria-label="Side selection"></div>

        <div class="action-stack">
          <button type="button" class="action-button" id="start-button"></button>
          <button type="button" class="ghost-button" id="reset-button"></button>
        </div>

        <div class="status-card" id="status-card"></div>
        <div class="error-box" id="error-box" hidden>
          <span class="error-text" id="error-text"></span>
          <button type="button" class="error-close" id="error-close" aria-label="Dismiss error">\u00D7</button>
        </div>
      </aside>
    </div>
  `;

  const resolvedRefs: Refs = {
    boardStage: requireElement<HTMLElement>("#board-stage"),
    controlRail: requireElement<HTMLElement>("#control-rail"),
    gameList: requireElement<HTMLDivElement>("#game-list"),
    turnPill: requireElement<HTMLDivElement>("#turn-pill"),
    scoreStrip: requireElement<HTMLDivElement>("#score-strip"),
    boardFrame: requireElement<HTMLDivElement>("#board-frame"),
    boardGrid: requireElement<HTMLDivElement>("#board-grid"),
    boardHtml: requireElement<HTMLDivElement>("#board-html"),
    boardPlaceholder: requireElement<HTMLDivElement>("#board-placeholder"),
    thinkingCard: requireElement<HTMLDivElement>("#thinking-card"),
    thinkingCopy: requireElement<HTMLSpanElement>("#thinking-copy"),
    stageCaption: requireElement<HTMLDivElement>("#stage-caption"),
    passButton: requireElement<HTMLButtonElement>("#pass-button"),
    currentGame: requireElement<HTMLDivElement>("#current-game"),
    botBadge: requireElement<HTMLDivElement>("#bot-badge"),
    sidePicker: requireElement<HTMLDivElement>("#side-picker"),
    startButton: requireElement<HTMLButtonElement>("#start-button"),
    resetButton: requireElement<HTMLButtonElement>("#reset-button"),
    statusCard: requireElement<HTMLDivElement>("#status-card"),
    errorBox: requireElement<HTMLDivElement>("#error-box"),
    errorText: requireElement<HTMLSpanElement>("#error-text"),
    errorClose: requireElement<HTMLButtonElement>("#error-close"),
    boardButtons: [],
    endOverlay: requireElement<HTMLDivElement>("#end-overlay"),
    endHeadline: requireElement<HTMLDivElement>("#end-headline"),
    endSub: requireElement<HTMLDivElement>("#end-sub"),
    endRematch: requireElement<HTMLButtonElement>("#end-rematch"),
    endClose: requireElement<HTMLButtonElement>("#end-close"),
  };

  buildBoardGrid(resolvedRefs);
  bindStaticEvents(resolvedRefs);
  return resolvedRefs;
}

function buildBoardGrid(shellRefs: Refs): void {
  const cells: string[] = ['<div class="axis-corner" aria-hidden="true"></div>'];
  for (const file of FILES) {
    cells.push(`<div class="axis-label">${escapeHtml(file)}</div>`);
  }

  for (let row = 0; row < 8; row += 1) {
    cells.push(`<div class="axis-label">${row + 1}</div>`);
    for (let column = 0; column < 8; column += 1) {
      const square = row * 8 + column;
      const label = `${FILES[column]}${row + 1}`;
      cells.push(
        `<button type="button" class="othello-cell" data-square="${square}" aria-label="${label}" disabled></button>`,
      );
    }
  }

  shellRefs.boardGrid.innerHTML = cells.join("");
  shellRefs.boardButtons = Array.from(
    shellRefs.boardGrid.querySelectorAll<HTMLButtonElement>("[data-square]"),
  );
}

function bindStaticEvents(shellRefs: Refs): void {
  shellRefs.gameList.addEventListener("click", (event) => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-game]");
    const nextGame = button?.dataset.game;
    if (!nextGame || nextGame === state.selectedGame) {
      return;
    }
    if (hasUnfinishedSession() && !window.confirm("Abandon current game?")) {
      return;
    }
    selectGame(nextGame);
  });

  shellRefs.sidePicker.addEventListener("click", (event) => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-side]");
    const nextSide = button?.dataset.side;
    if (!nextSide || nextSide === state.selectedSide) {
      return;
    }
    state.selectedSide = nextSide;
    state.selectedCheckersOrigin = null;
    state.gyreControl = null;
    state.twinFlamesControl = null;
    state.session = null;
    state.optimisticSession = null;
    state.error = null;
    clearBotAnimation(false);
    render();
  });

  shellRefs.startButton.addEventListener("click", () => {
    void startMatch();
  });

  shellRefs.resetButton.addEventListener("click", () => {
    void resetMatch();
  });

  shellRefs.boardGrid.addEventListener("click", (event) => {
    if (suppressNextClick) return;
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-action]");
    const action = Number(button?.dataset.action ?? "");
    if (Number.isInteger(action)) {
      void applyMove(action);
    }
  });

  shellRefs.boardHtml.addEventListener("click", (event) => {
    if (suppressNextClick) return;
    const target = event.target as Element;
    const checkersButton = target.closest<HTMLButtonElement>("[data-checkers-square]");
    if (checkersButton) {
      const square = Number(checkersButton.dataset.checkersSquare ?? "");
      if (Number.isInteger(square)) {
        void handleCheckersSquareClick(square);
      }
      return;
    }
    const gyreStart = target.closest<HTMLElement>("[data-gyre-start]");
    if (gyreStart) {
      handleGyreStart(gyreStart);
      return;
    }
    const twinFirst = target.closest<HTMLElement>("[data-twin-first-square]");
    if (twinFirst) {
      handleTwinFlamesFirst(twinFirst);
      return;
    }
    const actionTarget = target.closest<HTMLElement>("[data-action]");
    if (actionTarget) {
      const action = Number(actionTarget.dataset.action);
      if (Number.isInteger(action)) {
        state.gyreControl = null;
        state.twinFlamesControl = null;
        void applyMove(action);
      }
    }
  });

  shellRefs.boardHtml.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && (state.gyreControl || state.twinFlamesControl)) {
      event.preventDefault();
      clearGyreControl(true);
      clearTwinFlamesControl(true);
      return;
    }
    if (event.key !== "Enter" && event.key !== " ") {
      return;
    }
    const gyreStart = (event.target as Element).closest<HTMLElement>("[data-gyre-start]");
    if (gyreStart) {
      event.preventDefault();
      handleGyreStart(gyreStart);
      return;
    }
    const twinFirst = (event.target as Element).closest<HTMLElement>("[data-twin-first-square]");
    if (twinFirst) {
      event.preventDefault();
      handleTwinFlamesFirst(twinFirst);
      return;
    }
    const actionTarget = (event.target as Element).closest<HTMLElement>("[data-action]");
    if (!actionTarget) {
      return;
    }
    const action = Number(actionTarget.dataset.action);
    if (Number.isInteger(action)) {
      event.preventDefault();
      state.gyreControl = null;
      state.twinFlamesControl = null;
      void applyMove(action);
    }
  });

  shellRefs.boardHtml.addEventListener("mousemove", (event) => {
    updateGyreTargetPreview(event.target as Element);
  });

  shellRefs.boardHtml.addEventListener("mouseleave", () => {
    setGyreHoverTarget(null);
  });

  shellRefs.boardHtml.addEventListener("focusin", (event) => {
    updateGyreTargetPreview(event.target as Element);
  });

  shellRefs.boardHtml.addEventListener("focusout", () => {
    setGyreHoverTarget(null);
  });

  shellRefs.passButton.addEventListener("click", () => {
    const action = Number(shellRefs.passButton.dataset.action ?? "");
    if (Number.isInteger(action)) {
      void applyMove(action);
    }
  });

  shellRefs.errorClose.addEventListener("click", () => {
    state.error = null;
    renderErrors();
  });

  shellRefs.endRematch.addEventListener("click", () => {
    shellRefs.endOverlay.hidden = true;
    void resetMatch();
  });
  shellRefs.endClose.addEventListener("click", () => {
    shellRefs.endOverlay.hidden = true;
  });

  document.addEventListener("click", (event) => {
    if (!state.showBotPicker) return;
    const target = event.target as HTMLElement;
    if (!target.closest(".bot-badge")) {
      state.showBotPicker = false;
      render();
    }
  });

  shellRefs.botBadge.addEventListener("keydown", (event) => {
    const key = event.key;
    if (!shellRefs.botBadge.classList.contains("is-clickable")) return;

    if (!state.showBotPicker) {
      if (key === "Enter" || key === " " || key === "ArrowDown") {
        event.preventDefault();
        state.showBotPicker = true;
        render();
      }
      return;
    }

    const options = Array.from(
      shellRefs.botBadge.querySelectorAll<HTMLButtonElement>(".bot-option"),
    );
    if (!options.length) return;
    const activeIndex = options.findIndex((el) => el === document.activeElement);

    if (key === "ArrowDown" || key === "ArrowUp") {
      event.preventDefault();
      const delta = key === "ArrowDown" ? 1 : -1;
      const next = (activeIndex + delta + options.length) % options.length;
      options[next].focus();
    } else if (key === "Home") {
      event.preventDefault();
      options[0].focus();
    } else if (key === "End") {
      event.preventDefault();
      options[options.length - 1].focus();
    } else if (key === "Enter" || key === " ") {
      if (activeIndex >= 0) {
        event.preventDefault();
        options[activeIndex].click();
      }
    }
  });

  setupDragAndDrop(shellRefs);
  setupKeyboardControls();
}

async function loadGames(): Promise<void> {
  state.loadingGames = true;
  state.error = null;
  render();
  try {
    state.games = await api<GameRecord[]>("/games");
    const nextGame =
      state.games.find((game) => game.available)?.game ?? state.games[0]?.game ?? null;
    if (nextGame) {
      selectGame(nextGame, { renderNow: false });
    }
  } catch (error) {
    state.error = toMessage(error);
  } finally {
    state.loadingGames = false;
    render();
  }
}

function selectGame(gameName: string, options: { renderNow?: boolean } = {}): void {
  state.selectedGame = gameName;
  const game = selectedGameRecord();
  state.selectedBotId = resolveFeaturedBotId(game);
  state.selectedSide = game?.game_metadata.default_human_side ?? null;
  state.selectedCheckersOrigin = null;
  state.gyreControl = null;
  state.twinFlamesControl = null;
  state.session = null;
  state.optimisticSession = null;
  state.error = null;
  clearBotAnimation(false);
  clearBoardAnimations(false);
  if (options.renderNow !== false) {
    render();
  }
}

async function startMatch(): Promise<void> {
  if (!state.selectedGame || !state.selectedBotId || state.movePending || state.isAnimating) {
    return;
  }
  let playBoardAnimation: (() => Promise<void>) | null = null;
  state.startingMatch = true;
  state.error = null;
  state.selectedCheckersOrigin = null;
  state.gyreControl = null;
  state.twinFlamesControl = null;
  clearBotAnimation(false);
  clearBoardAnimations(false);
  render();
  try {
    const response = await api<SessionPayload>("/sessions", {
      method: "POST",
      body: {
        game: state.selectedGame,
        bot_id: state.selectedBotId,
        human_player: state.selectedSide,
      },
    });
    state.session = response;
    state.optimisticSession = null;
    state.gyreControl = null;
    state.twinFlamesControl = null;
    queueBotAnimation(response);
    playBoardAnimation = planBoardAnimation(response, initialBoardStateForGame(response.game));
  } catch (error) {
    state.error = toMessage(error);
  } finally {
    state.startingMatch = false;
    render();
    if (playBoardAnimation) {
      void playBoardAnimation();
    }
  }
}

async function resetMatch(): Promise<void> {
  if (!state.session || state.movePending || state.isAnimating) {
    return;
  }
  let playBoardAnimation: (() => Promise<void>) | null = null;
  state.resettingMatch = true;
  state.error = null;
  state.selectedCheckersOrigin = null;
  state.gyreControl = null;
  state.twinFlamesControl = null;
  clearBotAnimation(false);
  clearBoardAnimations(false);
  render();
  try {
    const response = await api<SessionPayload>(`/sessions/${state.session.session_id}/reset`, {
      method: "POST",
    });
    state.session = response;
    state.optimisticSession = null;
    state.gyreControl = null;
    state.twinFlamesControl = null;
    queueBotAnimation(response);
    playBoardAnimation = planBoardAnimation(response, initialBoardStateForGame(response.game));
  } catch (error) {
    state.error = toMessage(error);
  } finally {
    state.resettingMatch = false;
    render();
    if (playBoardAnimation) {
      void playBoardAnimation();
    }
  }
}

async function applyMove(action: number): Promise<void> {
  if (!state.session || state.movePending || state.isAnimating) {
    return;
  }

  const activeSession = state.session;
  const isLegal = activeSession.legal_actions.some((entry) => entry.action === action);
  if (!isLegal) {
    // Stale click (e.g. board animated out from under the pointer) — drop silently.
    return;
  }
  const previousCheckersState =
    activeSession.game === "checkers" && isCheckersState(activeSession.position.state)
      ? cloneCheckersState(activeSession.position.state)
      : null;
  const previousConnect4State =
    activeSession.game === "connect4" && isConnect4State(activeSession.position.state)
      ? cloneConnect4State(activeSession.position.state)
      : null;
  let followupAnimation: (() => Promise<void>) | null = null;

  state.error = null;
  state.selectedCheckersOrigin = null;
  state.gyreControl = null;
  state.twinFlamesControl = null;
  state.othelloHover = null;
  clearBotAnimation(false);
  clearBoardAnimations(false);

  const optimisticSession = buildOptimisticSession(activeSession, action);
  state.optimisticSession = optimisticSession;
  state.movePending = true;
  state.humanMovePreviewing = Boolean(optimisticSession);
  const optimisticBoardState = extractAnimatedBoardState(optimisticSession);
  const previousBoardState = previousCheckersState ?? previousConnect4State;
  const optimisticAnimation =
    optimisticSession && previousBoardState
      ? planBoardAnimation(optimisticSession, previousBoardState, "human")
      : null;

  try {
    if (optimisticAnimation) {
      await optimisticAnimation();
    } else {
      render();
      if (optimisticSession) {
        await waitMs(HUMAN_MOVE_PREVIEW_MS);
      }
    }
    if (optimisticSession) {
      state.humanMovePreviewing = false;
      render();
    }

    const response = await api<SessionPayload>(`/sessions/${activeSession.session_id}/move`, {
      method: "POST",
      body: { action },
    });
    state.session = response;
    queueBotAnimation(response);
    followupAnimation =
      optimisticBoardState && (response.game === "connect4" || response.game === "checkers")
        ? planBoardAnimation(response, optimisticBoardState, "model")
        : planBoardAnimation(response, previousBoardState, undefined);
  } catch (error) {
    state.error = toMessage(error);
    state.optimisticSession = null;
    state.humanMovePreviewing = false;
    clearBoardAnimations(false);
  } finally {
    state.humanMovePreviewing = false;
    state.movePending = false;
    if (!followupAnimation) {
      state.optimisticSession = null;
      render();
      return;
    }

    await followupAnimation();
    state.optimisticSession = null;
    render();
  }
}

function buildOptimisticSession(session: SessionPayload, action: number): SessionPayload | null {
  const moveLabel =
    session.legal_actions.find((entry) => entry.action === action)?.label ?? actionToLabel(action);
  const optimisticMove: SessionMove = {
    move_index: session.move_count,
    player: session.human_player,
    side: session.human_side,
    source: "human",
    action,
    action_label: moveLabel,
    root_value: null,
  };

  if (session.game === "othello" && isOthelloState(session.position.state)) {
    const nextState = applyOthelloAction(session.position.state, action);
    return {
      ...session,
      current_player: nextState.current_player,
      current_side:
        session.game_metadata.player_names[nextState.current_player] ?? session.current_side,
      status: "model_turn",
      move_count: session.move_count + 1,
      position: {
        ...session.position,
        player: nextState.current_player,
        state: nextState,
        legal_actions: [],
      },
      legal_actions: [],
      last_move: optimisticMove,
      turn_moves: [optimisticMove],
    };
  }

  if (session.game === "connect4" && isConnect4State(session.position.state)) {
    const step = applyConnect4AnimationMove(session.position.state, optimisticMove);
    if (!step) {
      return null;
    }
    return {
      ...session,
      current_player: step.afterState.current_player,
      current_side:
        session.game_metadata.player_names[step.afterState.current_player] ?? session.current_side,
      status: "model_turn",
      move_count: session.move_count + 1,
      position: {
        ...session.position,
        player: step.afterState.current_player,
        state: step.afterState,
        legal_actions: [],
      },
      legal_actions: [],
      last_move: optimisticMove,
      turn_moves: [optimisticMove],
    };
  }

  if (session.game === "checkers" && isCheckersState(session.position.state)) {
    const step = applyCheckersAnimationMove(session.position.state, optimisticMove);
    if (!step) {
      return null;
    }
    return {
      ...session,
      current_player: step.afterState.current_player,
      current_side:
        session.game_metadata.player_names[step.afterState.current_player] ?? session.current_side,
      status: "model_turn",
      move_count: session.move_count + 1,
      position: {
        ...session.position,
        player: step.afterState.current_player,
        state: step.afterState,
        legal_actions: [],
      },
      legal_actions: [],
      last_move: optimisticMove,
      turn_moves: [optimisticMove],
    };
  }

  if (session.game === "tictactoe" && isTicTacToeState(session.position.state)) {
    const nextState = applyTicTacToeAction(session.position.state, action);
    if (!nextState) {
      return null;
    }
    return {
      ...session,
      current_player: nextState.current_player,
      current_side:
        session.game_metadata.player_names[nextState.current_player] ?? session.current_side,
      status: "model_turn",
      move_count: session.move_count + 1,
      position: {
        ...session.position,
        player: nextState.current_player,
        state: nextState,
        legal_actions: [],
      },
      legal_actions: [],
      last_move: optimisticMove,
      turn_moves: [optimisticMove],
    };
  }

  if (session.game === "go9x9" && isGoState(session.position.state)) {
    const nextState = applyGoAction(session.position.state, action);
    if (!nextState) {
      return null;
    }
    return {
      ...session,
      current_player: nextState.current_player,
      current_side:
        session.game_metadata.player_names[nextState.current_player] ?? session.current_side,
      status: "model_turn",
      move_count: session.move_count + 1,
      position: {
        ...session.position,
        player: nextState.current_player,
        state: nextState,
        legal_actions: [],
      },
      legal_actions: [],
      last_move: optimisticMove,
      turn_moves: [optimisticMove],
    };
  }

  if (canRenderNovelBoard(session.game)) {
    const nextState = applyNovelAction(session.game, session.position.state, action);
    if (!nextState) {
      return null;
    }
    const nextPlayer = 1 - session.current_player;
    return {
      ...session,
      current_player: nextPlayer,
      current_side: session.game_metadata.player_names[nextPlayer] ?? session.current_side,
      status: "model_turn",
      move_count: session.move_count + 1,
      position: {
        ...session.position,
        player: nextPlayer,
        state: nextState as Record<string, unknown>,
        legal_actions: [],
      },
      legal_actions: [],
      last_move: optimisticMove,
      turn_moves: [optimisticMove],
    };
  }

  return null;
}

function extractAnimatedBoardState(
  session: SessionPayload | null,
): Connect4State | CheckersState | null {
  if (!session) {
    return null;
  }
  if (session.game === "connect4" && isConnect4State(session.position.state)) {
    return cloneConnect4State(session.position.state);
  }
  if (session.game === "checkers" && isCheckersState(session.position.state)) {
    return cloneCheckersState(session.position.state);
  }
  return null;
}

function render(): void {
  renderGameList();
  renderBoard();
  renderControls();
  renderErrors();
  renderEndOverlay();
  renderThinkingState();
}

function renderThinkingState(): void {
  const session = visualSession();
  const thinking = isBotThinkingVisible(session);
  const controlsBusy = Boolean(
    state.startingMatch || state.resettingMatch || state.movePending || state.isAnimating,
  );

  refs.boardStage.classList.toggle("is-bot-thinking", thinking);
  refs.controlRail.classList.toggle("is-busy", controlsBusy);
  refs.thinkingCard.hidden = !thinking;
  refs.thinkingCopy.textContent = state.movePending ? "Bot thinking" : "Bot turn";
}

function renderEndOverlay(): void {
  const session = state.session;
  if (!session) {
    refs.endOverlay.hidden = true;
    return;
  }
  const terminal =
    session.status === "player_0_win" ||
    session.status === "player_1_win" ||
    session.status === "draw" ||
    session.status === "truncated";
  if (!terminal) {
    refs.endOverlay.hidden = true;
    return;
  }
  // Delay overlay until bot animation finishes, then keep it sticky until dismissed.
  refs.endOverlay.hidden = false;
  let headline = "Draw";
  if (session.status === "player_0_win" || session.status === "player_1_win") {
    const winner = session.winner ?? 0;
    const winnerSide = session.game_metadata.player_names[winner] ?? "?";
    const youWon = winner === session.human_player;
    headline = youWon ? "You win!" : `${capitalize(winnerSide)} wins`;
  } else if (session.status === "truncated") {
    headline = "Stopped";
  }
  refs.endHeadline.textContent = headline;
  const movesPart = `${session.move_count} moves`;
  const botPart = session.checkpoint?.label ? `vs ${session.checkpoint.label}` : "";
  refs.endSub.textContent = [movesPart, botPart].filter(Boolean).join(" · ");
}

function capitalize(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function renderGameList(): void {
  if (state.loadingGames) {
    refs.gameList.innerHTML = Array.from({ length: 4 })
      .map(() => `<div class="game-card is-skeleton" aria-hidden="true"><span class="skeleton-line"></span></div>`)
      .join("");
    return;
  }

  if (!state.games.length) {
    refs.gameList.innerHTML = `<div class="game-empty">No games</div>`;
    return;
  }

  refs.gameList.innerHTML = state.games
    .map((game) => {
      const isActive = game.game === state.selectedGame;
      const badge = game.available ? "Play" : "Soon";
      return `
        <button
          type="button"
          class="game-card ${isActive ? "is-active" : ""}"
          data-game="${escapeHtml(game.game)}"
        >
          <span class="game-card-title">${escapeHtml(game.title)}</span>
          <span class="game-card-badge ${game.available ? "is-play" : "is-soon"}">${badge}</span>
        </button>
      `;
    })
    .join("");
}

function renderBoard(): void {
  const game = selectedGameRecord();
  const session = visualSession();

  refs.passButton.hidden = true;
  delete refs.passButton.dataset.action;
  refs.boardFrame.hidden = true;
  refs.boardHtml.hidden = true;
  refs.boardPlaceholder.hidden = true;
  refs.boardHtml.innerHTML = "";

  if (state.loadingGames) {
    refs.turnPill.textContent = "Loading";
    refs.turnPill.className = "turn-pill";
    refs.scoreStrip.innerHTML = "";
    refs.boardPlaceholder.hidden = false;
    refs.boardPlaceholder.textContent = "Loading board…";
    refs.stageCaption.textContent = "";
    return;
  }

  if (!game) {
    refs.turnPill.textContent = "Select";
    refs.turnPill.className = "turn-pill";
    refs.scoreStrip.innerHTML = "";
    refs.boardPlaceholder.hidden = false;
    refs.boardPlaceholder.textContent = "Choose a game.";
    refs.stageCaption.textContent = "";
    return;
  }

  if (!game.available) {
    refs.turnPill.textContent = "Soon";
    refs.turnPill.className = "turn-pill is-muted";
    refs.scoreStrip.innerHTML = "";
    refs.boardPlaceholder.hidden = false;
    refs.boardPlaceholder.textContent = "No play bot published yet.";
    refs.stageCaption.textContent = "";
    return;
  }

  refs.turnPill.textContent = renderStageStatus(game);
  refs.turnPill.className = `turn-pill ${renderTurnPillVariant()}`.trim();
  refs.stageCaption.textContent = renderStageCaption();

  const rendererName = resolveRendererName(game, session);
  if (rendererName === "othello") {
    renderOthelloBoard(session);
    return;
  }

  if (rendererName === "checkers") {
    renderCheckersBoard(session);
    return;
  }

  if (rendererName === "connect4") {
    renderConnect4Board(session);
    return;
  }

  if (rendererName === "tictactoe") {
    renderTicTacToeBoard(session);
    return;
  }

  if (rendererName === "go9x9") {
    renderGoBoard(session);
    return;
  }

  if (canRenderNovelBoard(rendererName)) {
    const rendered = renderNovelBoard(rendererName, session, canInteract(), {
      gyreControl:
        rendererName === "gyre" ||
        rendererName === "gyre_variant1" ||
        rendererName === "gyre_variant2" ||
        rendererName === "gyre_variant3" ||
        rendererName === "gyre_variant4"
          ? state.gyreControl
          : null,
      twinFlamesControl: rendererName === "twin_flames" ? state.twinFlamesControl : null,
    });
    if (rendered) {
      refs.scoreStrip.innerHTML = rendered.scoreHtml;
      refs.boardHtml.hidden = false;
      refs.boardHtml.innerHTML = rendered.html;
      return;
    }
  }

  renderFallbackBoard(session);
}

function renderOthelloBoard(session: SessionPayload | null): void {
  const boardState = isOthelloState(session?.position.state)
    ? session.position.state
    : buildInitialOthelloState();
  const score = summarizeOthelloBoard(boardState.board);
  const legalMoveMap = canInteract()
    ? buildLegalMoveMap(session?.legal_actions ?? [])
    : new Map<number, { action: number; label: string }>();
  const passAction =
    canInteract()
      ? session?.legal_actions.find((entry) => entry.label.toLowerCase() === "pass") ?? null
      : null;

  refs.scoreStrip.innerHTML = `
    <span class="score-pill is-dark">Black ${score.black}</span>
    <span class="score-pill is-light">White ${score.white}</span>
  `;
  refs.boardFrame.hidden = false;

  if (passAction) {
    refs.passButton.hidden = false;
    refs.passButton.dataset.action = String(passAction.action);
  }

  const lastActionSquare =
    typeof boardState.last_action === "number" && boardState.last_action !== PASS_ACTION
      ? boardState.last_action
      : null;
  const isPreview = Boolean(state.optimisticSession && state.movePending);
  const botMoveSquare = state.botAnimation?.moveSquare ?? null;
  const botChangedSquares = new Set(state.botAnimation?.changedSquares ?? []);
  const lastFlips = new Set(
    botMoveSquare === null && lastActionSquare !== null && session?.last_move?.source === "human"
      ? boardState.last_flips
      : [],
  );

  for (const button of refs.boardButtons) {
    const square = Number(button.dataset.square);
    const row = Math.floor(square / 8);
    const column = square % 8;
    const piece = boardState.board[row][column];
    const move = legalMoveMap.get(square) ?? null;
    const interactive = Boolean(move && canInteract());
    const classes = ["othello-cell"];

    if (move) {
      classes.push("is-legal");
    }
    if (lastActionSquare === square) {
      classes.push("is-last");
    }
    if (isPreview && lastActionSquare === square) {
      classes.push("is-human-preview");
    }
    if (!isPreview && lastActionSquare === square && session?.last_move?.source === "human") {
      classes.push("is-fresh-place");
    }
    if (botChangedSquares.has(square) || lastFlips.has(square)) {
      classes.push("is-bot-flip");
      // Cascade: stagger by distance from move square.
      const anchor = botMoveSquare ?? lastActionSquare;
      if (anchor !== null) {
        const anchorRow = Math.floor(anchor / 8);
        const anchorCol = anchor % 8;
        const dist = Math.max(Math.abs(row - anchorRow), Math.abs(column - anchorCol));
        button.style.setProperty("--flip-delay", `${dist * 55}ms`);
      }
    } else {
      button.style.removeProperty("--flip-delay");
    }
    if (botMoveSquare === square) {
      classes.push("is-bot-move");
    }

    button.className = classes.join(" ");
    button.disabled = !interactive;
    if (interactive && move) {
      button.dataset.action = String(move.action);
    } else {
      delete button.dataset.action;
    }

    const label = `${FILES[column]}${row + 1}`;
    const ariaLabel = move ? `${label}, legal move` : label;
    button.setAttribute("aria-label", ariaLabel);
    button.innerHTML = renderCellContent(piece, interactive);
  }

  updateOthelloHoverPreview();
}

function renderCheckersBoard(session: SessionPayload | null): void {
  const boardState =
    checkersBoardOverride ??
    (isCheckersState(session?.position.state) ? session.position.state : buildInitialCheckersState());
  const summary = summarizeCheckersBoard(boardState.board, new Set(boardState.pending_captures));
  const moveGroups = buildCheckersMoveGroups(canInteract() ? session?.legal_actions ?? [] : []);
  const activeOrigin = resolveSelectedCheckersOrigin(moveGroups);
  const lastMove =
    checkersAnimatedLastMove ??
    (session?.game === "checkers" && session.last_move
      ? decodeCheckersAction(session.last_move.action)
      : null);

  refs.scoreStrip.innerHTML = `
    <span class="score-pill is-dark">Black ${summary.black}</span>
    <span class="score-pill is-light">White ${summary.white}</span>
    ${
      boardState.forced_piece !== null
        ? `<span class="score-pill is-forced">Forced ${escapeHtml(checkersSquareName(boardState.forced_piece))}</span>`
        : ""
    }
  `;
  refs.boardHtml.hidden = false;
  refs.boardHtml.innerHTML = buildCheckersBoardMarkup(
    boardState,
    moveGroups,
    activeOrigin,
    lastMove,
  );
}

function renderFallbackBoard(session: SessionPayload | null): void {
  refs.scoreStrip.innerHTML = "";
  refs.boardHtml.hidden = false;
  refs.boardHtml.innerHTML = `
    <div class="ascii-frame">
      <pre class="ascii-board">${escapeHtml(session?.position.rendered ?? "No board available.")}</pre>
    </div>
  `;
}

function renderConnect4Board(session: SessionPayload | null): void {
  const boardState =
    connect4BoardOverride ??
    (isConnect4State(session?.position.state) ? session.position.state : buildInitialConnect4State());
  const winSet = new Set(boardState.winning_cells);
  const legalCols = canInteract()
    ? new Map(session?.legal_actions.map((a) => [a.action, a]) ?? [])
    : new Map<number, { action: number; label: string }>();

  const red = countPieces(boardState.board, 1);
  const yellow = countPieces(boardState.board, -1);
  refs.scoreStrip.innerHTML = `
    <span class="score-pill is-c4-red">Red ${red}</span>
    <span class="score-pill is-c4-yellow">Yellow ${yellow}</span>
  `;
  refs.boardHtml.hidden = false;

  const lastRow = findLastDropRow(boardState);
  const lastCol = boardState.last_action;
  const lastMoveSource = session?.last_move?.source ?? null;
  const showSettledMarker = !state.isAnimating;
  const cells: string[] = [];

  for (let col = 0; col < C4_COLUMNS; col++) {
    const legal = legalCols.has(col);
    cells.push(
      `<button type="button" class="c4-drop${legal ? " is-legal" : ""}" data-action="${col}" ${legal ? "" : "disabled"} aria-label="Drop ${C4_COLUMN_NAMES[col]}"><span class="c4-drop-chevron">\u25BC</span></button>`,
    );
  }

  for (let row = 0; row < C4_ROWS; row++) {
    for (let col = 0; col < C4_COLUMNS; col++) {
      const piece = boardState.board[row]?.[col] ?? 0;
      const idx = row * C4_COLUMNS + col;
      const classes = ["c4-cell"];
      if (winSet.has(idx)) classes.push("is-winning");
      const isLastDrop = lastRow === row && lastCol === col;
      if (isLastDrop && showSettledMarker) {
        classes.push("is-last");
        if (state.optimisticSession && state.movePending) {
          classes.push("is-human-preview");
        } else if (lastMoveSource === "model") {
          classes.push("is-bot-move");
        } else if (lastMoveSource === "human") {
          classes.push("is-human-preview");
        }
      }
      const legal = legalCols.has(col);

      cells.push(
        `<button type="button" class="${classes.join(" ")}" data-action="${col}" data-c4-row="${row}" data-c4-col="${col}" ${legal && canInteract() ? "" : "disabled"} aria-label="${C4_COLUMN_NAMES[col]}${C4_ROWS - row}${piece === 1 ? ", red" : piece === -1 ? ", yellow" : ""}">${piece === 1 ? '<span class="c4-disc is-red"></span>' : piece === -1 ? '<span class="c4-disc is-yellow"></span>' : ""}</button>`,
      );
    }
  }

  for (let col = 0; col < C4_COLUMNS; col++) {
    cells.push(`<div class="axis-label c4-label">${C4_COLUMN_NAMES[col]}</div>`);
  }

  refs.boardHtml.innerHTML = `
    <div class="c4-frame">
      <div class="c4-grid" role="grid" aria-label="Connect 4 board">${cells.join("")}</div>
    </div>
  `;
}

function renderTicTacToeBoard(session: SessionPayload | null): void {
  const boardState = isTicTacToeState(session?.position.state)
    ? session.position.state
    : buildInitialTicTacToeState();
  const winSet = new Set(boardState.winning_cells);
  const legalMap = canInteract()
    ? new Map(session?.legal_actions.map((a) => [a.action, a]) ?? [])
    : new Map<number, { action: number; label: string }>();

  refs.scoreStrip.innerHTML = "";
  refs.boardHtml.hidden = false;

  const isPreview = Boolean(state.optimisticSession && state.movePending);
  const cells: string[] = [];
  for (let row = 0; row < TTT_SIZE; row++) {
    for (let col = 0; col < TTT_SIZE; col++) {
      const action = row * TTT_SIZE + col;
      const piece = boardState.board[row]?.[col] ?? 0;
      const legal = legalMap.has(action);
      const classes = ["ttt-cell"];
      if (winSet.has(action)) classes.push("is-winning");
      if (boardState.last_action === action) classes.push("is-last");
      if (isPreview && boardState.last_action === action) classes.push("is-human-preview");
      if (legal) classes.push("is-legal");

      const content =
        piece === 1
          ? '<span class="ttt-mark is-x">X</span>'
          : piece === -1
            ? '<span class="ttt-mark is-o">O</span>'
            : legal
              ? '<span class="move-dot"></span>'
              : "";

      cells.push(
        `<button type="button" class="${classes.join(" ")}" data-action="${action}" ${legal ? "" : "disabled"} aria-label="${TTT_FILES[col]}${row + 1}${piece === 1 ? ", X" : piece === -1 ? ", O" : ""}">${content}</button>`,
      );
    }
  }

  refs.boardHtml.innerHTML = `
    <div class="ttt-frame">
      <div class="ttt-grid" role="grid" aria-label="Tic-Tac-Toe board">${cells.join("")}</div>
    </div>
  `;
}

function renderGoBoard(session: SessionPayload | null): void {
  const boardState = isGoState(session?.position.state)
    ? session.position.state
    : buildInitialGoState();
  const legalMap = canInteract()
    ? new Map(session?.legal_actions.map((a) => [a.action, a]) ?? [])
    : new Map<number, { action: number; label: string }>();

  const passAction = canInteract()
    ? session?.legal_actions.find((a) => a.action === GO_PASS_ACTION) ?? null
    : null;

  const bCount = countPieces(boardState.board, 1);
  const wCount = countPieces(boardState.board, -1);
  refs.scoreStrip.innerHTML = `
    <span class="score-pill is-dark">Black ${bCount} +${boardState.captured_by_black}cap</span>
    <span class="score-pill is-light">White ${wCount} +${boardState.captured_by_white}cap</span>
  `;
  refs.boardHtml.hidden = false;

  if (passAction) {
    refs.passButton.hidden = false;
    refs.passButton.dataset.action = String(passAction.action);
  }

  const lastSquare =
    boardState.last_action !== null && boardState.last_action !== GO_PASS_ACTION
      ? boardState.last_action
      : null;
  const isPreview = Boolean(state.optimisticSession && state.movePending);

  const cells: string[] = ['<div class="axis-corner" aria-hidden="true"></div>'];
  for (const label of GO_LABELS) {
    cells.push(`<div class="axis-label">${label}</div>`);
  }

  for (let row = 0; row < GO_SIZE; row++) {
    cells.push(`<div class="axis-label">${GO_SIZE - row}</div>`);
    for (let col = 0; col < GO_SIZE; col++) {
      const square = row * GO_SIZE + col;
      const piece = boardState.board[row]?.[col] ?? 0;
      const legal = legalMap.has(square);
      const classes = ["go-cell"];
      if (legal) classes.push("is-legal");
      if (lastSquare === square) classes.push("is-last");
      if (isPreview && lastSquare === square) classes.push("is-human-preview");
      if (boardState.ko_square === square) classes.push("is-ko");

      // 9x9 star points (hoshi): (2,2), (2,6), (4,4), (6,2), (6,6).
      const isHoshi =
        (row === 2 && (col === 2 || col === 6)) ||
        (row === 4 && col === 4) ||
        (row === 6 && (col === 2 || col === 6));
      if (isHoshi && piece === 0) classes.push("is-hoshi");

      const content =
        piece === 1
          ? '<span class="go-stone is-black"></span>'
          : piece === -1
            ? '<span class="go-stone is-white"></span>'
            : legal
              ? '<span class="move-dot"></span>'
              : "";

      const label = `${GO_LABELS[col]}${GO_SIZE - row}`;
      const ariaSuffix =
        piece === 1 ? ", black" : piece === -1 ? ", white" : legal ? ", legal move" : "";

      cells.push(
        `<button type="button" class="${classes.join(" ")}" data-action="${square}" ${legal ? "" : "disabled"} aria-label="${label}${ariaSuffix}">${content}</button>`,
      );
    }
  }

  refs.boardHtml.innerHTML = `
    <div class="go-frame">
      <div class="go-grid" role="grid" aria-label="Go 9x9 board">${cells.join("")}</div>
    </div>
  `;
}

function renderControls(): void {
  const game = selectedGameRecord();
  const playerNames = game?.game_metadata.player_names ?? ["black", "white"];
  const canPlay = Boolean(game?.available && state.selectedBotId);
  const hasActiveSession = Boolean(state.session || state.optimisticSession);
  const controlsLocked = Boolean(
    state.startingMatch || state.resettingMatch || state.movePending || state.isAnimating,
  );

  refs.currentGame.textContent = game?.title ?? "Play";
  renderBotPicker(game, canPlay, controlsLocked);
  refs.sidePicker.innerHTML = playerNames
    .map(
      (name) => `
        <button
          type="button"
          class="side-button ${state.selectedSide === name ? "is-active" : ""}"
          data-side="${escapeHtml(name)}"
          ${canPlay && !controlsLocked ? "" : "disabled"}
        >
          ${escapeHtml(name)}
        </button>
      `,
    )
    .join("");

  refs.startButton.textContent = state.startingMatch
    ? "Starting…"
    : state.movePending
      ? state.humanMovePreviewing
        ? "Move played"
        : "Bot thinking"
      : state.session
      ? "New game"
      : "Play";
  refs.startButton.classList.toggle("is-busy", state.startingMatch || state.movePending);
  refs.startButton.disabled = !canPlay || controlsLocked;

  refs.resetButton.textContent = state.resettingMatch ? "Resetting…" : "Reset";
  refs.resetButton.hidden = !hasActiveSession && !state.resettingMatch;
  refs.resetButton.disabled = !canPlay || !state.session || controlsLocked;

  refs.statusCard.innerHTML = renderStatusCard();
  refs.statusCard.classList.toggle(
    "is-thinking",
    isBotThinkingVisible(visualSession()),
  );
}

function renderBotPicker(game: GameRecord | null, canPlay: boolean, controlsLocked: boolean): void {
  refs.botBadge.innerHTML = "";
  if (!game || !canPlay) {
    refs.botBadge.textContent = "No bot";
    refs.botBadge.classList.remove("is-clickable", "is-open", "is-disabled");
    refs.botBadge.removeAttribute("aria-disabled");
    refs.botBadge.onclick = null;
    return;
  }
  const selected = game.bots.find((b) => b.bot_id === state.selectedBotId) ?? game.bots[0];
  const label = selected?.label ?? "House bot";
  const multipleBots = game.bots.length > 1;
  const canOpenPicker = multipleBots && !controlsLocked;
  if (controlsLocked) {
    state.showBotPicker = false;
  }
  refs.botBadge.classList.toggle("is-clickable", canOpenPicker);
  refs.botBadge.classList.toggle("is-open", state.showBotPicker && canOpenPicker);
  refs.botBadge.classList.toggle("is-disabled", multipleBots && controlsLocked);
  refs.botBadge.setAttribute("aria-disabled", String(controlsLocked));
  if (canOpenPicker) {
    refs.botBadge.setAttribute("role", "button");
    refs.botBadge.setAttribute("tabindex", "0");
    refs.botBadge.setAttribute("aria-haspopup", "listbox");
    refs.botBadge.setAttribute("aria-expanded", String(state.showBotPicker));
  } else {
    refs.botBadge.removeAttribute("role");
    refs.botBadge.removeAttribute("tabindex");
    refs.botBadge.removeAttribute("aria-haspopup");
    refs.botBadge.removeAttribute("aria-expanded");
  }

  const chevron = multipleBots ? '<span class="bot-chevron">\u25BE</span>' : "";
  refs.botBadge.innerHTML = `
    <span class="bot-label" title="${escapeHtml(label)}">${escapeHtml(truncate(label, 28))}</span>
    ${chevron}
  `;

  if (state.showBotPicker && canOpenPicker) {
    const menu = document.createElement("div");
    menu.className = "bot-menu";
    menu.setAttribute("role", "listbox");
    menu.innerHTML = game.bots
      .map(
        (b) => `
          <button type="button" role="option" aria-selected="${b.bot_id === state.selectedBotId}" class="bot-option ${b.bot_id === state.selectedBotId ? "is-active" : ""}" data-bot-id="${escapeHtml(b.bot_id)}">
            <span class="bot-option-label">${escapeHtml(b.label)}</span>
            <span class="bot-option-caption">${escapeHtml(b.caption ?? "")}</span>
          </button>
        `,
      )
      .join("");
    refs.botBadge.appendChild(menu);
    menu.addEventListener("click", (event) => {
      const button = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-bot-id]");
      const botId = button?.dataset.botId;
      if (botId && botId !== state.selectedBotId) {
        state.selectedBotId = botId;
        state.session = null;
        state.optimisticSession = null;
        state.gyreControl = null;
        state.twinFlamesControl = null;
        state.showBotPicker = false;
        render();
        return;
      }
      state.showBotPicker = false;
      render();
    });
    // Focus first option on open for keyboard flow.
    const firstOption =
      menu.querySelector<HTMLButtonElement>(".bot-option.is-active") ??
      menu.querySelector<HTMLButtonElement>(".bot-option");
    firstOption?.focus();
  }

  if (canOpenPicker) {
    refs.botBadge.onclick = (e) => {
      const target = e.target as HTMLElement;
      if (target.closest(".bot-menu")) return;
      state.showBotPicker = !state.showBotPicker;
      render();
    };
  } else {
    refs.botBadge.onclick = null;
  }
}

function truncate(s: string, n: number): string {
  return s.length > n ? s.slice(0, n - 1) + "\u2026" : s;
}

function renderStatusCard(): string {
  const game = selectedGameRecord();
  if (!game) {
    return `<div class="status-headline">Select a game</div>`;
  }

  if (!game.available) {
    return `
      <div class="status-headline">Unavailable</div>
      <div class="status-row"><span>Side</span><strong>${escapeHtml(game.game_metadata.default_human_side)}</strong></div>
    `;
  }

  const session = visualSession();
  if (!session) {
    const botLabel = selectedBotLabel(game);
    return `
      <div class="status-headline">Ready</div>
      <div class="status-row"><span>You</span><strong>${escapeHtml(state.selectedSide ?? game.game_metadata.default_human_side)}</strong></div>
      <div class="status-row"><span>Bot</span><strong title="${escapeHtml(botLabel)}">${escapeHtml(truncate(botLabel, 18))}</strong></div>
    `;
  }

  const lastMove = session?.last_move?.action_label ?? "—";
  const botLabel = selectedBotLabel(game);
  const isThinking = isBotThinkingVisible(session);
  return `
    <div class="status-headline ${isThinking ? "is-thinking" : ""}">${escapeHtml(renderStageStatus(game))}</div>
    ${
      isThinking
        ? '<div class="thinking-meter" aria-hidden="true"><span></span></div>'
        : ""
    }
    <div class="status-row"><span>You</span><strong>${escapeHtml(state.selectedSide ?? game.game_metadata.default_human_side)}</strong></div>
    <div class="status-row"><span>Bot</span><strong title="${escapeHtml(botLabel)}">${escapeHtml(truncate(botLabel, 18))}</strong></div>
    <div class="status-row"><span>Last</span><strong>${escapeHtml(lastMove)}</strong></div>
    <div class="status-row"><span>Moves</span><strong>${escapeHtml(String(session?.move_count ?? 0))}</strong></div>
  `;
}

function selectedBotLabel(game: GameRecord | null): string {
  const selected = game?.bots.find((bot) => bot.bot_id === state.selectedBotId);
  return selected?.label ?? game?.featured_bot?.label ?? state.session?.checkpoint?.label ?? "House bot";
}

function renderErrors(): void {
  if (!state.error) {
    refs.errorBox.hidden = true;
    refs.errorText.textContent = "";
    return;
  }
  refs.errorBox.hidden = false;
  refs.errorText.textContent = state.error;
}

function renderStageStatus(game: GameRecord): string {
  const session = visualSession();
  if (!game.available) {
    return "Unavailable";
  }
  if (state.startingMatch) {
    return "Starting";
  }
  if (state.resettingMatch) {
    return "Resetting";
  }
  if (state.movePending && state.humanMovePreviewing) {
    return "Move played";
  }
  if (state.movePending) {
    return "Thinking";
  }
  if (!session) {
    return "Ready";
  }
  switch (session.status) {
    case "human_turn":
      return "Your turn";
    case "model_turn":
      return "Thinking";
    case "player_0_win":
    case "player_1_win":
      return `${session.game_metadata.player_names[session.winner ?? 0]} wins`;
    case "draw":
      return "Draw";
    case "truncated":
      return "Stopped";
    default:
      return "Ready";
  }
}

function renderTurnPillVariant(): string {
  const session = visualSession();
  if (isBotThinkingVisible(session)) {
    return "is-thinking";
  }
  if (
    session?.status === "player_0_win" ||
    session?.status === "player_1_win" ||
    session?.status === "draw"
  ) {
    return "is-finished";
  }
  return "";
}

function resolveRendererName(game: GameRecord, session: SessionPayload | null): string {
  const rawValue =
    session?.game_metadata.replay_renderer ?? game.game_metadata.replay_renderer ?? game.game;
  return String(rawValue || game.game).trim().toLowerCase();
}

function renderStageCaption(): string {
  const session = visualSession();
  if (state.startingMatch || state.resettingMatch) {
    return "";
  }
  if (state.movePending) {
    if (state.humanMovePreviewing) {
      const move = session?.last_move?.action_label;
      return move ? `You played ${move}.` : "Move played.";
    }
    return "Bot thinking…";
  }
  if (!session) {
    return "";
  }
  if (session.game === "checkers" && session.status === "human_turn") {
    const moveGroups = buildCheckersMoveGroups(session.legal_actions);
    const activeOrigin = resolveSelectedCheckersOrigin(moveGroups);
    if (activeOrigin !== null) {
      return `Choose destination from ${checkersSquareName(activeOrigin)}.`;
    }
    if (session.last_move?.source === "model") {
      return `Bot played ${session.last_move.action_label}.`;
    }
    return "Pick a piece.";
  }
  if (!session.last_move) {
    return `${session.current_side} to move.`;
  }
  return session.last_move.source === "model"
    ? `Bot played ${session.last_move.action_label}.`
    : `You played ${session.last_move.action_label}.`;
}

function buildLegalMoveMap(
  legalActions: Array<{ action: number; label: string }>,
): Map<number, { action: number; label: string }> {
  const moveMap = new Map<number, { action: number; label: string }>();
  for (const action of legalActions) {
    const square = squareFromMoveLabel(action.label);
    if (square !== null) {
      moveMap.set(square, action);
    }
  }
  return moveMap;
}

function renderCellContent(piece: number, interactive: boolean): string {
  if (piece === BLACK) {
    return '<span class="disc disc-black"></span>';
  }
  if (piece === WHITE) {
    return '<span class="disc disc-white"></span>';
  }
  if (interactive) {
    return '<span class="move-dot"></span>';
  }
  return "";
}

async function handleCheckersSquareClick(square: number): Promise<void> {
  const session = visualSession();
  if (!session || session.game !== "checkers" || !canInteract()) {
    return;
  }
  // Drag ended here — skip click if we just dropped.
  if (dragState) return;

  const moveGroups = buildCheckersMoveGroups(session.legal_actions);
  const activeOrigin = resolveSelectedCheckersOrigin(moveGroups);
  const movesFromSquare = moveGroups.byFrom.get(square) ?? [];

  // No origin selected yet: first click ALWAYS just picks the piece,
  // even if it has a single legal move (requires explicit destination click).
  if (activeOrigin === null) {
    if (movesFromSquare.length > 0) {
      state.selectedCheckersOrigin = square;
      renderBoard();
    }
    return;
  }

  // Click on the already-selected origin: deselect.
  if (square === activeOrigin) {
    state.selectedCheckersOrigin = null;
    renderBoard();
    return;
  }

  // Click on a valid destination from the selected origin: commit.
  const chosenMove = moveGroups.destinationActions.get(`${activeOrigin}:${square}`) ?? null;
  if (chosenMove) {
    await applyMove(chosenMove.action);
    return;
  }

  // Click on a DIFFERENT selectable source: switch selection.
  if (movesFromSquare.length > 0) {
    state.selectedCheckersOrigin = square;
    renderBoard();
  }
}

function buildCheckersMoveGroups(
  legalActions: Array<{ action: number; label: string }>,
): CheckersMoveGroups {
  const byFrom = new Map<number, CheckersMoveOption[]>();
  const destinationActions = new Map<string, CheckersMoveOption>();

  for (const entry of legalActions) {
    const decoded = decodeCheckersAction(entry.action);
    if (!decoded) {
      continue;
    }
    const move: CheckersMoveOption = {
      action: entry.action,
      label: entry.label,
      fromSquare: decoded.fromSquare,
      toSquare: decoded.toSquare,
      jumpedSquare: decoded.jumpedSquare,
    };
    const existing = byFrom.get(move.fromSquare) ?? [];
    existing.push(move);
    byFrom.set(move.fromSquare, existing);
    destinationActions.set(`${move.fromSquare}:${move.toSquare}`, move);
  }

  return { byFrom, destinationActions };
}

function resolveSelectedCheckersOrigin(moveGroups: CheckersMoveGroups): number | null {
  if (
    state.selectedCheckersOrigin !== null &&
    moveGroups.byFrom.has(state.selectedCheckersOrigin)
  ) {
    return state.selectedCheckersOrigin;
  }
  return null;
}

function buildCheckersBoardMarkup(
  boardState: CheckersState,
  moveGroups: CheckersMoveGroups,
  activeOrigin: number | null,
  lastMove:
    | {
        fromSquare: number;
        toSquare: number;
        jumpedSquare: number | null;
      }
    | null,
  captureGhosts: Map<number, number> = new Map(),
): string {
  const pendingSquares = new Set(boardState.pending_captures);
  const sourceSquares = new Set(moveGroups.byFrom.keys());
  const destinationSquares = new Set(
    activeOrigin === null
      ? []
      : (moveGroups.byFrom.get(activeOrigin) ?? []).map((move) => move.toSquare),
  );
  const cells: string[] = ['<div class="axis-corner" aria-hidden="true"></div>'];

  for (const file of CHECKERS_FILES) {
    cells.push(`<div class="axis-label">${escapeHtml(file)}</div>`);
  }

  for (let row = 0; row < CHECKERS_BOARD_SIZE; row += 1) {
    cells.push(`<div class="axis-label">${CHECKERS_BOARD_SIZE - row}</div>`);

    for (let column = 0; column < CHECKERS_BOARD_SIZE; column += 1) {
      const square = checkersSquareAt(row, column);
      if (square === null) {
        cells.push('<div class="checkers-cell is-light" aria-hidden="true"></div>');
        continue;
      }

      const piece = boardState.board[square] ?? EMPTY;
      const isSource = sourceSquares.has(square);
      const isDestination = destinationSquares.has(square);
      const isSelected = activeOrigin === square;
      const isForced = boardState.forced_piece === square;
      const isPending = pendingSquares.has(square);
      const interactive = canInteract() && (isSource || isDestination || isSelected);
      const classes = ["checkers-cell", "is-dark"];

      if (isSource) {
        classes.push("is-source");
      }
      if (isDestination) {
        classes.push("is-destination");
      }
      if (isSelected) {
        classes.push("is-selected");
      }
      if (isForced) {
        classes.push("is-forced");
      }
      if (isPending) {
        classes.push("is-pending");
      }
      if (lastMove?.fromSquare === square) {
        classes.push("is-last-from");
      }
      if (lastMove?.toSquare === square) {
        classes.push("is-last-to");
      }
      if (lastMove?.jumpedSquare === square) {
        classes.push("is-last-capture");
      }

      const ariaLabel = buildCheckersAriaLabel(square, piece, {
        isSource,
        isDestination,
        isForced,
        isPending,
      });

      const ghostPiece = captureGhosts.get(square) ?? 0;
      const ghostHtml =
        ghostPiece !== 0 && piece === EMPTY
          ? `<span class="capture-ghost" data-capture-ghost="${square}">${renderCheckersPiece(ghostPiece, false)}</span>`
          : "";

      cells.push(`
        <button
          type="button"
          class="${classes.join(" ")}"
          data-checkers-square="${square}"
          aria-label="${escapeHtml(ariaLabel)}"
          ${interactive ? "" : "disabled"}
        >
          ${
            piece === EMPTY && isDestination
              ? '<span class="move-dot checkers-target"></span>'
              : renderCheckersPiece(piece, isPending)
          }
          ${ghostHtml}
        </button>
      `);
    }
  }

  return `
    <div class="checkers-frame">
      <div class="checkers-grid" role="grid" aria-label="Checkers board">
        ${cells.join("")}
      </div>
    </div>
  `;
}

function buildCheckersAriaLabel(
  square: number,
  piece: number,
  options: {
    isSource: boolean;
    isDestination: boolean;
    isForced: boolean;
    isPending: boolean;
  },
): string {
  const descriptors = [checkersSquareName(square)];

  if (piece === BLACK) {
    descriptors.push("black piece");
  } else if (piece === WHITE) {
    descriptors.push("white piece");
  } else if (piece === CHECKERS_BLACK_KING) {
    descriptors.push("black king");
  } else if (piece === CHECKERS_WHITE_KING) {
    descriptors.push("white king");
  } else {
    descriptors.push("empty square");
  }

  if (options.isSource) {
    descriptors.push("selectable");
  }
  if (options.isDestination) {
    descriptors.push("destination");
  }
  if (options.isForced) {
    descriptors.push("forced capture");
  }
  if (options.isPending) {
    descriptors.push("captured piece pending removal");
  }

  return descriptors.join(", ");
}

function renderCheckersPiece(piece: number, isPending: boolean): string {
  if (piece === EMPTY) {
    return "";
  }

  const classes = [
    "checker-piece",
    piece > 0 ? "is-black" : "is-white",
    isPending ? "is-pending" : "",
    Math.abs(piece) === CHECKERS_BLACK_KING ? "is-king" : "",
  ].filter(Boolean);

  return `
    <span class="${classes.join(" ")}">
      ${Math.abs(piece) === CHECKERS_BLACK_KING ? '<span class="checker-crown" aria-label="king">\u2654</span>' : ""}
    </span>
  `;
}

function initialBoardStateForGame(game: string): Connect4State | CheckersState | null {
  if (game === "connect4") {
    return buildInitialConnect4State();
  }
  if (game === "checkers") {
    return buildInitialCheckersState();
  }
  return null;
}

function planBoardAnimation(
  session: SessionPayload,
  previousState: Connect4State | CheckersState | null,
  sourceFilter?: string,
): (() => Promise<void>) | null {
  if (!previousState) {
    return null;
  }

  if (session.game === "connect4") {
    const steps = buildConnect4AnimationSteps(
      session,
      previousState as Connect4State,
      sourceFilter,
    );
    return steps.length ? async () => playConnect4Animation(steps) : null;
  }

  if (session.game === "checkers") {
    const steps = buildCheckersAnimationSteps(
      session,
      previousState as CheckersState,
      sourceFilter,
    );
    return steps.length ? async () => playCheckersAnimation(steps) : null;
  }

  return null;
}

function clearBoardAnimations(shouldRender: boolean): void {
  boardAnimationToken += 1;
  connect4BoardOverride = null;
  checkersBoardOverride = null;
  checkersAnimatedLastMove = null;
  state.isAnimating = false;
  if (shouldRender) {
    render();
  }
}

function beginBoardAnimation(): number {
  boardAnimationToken += 1;
  connect4BoardOverride = null;
  checkersBoardOverride = null;
  checkersAnimatedLastMove = null;
  state.isAnimating = true;
  return boardAnimationToken;
}

function finishBoardAnimation(token: number): void {
  if (token !== boardAnimationToken) {
    return;
  }
  connect4BoardOverride = null;
  checkersBoardOverride = null;
  checkersAnimatedLastMove = null;
  state.isAnimating = false;
  render();
}

function resolveTurnMoves(session: SessionPayload, sourceFilter?: string): SessionMove[] {
  const moves = session.turn_moves?.length ? session.turn_moves : session.last_move ? [session.last_move] : [];
  if (!sourceFilter) {
    return moves;
  }
  return moves.filter((move) => move.source === sourceFilter);
}

function buildConnect4AnimationSteps(
  session: SessionPayload,
  previousState: Connect4State,
  sourceFilter?: string,
): Connect4AnimationStep[] {
  const steps: Connect4AnimationStep[] = [];
  let cursor = cloneConnect4State(previousState);

  for (const move of resolveTurnMoves(session, sourceFilter)) {
    const step = applyConnect4AnimationMove(cursor, move);
    if (!step) {
      continue;
    }
    steps.push(step);
    cursor = cloneConnect4State(step.afterState);
  }

  return steps;
}

function applyConnect4AnimationMove(
  statePayload: Connect4State,
  move: SessionMove,
): Connect4AnimationStep | null {
  const column = move.action;
  if (!Number.isInteger(column) || column < 0 || column >= C4_COLUMNS) {
    return null;
  }

  let row: number | null = null;
  for (let candidate = C4_ROWS - 1; candidate >= 0; candidate -= 1) {
    if ((statePayload.board[candidate]?.[column] ?? EMPTY) === EMPTY) {
      row = candidate;
      break;
    }
  }
  if (row === null) {
    return null;
  }

  const piece = pieceForPlayer(move.player);
  const beforeState = cloneConnect4State(statePayload);
  const afterState = cloneConnect4State(statePayload);
  afterState.board[row][column] = piece;
  afterState.column_heights[column] = (afterState.column_heights[column] ?? 0) + 1;
  afterState.last_action = column;
  afterState.current_player = 1 - move.player;
  afterState.ply_count = statePayload.ply_count + 1;
  afterState.winner = null;
  afterState.winning_cells = [];

  return { beforeState, afterState, column, row, piece, source: move.source };
}

function buildCheckersAnimationSteps(
  session: SessionPayload,
  previousState: CheckersState,
  sourceFilter?: string,
): CheckersAnimationStep[] {
  const steps: CheckersAnimationStep[] = [];
  let cursor = cloneCheckersState(previousState);

  for (const move of resolveTurnMoves(session, sourceFilter)) {
    const step = applyCheckersAnimationMove(cursor, move);
    if (!step) {
      continue;
    }
    steps.push(step);
    cursor = cloneCheckersState(step.afterState);
  }

  return steps;
}

function applyCheckersAnimationMove(
  statePayload: CheckersState,
  move: SessionMove,
): CheckersAnimationStep | null {
  const decoded = decodeCheckersAction(move.action);
  if (!decoded) {
    return null;
  }

  const hops = expandCheckersHops(decoded);
  const beforeState = cloneCheckersState(statePayload);
  const board = [...statePayload.board];
  const piece = board[decoded.fromSquare] ?? EMPTY;
  if (piece === EMPTY) {
    return null;
  }

  board[decoded.fromSquare] = EMPTY;
  for (const hop of hops) {
    if (hop.jumpedSquare !== null) {
      board[hop.jumpedSquare] = EMPTY;
    }
  }

  const finalSquare = hops[hops.length - 1]?.toSquare ?? decoded.toSquare;
  board[finalSquare] = maybePromoteCheckersPiece(piece, finalSquare);

  const wasCapture = hops.some((hop) => hop.jumpedSquare !== null);
  const afterState: CheckersState = {
    board,
    current_player: 1 - statePayload.current_player,
    forced_piece: null,
    pending_captures: [],
    ply_count: statePayload.ply_count + 1,
    no_progress_count: wasCapture ? 0 : statePayload.no_progress_count + 1,
  };

  return {
    beforeState,
    afterState,
    move: hops[hops.length - 1] ?? decoded,
    hops,
    piece,
  };
}

function expandCheckersHops(slide: CheckersSlide): CheckersSlide[] {
  const from = CHECKERS_PLAYABLE_COORDS[slide.fromSquare];
  const to = CHECKERS_PLAYABLE_COORDS[slide.toSquare];
  if (!from || !to) return [slide];
  const rowDistance = Math.abs(to.row - from.row);
  const colDistance = Math.abs(to.column - from.column);
  if (rowDistance <= 2 && colDistance <= 2) {
    return [slide];
  }
  // Multi-square diagonal — produce intermediate distance-2 hops.
  const rowStep = Math.sign(to.row - from.row) * 2;
  const colStep = Math.sign(to.column - from.column) * 2;
  const hops: CheckersSlide[] = [];
  let curRow = from.row;
  let curCol = from.column;
  while (curRow !== to.row && curCol !== to.column) {
    const nextRow = curRow + rowStep;
    const nextCol = curCol + colStep;
    const fromSq = checkersSquareAt(curRow, curCol);
    const toSq = checkersSquareAt(nextRow, nextCol);
    const jumpedRow = curRow + rowStep / 2;
    const jumpedCol = curCol + colStep / 2;
    const jumpedSq = checkersSquareAt(jumpedRow, jumpedCol);
    if (fromSq !== null && toSq !== null) {
      hops.push({ fromSquare: fromSq, toSquare: toSq, jumpedSquare: jumpedSq });
    }
    curRow = nextRow;
    curCol = nextCol;
  }
  return hops.length > 0 ? hops : [slide];
}

async function playConnect4Animation(steps: Connect4AnimationStep[]): Promise<void> {
  if (!steps.length) {
    return;
  }

  const token = beginBoardAnimation();
  let floatingPiece: HTMLElement | null = null;
  connect4BoardOverride = cloneConnect4State(steps[0].beforeState);
  render();

  try {
    for (let index = 0; index < steps.length; index += 1) {
      if (token !== boardAnimationToken) {
        return;
      }
      await nextFrame();
      floatingPiece = await animateConnect4Step(steps[index]);
      if (token !== boardAnimationToken) {
        return;
      }
      connect4BoardOverride = cloneConnect4State(steps[index].afterState);
      render();
      await nextFrame();
      floatingPiece?.remove();
      floatingPiece = null;
      if (index < steps.length - 1) {
        await waitMs(55);
      }
    }
  } finally {
    floatingPiece?.remove();
    finishBoardAnimation(token);
  }
}

async function playCheckersAnimation(steps: CheckersAnimationStep[]): Promise<void> {
  if (!steps.length) {
    return;
  }

  const token = beginBoardAnimation();
  checkersBoardOverride = cloneCheckersState(steps[0].beforeState);
  render();

  try {
    for (let index = 0; index < steps.length; index += 1) {
      if (token !== boardAnimationToken) {
        return;
      }
      await nextFrame();
      await animateCheckersStep(steps[index]);
      if (token !== boardAnimationToken) {
        return;
      }
      checkersBoardOverride = cloneCheckersState(steps[index].afterState);
      checkersAnimatedLastMove = steps[index].move;
      render();
      if (index < steps.length - 1) {
        await waitMs(90);
      }
    }
  } finally {
    finishBoardAnimation(token);
  }
}

function nextFrame(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function waitMs(durationMs: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, durationMs));
}

function cloneConnect4State(statePayload: Connect4State): Connect4State {
  return {
    ...statePayload,
    board: statePayload.board.map((row) => [...row]),
    column_heights: [...statePayload.column_heights],
    winning_cells: [...statePayload.winning_cells],
  };
}

function cloneCheckersState(statePayload: CheckersState): CheckersState {
  return {
    ...statePayload,
    board: [...statePayload.board],
    pending_captures: [...statePayload.pending_captures],
  };
}

function maybePromoteCheckersPiece(piece: number, square: number): number {
  if (piece === BLACK && CHECKERS_PLAYABLE_COORDS[square]?.row === CHECKERS_BOARD_SIZE - 1) {
    return CHECKERS_BLACK_KING;
  }
  if (piece === WHITE && CHECKERS_PLAYABLE_COORDS[square]?.row === 0) {
    return CHECKERS_WHITE_KING;
  }
  return piece;
}

async function animateConnect4Step(step: Connect4AnimationStep): Promise<HTMLElement | null> {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return null;
  }

  const targetCell = refs.boardHtml.querySelector<HTMLElement>(
    `[data-c4-row="${step.row}"][data-c4-col="${step.column}"]`,
  );
  if (!targetCell) {
    return null;
  }

  const columnTopCell =
    refs.boardHtml.querySelector<HTMLElement>(`[data-c4-row="0"][data-c4-col="${step.column}"]`) ??
    targetCell;
  const targetRect = centeredRect(targetCell.getBoundingClientRect(), 0.78);
  const topRect = centeredRect(columnTopCell.getBoundingClientRect(), 0.78);
  const startRect = {
    ...topRect,
    top: topRect.top - topRect.height * 1.35,
  };
  const colorClass = step.piece === BLACK ? "is-red" : "is-yellow";
  const sourceClass = step.source === "model" ? "is-model-drop" : "is-human-drop";
  const piece = createFloatingElement(
    `<span class="c4-disc is-floating-drop ${colorClass} ${sourceClass}"></span>`,
    startRect,
  );

  try {
    const dy = targetRect.top - startRect.top;
    const dropDuration = Math.min(360, 210 + (step.row + 1) * 22);
    await runElementAnimation(
      piece,
      [
        { transform: "translate3d(0, -6px, 0) scale(0.96)", opacity: 0.96, offset: 0 },
        {
          transform: `translate3d(0, ${dy - Math.min(7, targetRect.height * 0.1)}px, 0) scale(1)`,
          opacity: 1,
          offset: 0.88,
        },
        { transform: `translate3d(0, ${dy}px, 0) scale(1)`, opacity: 1, offset: 1 },
      ],
      {
        duration: dropDuration,
        easing: "cubic-bezier(0.22, 1, 0.36, 1)",
        fill: "forwards",
      },
    );
    return piece;
  } catch {
    piece.remove();
    return null;
  }
}

async function animateCheckersStep(step: CheckersAnimationStep): Promise<void> {
  const grid = refs.boardHtml.querySelector(".checkers-grid");
  if (!grid) {
    return;
  }

  const sourceSquare = step.hops[0]?.fromSquare ?? step.move.fromSquare;
  const sourceCell = grid.querySelector<HTMLElement>(`[data-checkers-square="${sourceSquare}"]`);
  if (!sourceCell) {
    return;
  }

  const sourcePiece = sourceCell.querySelector<HTMLElement>(".checker-piece");
  const sourceRect =
    sourcePiece?.getBoundingClientRect() ?? centeredRect(sourceCell.getBoundingClientRect(), 0.7);
  const piece = createFloatingElement(renderCheckersPiece(step.piece, false), sourceRect);
  if (sourcePiece) {
    sourcePiece.style.opacity = "0";
  }

  let currentDx = 0;
  let currentDy = 0;

  try {
    for (const hop of step.hops) {
      const targetCell = grid.querySelector<HTMLElement>(`[data-checkers-square="${hop.toSquare}"]`);
      if (!targetCell) {
        continue;
      }

      const targetRect = centeredRect(targetCell.getBoundingClientRect(), 0.7);
      const targetDx = targetRect.left - sourceRect.left;
      const targetDy = targetRect.top - sourceRect.top;
      const capturedPiece =
        hop.jumpedSquare === null
          ? null
          : grid.querySelector<HTMLElement>(
              `[data-checkers-square="${hop.jumpedSquare}"] .checker-piece`,
            );

      if (capturedPiece) {
        void runElementAnimation(
          capturedPiece,
          [
            { transform: "scale(1)", opacity: 1 },
            { transform: "scale(0.72)", opacity: 0 },
          ],
          {
            duration: 180,
            easing: "ease-out",
            fill: "forwards",
          },
        );
      }

      await runElementAnimation(
        piece,
        [
          { transform: `translate(${currentDx}px, ${currentDy}px)` },
          { transform: `translate(${targetDx}px, ${targetDy}px) scale(1.03)` },
          { transform: `translate(${targetDx}px, ${targetDy}px) scale(1)` },
        ],
        {
          duration: 220,
          easing: "cubic-bezier(0.22, 0.7, 0.3, 1)",
          fill: "forwards",
        },
      );
      currentDx = targetDx;
      currentDy = targetDy;
    }
  } finally {
    if (sourcePiece) {
      sourcePiece.style.opacity = "";
    }
    piece.remove();
  }
}

function createFloatingElement(
  markup: string,
  rect: { left: number; top: number; width: number; height: number },
): HTMLElement {
  const template = document.createElement("template");
  template.innerHTML = markup.trim();
  const element = template.content.firstElementChild;
  if (!(element instanceof HTMLElement)) {
    throw new Error("Could not build animation element.");
  }

  Object.assign(element.style, {
    position: "fixed",
    left: `${rect.left}px`,
    top: `${rect.top}px`,
    width: `${rect.width}px`,
    height: `${rect.height}px`,
    margin: "0",
    pointerEvents: "none",
    zIndex: "80",
    willChange: "transform, opacity",
  });
  document.body.appendChild(element);
  return element;
}

function centeredRect(rect: DOMRect, scale: number): { left: number; top: number; width: number; height: number } {
  const size = Math.min(rect.width, rect.height) * scale;
  return {
    left: rect.left + rect.width / 2 - size / 2,
    top: rect.top + rect.height / 2 - size / 2,
    width: size,
    height: size,
  };
}

async function runElementAnimation(
  element: HTMLElement,
  keyframes: Keyframe[],
  options: KeyframeAnimationOptions,
): Promise<void> {
  const animation = element.animate(keyframes, options);
  try {
    await animation.finished;
  } catch {
    // Ignore cancellations when a new animation cycle supersedes the old one.
  }
}

function queueBotAnimation(session: SessionPayload): void {
  clearBotAnimation(false);
  if (
    session.game !== "othello" ||
    session.last_move?.source !== "model" ||
    !isOthelloState(session.position.state)
  ) {
    return;
  }
  const moveSquare = squareFromMoveLabel(session.last_move.action_label);
  const changedSquares = [
    ...new Set(
      [moveSquare, ...session.position.state.last_flips].filter((value): value is number =>
        Number.isInteger(value),
      ),
    ),
  ];
  if (!changedSquares.length) {
    return;
  }
  state.botAnimation = { moveSquare, changedSquares };
  const token = ++botAnimationToken;
  botAnimationTimer = window.setTimeout(() => {
    if (token !== botAnimationToken) return;
    state.botAnimation = null;
    botAnimationTimer = null;
    renderBoard();
  }, 900);
}

function clearBotAnimation(shouldRender: boolean): void {
  botAnimationToken += 1;
  if (botAnimationTimer !== null) {
    window.clearTimeout(botAnimationTimer);
    botAnimationTimer = null;
  }
  state.checkersSlides = [];
  if (state.botAnimation) {
    state.botAnimation = null;
    if (shouldRender) {
      renderBoard();
    }
  }
}

function selectedGameRecord(): GameRecord | null {
  return state.games.find((game) => game.game === state.selectedGame) ?? null;
}

function resolveFeaturedBotId(game: GameRecord | null): string | null {
  return game?.featured_bot_id ?? game?.featured_bot?.bot_id ?? game?.bots[0]?.bot_id ?? null;
}

function visualSession(): SessionPayload | null {
  return state.optimisticSession ?? state.session;
}

function isBotThinkingVisible(session: SessionPayload | null = visualSession()): boolean {
  return Boolean(!state.humanMovePreviewing && (state.movePending || session?.status === "model_turn"));
}

function canInteract(): boolean {
  const session = visualSession();
  return Boolean(session && session.status === "human_turn" && !state.movePending && !state.isAnimating);
}

function handleGyreStart(target: HTMLElement): void {
  const session = visualSession();
  if (!session || !isGyreRendererSession(session) || !canInteract()) {
    return;
  }

  const mode = target.dataset.gyreStart;
  if (mode === "deploy") {
    const fixed = Number(target.dataset.gyreFixed ?? "");
    if (!Number.isInteger(fixed)) {
      return;
    }
    if (state.gyreControl?.mode === "deploy" && state.gyreControl.fixed === fixed) {
      clearGyreControl(true);
      return;
    }
    state.gyreControl = { mode: "deploy", fixed, hoverTarget: null };
    renderBoard();
    return;
  }

  if (mode === "pivot") {
    const anchor = Number(target.dataset.gyreAnchor ?? "");
    const from = Number(target.dataset.gyreFrom ?? "");
    if (!Number.isInteger(anchor) || !Number.isInteger(from)) {
      return;
    }
    if (
      state.gyreControl?.mode === "pivot" &&
      state.gyreControl.anchor === anchor &&
      state.gyreControl.from === from
    ) {
      clearGyreControl(true);
      return;
    }
    state.gyreControl = { mode: "pivot", anchor, from, hoverTarget: null };
    renderBoard();
  }
}

function isGyreRendererSession(session: SessionPayload): boolean {
  const rendererName = String(session.game_metadata?.replay_renderer ?? session.game)
    .trim()
    .toLowerCase();
  return (
    rendererName === "gyre" ||
    session.game === "gyre" ||
    session.game === "gyre_variant1" ||
    session.game === "gyre_variant2" ||
    session.game === "gyre_variant3" ||
    session.game === "gyre_variant4"
  );
}

function handleTwinFlamesFirst(target: HTMLElement): void {
  const session = visualSession();
  if (!session || !isTwinFlamesRendererSession(session) || !canInteract()) {
    return;
  }
  const square = Number(target.dataset.twinFirstSquare ?? "");
  const piece = Number(target.dataset.twinFirstPiece ?? "");
  if (!Number.isInteger(square) || (piece !== 1 && piece !== -1)) {
    return;
  }
  const current = state.twinFlamesControl?.first;
  if (current?.square === square && current.piece === piece) {
    clearTwinFlamesControl(true);
    return;
  }
  state.twinFlamesControl = { first: { square, piece } };
  renderBoard();
}

function isTwinFlamesRendererSession(session: SessionPayload): boolean {
  const rendererName = String(session.game_metadata?.replay_renderer ?? session.game)
    .trim()
    .toLowerCase();
  return rendererName === "twin_flames" || session.game === "twin_flames";
}

function updateGyreTargetPreview(target: Element): void {
  if (!state.gyreControl) {
    return;
  }
  const targetEl = target.closest<HTMLElement>("[data-gyre-target-square]");
  const square = Number(targetEl?.dataset.gyreTargetSquare ?? "");
  setGyreHoverTarget(Number.isInteger(square) ? square : null);
}

function setGyreHoverTarget(square: number | null): void {
  if (!state.gyreControl || state.gyreControl.hoverTarget === square) {
    return;
  }
  state.gyreControl = { ...state.gyreControl, hoverTarget: square };
  renderBoard();
}

function clearGyreControl(shouldRender: boolean): void {
  if (!state.gyreControl) {
    return;
  }
  state.gyreControl = null;
  if (shouldRender) {
    renderBoard();
  }
}

function clearTwinFlamesControl(shouldRender: boolean): void {
  if (!state.twinFlamesControl) {
    return;
  }
  state.twinFlamesControl = null;
  if (shouldRender) {
    renderBoard();
  }
}

function hasUnfinishedSession(): boolean {
  const session = state.session;
  if (!session) return false;
  const status = session.status;
  return (
    status !== "player_0_win" &&
    status !== "player_1_win" &&
    status !== "draw" &&
    status !== "truncated"
  );
}

function summarizeOthelloBoard(board: number[][]): { black: number; white: number } {
  let black = 0;
  let white = 0;
  for (const row of board) {
    for (const piece of row) {
      if (piece === BLACK) {
        black += 1;
      } else if (piece === WHITE) {
        white += 1;
      }
    }
  }
  return { black, white };
}

function summarizeCheckersBoard(
  board: number[],
  pendingSquares: Set<number>,
): { black: number; white: number } {
  let black = 0;
  let white = 0;

  board.forEach((piece, square) => {
    if (pendingSquares.has(square)) {
      return;
    }
    if (piece > 0) {
      black += 1;
    } else if (piece < 0) {
      white += 1;
    }
  });

  return { black, white };
}

function buildInitialOthelloState(): OthelloState {
  const board = Array.from({ length: 8 }, () => Array.from({ length: 8 }, () => EMPTY));
  board[3][3] = WHITE;
  board[3][4] = BLACK;
  board[4][3] = BLACK;
  board[4][4] = WHITE;
  return {
    board,
    current_player: 0,
    consecutive_passes: 0,
    last_action: null,
    last_flips: [],
    ply_count: 0,
  };
}

function buildInitialCheckersState(): CheckersState {
  const board = Array.from({ length: CHECKERS_PLAYABLE_SQUARES }, () => EMPTY);
  CHECKERS_PLAYABLE_COORDS.forEach(({ row }, square) => {
    if (row <= 2) {
      board[square] = BLACK;
    } else if (row >= 5) {
      board[square] = WHITE;
    }
  });
  return {
    board,
    current_player: 0,
    forced_piece: null,
    pending_captures: [],
    ply_count: 0,
    no_progress_count: 0,
  };
}

function applyOthelloAction(statePayload: OthelloState, action: number): OthelloState {
  if (action === PASS_ACTION) {
    return {
      ...statePayload,
      current_player: 1 - statePayload.current_player,
      consecutive_passes: statePayload.consecutive_passes + 1,
      last_action: PASS_ACTION,
      last_flips: [],
      ply_count: statePayload.ply_count + 1,
    };
  }

  const flips = resolveOthelloFlips(statePayload.board, statePayload.current_player, action);
  const piece = pieceForPlayer(statePayload.current_player);
  const nextBoard = statePayload.board.map((row) => [...row]);
  const row = Math.floor(action / 8);
  const column = action % 8;
  nextBoard[row][column] = piece;

  for (const square of flips) {
    nextBoard[Math.floor(square / 8)][square % 8] = piece;
  }

  return {
    board: nextBoard,
    current_player: 1 - statePayload.current_player,
    consecutive_passes: 0,
    last_action: action,
    last_flips: flips,
    ply_count: statePayload.ply_count + 1,
  };
}

function resolveOthelloFlips(
  board: number[][],
  currentPlayer: number,
  action: number,
): number[] {
  const row = Math.floor(action / 8);
  const column = action % 8;
  if (!isOnBoard(row, column) || board[row][column] !== EMPTY) {
    return [];
  }

  const ownPiece = pieceForPlayer(currentPlayer);
  const opponentPiece = -ownPiece;
  const flips: number[] = [];

  for (const [rowDelta, columnDelta] of DIRECTIONS) {
    const line: number[] = [];
    let scanRow = row + rowDelta;
    let scanColumn = column + columnDelta;

    while (isOnBoard(scanRow, scanColumn)) {
      const piece = board[scanRow][scanColumn];
      if (piece === opponentPiece) {
        line.push(scanRow * 8 + scanColumn);
      } else if (piece === ownPiece) {
        if (line.length) {
          flips.push(...line);
        }
        break;
      } else {
        break;
      }
      scanRow += rowDelta;
      scanColumn += columnDelta;
    }
  }

  return flips;
}

function pieceForPlayer(player: number): number {
  return player === 0 ? BLACK : WHITE;
}

function isOnBoard(row: number, column: number): boolean {
  return row >= 0 && row < 8 && column >= 0 && column < 8;
}

function squareFromMoveLabel(label: string): number | null {
  const match = label.trim().toUpperCase().match(/^([A-H])([1-8])$/);
  if (!match) {
    return null;
  }
  const column = match[1].charCodeAt(0) - "A".charCodeAt(0);
  const row = Number(match[2]) - 1;
  return row * 8 + column;
}

function actionToLabel(action: number): string {
  if (action === PASS_ACTION) {
    return "pass";
  }
  const row = Math.floor(action / 8);
  const column = action % 8;
  return `${FILES[column]}${row + 1}`;
}

function applyTicTacToeAction(statePayload: TicTacToeState, action: number): TicTacToeState | null {
  const row = Math.floor(action / TTT_SIZE);
  const column = action % TTT_SIZE;
  if (row < 0 || row >= TTT_SIZE || column < 0 || column >= TTT_SIZE) {
    return null;
  }
  if (statePayload.board[row]?.[column] !== EMPTY) {
    return null;
  }

  const nextBoard = statePayload.board.map((boardRow) => [...boardRow]);
  nextBoard[row][column] = pieceForPlayer(statePayload.current_player);
  const result = resolveTicTacToeWinner(nextBoard);
  return {
    board: nextBoard,
    current_player: 1 - statePayload.current_player,
    winner: result.winner,
    winning_cells: result.winningCells,
    last_action: action,
    ply_count: statePayload.ply_count + 1,
  };
}

function resolveTicTacToeWinner(board: number[][]): { winner: number | null; winningCells: number[] } {
  const lines = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
  ];

  for (const line of lines) {
    const pieces = line.map((square) => board[Math.floor(square / TTT_SIZE)]?.[square % TTT_SIZE] ?? EMPTY);
    if (pieces[0] !== EMPTY && pieces.every((piece) => piece === pieces[0])) {
      return { winner: pieces[0] === BLACK ? 0 : 1, winningCells: line };
    }
  }

  return { winner: null, winningCells: [] };
}

function applyGoAction(statePayload: GoState, action: number): GoState | null {
  if (action === GO_PASS_ACTION) {
    return {
      ...statePayload,
      board: statePayload.board.map((row) => [...row]),
      current_player: 1 - statePayload.current_player,
      ko_square: null,
      consecutive_passes: statePayload.consecutive_passes + 1,
      ply_count: statePayload.ply_count + 1,
      last_action: GO_PASS_ACTION,
    };
  }

  const row = Math.floor(action / GO_SIZE);
  const column = action % GO_SIZE;
  if (!isOnGoBoard(row, column) || statePayload.board[row]?.[column] !== EMPTY) {
    return null;
  }

  const nextBoard = statePayload.board.map((boardRow) => [...boardRow]);
  const piece = pieceForPlayer(statePayload.current_player);
  const opponent = -piece;
  nextBoard[row][column] = piece;

  let captured = 0;
  for (const [rowDelta, columnDelta] of GO_DIRECTIONS) {
    const neighborRow = row + rowDelta;
    const neighborColumn = column + columnDelta;
    if (!isOnGoBoard(neighborRow, neighborColumn)) continue;
    if (nextBoard[neighborRow][neighborColumn] !== opponent) continue;

    const group = collectGoGroup(nextBoard, neighborRow, neighborColumn);
    if (!goGroupHasLiberty(nextBoard, group)) {
      captured += group.length;
      for (const square of group) {
        nextBoard[Math.floor(square / GO_SIZE)][square % GO_SIZE] = EMPTY;
      }
    }
  }

  const ownGroup = collectGoGroup(nextBoard, row, column);
  if (!goGroupHasLiberty(nextBoard, ownGroup)) {
    return null;
  }

  return {
    board: nextBoard,
    current_player: 1 - statePayload.current_player,
    ko_square: null,
    consecutive_passes: 0,
    captured_by_black: statePayload.captured_by_black + (piece === BLACK ? captured : 0),
    captured_by_white: statePayload.captured_by_white + (piece === WHITE ? captured : 0),
    ply_count: statePayload.ply_count + 1,
    last_action: action,
  };
}

function collectGoGroup(board: number[][], startRow: number, startColumn: number): number[] {
  const piece = board[startRow]?.[startColumn] ?? EMPTY;
  if (piece === EMPTY) {
    return [];
  }

  const group: number[] = [];
  const seen = new Set<number>();
  const stack = [startRow * GO_SIZE + startColumn];
  while (stack.length) {
    const square = stack.pop() ?? 0;
    if (seen.has(square)) continue;
    seen.add(square);
    group.push(square);
    const row = Math.floor(square / GO_SIZE);
    const column = square % GO_SIZE;
    for (const [rowDelta, columnDelta] of GO_DIRECTIONS) {
      const neighborRow = row + rowDelta;
      const neighborColumn = column + columnDelta;
      if (!isOnGoBoard(neighborRow, neighborColumn)) continue;
      const neighborSquare = neighborRow * GO_SIZE + neighborColumn;
      if (!seen.has(neighborSquare) && board[neighborRow][neighborColumn] === piece) {
        stack.push(neighborSquare);
      }
    }
  }

  return group;
}

function goGroupHasLiberty(board: number[][], group: number[]): boolean {
  for (const square of group) {
    const row = Math.floor(square / GO_SIZE);
    const column = square % GO_SIZE;
    for (const [rowDelta, columnDelta] of GO_DIRECTIONS) {
      const neighborRow = row + rowDelta;
      const neighborColumn = column + columnDelta;
      if (isOnGoBoard(neighborRow, neighborColumn) && board[neighborRow][neighborColumn] === EMPTY) {
        return true;
      }
    }
  }
  return false;
}

function isOnGoBoard(row: number, column: number): boolean {
  return row >= 0 && row < GO_SIZE && column >= 0 && column < GO_SIZE;
}

function decodeCheckersAction(
  action: number,
):
  | {
      fromSquare: number;
      toSquare: number;
      jumpedSquare: number | null;
    }
  | null {
  if (!Number.isInteger(action)) {
    return null;
  }

  const fromSquare = Math.floor(action / CHECKERS_PLAYABLE_SQUARES);
  const toSquare = action % CHECKERS_PLAYABLE_SQUARES;
  const from = CHECKERS_PLAYABLE_COORDS[fromSquare];
  const to = CHECKERS_PLAYABLE_COORDS[toSquare];
  if (!from || !to) {
    return null;
  }

  let jumpedSquare: number | null = null;
  if (Math.abs(from.row - to.row) === 2 && Math.abs(from.column - to.column) === 2) {
    const jumpedRow = (from.row + to.row) / 2;
    const jumpedColumn = (from.column + to.column) / 2;
    jumpedSquare = checkersSquareAt(jumpedRow, jumpedColumn);
  }

  return { fromSquare, toSquare, jumpedSquare };
}

function checkersSquareAt(row: number, column: number): number | null {
  return CHECKERS_COORD_TO_SQUARE.get(`${row},${column}`) ?? null;
}

function checkersSquareName(square: number): string {
  return CHECKERS_PLAYABLE_COORDS[square]?.name ?? "?";
}

function isOthelloState(value: unknown): value is OthelloState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as OthelloState).board) &&
      Array.isArray((value as OthelloState).last_flips),
  );
}

function isCheckersState(value: unknown): value is CheckersState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as CheckersState).board) &&
      Array.isArray((value as CheckersState).pending_captures),
  );
}

function isConnect4State(value: unknown): value is Connect4State {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as Connect4State).board) &&
      "column_heights" in (value as Record<string, unknown>),
  );
}

function isTicTacToeState(value: unknown): value is TicTacToeState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as TicTacToeState).board) &&
      "winning_cells" in (value as Record<string, unknown>),
  );
}

function isGoState(value: unknown): value is GoState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as GoState).board) &&
      "captured_by_black" in (value as Record<string, unknown>),
  );
}

function buildInitialConnect4State(): Connect4State {
  return {
    board: Array.from({ length: C4_ROWS }, () => Array.from({ length: C4_COLUMNS }, () => 0)),
    current_player: 0,
    column_heights: Array.from({ length: C4_COLUMNS }, () => 0),
    winner: null,
    winning_cells: [],
    last_action: null,
    ply_count: 0,
  };
}

function buildInitialTicTacToeState(): TicTacToeState {
  return {
    board: Array.from({ length: TTT_SIZE }, () => Array.from({ length: TTT_SIZE }, () => 0)),
    current_player: 0,
    winner: null,
    winning_cells: [],
    last_action: null,
    ply_count: 0,
  };
}

function buildInitialGoState(): GoState {
  return {
    board: Array.from({ length: GO_SIZE }, () => Array.from({ length: GO_SIZE }, () => 0)),
    current_player: 0,
    ko_square: null,
    consecutive_passes: 0,
    captured_by_black: 0,
    captured_by_white: 0,
    ply_count: 0,
    last_action: null,
  };
}

function countPieces(board: number[][], target: number): number {
  let count = 0;
  for (const row of board) {
    for (const piece of row) {
      if (piece === target) count += 1;
    }
  }
  return count;
}

function findLastDropRow(state: Connect4State): number | null {
  if (state.last_action === null) return null;
  const col = state.last_action;
  for (let row = 0; row < C4_ROWS; row++) {
    if ((state.board[row]?.[col] ?? 0) !== 0) return row;
  }
  return null;
}

async function api<T>(path: string, options: { method?: string; body?: unknown } = {}): Promise<T> {
  const response = await fetch(path, {
    method: options.method ?? "GET",
    headers: options.body ? { "Content-Type": "application/json" } : undefined,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as T;
}

async function parseError(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { detail?: string };
    if (payload.detail) {
      return payload.detail;
    }
  } catch {
    // Fall through to the generic status text.
  }
  return `${response.status} ${response.statusText}`;
}

// ============ Drag and drop ============

function setupDragAndDrop(shellRefs: Refs): void {
  const onPointerDown = (event: PointerEvent) => {
    if (state.movePending || state.isAnimating) return;
    const session = visualSession();
    if (!session || session.status !== "human_turn") return;

    // Ignore non-primary pointers and modifier clicks.
    if (event.button !== 0 && event.pointerType === "mouse") return;

    const target = event.target as HTMLElement;

    if (session.game === "checkers") {
      const cell = target.closest<HTMLElement>("[data-checkers-square]");
      const piece = cell?.querySelector<HTMLElement>(".checker-piece");
      if (!cell || !piece) return;
      const square = Number(cell.dataset.checkersSquare ?? "-1");
      const moveGroups = buildCheckersMoveGroups(session.legal_actions);
      const moves = moveGroups.byFrom.get(square);
      if (!moves || moves.length === 0) return;
      const validTargets = new Set<number>();
      const moveDestinations = new Map<number, number>();
      for (const m of moves) {
        validTargets.add(m.toSquare);
        moveDestinations.set(m.toSquare, m.action);
      }
      beginDrag("checkers", event, square, piece, cell, validTargets, moveDestinations);
      return;
    }

    if (session.game === "othello") {
      // Only support drag from source cells — nearest "reserve pile" isn't modelled yet,
      // so use press-and-drag from a legal square to preview the move.
      const cell = target.closest<HTMLButtonElement>(".othello-cell.is-legal");
      if (!cell) return;
      const square = Number(cell.dataset.square ?? "-1");
      const action = Number(cell.dataset.action ?? "-1");
      if (!Number.isInteger(square) || !Number.isInteger(action)) return;
      const targets = new Set<number>([square]);
      const destinations = new Map<number, number>([[square, action]]);
      beginDrag("othello", event, square, null, cell, targets, destinations);
      return;
    }

    const actionTarget = target.closest<HTMLElement>("[data-action]");
    if (actionTarget && refs.boardHtml.contains(actionTarget) && session.game !== "checkers") {
      const action = Number(actionTarget.dataset.action ?? "");
      const legalAction = session.legal_actions.find((entry) => entry.action === action);
      if (Number.isInteger(action) && legalAction) {
        beginActionDrag(event, action, legalAction.label);
      }
    }
  };

  const onPointerMove = (event: PointerEvent) => {
    if (actionDragState && event.pointerId === actionDragState.pointerId) {
      updateActionDrag(event);
      return;
    }
    if (!dragState || event.pointerId !== dragState.pointerId) return;
    const dx = event.clientX - dragState.pointerStartX;
    const dy = event.clientY - dragState.pointerStartY;
    if (!dragState.moved && Math.hypot(dx, dy) < 4) return;
    dragState.moved = true;
    if (dragState.ghost) {
      dragState.ghost.style.transform = `translate(${event.clientX}px, ${event.clientY}px) translate(-50%, -50%)`;
    }
    updateDropTargetHighlight(event.clientX, event.clientY);
  };

  const onPointerUp = (event: PointerEvent) => {
    if (actionDragState && event.pointerId === actionDragState.pointerId) {
      endActionDrag(event);
      return;
    }
    if (!dragState || event.pointerId !== dragState.pointerId) return;
    const { game, moveDestinations, moved } = dragState;
    let targetSquare: number | null = null;
    const elUnder = document.elementFromPoint(event.clientX, event.clientY);
    if (elUnder) {
      if (game === "checkers") {
        const cell = (elUnder as HTMLElement).closest<HTMLElement>("[data-checkers-square]");
        if (cell) targetSquare = Number(cell.dataset.checkersSquare);
      } else {
        const cell = (elUnder as HTMLElement).closest<HTMLElement>("[data-square]");
        if (cell) targetSquare = Number(cell.dataset.square);
      }
    }

    endDrag();

    if (!moved) {
      // Treat as a click — let the existing click handler do its job.
      return;
    }

    if (targetSquare !== null && moveDestinations.has(targetSquare)) {
      void applyMove(moveDestinations.get(targetSquare)!);
    }
  };

  const onPointerCancel = (event: PointerEvent) => {
    if (actionDragState && event.pointerId === actionDragState.pointerId) {
      cancelActionDrag();
      return;
    }
    if (!dragState || event.pointerId !== dragState.pointerId) return;
    endDrag();
  };

  const onMouseDown = (event: MouseEvent) => {
    if (event.button !== 0 || actionDragState || dragState || state.movePending || state.isAnimating) {
      return;
    }
    const session = visualSession();
    if (!session || session.status !== "human_turn" || session.game === "checkers") {
      return;
    }
    const actionTarget = (event.target as Element).closest<HTMLElement>("[data-action]");
    if (!actionTarget || !refs.boardHtml.contains(actionTarget)) {
      return;
    }
    const action = Number(actionTarget.dataset.action ?? "");
    const legalAction = session.legal_actions.find((entry) => entry.action === action);
    if (Number.isInteger(action) && legalAction) {
      beginActionDragAt(-1, action, legalAction.label, event.clientX, event.clientY);
    }
  };

  const onMouseMove = (event: MouseEvent) => {
    if (!actionDragState || actionDragState.pointerId !== -1) {
      return;
    }
    updateActionDragPoint(event.clientX, event.clientY);
  };

  const onMouseUp = (event: MouseEvent) => {
    if (!actionDragState || actionDragState.pointerId !== -1) {
      return;
    }
    endActionDragPoint(event.clientX, event.clientY, () => event.preventDefault());
  };

  shellRefs.boardFrame.addEventListener("pointerdown", onPointerDown);
  shellRefs.boardHtml.addEventListener("pointerdown", onPointerDown);
  shellRefs.boardHtml.addEventListener("mousedown", onMouseDown);
  window.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("pointercancel", onPointerCancel);
  window.addEventListener("mousemove", onMouseMove);
  window.addEventListener("mouseup", onMouseUp);

  // Hover preview for Othello legal moves (desktop). Coalesce to a single rAF tick.
  let hoverRafId: number | null = null;
  let pendingHoverSquare: number | null = null;
  const flushHover = () => {
    hoverRafId = null;
    if (pendingHoverSquare !== state.othelloHover) {
      state.othelloHover = pendingHoverSquare;
      updateOthelloHoverPreview();
    }
  };
  const scheduleHover = (square: number | null) => {
    pendingHoverSquare = square;
    if (hoverRafId === null) {
      hoverRafId = requestAnimationFrame(flushHover);
    }
  };
  const onHover = (event: PointerEvent) => {
    if (state.movePending || dragState) return;
    const session = visualSession();
    if (!session || session.game !== "othello" || session.status !== "human_turn") return;
    const cell = (event.target as HTMLElement).closest<HTMLButtonElement>(
      ".othello-cell.is-legal",
    );
    scheduleHover(cell ? Number(cell.dataset.square) : null);
  };
  shellRefs.boardFrame.addEventListener("pointermove", onHover);
  shellRefs.boardFrame.addEventListener("pointerleave", () => {
    if (state.othelloHover !== null || pendingHoverSquare !== null) {
      scheduleHover(null);
    }
  });
}

function beginDrag(
  game: "checkers" | "othello",
  event: PointerEvent,
  fromSquare: number,
  pieceEl: HTMLElement | null,
  originCell: HTMLElement,
  validTargets: Set<number>,
  moveDestinations: Map<number, number>,
): void {
  event.preventDefault();
  const ghost = buildDragGhost(game, pieceEl);
  document.body.appendChild(ghost);
  ghost.style.transform = `translate(${event.clientX}px, ${event.clientY}px) translate(-50%, -50%)`;

  dragState = {
    game,
    fromSquare,
    pointerId: event.pointerId,
    ghost,
    pieceEl,
    validTargets,
    originCell,
    moveDestinations,
    pointerStartX: event.clientX,
    pointerStartY: event.clientY,
    moved: false,
  };

  originCell.classList.add("is-dragging-from");
  if (pieceEl) pieceEl.classList.add("is-dragging-piece");
  document.body.classList.add("is-dragging");

  // Light up valid drop targets.
  highlightDropTargets(true);
}

function buildDragGhost(
  game: "checkers" | "othello",
  pieceEl: HTMLElement | null,
): HTMLElement {
  const ghost = document.createElement("div");
  ghost.className = "drag-ghost";
  ghost.setAttribute("aria-hidden", "true");
  if (pieceEl) {
    const clone = pieceEl.cloneNode(true) as HTMLElement;
    clone.classList.add("is-ghost");
    ghost.appendChild(clone);
    const rect = pieceEl.getBoundingClientRect();
    ghost.style.width = `${rect.width}px`;
    ghost.style.height = `${rect.height}px`;
  } else if (game === "othello") {
    const session = visualSession();
    const isBlack =
      (session?.human_side ?? "black").toLowerCase() === "black" ||
      (session?.human_side ?? "").toLowerCase() === "x";
    const disc = document.createElement("span");
    disc.className = `disc ${isBlack ? "disc-black" : "disc-white"}`;
    ghost.appendChild(disc);
    const originRect = dragState?.originCell?.getBoundingClientRect();
    const size = originRect ? Math.min(originRect.width, originRect.height) * 0.66 : 36;
    ghost.style.width = `${size}px`;
    ghost.style.height = `${size}px`;
  }
  return ghost;
}

function highlightDropTargets(on: boolean): void {
  if (!dragState) return;
  const selector =
    dragState.game === "checkers" ? "[data-checkers-square]" : "[data-square]";
  const root =
    dragState.game === "checkers" ? refs.boardHtml : refs.boardGrid;
  for (const square of dragState.validTargets) {
    const attr = dragState.game === "checkers" ? "data-checkers-square" : "data-square";
    const cell = root.querySelector<HTMLElement>(`[${attr}="${square}"]`);
    if (cell) cell.classList.toggle("is-drop-target", on);
  }
  // Clear any over state too.
  if (!on) {
    root.querySelectorAll(`${selector}.is-drop-over`).forEach((el) => {
      (el as HTMLElement).classList.remove("is-drop-over");
    });
  }
}

function updateDropTargetHighlight(x: number, y: number): void {
  if (!dragState) return;
  const root =
    dragState.game === "checkers" ? refs.boardHtml : refs.boardGrid;
  const attr = dragState.game === "checkers" ? "data-checkers-square" : "data-square";
  const elUnder = document.elementFromPoint(x, y);
  const cell = (elUnder as HTMLElement | null)?.closest<HTMLElement>(`[${attr}]`);
  const raw =
    dragState.game === "checkers"
      ? cell?.dataset.checkersSquare
      : cell?.dataset.square;
  const hoverSquare = raw !== undefined ? Number(raw) : null;
  root.querySelectorAll(`[${attr}].is-drop-over`).forEach((el) => {
    (el as HTMLElement).classList.remove("is-drop-over");
  });
  if (hoverSquare !== null && dragState.validTargets.has(hoverSquare) && cell) {
    cell.classList.add("is-drop-over");
  }
}

function endDrag(): void {
  if (!dragState) return;
  if (dragState.moved) {
    // A drag happened — eat the follow-up click so it doesn't double-fire a move.
    suppressNextClick = true;
    setTimeout(() => {
      suppressNextClick = false;
    }, 50);
  }
  highlightDropTargets(false);
  if (dragState.originCell) dragState.originCell.classList.remove("is-dragging-from");
  if (dragState.pieceEl) dragState.pieceEl.classList.remove("is-dragging-piece");
  if (dragState.ghost?.parentElement) dragState.ghost.parentElement.removeChild(dragState.ghost);
  document.body.classList.remove("is-dragging");
  dragState = null;
}

function beginActionDrag(event: PointerEvent, action: number, label: string): void {
  beginActionDragAt(event.pointerId, action, label, event.clientX, event.clientY);
}

function beginActionDragAt(
  pointerId: number,
  action: number,
  label: string,
  clientX: number,
  clientY: number,
): void {
  actionDragState = {
    action,
    label,
    pointerId,
    pointerStartX: clientX,
    pointerStartY: clientY,
    ghost: null,
    moved: false,
  };
}

function updateActionDrag(event: PointerEvent): void {
  updateActionDragPoint(event.clientX, event.clientY);
}

function updateActionDragPoint(clientX: number, clientY: number): void {
  if (!actionDragState) {
    return;
  }
  const dx = clientX - actionDragState.pointerStartX;
  const dy = clientY - actionDragState.pointerStartY;
  if (!actionDragState.moved && Math.hypot(dx, dy) < 4) {
    return;
  }
  if (!actionDragState.ghost) {
    actionDragState.ghost = buildActionDragGhost(actionDragState.label);
    document.body.appendChild(actionDragState.ghost);
    document.body.classList.add("is-dragging");
  }
  actionDragState.moved = true;
  actionDragState.ghost.style.transform = `translate(${clientX}px, ${clientY}px) translate(-50%, -50%)`;
}

function endActionDrag(event: PointerEvent): void {
  endActionDragPoint(event.clientX, event.clientY, () => event.preventDefault());
}

function endActionDragPoint(clientX: number, clientY: number, preventDefault: () => void): void {
  if (!actionDragState) {
    return;
  }
  const dx = clientX - actionDragState.pointerStartX;
  const dy = clientY - actionDragState.pointerStartY;
  const moved = actionDragState.moved || Math.hypot(dx, dy) >= 4;
  const { action } = actionDragState;
  cancelActionDrag();
  if (!moved) {
    return;
  }
  preventDefault();
  suppressNextClick = true;
  setTimeout(() => {
    suppressNextClick = false;
  }, 50);
  void applyMove(action);
}

function cancelActionDrag(): void {
  if (!actionDragState) {
    return;
  }
  actionDragState.ghost?.remove();
  actionDragState = null;
  if (!dragState) {
    document.body.classList.remove("is-dragging");
  }
}

function buildActionDragGhost(label: string): HTMLElement {
  const ghost = document.createElement("div");
  ghost.className = "drag-ghost is-action-ghost";
  ghost.setAttribute("aria-hidden", "true");
  ghost.textContent = label;
  return ghost;
}

function updateOthelloHoverPreview(): void {
  // Strip previous preview classes.
  for (const btn of refs.boardButtons) {
    btn.classList.remove("is-hover-preview", "is-hover-flip");
  }
  const session = visualSession();
  if (
    state.othelloHover === null ||
    !session ||
    !isOthelloState(session.position.state) ||
    session.status !== "human_turn"
  ) {
    return;
  }
  const square = state.othelloHover;
  const flips = resolveOthelloFlips(
    session.position.state.board,
    session.position.state.current_player,
    square,
  );
  const hoverBtn = refs.boardButtons[square];
  if (hoverBtn) hoverBtn.classList.add("is-hover-preview");
  for (const flipSq of flips) {
    const b = refs.boardButtons[flipSq];
    if (b) b.classList.add("is-hover-flip");
  }
}

// ============ Keyboard controls ============

function setupKeyboardControls(): void {
  window.addEventListener("keydown", (event) => {
    // Ignore if user is typing in an input.
    const tag = (event.target as HTMLElement | null)?.tagName ?? "";
    if (tag === "INPUT" || tag === "TEXTAREA") return;

    if (event.key === "Escape") {
      if (dragState) {
        endDrag();
        return;
      }
      if (state.selectedCheckersOrigin !== null) {
        state.selectedCheckersOrigin = null;
        renderBoard();
        event.preventDefault();
        return;
      }
      if (state.showBotPicker) {
        state.showBotPicker = false;
        renderControls();
        event.preventDefault();
        return;
      }
    }

    if (event.key === "p" || event.key === "P") {
      if (!refs.passButton.hidden && !refs.passButton.disabled) {
        refs.passButton.click();
        event.preventDefault();
      }
    }

    if (event.key === "n" || event.key === "N") {
      if (!refs.startButton.disabled) {
        refs.startButton.click();
        event.preventDefault();
      }
    }

    if (event.key === "r" || event.key === "R") {
      if (!refs.resetButton.disabled && !refs.resetButton.hidden) {
        refs.resetButton.click();
        event.preventDefault();
      }
    }
  });
}

function requireAppRoot(): HTMLDivElement {
  const element = document.querySelector<HTMLDivElement>("#app");
  if (!element) {
    throw new Error("App root not found");
  }
  return element;
}

function requireElement<ElementT extends HTMLElement>(selector: string): ElementT {
  const element = appRoot.querySelector<ElementT>(selector);
  if (!element) {
    throw new Error(`Missing element ${selector}`);
  }
  return element;
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}
