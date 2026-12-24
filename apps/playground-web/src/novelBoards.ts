type LegalAction = {
  action: number;
  label: string;
};

type SessionLike = {
  game: string;
  current_side: string;
  human_side: string;
  status: string;
  position: {
    state: unknown;
    rendered?: string;
    legal_actions?: string[];
  };
  legal_actions: LegalAction[];
};

type BoardRender = {
  html: string;
  scoreHtml: string;
};

type EclipticState = {
  white_obelisks: number[];
  black_obelisks: number[];
  white_illumination?: number[];
  black_illumination?: number[];
  current_player: number;
  last_action: number | null;
  ply_count: number;
};

type BraceState = {
  white_stones: number[];
  black_stones: number[];
  pillars: number[];
  captured?: number[];
  current_player: number;
  last_action?: number | null;
  last_from: number | null;
  last_to: number | null;
  ply_count: number;
};

type MoraineState = {
  white_light: number[];
  black_light: number[];
  white_heavy: number[];
  black_heavy: number[];
  current_player: number;
  last_action?: number | null;
  last_from: number | null;
  last_to: number | null;
  last_stop: number | null;
  last_collision: number | null;
  last_merged: boolean;
  ply_count: number;
};

type ShadowPointState = {
  white_stones: number[];
  black_stones: number[];
  shadowed?: number[];
  current_player: number;
  last_action?: number | null;
  ply_count: number;
};

type Vector5State = {
  black_stones: number[];
  white_stones: number[];
  valid_squares?: number[];
  perimeter_squares?: number[];
  current_player: number;
  last_action?: number | null;
  last_entry: number | null;
  last_to: number | null;
  ply_count: number;
};

type GyreState = {
  onyx_tiles: number[][];
  alabaster_tiles: number[][];
  board_squares?: number[];
  blocked_squares?: number[];
  valid_squares?: number[];
  perimeter_squares?: number[];
  current_player: number;
  last_action?: number | null;
  last_action_type: string | null;
  last_anchor: number | null;
  last_from: number | null;
  last_to: number | null;
  ply_count: number;
};

type TwinFlamesState = {
  black_stones: number[];
  white_stones: number[];
  blockers: number[];
  current_player: number;
  placements_remaining?: number;
  last_action?: number | null;
  last_placements?: number[][];
  ply_count: number;
};

type ChessSideState = {
  pawns?: string[];
  knights?: string[];
  bishops?: string[];
  rooks?: string[];
  queens?: string[];
  kings?: string[];
};

type ChessState = {
  white: ChessSideState;
  black: ChessSideState;
  current_player: number;
  result?: string;
  fen?: string;
  last_move?: string | { uci?: string } | null;
  ply_count?: number;
};

export type GyreControlState =
  | {
      mode: "deploy";
      fixed: number;
      hoverTarget: number | null;
    }
  | {
      mode: "pivot";
      anchor: number;
      from: number;
      hoverTarget: number | null;
  };

export type TwinFlamesPlacement = {
  square: number;
  piece: number;
};

export type TwinFlamesControlState = {
  first: TwinFlamesPlacement;
};

type NovelBoardOptions = {
  gyreControl?: GyreControlState | null;
  twinFlamesControl?: TwinFlamesControlState | null;
};

type SquareMove = LegalAction & {
  square: number;
};

type SlideMove = LegalAction & {
  from: number;
  to: number;
  direction: number;
};

type MoraineMove = SlideMove & {
  stop: number;
  collision: number | null;
  merge: boolean;
};

type VectorMove = LegalAction & {
  entry: number;
  to: number;
  direction: number;
};

type GyreMove = LegalAction &
  (
    | {
        type: "deploy";
        from: number;
        to: number;
        direction: number;
      }
    | {
        type: "pivot";
        anchor: number;
        from: number;
        to: number;
        startDirection: number;
        targetDirection: number;
      }
  );

type GyreTarget = {
  square: number;
  action: number;
  label: string;
};

type GyreDeployChoice = {
  fixed: number;
  targets: GyreTarget[];
};

type GyrePivotChoice = {
  anchor: number;
  from: number;
  targets: GyreTarget[];
};

type TwinFlamesMove = LegalAction & {
  placements: TwinFlamesPlacement[];
};

const EMPTY = 0;
const BLACK = 1;
const WHITE = -1;

const ECLIPTIC_SIZE = 8;
const ECLIPTIC_CELLS = ECLIPTIC_SIZE * ECLIPTIC_SIZE;
const ECLIPTIC_FILES = files(ECLIPTIC_SIZE);
const ECLIPTIC_DIRECTIONS = [
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
  [0, 1],
  [1, -1],
  [1, 0],
  [1, 1],
] as const;

const BRACE_SIZE = 9;
const BRACE_CELLS = BRACE_SIZE * BRACE_SIZE;
const BRACE_DIR_COUNT = 4;
const BRACE_FILES = files(BRACE_SIZE);
const BRACE_DIRECTIONS = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
] as const;
const BRACE_DIRECTION_LABELS = ["N", "E", "S", "W"];

const MORAINE_SIZE = 8;
const MORAINE_CELLS = MORAINE_SIZE * MORAINE_SIZE;
const MORAINE_DIR_COUNT = 4;
const MORAINE_FILES = files(MORAINE_SIZE);
const MORAINE_DIRECTIONS = BRACE_DIRECTIONS;

const SHADOW_POINT_SIZE = 12;
const SHADOW_POINT_CELLS = SHADOW_POINT_SIZE * SHADOW_POINT_SIZE;
const SHADOW_POINT_FILES = files(SHADOW_POINT_SIZE);

const CHESS_SIZE = 8;
const CHESS_FILES = files(CHESS_SIZE);
const CHESS_PIECE_KEYS = ["pawns", "knights", "bishops", "rooks", "queens", "kings"] as const;
const CHESS_GLYPHS: Record<"white" | "black", Record<(typeof CHESS_PIECE_KEYS)[number], string>> = {
  white: { pawns: "♙", knights: "♘", bishops: "♗", rooks: "♖", queens: "♕", kings: "♔" },
  black: { pawns: "♟", knights: "♞", bishops: "♝", rooks: "♜", queens: "♛", kings: "♚" },
};

const HEX_RADIUS = 4;
const HEX_DIAMETER = HEX_RADIUS * 2 + 1;
const HEX_CELLS = HEX_DIAMETER * HEX_DIAMETER;
const HEX_DIR_COUNT = 6;
const HEX_FILES = files(HEX_DIAMETER);
const HEX_DIRECTIONS = [
  [1, 0],
  [1, -1],
  [0, -1],
  [-1, 0],
  [-1, 1],
  [0, 1],
] as const;
const HEX_DIRECTION_LABELS = ["E", "NE", "NW", "W", "SW", "SE"];
const HEX_GRID_DIRECTIONS = [0, 4, 5];
const GYRE_DEPLOY_ACTION_SIZE = HEX_CELLS * HEX_DIR_COUNT;
const GYRE_ACTION_SIZE = GYRE_DEPLOY_ACTION_SIZE + HEX_CELLS * HEX_DIR_COUNT * HEX_DIR_COUNT;

const TWIN_FLAMES_SHORT_SIDE = 5;
const TWIN_FLAMES_ROW_LENGTHS = [6, 7, 8, 9, 10, 9, 8, 7, 6] as const;
const TWIN_FLAMES_ROWS = TWIN_FLAMES_ROW_LENGTHS.length;
const TWIN_FLAMES_COLUMNS = 10;
const TWIN_FLAMES_CELLS = TWIN_FLAMES_ROW_LENGTHS.reduce((sum, length) => sum + length, 0);
const TWIN_FLAMES_SINGLE_ACTIONS = TWIN_FLAMES_CELLS * 2;
const TWIN_FLAMES_ACTION_SIZE = TWIN_FLAMES_SINGLE_ACTIONS;
const TWIN_FLAMES_HEX_SIZE = 30;
const TWIN_FLAMES_FILES = files(TWIN_FLAMES_ROWS);

export function canRenderNovelBoard(rendererName: string): boolean {
  return [
    "ecliptic",
    "brace",
    "moraine",
    "shadow_point",
    "vector5",
    "gyre",
    "gyre_variant1",
    "gyre_variant2",
    "gyre_variant3",
    "gyre_variant4",
    "gyre_rob",
    "twin_flames",
    "chess",
  ].includes(rendererName);
}

export function renderNovelBoard(
  rendererName: string,
  session: SessionLike | null,
  canInteract: boolean,
  options: NovelBoardOptions = {},
): BoardRender | null {
  if (rendererName === "ecliptic") {
    return renderEcliptic(session, canInteract);
  }
  if (rendererName === "brace") {
    return renderBrace(session, canInteract);
  }
  if (rendererName === "moraine") {
    return renderMoraine(session, canInteract);
  }
  if (rendererName === "shadow_point") {
    return renderShadowPoint(session, canInteract);
  }
  if (rendererName === "vector5") {
    return renderVector5(session, canInteract);
  }
  if (
    rendererName === "gyre" ||
    rendererName === "gyre_variant1" ||
    rendererName === "gyre_variant2" ||
    rendererName === "gyre_variant3" ||
    rendererName === "gyre_variant4" ||
    rendererName === "gyre_rob"
  ) {
    return renderGyre(session, canInteract, options.gyreControl ?? null);
  }
  if (rendererName === "twin_flames") {
    return renderTwinFlames(session, canInteract, options.twinFlamesControl ?? null);
  }
  if (rendererName === "chess") {
    return renderChess(session, canInteract);
  }
  return null;
}

export function applyNovelAction(
  rendererName: string,
  rawState: unknown,
  action: number,
): unknown | null {
  if (rendererName === "ecliptic") {
    return applyEclipticAction(rawState, action);
  }
  if (rendererName === "brace") {
    return applyBraceAction(rawState, action);
  }
  if (rendererName === "moraine") {
    return applyMoraineAction(rawState, action);
  }
  if (rendererName === "shadow_point") {
    return applyShadowPointAction(rawState, action);
  }
  if (rendererName === "vector5") {
    return applyVector5Action(rawState, action);
  }
  if (
    rendererName === "gyre" ||
    rendererName === "gyre_variant1" ||
    rendererName === "gyre_variant2" ||
    rendererName === "gyre_variant3" ||
    rendererName === "gyre_variant4" ||
    rendererName === "gyre_rob"
  ) {
    return applyGyreAction(rawState, action);
  }
  if (rendererName === "twin_flames") {
    return applyTwinFlamesAction(rawState, action);
  }
  return null;
}

function applyEclipticAction(rawState: unknown, action: number): EclipticState | null {
  const square = Number(action);
  if (!Number.isInteger(square) || square < 0 || square >= ECLIPTIC_CELLS) {
    return null;
  }

  const state = isEclipticState(rawState) ? rawState : buildInitialEclipticState();
  const player = normalizePlayer(state.current_player);
  const whiteObelisks = sortedUniqueSquares(state.white_obelisks, ECLIPTIC_CELLS);
  const blackObelisks = sortedUniqueSquares(state.black_obelisks, ECLIPTIC_CELLS);
  const occupied = new Set([...whiteObelisks, ...blackObelisks]);
  if (occupied.has(square)) {
    return null;
  }

  if (player === 0) {
    whiteObelisks.push(square);
  } else {
    blackObelisks.push(square);
  }
  const nextWhite = sortedUnique(whiteObelisks);
  const nextBlack = sortedUnique(blackObelisks);
  const nextOccupied = new Set([...nextWhite, ...nextBlack]);

  return {
    ...state,
    white_obelisks: nextWhite,
    black_obelisks: nextBlack,
    white_illumination: sortedUnique(computeEclipticIllumination(nextWhite, nextOccupied)),
    black_illumination: sortedUnique(computeEclipticIllumination(nextBlack, nextOccupied)),
    current_player: 1 - player,
    last_action: square,
    ply_count: nextPly(state.ply_count),
  };
}

function applyBraceAction(rawState: unknown, action: number): BraceState | null {
  const value = Number(action);
  if (!Number.isInteger(value) || value < 0 || value >= BRACE_CELLS * BRACE_DIR_COUNT) {
    return null;
  }

  const state = isBraceState(rawState) ? rawState : buildInitialBraceState();
  const from = Math.floor(value / BRACE_DIR_COUNT);
  const direction = value % BRACE_DIR_COUNT;
  const whiteStones = new Set(sortedUniqueSquares(state.white_stones, BRACE_CELLS));
  const blackStones = new Set(sortedUniqueSquares(state.black_stones, BRACE_CELLS));
  const pillars = new Set(sortedUniqueSquares(state.pillars, BRACE_CELLS));
  const occupied = new Set([...whiteStones, ...blackStones, ...pillars]);
  const destination = braceSlideDestination(from, direction, occupied);
  if (destination === null) {
    return null;
  }

  const player = normalizePlayer(state.current_player);
  const playerStones = player === 0 ? whiteStones : blackStones;
  const opponentStones = player === 0 ? blackStones : whiteStones;

  if (pillars.has(from)) {
    pillars.delete(from);
    pillars.add(destination);
  } else if (playerStones.has(from)) {
    playerStones.delete(from);
    playerStones.add(destination);
  } else {
    return null;
  }

  const captured = findBraceCaptures(destination, playerStones, opponentStones, pillars);
  for (const square of captured) {
    opponentStones.delete(square);
  }

  return {
    ...state,
    white_stones: sortedUnique([...whiteStones]),
    black_stones: sortedUnique([...blackStones]),
    pillars: sortedUnique([...pillars]),
    current_player: 1 - player,
    last_action: value,
    last_from: from,
    last_to: destination,
    captured,
    ply_count: nextPly(state.ply_count),
  };
}

function applyMoraineAction(rawState: unknown, action: number): MoraineState | null {
  const value = Number(action);
  if (!Number.isInteger(value) || value < 0 || value >= MORAINE_CELLS * MORAINE_DIR_COUNT) {
    return null;
  }

  const state = isMoraineState(rawState) ? rawState : buildInitialMoraineState();
  const from = Math.floor(value / MORAINE_DIR_COUNT);
  const direction = value % MORAINE_DIR_COUNT;
  const whiteLight = new Set(sortedUniqueSquares(state.white_light, MORAINE_CELLS));
  const blackLight = new Set(sortedUniqueSquares(state.black_light, MORAINE_CELLS));
  const whiteHeavy = new Set(sortedUniqueSquares(state.white_heavy, MORAINE_CELLS));
  const blackHeavy = new Set(sortedUniqueSquares(state.black_heavy, MORAINE_CELLS));
  const occupied = new Set([...whiteLight, ...blackLight, ...whiteHeavy, ...blackHeavy]);
  const player = normalizePlayer(state.current_player);
  const playerLight = player === 0 ? whiteLight : blackLight;
  const playerHeavy = player === 0 ? whiteHeavy : blackHeavy;
  const outcome = moraineSlideOutcome(from, direction, occupied, playerLight);
  if (!outcome || !playerLight.has(from)) {
    return null;
  }

  playerLight.delete(from);
  if (outcome.merge) {
    if (outcome.collision === null || !playerLight.has(outcome.collision)) {
      return null;
    }
    playerLight.delete(outcome.collision);
    playerHeavy.add(outcome.collision);
  } else {
    playerLight.add(outcome.to);
  }

  return {
    ...state,
    white_light: sortedUnique([...whiteLight]),
    black_light: sortedUnique([...blackLight]),
    white_heavy: sortedUnique([...whiteHeavy]),
    black_heavy: sortedUnique([...blackHeavy]),
    current_player: 1 - player,
    last_action: value,
    last_from: from,
    last_to: outcome.to,
    last_stop: outcome.stop,
    last_collision: outcome.collision,
    last_merged: outcome.merge,
    ply_count: nextPly(state.ply_count),
  };
}

function applyShadowPointAction(rawState: unknown, action: number): ShadowPointState | null {
  const square = Number(action);
  if (!Number.isInteger(square) || square < 0 || square >= SHADOW_POINT_CELLS) {
    return null;
  }

  const state = isShadowPointState(rawState) ? rawState : buildInitialShadowPointState();
  const player = normalizePlayer(state.current_player);
  const whiteStones = sortedUniqueSquares(state.white_stones, SHADOW_POINT_CELLS);
  const blackStones = sortedUniqueSquares(state.black_stones, SHADOW_POINT_CELLS);
  if (!isShadowPointLegalPlacement(square, player, whiteStones, blackStones)) {
    return null;
  }

  if (player === 0) {
    whiteStones.push(square);
  } else {
    blackStones.push(square);
  }
  const nextWhite = sortedUnique(whiteStones);
  const nextBlack = sortedUnique(blackStones);
  const occupied = new Set([...nextWhite, ...nextBlack]);

  return {
    ...state,
    white_stones: nextWhite,
    black_stones: nextBlack,
    shadowed: computeShadowPointShadows(occupied),
    current_player: 1 - player,
    last_action: square,
    ply_count: nextPly(state.ply_count),
  };
}

function applyVector5Action(rawState: unknown, action: number): Vector5State | null {
  const value = Number(action);
  if (!Number.isInteger(value) || value < 0 || value >= HEX_CELLS * HEX_DIR_COUNT) {
    return null;
  }

  const state = isVector5State(rawState) ? rawState : buildInitialVector5State();
  const entrySquare = Math.floor(value / HEX_DIR_COUNT);
  const direction = value % HEX_DIR_COUNT;
  const blackStones = new Set(sortedUniqueSquares(state.black_stones, HEX_CELLS));
  const whiteStones = new Set(sortedUniqueSquares(state.white_stones, HEX_CELLS));
  const occupied = new Set([...blackStones, ...whiteStones]);
  const destination = vectorSlideDestination(entrySquare, direction, occupied);
  if (destination === null) {
    return null;
  }

  const player = normalizePlayer(state.current_player);
  if (player === 0) {
    blackStones.add(destination);
  } else {
    whiteStones.add(destination);
  }

  return {
    ...state,
    black_stones: sortedUnique([...blackStones]),
    white_stones: sortedUnique([...whiteStones]),
    current_player: 1 - player,
    last_action: value,
    last_entry: entrySquare,
    last_to: destination,
    ply_count: nextPly(state.ply_count),
  };
}

function applyGyreAction(rawState: unknown, action: number): GyreState | null {
  const value = Number(action);
  if (!Number.isInteger(value) || value < 0 || value >= GYRE_ACTION_SIZE) {
    return null;
  }

  const state = isGyreState(rawState) ? rawState : buildInitialGyreState();
  const player = normalizePlayer(state.current_player);
  const onyxTiles = normalizeGyreTiles(state.onyx_tiles);
  const alabasterTiles = normalizeGyreTiles(state.alabaster_tiles);
  const playable = new Set(normalizeSquares(state.valid_squares, HEX_CELLS, buildValidHexSquares));
  const blocked = new Set(normalizeSquares(state.blocked_squares, HEX_CELLS));
  const playerTiles = player === 0 ? onyxTiles : alabasterTiles;
  let lastActionType: string;
  let lastAnchor: number | null;
  let lastFrom: number;
  let lastTo: number;

  if (value < GYRE_DEPLOY_ACTION_SIZE) {
    const from = Math.floor(value / HEX_DIR_COUNT);
    const direction = value % HEX_DIR_COUNT;
    const to = hexStep(from, direction);
    if (!isValidHexSquare(from) || to === null || !playable.has(from) || !playable.has(to)) {
      return null;
    }
    const occupied = gyreOccupiedHexes(onyxTiles, alabasterTiles);
    if (occupied.has(from) || occupied.has(to) || blocked.has(from) || blocked.has(to)) {
      return null;
    }
    playerTiles.push(normalizeGyreTile(from, to));
    lastActionType = "deploy";
    lastAnchor = null;
    lastFrom = from;
    lastTo = to;
  } else {
    const offset = value - GYRE_DEPLOY_ACTION_SIZE;
    const anchorAndStart = Math.floor(offset / HEX_DIR_COUNT);
    const targetDirection = offset % HEX_DIR_COUNT;
    const anchor = Math.floor(anchorAndStart / HEX_DIR_COUNT);
    const startDirection = anchorAndStart % HEX_DIR_COUNT;
    const from = hexStep(anchor, startDirection);
    const to = hexStep(anchor, targetDirection);
    if (
      !isValidHexSquare(anchor) ||
      from === null ||
      to === null ||
      !playable.has(anchor) ||
      !playable.has(from) ||
      !playable.has(to)
    ) {
      return null;
    }
    const oldTile = normalizeGyreTile(anchor, from);
    const tileIndex = playerTiles.findIndex((tile) => isSameGyreTile(tile, oldTile));
    if (tileIndex === -1) {
      return null;
    }
    const occupiedWithoutSwing = gyreOccupiedHexes(onyxTiles, alabasterTiles, oldTile);
    if (occupiedWithoutSwing.has(to) || blocked.has(to)) {
      return null;
    }
    playerTiles.splice(tileIndex, 1);
    playerTiles.push(normalizeGyreTile(anchor, to));
    lastActionType = "pivot";
    lastAnchor = anchor;
    lastFrom = from;
    lastTo = to;
  }

  return {
    ...state,
    onyx_tiles: normalizeGyreTiles(onyxTiles),
    alabaster_tiles: normalizeGyreTiles(alabasterTiles),
    current_player: 1 - player,
    last_action: value,
    last_action_type: lastActionType,
    last_anchor: lastAnchor,
    last_from: lastFrom,
    last_to: lastTo,
    ply_count: nextPly(state.ply_count),
  };
}

function applyTwinFlamesAction(rawState: unknown, action: number): TwinFlamesState | null {
  const move = decodeTwinFlamesMove({ action, label: String(action) });
  if (!move) {
    return null;
  }

  const state = isTwinFlamesState(rawState) ? rawState : buildInitialTwinFlamesState();
  const blackStones = new Set(sortedUniqueSquares(state.black_stones, TWIN_FLAMES_CELLS));
  const whiteStones = new Set(sortedUniqueSquares(state.white_stones, TWIN_FLAMES_CELLS));
  const blockers = sortedUniqueSquares(state.blockers, TWIN_FLAMES_CELLS);
  const occupied = new Set([...blackStones, ...whiteStones, ...blockers]);
  const remaining = normalizeTwinFlamesPlacementsRemaining(state.placements_remaining);
  for (const placement of move.placements) {
    if (occupied.has(placement.square)) {
      return null;
    }
    occupied.add(placement.square);
  }

  for (const placement of move.placements) {
    if (placement.piece === BLACK) {
      blackStones.add(placement.square);
    } else {
      whiteStones.add(placement.square);
    }
  }
  const emptyAfter = TWIN_FLAMES_CELLS - blockers.length - blackStones.size - whiteStones.size;
  const turnComplete = state.ply_count === 0 || remaining <= 1 || emptyAfter === 0;
  const previousPlacements =
    state.ply_count > 0 && remaining === 1
      ? normalizeTwinFlamesPlacements(state.last_placements)
      : [];
  const nextPlacements = [...previousPlacements, ...move.placements];

  return {
    ...state,
    black_stones: sortedUnique([...blackStones]),
    white_stones: sortedUnique([...whiteStones]),
    blockers,
    current_player: turnComplete
      ? 1 - normalizePlayer(state.current_player)
      : normalizePlayer(state.current_player),
    placements_remaining: turnComplete ? 2 : Math.max(remaining - 1, 1),
    last_action: Number(action),
    last_placements: nextPlacements.map((placement) => [placement.square, placement.piece]),
    ply_count: nextPly(state.ply_count),
  };
}

function renderEcliptic(session: SessionLike | null, canInteract: boolean): BoardRender {
  const state = isEclipticState(session?.position.state)
    ? session.position.state
    : buildInitialEclipticState();
  const occupied = new Set([...state.white_obelisks, ...state.black_obelisks]);
  const whiteLight = new Set(
    normalizeSquares(state.white_illumination, ECLIPTIC_CELLS, () =>
      computeEclipticIllumination(state.white_obelisks, occupied),
    ),
  );
  const blackLight = new Set(
    normalizeSquares(state.black_illumination, ECLIPTIC_CELLS, () =>
      computeEclipticIllumination(state.black_obelisks, occupied),
    ),
  );
  const legalMoves = canInteract ? eclipticMoves(session?.legal_actions ?? []) : [];

  return {
    scoreHtml: `
      <span class="score-pill is-light">White ${state.white_obelisks.length}</span>
      <span class="score-pill is-dark">Black ${state.black_obelisks.length}</span>
      <span class="score-pill is-beam">Lit ${new Set([...whiteLight, ...blackLight]).size}</span>
    `,
    html: `
      <div class="novel-frame ecliptic-frame">
        <svg class="novel-board-svg ecliptic-board" viewBox="0 0 600 600" role="img" aria-label="Ecliptic board">
          <defs>
            <linearGradient id="ecliptic-sky" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#26352f" />
              <stop offset="58%" stop-color="#334036" />
              <stop offset="100%" stop-color="#51452f" />
            </linearGradient>
            <radialGradient id="ecliptic-white-piece" cx="34%" cy="18%" r="78%">
              <stop offset="0%" stop-color="#fff8df" />
              <stop offset="64%" stop-color="#e8d396" />
              <stop offset="100%" stop-color="#ad8d4b" />
            </radialGradient>
            <radialGradient id="ecliptic-black-piece" cx="35%" cy="18%" r="78%">
              <stop offset="0%" stop-color="#66736d" />
              <stop offset="62%" stop-color="#1a221f" />
              <stop offset="100%" stop-color="#090d0b" />
            </radialGradient>
          </defs>
          <rect x="44" y="44" width="512" height="512" rx="24" fill="url(#ecliptic-sky)" />
          ${renderEclipticCells(whiteLight, blackLight, new Set(legalMoves.map((move) => move.square)))}
          ${renderEclipticBeams(state.white_obelisks, occupied, "white")}
          ${renderEclipticBeams(state.black_obelisks, occupied, "black")}
          ${legalMoves.map((move) => renderSquareAction("ecliptic-action", move, eclipticPoint(move.square), 27)).join("")}
          ${state.white_obelisks.map((square) => renderEclipticObelisk(square, "white", square === state.last_action)).join("")}
          ${state.black_obelisks.map((square) => renderEclipticObelisk(square, "black", square === state.last_action)).join("")}
          ${renderSquareLabels(ECLIPTIC_SIZE, ECLIPTIC_FILES, 44, 64, "novel-label ecliptic-label")}
        </svg>
      </div>
    `,
  };
}

function renderBrace(session: SessionLike | null, canInteract: boolean): BoardRender {
  const state = isBraceState(session?.position.state) ? session.position.state : buildInitialBraceState();
  const occupied = new Set([...state.white_stones, ...state.black_stones, ...state.pillars]);
  const legalMoves = canInteract ? braceMoves(session?.legal_actions ?? [], occupied) : [];
  const captured = new Set(normalizeSquares(state.captured, BRACE_CELLS));

  return {
    scoreHtml: `
      <span class="score-pill is-light">White ${state.white_stones.length}</span>
      <span class="score-pill is-dark">Black ${state.black_stones.length}</span>
      <span class="score-pill is-pillar">Pillars ${state.pillars.length}</span>
    `,
    html: `
      <div class="novel-frame brace-frame">
        <svg class="novel-board-svg brace-board" viewBox="0 0 600 600" role="img" aria-label="Brace board">
          <defs>
            <linearGradient id="brace-table" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#ded4bc" />
              <stop offset="60%" stop-color="#b8ae95" />
              <stop offset="100%" stop-color="#817765" />
            </linearGradient>
            <linearGradient id="brace-pillar-fill" x1="18%" y1="8%" x2="82%" y2="100%">
              <stop offset="0%" stop-color="#dec587" />
              <stop offset="58%" stop-color="#9f7b3c" />
              <stop offset="100%" stop-color="#594120" />
            </linearGradient>
            <marker id="brace-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(32, 102, 88, 0.7)" />
            </marker>
          </defs>
          <rect x="42" y="42" width="516" height="516" rx="20" fill="url(#brace-table)" />
          ${renderBraceCells(captured)}
          ${renderBraceLastMove(state.last_from, state.last_to)}
          ${legalMoves.map(renderBraceAction).join("")}
          ${state.pillars.map((square) => renderBracePillar(square, square === state.last_to)).join("")}
          ${state.white_stones.map((square) => renderRoundStone(square, "white", "brace", square === state.last_to)).join("")}
          ${state.black_stones.map((square) => renderRoundStone(square, "black", "brace", square === state.last_to)).join("")}
          ${renderSquareLabels(BRACE_SIZE, BRACE_FILES, 42, 57.3333333333, "novel-label brace-label")}
        </svg>
      </div>
    `,
  };
}

function renderMoraine(session: SessionLike | null, canInteract: boolean): BoardRender {
  const state = isMoraineState(session?.position.state)
    ? session.position.state
    : buildInitialMoraineState();
  const whiteLight = sortedUniqueSquares(state.white_light, MORAINE_CELLS);
  const blackLight = sortedUniqueSquares(state.black_light, MORAINE_CELLS);
  const whiteHeavy = sortedUniqueSquares(state.white_heavy, MORAINE_CELLS);
  const blackHeavy = sortedUniqueSquares(state.black_heavy, MORAINE_CELLS);
  const occupied = new Set([...whiteLight, ...blackLight, ...whiteHeavy, ...blackHeavy]);
  const ownLight = normalizePlayer(state.current_player) === 0 ? new Set(whiteLight) : new Set(blackLight);
  const legalMoves = canInteract ? moraineMoves(session?.legal_actions ?? [], occupied, ownLight) : [];

  return {
    scoreHtml: `
      <span class="score-pill is-light">White L ${whiteLight.length}</span>
      <span class="score-pill is-stack">White H ${whiteHeavy.length}</span>
      <span class="score-pill is-dark">Black L ${blackLight.length}</span>
      <span class="score-pill is-stack">Black H ${blackHeavy.length}</span>
    `,
    html: `
      <div class="novel-frame moraine-frame">
        <svg class="novel-board-svg moraine-board" viewBox="0 0 600 600" role="img" aria-label="Moraine board">
          <defs>
            <linearGradient id="moraine-table" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#dce4df" />
              <stop offset="58%" stop-color="#b5c0b8" />
              <stop offset="100%" stop-color="#829188" />
            </linearGradient>
            <marker id="moraine-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(33, 101, 87, 0.72)" />
            </marker>
          </defs>
          <rect x="44" y="44" width="512" height="512" rx="24" fill="url(#moraine-table)" />
          ${renderMoraineCells()}
          ${renderMoraineLast(state.last_from, state.last_to, state.last_stop, state.last_collision, state.last_merged)}
          ${legalMoves.map(renderMoraineAction).join("")}
          ${whiteLight.map((square) => renderMoraineLight(square, "white", square === state.last_to)).join("")}
          ${blackLight.map((square) => renderMoraineLight(square, "black", square === state.last_to)).join("")}
          ${whiteHeavy.map((square) => renderMoraineHeavy(square, "white", square === state.last_to)).join("")}
          ${blackHeavy.map((square) => renderMoraineHeavy(square, "black", square === state.last_to)).join("")}
          ${renderSquareLabels(MORAINE_SIZE, MORAINE_FILES, 44, 64, "novel-label moraine-label")}
        </svg>
      </div>
    `,
  };
}

function renderShadowPoint(session: SessionLike | null, canInteract: boolean): BoardRender {
  const state = isShadowPointState(session?.position.state)
    ? session.position.state
    : buildInitialShadowPointState();
  const whiteStones = sortedUniqueSquares(state.white_stones, SHADOW_POINT_CELLS);
  const blackStones = sortedUniqueSquares(state.black_stones, SHADOW_POINT_CELLS);
  const occupied = new Set([...whiteStones, ...blackStones]);
  const shadowed = new Set(
    normalizeSquares(state.shadowed, SHADOW_POINT_CELLS, () =>
      computeShadowPointShadows(occupied),
    ),
  );
  const legalMoves = canInteract ? shadowPointMoves(session?.legal_actions ?? []) : [];

  return {
    scoreHtml: `
      <span class="score-pill is-light">White ${whiteStones.length}</span>
      <span class="score-pill is-dark">Black ${blackStones.length}</span>
      <span class="score-pill is-shadow">Shadows ${shadowed.size}</span>
    `,
    html: `
      <div class="novel-frame shadow-point-frame">
        <svg class="novel-board-svg shadow-point-board" viewBox="0 0 680 680" role="img" aria-label="Shadow-Point board">
          <defs>
            <linearGradient id="shadow-point-table" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#efe2c3" />
              <stop offset="58%" stop-color="#cfbc91" />
              <stop offset="100%" stop-color="#9d875f" />
            </linearGradient>
            <radialGradient id="shadow-point-white" cx="35%" cy="24%" r="74%">
              <stop offset="0%" stop-color="#fffdf3" />
              <stop offset="68%" stop-color="#e8dfc6" />
              <stop offset="100%" stop-color="#b7a780" />
            </radialGradient>
            <radialGradient id="shadow-point-black" cx="34%" cy="24%" r="74%">
              <stop offset="0%" stop-color="#5e6762" />
              <stop offset="65%" stop-color="#191f1c" />
              <stop offset="100%" stop-color="#050706" />
            </radialGradient>
            <pattern id="shadow-point-novel-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(30,39,35,0.34)" stroke-width="3" />
            </pattern>
          </defs>
          <rect x="44" y="44" width="592" height="592" rx="24" fill="url(#shadow-point-table)" />
          ${renderShadowPointCells(shadowed, new Set(legalMoves.map((move) => move.square)))}
          ${renderShadowPointCenter()}
          ${state.last_action == null ? "" : renderShadowPointLast(state.last_action)}
          ${legalMoves.map((move) => renderSquareAction("shadow-point-action", move, shadowPointPoint(move.square), 20)).join("")}
          ${whiteStones.map((square) => renderShadowPointStone(square, "white", square === state.last_action)).join("")}
          ${blackStones.map((square) => renderShadowPointStone(square, "black", square === state.last_action)).join("")}
          ${renderSquareLabels(SHADOW_POINT_SIZE, SHADOW_POINT_FILES, 44, 49.3333333333, "novel-label shadow-point-label")}
        </svg>
      </div>
    `,
  };
}

function renderChess(session: SessionLike | null, canInteract: boolean): BoardRender {
  const state = isChessState(session?.position.state)
    ? session.position.state
    : buildInitialChessState();
  const legalMoves = canInteract ? chessMoves(session?.legal_actions ?? []) : [];
  const lastMove = chessMoveFromLabel(
    typeof state.last_move === "string" ? state.last_move : state.last_move?.uci ?? "",
    null,
  );
  const pieces = chessPieces(state);

  return {
    scoreHtml: `
      <span class="score-pill is-light">White ${chessPieceCount(state.white)}</span>
      <span class="score-pill is-dark">Black ${chessPieceCount(state.black)}</span>
      <span class="score-pill is-vector">Moves ${legalMoves.length}</span>
      ${state.result && state.result !== "*" ? `<span class="score-pill is-stack">${escapeHtml(state.result)}</span>` : ""}
    `,
    html: `
      <div class="novel-frame chess-frame">
        <svg class="novel-board-svg chess-board" viewBox="0 0 600 600" role="img" aria-label="Chess board">
          <defs>
            <marker id="chess-novel-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(33, 101, 87, 0.72)" />
            </marker>
          </defs>
          <rect x="44" y="44" width="512" height="512" rx="24" class="chess-table" />
          ${renderChessSquares(lastMove)}
          ${lastMove ? renderChessLast(lastMove) : ""}
          ${legalMoves.map(renderChessAction).join("")}
          ${pieces.map(renderChessPiece).join("")}
          ${renderSquareLabels(CHESS_SIZE, CHESS_FILES, 44, 64, "novel-label chess-label")}
        </svg>
      </div>
    `,
  };
}

function renderVector5(session: SessionLike | null, canInteract: boolean): BoardRender {
  const state = isVector5State(session?.position.state)
    ? session.position.state
    : buildInitialVector5State();
  const validSquares = normalizeSquares(state.valid_squares, HEX_CELLS, buildValidHexSquares);
  const perimeterSquares = normalizeSquares(state.perimeter_squares, HEX_CELLS, () =>
    validSquares.filter((square) => hexRadius(...squareToAxial(square)) === HEX_RADIUS),
  );
  const occupied = new Set([...state.black_stones, ...state.white_stones]);
  const legalMoves = canInteract ? vectorMoves(session?.legal_actions ?? [], occupied) : [];
  const blackSet = new Set(state.black_stones);
  const whiteSet = new Set(state.white_stones);

  return {
    scoreHtml: `
      <span class="score-pill is-dark">Black ${state.black_stones.length}</span>
      <span class="score-pill is-light">White ${state.white_stones.length}</span>
      <span class="score-pill is-vector">Vectors ${legalMoves.length}</span>
    `,
    html: `
      <div class="novel-frame vector5-frame">
        <svg class="novel-board-svg vector5-board" viewBox="0 0 700 620" role="img" aria-label="Vector5 board">
          <defs>
            <radialGradient id="vector-table" cx="48%" cy="38%" r="72%">
              <stop offset="0%" stop-color="#eee1bd" />
              <stop offset="72%" stop-color="#c2ad78" />
              <stop offset="100%" stop-color="#927746" />
            </radialGradient>
            <marker id="vector-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(112, 70, 30, 0.74)" />
            </marker>
          </defs>
          ${renderHexBackground(perimeterSquares, "url(#vector-table)", "rgba(77,56,30,0.34)")}
          ${renderHexGrid(validSquares, "rgba(67,49,25,0.24)")}
          ${renderHexLabels(perimeterSquares, "novel-label vector5-label", 23)}
          ${renderVectorLast(state.last_entry, state.last_to)}
          ${legalMoves.map(renderVectorAction).join("")}
          ${validSquares.map((square) => renderVectorPoint(square, blackSet, whiteSet, state.last_to)).join("")}
        </svg>
      </div>
    `,
  };
}

function renderGyre(
  session: SessionLike | null,
  canInteract: boolean,
  controlState: GyreControlState | null,
): BoardRender {
  const state = isGyreState(session?.position.state) ? session.position.state : buildInitialGyreState();
  const validSquares = normalizeSquares(state.valid_squares, HEX_CELLS, buildValidHexSquares);
  const boardSquares = normalizeSquares(state.board_squares, HEX_CELLS, buildValidHexSquares);
  const blockedSquares = normalizeSquares(state.blocked_squares, HEX_CELLS);
  const perimeterSquares = normalizeSquares(state.perimeter_squares, HEX_CELLS, () =>
    validSquares.filter((square) => hexRadius(...squareToAxial(square)) === HEX_RADIUS),
  );
  const boardPerimeterSquares = boardSquares.filter(
    (square) => hexRadius(...squareToAxial(square)) === HEX_RADIUS,
  );
  const legalMoves = canInteract ? gyreMoves(session?.legal_actions ?? []) : [];

  return {
    scoreHtml: `
      <span class="score-pill is-dark">Onyx ${state.onyx_tiles.length}/10</span>
      <span class="score-pill is-light">Alabaster ${state.alabaster_tiles.length}/10</span>
      <span class="score-pill is-gyre">Moves ${legalMoves.length}</span>
      ${blockedSquares.length ? `<span class="score-pill is-warm">Blocks ${blockedSquares.length}</span>` : ""}
    `,
    html: `
      <div class="novel-frame gyre-frame">
        <svg class="novel-board-svg gyre-board" viewBox="0 0 700 620" role="img" aria-label="Gyre board">
          <defs>
            <radialGradient id="gyre-table" cx="45%" cy="36%" r="74%">
              <stop offset="0%" stop-color="#dce2d2" />
              <stop offset="64%" stop-color="#a0b09a" />
              <stop offset="100%" stop-color="#64796d" />
            </radialGradient>
          </defs>
          ${renderHexBackground(boardPerimeterSquares.length ? boardPerimeterSquares : perimeterSquares, "url(#gyre-table)", "rgba(35,54,44,0.38)")}
          ${renderHexCells(validSquares)}
          ${renderHexGrid(validSquares, "rgba(18,37,30,0.16)")}
          ${renderGyreBlockedCells(blockedSquares)}
          ${renderGyreLast(state.last_action_type, state.last_anchor, state.last_from, state.last_to)}
          ${state.onyx_tiles.map((tile) => renderGyreTile(tile, "onyx", tile.includes(state.last_to ?? -1))).join("")}
          ${state.alabaster_tiles.map((tile) => renderGyreTile(tile, "alabaster", tile.includes(state.last_to ?? -1))).join("")}
          ${canInteract ? renderGyreControls(legalMoves, controlState) : ""}
          ${renderHexLabels(perimeterSquares, "novel-label gyre-label", 27)}
        </svg>
      </div>
    `,
  };
}

function renderTwinFlames(
  session: SessionLike | null,
  canInteract: boolean,
  controlState: TwinFlamesControlState | null,
): BoardRender {
  const state = isTwinFlamesState(session?.position.state)
    ? session.position.state
    : buildInitialTwinFlamesState();
  const blackStones = new Set(sortedUniqueSquares(state.black_stones, TWIN_FLAMES_CELLS));
  const whiteStones = new Set(sortedUniqueSquares(state.white_stones, TWIN_FLAMES_CELLS));
  const blockers = new Set(sortedUniqueSquares(state.blockers, TWIN_FLAMES_CELLS));
  const lastPlacements = normalizeTwinFlamesPlacements(state.last_placements);
  const lastSquares = new Set(lastPlacements.map((placement) => placement.square));
  const legalMoves = canInteract ? twinFlamesMoves(session?.legal_actions ?? []) : [];
  const blackScore = twinFlamesScore([...blackStones]);
  const whiteScore = twinFlamesScore([...whiteStones]);

  return {
    scoreHtml: `
      <span class="score-pill is-dark">Black ${blackScore}</span>
      <span class="score-pill is-light">White ${whiteScore}</span>
      <span class="score-pill is-gyre">Moves ${legalMoves.length}</span>
      ${blockers.size ? `<span class="score-pill is-warm">Blocks ${blockers.size}</span>` : ""}
    `,
    html: `
      <div class="novel-frame twin-flames-frame">
        <svg class="novel-board-svg twin-flames-board" viewBox="0 0 700 620" role="img" aria-label="Twin Flames board">
          <defs>
            <radialGradient id="twin-flames-table" cx="48%" cy="36%" r="72%">
              <stop offset="0%" stop-color="#f0dfb7" />
              <stop offset="68%" stop-color="#caa96b" />
              <stop offset="100%" stop-color="#8e7043" />
            </radialGradient>
          </defs>
          ${renderTwinFlamesTable()}
          ${buildTwinFlamesSquares().map((square) => renderTwinFlamesCell(square)).join("")}
          ${[...blockers].map(renderTwinFlamesBlocker).join("")}
          ${renderTwinFlamesLast(lastPlacements)}
          ${[...blackStones].map((square) => renderTwinFlamesStone(square, BLACK, lastSquares.has(square))).join("")}
          ${[...whiteStones].map((square) => renderTwinFlamesStone(square, WHITE, lastSquares.has(square))).join("")}
          ${canInteract ? renderTwinFlamesControls(legalMoves, controlState, blackStones, whiteStones, blockers) : ""}
          ${renderTwinFlamesLabels()}
        </svg>
      </div>
    `,
  };
}

function renderEclipticCells(
  whiteLight: Set<number>,
  blackLight: Set<number>,
  legalSquares: Set<number>,
): string {
  const parts: string[] = [];
  for (let rank = ECLIPTIC_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < ECLIPTIC_SIZE; file += 1) {
      const square = rank * ECLIPTIC_SIZE + file;
      const point = eclipticRect(square);
      const parity = (rank + file) % 2 === 0;
      parts.push(`
        <rect x="${point.x}" y="${point.y}" width="64" height="64" fill="${parity ? "rgba(255,255,255,0.05)" : "rgba(0,0,0,0.08)"}" stroke="rgba(247,229,166,0.08)" />
        ${blackLight.has(square) ? `<rect x="${point.x + 6}" y="${point.y + 6}" width="52" height="52" rx="13" class="ecliptic-black-light" />` : ""}
        ${whiteLight.has(square) ? `<rect x="${point.x + 10}" y="${point.y + 10}" width="44" height="44" rx="12" class="ecliptic-white-light" />` : ""}
        ${legalSquares.has(square) ? `<rect x="${point.x + 13}" y="${point.y + 13}" width="38" height="38" rx="12" class="novel-square-halo" />` : ""}
      `);
    }
  }
  return parts.join("");
}

function renderEclipticBeams(obelisks: number[], occupied: Set<number>, tone: "white" | "black"): string {
  const parts: string[] = [];
  for (const source of obelisks) {
    const sourcePoint = eclipticPoint(source);
    const [sourceRank, sourceFile] = squareCoords(source, ECLIPTIC_SIZE);
    for (const [rankDelta, fileDelta] of ECLIPTIC_DIRECTIONS) {
      let rank = sourceRank + rankDelta;
      let file = sourceFile + fileDelta;
      let lastEmpty: number | null = null;
      while (rank >= 0 && rank < ECLIPTIC_SIZE && file >= 0 && file < ECLIPTIC_SIZE) {
        const square = rank * ECLIPTIC_SIZE + file;
        if (occupied.has(square)) break;
        lastEmpty = square;
        rank += rankDelta;
        file += fileDelta;
      }
      if (lastEmpty !== null) {
        const target = eclipticPoint(lastEmpty);
        parts.push(`<line x1="${sourcePoint.x}" y1="${sourcePoint.y}" x2="${target.x}" y2="${target.y}" class="ecliptic-beam ecliptic-beam-${tone}" />`);
      }
    }
  }
  return parts.join("");
}

function renderEclipticObelisk(square: number, tone: "white" | "black", isLast: boolean): string {
  const { x, y } = eclipticPoint(square);
  return `
    <g class="ecliptic-obelisk ecliptic-obelisk-${tone}" transform="translate(${x} ${y})">
      <ellipse cx="0" cy="18" rx="23" ry="8" class="piece-shadow" />
      <path d="M 0 -30 L 18 -10 L 13 20 L -13 20 L -18 -10 Z" fill="url(#ecliptic-${tone}-piece)" />
      <path d="M 0 -30 L 0 20" class="piece-shine" />
      ${isLast ? '<circle r="31" class="novel-last-ring" />' : ""}
    </g>
  `;
}

function renderSquareAction(
  className: string,
  move: LegalAction,
  point: { x: number; y: number },
  radius: number,
): string {
  return `
    <g class="${className} novel-action-target" data-action="${move.action}" tabindex="0" role="button" aria-label="${escapeAttr(move.label)}">
      <circle cx="${point.x}" cy="${point.y}" r="${radius}" class="novel-action-hit" />
      <title>${escapeHtml(move.label)}</title>
    </g>
  `;
}

function renderBraceCells(captured: Set<number>): string {
  const parts: string[] = [];
  for (let rank = BRACE_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < BRACE_SIZE; file += 1) {
      const square = rank * BRACE_SIZE + file;
      const { x, y } = braceRect(square);
      const parity = (rank + file) % 2 === 0;
      parts.push(`
        <rect x="${x}" y="${y}" width="57.3333333333" height="57.3333333333" fill="${parity ? "rgba(255,255,255,0.15)" : "rgba(49,44,31,0.08)"}" stroke="rgba(67,58,39,0.18)" />
        ${captured.has(square) ? `<rect x="${x + 7}" y="${y + 7}" width="43.3333333333" height="43.3333333333" rx="11" class="brace-capture-square" />` : ""}
      `);
    }
  }
  return parts.join("");
}

function renderBraceAction(move: SlideMove): string {
  const from = bracePoint(move.from);
  const to = bracePoint(move.to);
  return `
    <g class="novel-action-target brace-action" data-action="${move.action}" tabindex="0" role="button" aria-label="${escapeAttr(move.label)}">
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-action-rail" />
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="brace-action-line" marker-end="url(#brace-arrow)" />
      <circle cx="${from.x}" cy="${from.y}" r="5" class="brace-source-dot" />
      <rect x="${to.x - 13}" y="${to.y - 13}" width="26" height="26" rx="5" transform="rotate(45 ${to.x} ${to.y})" class="brace-destination" />
      <title>${escapeHtml(move.label)}</title>
    </g>
  `;
}

function renderBraceLastMove(fromSquare: number | null, toSquare: number | null): string {
  if (fromSquare === null || toSquare === null) return "";
  const from = bracePoint(fromSquare);
  const to = bracePoint(toSquare);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="9" class="novel-last-from" />
    <circle cx="${to.x}" cy="${to.y}" r="24" class="novel-last-to" />
  `;
}

function renderBracePillar(square: number, isLast: boolean): string {
  const { x, y } = bracePoint(square);
  return `
    <g class="brace-pillar-piece">
      <rect x="${x - 19}" y="${y - 19}" width="38" height="38" rx="7" fill="url(#brace-pillar-fill)" />
      <path d="M ${x - 15} ${y - 10} L ${x + 15} ${y - 15} L ${x + 10} ${y + 14} L ${x - 14} ${y + 12} Z" class="piece-shine-fill" />
      ${isLast ? `<rect x="${x - 25}" y="${y - 25}" width="50" height="50" rx="11" class="novel-last-box" />` : ""}
    </g>
  `;
}

function renderMoraineCells(): string {
  const parts: string[] = [];
  for (let rank = MORAINE_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < MORAINE_SIZE; file += 1) {
      const square = rank * MORAINE_SIZE + file;
      const { x, y } = moraineRect(square);
      const parity = (rank + file) % 2 === 0;
      parts.push(`
        <rect x="${x}" y="${y}" width="64" height="64" fill="${parity ? "rgba(255,255,255,0.18)" : "rgba(26,45,38,0.08)"}" stroke="rgba(34,52,45,0.17)" />
      `);
    }
  }
  return parts.join("");
}

function renderMoraineAction(move: MoraineMove): string {
  const from = morainePoint(move.from);
  const to = morainePoint(move.to);
  return `
    <g class="novel-action-target moraine-action" data-action="${move.action}" tabindex="0" role="button" aria-label="${escapeAttr(move.label)}">
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-action-rail" />
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="moraine-action-line ${move.merge ? "moraine-action-line-merge" : ""}" marker-end="url(#moraine-arrow)" />
      <circle cx="${from.x}" cy="${from.y}" r="5" class="moraine-source-dot" />
      ${move.merge
        ? `<circle cx="${to.x}" cy="${to.y}" r="24" class="moraine-merge-target" />`
        : `<rect x="${to.x - 13}" y="${to.y - 13}" width="26" height="26" rx="5" transform="rotate(45 ${to.x} ${to.y})" class="moraine-destination" />`
      }
      <title>${escapeHtml(move.label)}</title>
    </g>
  `;
}

function renderMoraineLast(
  fromSquare: number | null,
  toSquare: number | null,
  stopSquare: number | null,
  collisionSquare: number | null,
  merged: boolean,
): string {
  if (fromSquare === null || toSquare === null) return "";
  const from = morainePoint(fromSquare);
  const to = morainePoint(toSquare);
  const stop = stopSquare === null ? null : morainePoint(stopSquare);
  const collision = collisionSquare === null ? null : morainePoint(collisionSquare);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="9" class="novel-last-from" />
    ${stop && (stop.x !== to.x || stop.y !== to.y) ? `<circle cx="${stop.x}" cy="${stop.y}" r="12" class="moraine-last-stop" />` : ""}
    ${collision && !merged ? `<circle cx="${collision.x}" cy="${collision.y}" r="18" class="moraine-last-collision" />` : ""}
    <circle cx="${to.x}" cy="${to.y}" r="${merged ? 28 : 23}" class="novel-last-to" />
  `;
}

function renderMoraineLight(square: number, tone: "black" | "white", isLast: boolean): string {
  const { x, y } = morainePoint(square);
  return `
    <g class="moraine-disc moraine-disc-${tone}">
      <ellipse cx="${x}" cy="${y + 7}" rx="19" ry="6" class="moraine-piece-shadow" />
      <circle cx="${x}" cy="${y}" r="20" class="moraine-disc-fill" />
      <circle cx="${x - 6}" cy="${y - 7}" r="5" class="moraine-disc-shine" />
      ${isLast ? `<circle cx="${x}" cy="${y}" r="28" class="novel-last-ring" />` : ""}
    </g>
  `;
}

function renderMoraineHeavy(square: number, tone: "black" | "white", isLast: boolean): string {
  const { x, y } = morainePoint(square);
  return `
    <g class="moraine-disc moraine-disc-${tone} moraine-disc-heavy">
      <ellipse cx="${x}" cy="${y + 12}" rx="23" ry="7" class="moraine-piece-shadow" />
      <circle cx="${x}" cy="${y + 5}" r="21" class="moraine-disc-fill" />
      <circle cx="${x}" cy="${y - 5}" r="21" class="moraine-disc-fill" />
      <path d="M ${x - 15} ${y - 11} C ${x - 6} ${y - 18}, ${x + 9} ${y - 17}, ${x + 16} ${y - 8}" class="moraine-stack-shine" />
      ${isLast ? `<circle cx="${x}" cy="${y}" r="31" class="novel-last-ring" />` : ""}
    </g>
  `;
}

function renderShadowPointCells(shadowed: Set<number>, legalSquares: Set<number>): string {
  const parts: string[] = [];
  for (let rank = SHADOW_POINT_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < SHADOW_POINT_SIZE; file += 1) {
      const square = rank * SHADOW_POINT_SIZE + file;
      const { x, y } = shadowPointRect(square);
      const parity = (rank + file) % 2 === 0;
      parts.push(`
        <rect x="${x}" y="${y}" width="49.3333333333" height="49.3333333333" fill="${parity ? "rgba(255,255,255,0.16)" : "rgba(54,42,27,0.08)"}" stroke="rgba(63,48,29,0.16)" />
        ${shadowed.has(square) ? `<rect x="${x + 5}" y="${y + 5}" width="39.3333333333" height="39.3333333333" rx="9" class="shadow-point-shadow" />` : ""}
        ${legalSquares.has(square) ? `<circle cx="${x + 24.6666666667}" cy="${y + 24.6666666667}" r="5" class="shadow-point-legal-dot" />` : ""}
      `);
    }
  }
  return parts.join("");
}

function renderShadowPointCenter(): string {
  return `
    <circle cx="340" cy="340" r="7" class="shadow-point-center-dot" />
    <circle cx="340" cy="340" r="15" class="shadow-point-center-ring" />
  `;
}

function renderShadowPointLast(square: number): string {
  const from = shadowPointPoint(square);
  const to = shadowPointPoint(reflectShadowPointSquare(square));
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="shadow-point-last-link" />
    <circle cx="${from.x}" cy="${from.y}" r="24" class="novel-last-to" />
    <circle cx="${to.x}" cy="${to.y}" r="18" class="shadow-point-last-shadow" />
  `;
}

function renderShadowPointStone(square: number, tone: "black" | "white", isLast: boolean): string {
  const { x, y } = shadowPointPoint(square);
  return `
    <g class="shadow-point-stone shadow-point-stone-${tone}">
      <ellipse cx="${x}" cy="${y + 9}" rx="17" ry="5" class="shadow-point-stone-shadow" />
      <circle cx="${x}" cy="${y}" r="18" class="shadow-point-stone-fill" />
      <circle cx="${x - 6}" cy="${y - 7}" r="4.5" class="round-stone-shine" />
      ${isLast ? `<circle cx="${x}" cy="${y}" r="25" class="novel-last-ring" />` : ""}
    </g>
  `;
}

type ChessMove = LegalAction & {
  from: string;
  to: string;
  promotion: string | null;
};

type ChessPiece = {
  color: "white" | "black";
  key: (typeof CHESS_PIECE_KEYS)[number];
  square: string;
};

function chessMoves(actions: LegalAction[]): ChessMove[] {
  return actions
    .map((entry) => chessMoveFromLabel(entry.label, entry.action))
    .filter((entry): entry is ChessMove => entry !== null);
}

function chessMoveFromLabel(label: string, action: number | null): ChessMove | null {
  const match = String(label || "").trim().toLowerCase().match(/^([a-h][1-8])([a-h][1-8])([qrbn])?$/);
  if (!match) {
    return null;
  }
  return {
    action: action ?? -1,
    label,
    from: match[1],
    to: match[2],
    promotion: match[3] ?? null,
  };
}

function chessPieces(state: ChessState): ChessPiece[] {
  const pieces: ChessPiece[] = [];
  for (const color of ["white", "black"] as const) {
    const side = state[color];
    for (const key of CHESS_PIECE_KEYS) {
      for (const square of normalizeChessSquares(side[key])) {
        pieces.push({ color, key, square });
      }
    }
  }
  return pieces;
}

function normalizeChessSquares(values: unknown): string[] {
  return (Array.isArray(values) ? values : [])
    .map((value) => String(value || "").trim().toLowerCase())
    .filter((value) => /^[a-h][1-8]$/.test(value));
}

function chessPieceCount(side: ChessSideState): number {
  return CHESS_PIECE_KEYS.reduce((total, key) => total + normalizeChessSquares(side[key]).length, 0);
}

function renderChessSquares(lastMove: ChessMove | null): string {
  const lastSquares = new Set(lastMove ? [lastMove.from, lastMove.to] : []);
  const parts: string[] = [];
  for (let rank = CHESS_SIZE - 1; rank >= 0; rank -= 1) {
    for (let file = 0; file < CHESS_SIZE; file += 1) {
      const square = `${String.fromCharCode("a".charCodeAt(0) + file)}${rank + 1}`;
      const { x, y } = chessRect(square);
      const tone = (rank + file) % 2 === 0 ? "dark" : "light";
      parts.push(
        `<rect x="${x}" y="${y}" width="64" height="64" class="chess-square chess-square-${tone} ${lastSquares.has(square) ? "chess-square-last" : ""}" />`,
      );
    }
  }
  return parts.join("");
}

function renderChessAction(move: ChessMove): string {
  const from = chessPoint(move.from);
  const to = chessPoint(move.to);
  const promotion = move.promotion
    ? `<text x="${to.x}" y="${to.y + 5}" text-anchor="middle" class="chess-promotion-label">${escapeHtml(move.promotion.toUpperCase())}</text>`
    : "";
  return `
    <g class="novel-action-target chess-action" data-action="${move.action}" tabindex="0" role="button" aria-label="${escapeAttr(move.label)}">
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-action-rail" />
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="chess-action-line" marker-end="url(#chess-novel-arrow)" />
      <circle cx="${from.x}" cy="${from.y}" r="5" class="chess-action-source" />
      <circle cx="${to.x}" cy="${to.y}" r="16" class="chess-action-destination" />
      ${promotion}
      <title>${escapeHtml(move.label)}</title>
    </g>
  `;
}

function renderChessLast(move: ChessMove): string {
  const from = chessPoint(move.from);
  const to = chessPoint(move.to);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="9" class="novel-last-from" />
    <circle cx="${to.x}" cy="${to.y}" r="24" class="novel-last-to" />
  `;
}

function renderChessPiece(piece: ChessPiece): string {
  const { x, y } = chessPoint(piece.square);
  const glyph = CHESS_GLYPHS[piece.color][piece.key];
  return `
    <g class="chess-piece chess-piece-${piece.color}">
      <ellipse cx="${x}" cy="${y + 16}" rx="21" ry="7" class="chess-piece-shadow" />
      <circle cx="${x}" cy="${y + 3}" r="24" class="chess-piece-disc" />
      <text x="${x}" y="${y + 12}" text-anchor="middle" class="chess-piece-glyph">${glyph}</text>
    </g>
  `;
}

function renderRoundStone(
  square: number,
  tone: "black" | "white",
  family: "brace" | "vector",
  isLast: boolean,
): string {
  const point = family === "brace" ? bracePoint(square) : hexPoint(square);
  const radius = family === "brace" ? 20 : 18;
  return `
    <g class="round-stone round-stone-${tone}">
      <circle cx="${point.x}" cy="${point.y}" r="${radius}" class="round-stone-fill" />
      <circle cx="${point.x - 6}" cy="${point.y - 7}" r="5" class="round-stone-shine" />
      ${isLast ? `<circle cx="${point.x}" cy="${point.y}" r="${radius + 8}" class="novel-last-ring" />` : ""}
    </g>
  `;
}

function renderHexBackground(perimeterSquares: number[], fill: string, stroke: string): string {
  const points = perimeterSquares
    .filter(isCornerHex)
    .sort((a, b) => cornerAngle(a) - cornerAngle(b))
    .map((square) => {
      const point = hexPoint(square);
      return `${point.x},${point.y}`;
    })
    .join(" ");
  return `<polygon points="${points}" fill="${fill}" stroke="${stroke}" stroke-width="5" />`;
}

function renderHexGrid(validSquares: number[], stroke: string): string {
  const valid = new Set(validSquares);
  const parts: string[] = [];
  for (const square of validSquares) {
    const from = hexPoint(square);
    for (const direction of HEX_GRID_DIRECTIONS) {
      const neighbor = hexStep(square, direction);
      if (neighbor === null || !valid.has(neighbor)) continue;
      const to = hexPoint(neighbor);
      parts.push(`<line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" stroke="${stroke}" stroke-width="1.4" />`);
    }
  }
  return parts.join("");
}

function renderHexCells(validSquares: number[]): string {
  return validSquares
    .map((square) => {
      const point = hexPoint(square);
      const [q, r] = squareToAxial(square);
      const tone = (q - r + 24) % 3;
      const fill =
        tone === 0
          ? "rgba(255,255,255,0.16)"
          : tone === 1
            ? "rgba(21,41,32,0.08)"
            : "rgba(193,143,47,0.08)";
      return `<polygon points="${hexPoints(point, 29)}" fill="${fill}" stroke="rgba(30,47,39,0.2)" stroke-width="1" />`;
    })
    .join("");
}

function renderHexLabels(perimeterSquares: number[], className: string, offset: number): string {
  return perimeterSquares
    .map((square) => {
      const point = hexPoint(square);
      const dx = point.x - 350;
      const dy = point.y - 310;
      const length = Math.max(Math.hypot(dx, dy), 1);
      const x = point.x + (dx / length) * offset;
      const y = point.y + (dy / length) * offset + 4;
      return `<text x="${x}" y="${y}" text-anchor="middle" class="${className}">${escapeHtml(hexSquareName(square))}</text>`;
    })
    .join("");
}

function renderVectorLast(entry: number | null, toSquare: number | null): string {
  if (entry === null || toSquare === null) return "";
  const from = hexPoint(entry);
  const to = hexPoint(toSquare);
  return `
    <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="novel-last-line" />
    <circle cx="${from.x}" cy="${from.y}" r="9" class="novel-last-from" />
    <circle cx="${to.x}" cy="${to.y}" r="23" class="novel-last-to" />
  `;
}

function renderVectorAction(move: VectorMove): string {
  const entry = hexPoint(move.entry);
  const stop = hexPoint(move.to);
  return `
    <g class="novel-action-target vector-action" data-action="${move.action}" tabindex="0" role="button" aria-label="${escapeAttr(move.label)}">
      ${move.entry === move.to ? "" : `<line x1="${entry.x}" y1="${entry.y}" x2="${stop.x}" y2="${stop.y}" class="novel-action-rail" />`}
      ${move.entry === move.to ? "" : `<line x1="${entry.x}" y1="${entry.y}" x2="${stop.x}" y2="${stop.y}" class="vector-action-line" marker-end="url(#vector-arrow)" />`}
      <circle cx="${entry.x}" cy="${entry.y}" r="6" class="vector-entry-dot" />
      <rect x="${stop.x - 12}" y="${stop.y - 12}" width="24" height="24" rx="5" transform="rotate(45 ${stop.x} ${stop.y})" class="vector-stop" />
      <title>${escapeHtml(move.label)}</title>
    </g>
  `;
}

function renderVectorPoint(
  square: number,
  blackSet: Set<number>,
  whiteSet: Set<number>,
  lastTo: number | null,
): string {
  if (blackSet.has(square)) {
    return renderRoundStone(square, "black", "vector", square === lastTo);
  }
  if (whiteSet.has(square)) {
    return renderRoundStone(square, "white", "vector", square === lastTo);
  }
  const point = hexPoint(square);
  return `<circle cx="${point.x}" cy="${point.y}" r="4" class="hex-empty-dot" />`;
}

function renderTwinFlamesTable(): string {
  const corners = [0, 5, 34, 64, 69, 35]
    .map((square) => {
      const point = twinFlamesPoint(square);
      return `${point.x},${point.y}`;
    })
    .join(" ");
  return `<polygon points="${corners}" fill="url(#twin-flames-table)" stroke="rgba(89,60,28,0.38)" stroke-width="5" />`;
}

function renderTwinFlamesCell(square: number): string {
  const point = twinFlamesPoint(square);
  const [row, col] = twinFlamesCoords(square);
  const tone = (row + col) % 3;
  const fill =
    tone === 0
      ? "rgba(255,255,255,0.18)"
      : tone === 1
        ? "rgba(43,35,25,0.07)"
        : "rgba(154,103,36,0.08)";
  return `<polygon points="${hexPoints(point, 29)}" class="twin-flames-cell" fill="${fill}" />`;
}

function renderTwinFlamesBlocker(square: number): string {
  const point = twinFlamesPoint(square);
  const label = `${twinFlamesSquareName(square)} blocker`;
  return `
    <g class="twin-flames-blocker" aria-label="${escapeAttr(label)}">
      <polygon points="${starPoints(point, 28, 14, 6)}" class="twin-flames-blocker-star" />
      <title>${escapeHtml(label)}</title>
    </g>
  `;
}

function renderTwinFlamesStone(square: number, piece: number, isLast: boolean): string {
  const point = twinFlamesPoint(square);
  const tone = piece === BLACK ? "black" : "white";
  const label = `${piece === BLACK ? "Black" : "White"} at ${twinFlamesSquareName(square)}`;
  return `
    <g class="twin-flames-stone twin-flames-stone-${tone}" aria-label="${escapeAttr(label)}">
      <polygon points="${hexPoints(point, 24)}" class="twin-flames-stone-fill" />
      ${piece === WHITE ? `<circle cx="${point.x - 7}" cy="${point.y - 8}" r="5" class="round-stone-shine" />` : ""}
      ${isLast ? `<circle cx="${point.x}" cy="${point.y}" r="31" class="novel-last-ring" />` : ""}
      <title>${escapeHtml(label)}</title>
    </g>
  `;
}

function renderTwinFlamesLast(placements: TwinFlamesPlacement[]): string {
  if (!placements.length) return "";
  return placements
    .map((placement) => {
      const point = twinFlamesPoint(placement.square);
      return `<circle cx="${point.x}" cy="${point.y}" r="32" class="twin-flames-last-target" />`;
    })
    .join("");
}

function renderTwinFlamesControls(
  legalMoves: TwinFlamesMove[],
  controlState: TwinFlamesControlState | null,
  blackStones: Set<number>,
  whiteStones: Set<number>,
  blockers: Set<number>,
): string {
  void controlState;
  void blackStones;
  void whiteStones;
  void blockers;
  return legalMoves
    .filter((move) => move.placements.length === 1)
    .map((move) => renderTwinFlamesPlacementTarget(move.placements[0], move, "direct"))
    .join("");
}

function renderTwinFlamesPlacementTarget(
  placement: TwinFlamesPlacement,
  move: TwinFlamesMove,
  mode: "direct" | "confirm",
): string {
  const point = twinFlamesPlacementPoint(placement);
  const color = placement.piece === BLACK ? "black" : "white";
  const label = mode === "direct" ? move.label : `Finish with ${move.label}`;
  return `
    <g class="novel-action-target twin-flames-control twin-flames-target twin-flames-target-${color}" data-action="${move.action}" tabindex="0" role="button" aria-label="${escapeAttr(label)}">
      <circle cx="${point.x}" cy="${point.y}" r="14" class="twin-flames-choice-hit" />
      <circle cx="${point.x}" cy="${point.y}" r="9" class="twin-flames-choice-dot" />
      <title>${escapeHtml(label)}</title>
    </g>
  `;
}

function renderTwinFlamesLabels(): string {
  return buildTwinFlamesSquares()
    .filter((square) => twinFlamesIsEdge(square))
    .map((square) => {
      const point = twinFlamesPoint(square);
      const dx = point.x - 350;
      const dy = point.y - 310;
      const length = Math.max(Math.hypot(dx, dy), 1);
      const x = point.x + (dx / length) * 27;
      const y = point.y + (dy / length) * 27 + 4;
      return `<text x="${x}" y="${y}" text-anchor="middle" class="novel-label twin-flames-label">${escapeHtml(twinFlamesSquareName(square))}</text>`;
    })
    .join("");
}

function renderGyreControls(
  legalMoves: GyreMove[],
  controlState: GyreControlState | null,
): string {
  const deployChoices = buildGyreDeployChoices(legalMoves);
  const pivotChoices = buildGyrePivotChoices(legalMoves);

  if (controlState?.mode === "deploy") {
    const choice = deployChoices.get(controlState.fixed);
    if (choice) {
      return renderGyreDeploySelection(choice, controlState.hoverTarget);
    }
  }

  if (controlState?.mode === "pivot") {
    const choice = pivotChoices.get(controlState.anchor);
    if (choice && choice.from === controlState.from) {
      return renderGyrePivotSelection(choice, controlState.hoverTarget);
    }
  }

  return [
    [...deployChoices.values()].map(renderGyreDeployStart).join(""),
    [...pivotChoices.values()].map(renderGyrePivotStart).join(""),
  ].join("");
}

function buildGyreDeployChoices(legalMoves: GyreMove[]): Map<number, GyreDeployChoice> {
  const choices = new Map<number, GyreDeployChoice>();
  const addTarget = (fixed: number, target: number, move: GyreMove): void => {
    if (move.type !== "deploy") return;
    const choice = choices.get(fixed) ?? { fixed, targets: [] };
    if (!choice.targets.some((entry) => entry.square === target && entry.action === move.action)) {
      choice.targets.push({ square: target, action: move.action, label: move.label });
    }
    choices.set(fixed, choice);
  };

  for (const move of legalMoves) {
    if (move.type !== "deploy") continue;
    addTarget(move.from, move.to, move);
    addTarget(move.to, move.from, move);
  }

  for (const choice of choices.values()) {
    choice.targets.sort((a, b) => angleAround(choice.fixed, a.square) - angleAround(choice.fixed, b.square));
  }
  return new Map([...choices.entries()].sort((a, b) => a[0] - b[0]));
}

function buildGyrePivotChoices(legalMoves: GyreMove[]): Map<number, GyrePivotChoice> {
  const choices = new Map<number, GyrePivotChoice>();
  for (const move of legalMoves) {
    if (move.type !== "pivot") continue;
    const choice = choices.get(move.anchor) ?? { anchor: move.anchor, from: move.from, targets: [] };
    choice.targets.push({ square: move.to, action: move.action, label: move.label });
    choices.set(move.anchor, choice);
  }

  for (const choice of choices.values()) {
    choice.targets.sort((a, b) => angleAround(choice.anchor, a.square) - angleAround(choice.anchor, b.square));
  }
  return new Map([...choices.entries()].sort((a, b) => a[0] - b[0]));
}

function renderGyreDeployStart(choice: GyreDeployChoice): string {
  const point = hexPoint(choice.fixed);
  const label = `Fix first Gyre hex at ${hexSquareName(choice.fixed)}`;
  return `
    <g class="gyre-control gyre-start gyre-deploy-start" data-gyre-start="deploy" data-gyre-fixed="${choice.fixed}" tabindex="0" role="button" aria-label="${escapeAttr(label)}">
      <circle cx="${point.x}" cy="${point.y}" r="21" class="gyre-start-hit" />
      <circle cx="${point.x}" cy="${point.y}" r="5.5" class="gyre-start-dot" />
      <title>${escapeHtml(label)}</title>
    </g>
  `;
}

function renderGyrePivotStart(choice: GyrePivotChoice): string {
  const anchor = hexPoint(choice.anchor);
  const label = `Anchor Gyre tile at ${hexSquareName(choice.anchor)}`;
  return `
    <g class="gyre-control gyre-start gyre-pivot-start" data-gyre-start="pivot" data-gyre-anchor="${choice.anchor}" data-gyre-from="${choice.from}" tabindex="0" role="button" aria-label="${escapeAttr(label)}">
      <circle cx="${anchor.x}" cy="${anchor.y}" r="29" class="gyre-pivot-start-hit" />
      <circle cx="${anchor.x}" cy="${anchor.y}" r="12" class="gyre-anchor-ring" />
      <title>${escapeHtml(label)}</title>
    </g>
  `;
}

function renderGyreDeploySelection(choice: GyreDeployChoice, hoverTarget: number | null): string {
  const hover = choice.targets.find((target) => target.square === hoverTarget) ?? null;
  return [
    renderGyreOptionLines(choice.fixed, choice.targets, "deploy"),
    hover ? renderGyrePreviewTile(choice.fixed, hover.square, "deploy") : "",
    renderGyreFixedMarker(choice.fixed, "deploy"),
    choice.targets.map((target) => renderGyreConfirmTarget(choice.fixed, target, "deploy")).join(""),
  ].join("");
}

function renderGyrePivotSelection(choice: GyrePivotChoice, hoverTarget: number | null): string {
  const hover = choice.targets.find((target) => target.square === hoverTarget) ?? null;
  return [
    renderGyrePivotCurrent(choice.anchor, choice.from),
    renderGyrePivotOptionArcs(choice.anchor, choice.from, choice.targets),
    hover ? renderGyrePivotPreview(choice.anchor, choice.from, hover.square) : "",
    renderGyreFixedMarker(choice.anchor, "pivot"),
    renderGyreLooseMarker(choice.from),
    choice.targets.map((target) => renderGyreConfirmTarget(choice.anchor, target, "pivot")).join(""),
  ].join("");
}

function renderGyreBlockedCells(blockedSquares: number[]): string {
  return blockedSquares
    .map((square) => {
      const point = hexPoint(square);
      const label = `${hexSquareName(square)} blocked corner`;
      return `
        <g class="gyre-blocked-cell" aria-label="${escapeAttr(label)}">
          <polygon points="${hexPoints(point, 30)}" class="gyre-blocked-plate" />
          <polygon points="${hexPoints(point, 20)}" class="gyre-blocked-core" />
          <line x1="${point.x - 16}" y1="${point.y - 10}" x2="${point.x + 16}" y2="${point.y + 10}" class="gyre-blocked-score" />
          <line x1="${point.x - 16}" y1="${point.y + 10}" x2="${point.x + 16}" y2="${point.y - 10}" class="gyre-blocked-score" />
          <title>${escapeHtml(label)}</title>
        </g>
      `;
    })
    .join("");
}

function renderGyreOptionLines(
  fixed: number,
  targets: GyreTarget[],
  mode: "deploy" | "pivot",
): string {
  const from = hexPoint(fixed);
  return targets
    .map((target) => {
      const to = hexPoint(target.square);
      return `<line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="gyre-option-line gyre-option-line-${mode}" />`;
    })
    .join("");
}

function renderGyrePivotOptionArcs(anchorSquare: number, fromSquare: number, targets: GyreTarget[]): string {
  const anchor = hexPoint(anchorSquare);
  const from = hexPoint(fromSquare);
  return targets
    .map((target) => {
      const to = hexPoint(target.square);
      return `<path d="M ${from.x} ${from.y} Q ${anchor.x} ${anchor.y} ${to.x} ${to.y}" class="gyre-option-arc" />`;
    })
    .join("");
}

function renderGyrePreviewTile(
  fixedSquare: number,
  targetSquare: number,
  mode: "deploy" | "pivot",
): string {
  const fixed = hexPoint(fixedSquare);
  const target = hexPoint(targetSquare);
  return `
    <g class="gyre-preview-tile gyre-preview-tile-${mode}">
      <line x1="${fixed.x}" y1="${fixed.y}" x2="${target.x}" y2="${target.y}" class="gyre-preview-bridge" />
      <polygon points="${hexPoints(fixed, 24)}" class="gyre-preview-end gyre-preview-fixed-end" />
      <polygon points="${hexPoints(target, 24)}" class="gyre-preview-end" />
    </g>
  `;
}

function renderGyrePivotPreview(anchorSquare: number, fromSquare: number, targetSquare: number): string {
  const anchor = hexPoint(anchorSquare);
  const from = hexPoint(fromSquare);
  const target = hexPoint(targetSquare);
  return `
    <path d="M ${from.x} ${from.y} Q ${anchor.x} ${anchor.y} ${target.x} ${target.y}" class="gyre-preview-swing" />
    ${renderGyrePreviewTile(anchorSquare, targetSquare, "pivot")}
  `;
}

function renderGyrePivotCurrent(anchorSquare: number, fromSquare: number): string {
  const anchor = hexPoint(anchorSquare);
  const from = hexPoint(fromSquare);
  return `
    <line x1="${anchor.x}" y1="${anchor.y}" x2="${from.x}" y2="${from.y}" class="gyre-current-tile" />
  `;
}

function renderGyreFixedMarker(square: number, mode: "deploy" | "pivot"): string {
  const point = hexPoint(square);
  return `
    <g class="gyre-fixed-marker gyre-fixed-marker-${mode}">
      <circle cx="${point.x}" cy="${point.y}" r="30" class="gyre-fixed-ring" />
      <circle cx="${point.x}" cy="${point.y}" r="8" class="gyre-fixed-dot" />
    </g>
  `;
}

function renderGyreLooseMarker(square: number): string {
  const point = hexPoint(square);
  return `<circle cx="${point.x}" cy="${point.y}" r="21" class="gyre-loose-marker" />`;
}

function renderGyreConfirmTarget(
  fixedSquare: number,
  target: GyreTarget,
  mode: "deploy" | "pivot",
): string {
  const point = hexPoint(target.square);
  const label =
    mode === "deploy"
      ? `Place Gyre tile ${hexSquareName(fixedSquare)}-${hexSquareName(target.square)}`
      : target.label;
  return `
    <g class="novel-action-target gyre-control gyre-target gyre-${mode}-target" data-action="${target.action}" data-gyre-target-square="${target.square}" tabindex="0" role="button" aria-label="${escapeAttr(label)}">
      <circle cx="${point.x}" cy="${point.y}" r="25" class="gyre-target-hit" />
      <polygon points="${hexPoints(point, 15)}" class="gyre-target-mark" />
      <title>${escapeHtml(label)}</title>
    </g>
  `;
}

function renderGyreLast(
  actionType: string | null,
  anchorSquare: number | null,
  fromSquare: number | null,
  toSquare: number | null,
): string {
  if (fromSquare === null || toSquare === null) return "";
  const from = hexPoint(fromSquare);
  const to = hexPoint(toSquare);
  if (actionType === "pivot" && anchorSquare !== null) {
    const anchor = hexPoint(anchorSquare);
    return `
      <path d="M ${from.x} ${from.y} Q ${anchor.x} ${anchor.y} ${to.x} ${to.y}" class="novel-last-arc" />
      <circle cx="${anchor.x}" cy="${anchor.y}" r="13" class="novel-last-from" />
      <circle cx="${to.x}" cy="${to.y}" r="22" class="novel-last-to" />
    `;
  }
  return renderVectorLast(fromSquare, toSquare);
}

function renderGyreTile(tile: number[], tone: "onyx" | "alabaster", isLast: boolean): string {
  if (tile.length < 2) return "";
  const from = hexPoint(tile[0]);
  const to = hexPoint(tile[1]);
  return `
    <g class="gyre-tile gyre-tile-${tone}">
      <line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="gyre-tile-bridge" />
      <polygon points="${hexPoints(from, 25)}" class="gyre-tile-end" />
      <polygon points="${hexPoints(to, 25)}" class="gyre-tile-end" />
      <circle cx="${from.x - 7}" cy="${from.y - 8}" r="4.5" class="round-stone-shine" />
      <circle cx="${to.x - 7}" cy="${to.y - 8}" r="4.5" class="round-stone-shine" />
      ${isLast ? `<line x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" class="gyre-last-tile" />` : ""}
    </g>
  `;
}

function eclipticMoves(actions: LegalAction[]): SquareMove[] {
  return actions
    .map((entry) => {
      const square = Number(entry.action);
      return Number.isInteger(square) && square >= 0 && square < ECLIPTIC_CELLS
        ? { ...entry, square }
        : null;
    })
    .filter((entry): entry is SquareMove => entry !== null);
}

function braceMoves(actions: LegalAction[], occupied: Set<number>): SlideMove[] {
  return actions
    .map((entry) => {
      const value = Number(entry.action);
      if (!Number.isInteger(value) || value < 0 || value >= BRACE_CELLS * BRACE_DIR_COUNT) {
        return null;
      }
      const from = Math.floor(value / BRACE_DIR_COUNT);
      const direction = value % BRACE_DIR_COUNT;
      const to = braceSlideDestination(from, direction, occupied);
      return to === null ? null : { ...entry, from, to, direction };
    })
    .filter((entry): entry is SlideMove => entry !== null);
}

function moraineMoves(
  actions: LegalAction[],
  occupied: Set<number>,
  ownLight: Set<number>,
): MoraineMove[] {
  const moves: MoraineMove[] = [];
  for (const entry of actions) {
    const value = Number(entry.action);
    if (!Number.isInteger(value) || value < 0 || value >= MORAINE_CELLS * MORAINE_DIR_COUNT) {
      continue;
    }
    const from = Math.floor(value / MORAINE_DIR_COUNT);
    const direction = value % MORAINE_DIR_COUNT;
    const outcome = moraineSlideOutcome(from, direction, occupied, ownLight);
    if (outcome) {
      moves.push({ ...entry, from, direction, ...outcome });
    }
  }
  return moves;
}

function shadowPointMoves(actions: LegalAction[]): SquareMove[] {
  return actions
    .map((entry) => {
      const square = Number(entry.action);
      return Number.isInteger(square) && square >= 0 && square < SHADOW_POINT_CELLS
        ? { ...entry, square }
        : null;
    })
    .filter((entry): entry is SquareMove => entry !== null);
}

function vectorMoves(actions: LegalAction[], occupied: Set<number>): VectorMove[] {
  return actions
    .map((entry) => {
      const value = Number(entry.action);
      if (!Number.isInteger(value) || value < 0 || value >= HEX_CELLS * HEX_DIR_COUNT) {
        return null;
      }
      const entrySquare = Math.floor(value / HEX_DIR_COUNT);
      const direction = value % HEX_DIR_COUNT;
      const to = vectorSlideDestination(entrySquare, direction, occupied);
      return to === null ? null : { ...entry, entry: entrySquare, to, direction };
    })
    .filter((entry): entry is VectorMove => entry !== null);
}

function gyreMoves(actions: LegalAction[]): GyreMove[] {
  return actions
    .map((entry) => {
      const value = Number(entry.action);
      if (!Number.isInteger(value) || value < 0) return null;
      if (value < GYRE_DEPLOY_ACTION_SIZE) {
        const from = Math.floor(value / HEX_DIR_COUNT);
        const direction = value % HEX_DIR_COUNT;
        const to = hexStep(from, direction);
        return to === null ? null : { ...entry, type: "deploy" as const, from, to, direction };
      }
      const offset = value - GYRE_DEPLOY_ACTION_SIZE;
      const anchorAndStart = Math.floor(offset / HEX_DIR_COUNT);
      const targetDirection = offset % HEX_DIR_COUNT;
      const anchor = Math.floor(anchorAndStart / HEX_DIR_COUNT);
      const startDirection = anchorAndStart % HEX_DIR_COUNT;
      const from = hexStep(anchor, startDirection);
      const to = hexStep(anchor, targetDirection);
      if (from === null || to === null) return null;
      return {
        ...entry,
        type: "pivot" as const,
        anchor,
        from,
        to,
        startDirection,
        targetDirection,
      };
    })
    .filter((entry): entry is GyreMove => entry !== null);
}

function twinFlamesMoves(actions: LegalAction[]): TwinFlamesMove[] {
  return actions
    .map(decodeTwinFlamesMove)
    .filter((entry): entry is TwinFlamesMove => entry !== null);
}

function decodeTwinFlamesMove(entry: LegalAction): TwinFlamesMove | null {
  const value = Number(entry.action);
  if (!Number.isInteger(value) || value < 0 || value >= TWIN_FLAMES_ACTION_SIZE) {
    return null;
  }
  const square = Math.floor(value / 2);
  const piece = value % 2 === 0 ? BLACK : WHITE;
  return { ...entry, placements: [{ square, piece }] };
}

function computeEclipticIllumination(obelisks: number[], occupied: Set<number>): number[] {
  const lit = new Set<number>();
  for (const source of obelisks) {
    const [sourceRank, sourceFile] = squareCoords(source, ECLIPTIC_SIZE);
    for (const [rankDelta, fileDelta] of ECLIPTIC_DIRECTIONS) {
      let rank = sourceRank + rankDelta;
      let file = sourceFile + fileDelta;
      while (rank >= 0 && rank < ECLIPTIC_SIZE && file >= 0 && file < ECLIPTIC_SIZE) {
        const square = rank * ECLIPTIC_SIZE + file;
        if (occupied.has(square)) break;
        lit.add(square);
        rank += rankDelta;
        file += fileDelta;
      }
    }
  }
  return [...lit];
}

function computeShadowPointShadows(occupied: Set<number>): number[] {
  return sortedUnique([...occupied].map(reflectShadowPointSquare));
}

function isShadowPointLegalPlacement(
  square: number,
  player: number,
  whiteStones: number[],
  blackStones: number[],
): boolean {
  const occupied = new Set([...whiteStones, ...blackStones]);
  if (occupied.has(square) || occupied.has(reflectShadowPointSquare(square))) {
    return false;
  }
  const ownStones = player === 0 ? whiteStones : blackStones;
  if (ownStones.length === 0) {
    return isShadowPointPerimeter(square);
  }
  return shadowPointNeighbors(square).some((neighbor) => ownStones.includes(neighbor));
}

function braceSlideDestination(from: number, direction: number, occupied: Set<number>): number | null {
  let next = braceStep(from, direction);
  if (next === null || occupied.has(next)) return null;
  let destination = next;
  while (true) {
    next = braceStep(destination, direction);
    if (next === null || occupied.has(next)) return destination;
    destination = next;
  }
}

function moraineSlideOutcome(
  from: number,
  direction: number,
  occupied: Set<number>,
  ownLight: Set<number>,
): { to: number; stop: number; collision: number | null; merge: boolean } | null {
  if (!ownLight.has(from)) {
    return null;
  }
  let next = moraineStep(from, direction);
  if (next === null || occupied.has(next)) return null;
  let stop = next;
  while (true) {
    next = moraineStep(stop, direction);
    if (next === null) {
      return { to: stop, stop, collision: null, merge: false };
    }
    if (occupied.has(next)) {
      const merge = ownLight.has(next);
      return {
        to: merge ? next : stop,
        stop,
        collision: next,
        merge,
      };
    }
    stop = next;
  }
}

function vectorSlideDestination(entry: number, direction: number, occupied: Set<number>): number | null {
  if (!isPerimeterHex(entry) || !isInwardHexDirection(entry, direction) || occupied.has(entry)) {
    return null;
  }
  const adjacent = hexStep(entry, direction);
  if (adjacent === null) return null;
  if (occupied.has(adjacent)) return entry;
  let destination = adjacent;
  while (true) {
    const next = hexStep(destination, direction);
    if (next === null || occupied.has(next)) return destination;
    destination = next;
  }
}

function braceStep(square: number, direction: number): number | null {
  const [rank, file] = squareCoords(square, BRACE_SIZE);
  const [rankDelta, fileDelta] = BRACE_DIRECTIONS[direction];
  const nextRank = rank + rankDelta;
  const nextFile = file + fileDelta;
  if (nextRank < 0 || nextRank >= BRACE_SIZE || nextFile < 0 || nextFile >= BRACE_SIZE) {
    return null;
  }
  return nextRank * BRACE_SIZE + nextFile;
}

function moraineStep(square: number, direction: number): number | null {
  const [rank, file] = squareCoords(square, MORAINE_SIZE);
  const [rankDelta, fileDelta] = MORAINE_DIRECTIONS[direction];
  const nextRank = rank + rankDelta;
  const nextFile = file + fileDelta;
  if (nextRank < 0 || nextRank >= MORAINE_SIZE || nextFile < 0 || nextFile >= MORAINE_SIZE) {
    return null;
  }
  return nextRank * MORAINE_SIZE + nextFile;
}

function hexStep(square: number, direction: number): number | null {
  const [q, r] = squareToAxial(square);
  const [dq, dr] = HEX_DIRECTIONS[direction];
  const nextQ = q + dq;
  const nextR = r + dr;
  return isValidAxial(nextQ, nextR) ? axialToSquare(nextQ, nextR) : null;
}

function isInwardHexDirection(square: number, direction: number): boolean {
  const adjacent = hexStep(square, direction);
  return adjacent !== null && hexRadius(...squareToAxial(adjacent)) < HEX_RADIUS;
}

function isPerimeterHex(square: number): boolean {
  return hexRadius(...squareToAxial(square)) === HEX_RADIUS;
}

function isValidAxial(q: number, r: number): boolean {
  return hexRadius(q, r) <= HEX_RADIUS;
}

function hexRadius(q: number, r: number): number {
  return Math.max(Math.abs(q), Math.abs(r), Math.abs(-q - r));
}

function axialToSquare(q: number, r: number): number {
  return (r + HEX_RADIUS) * HEX_DIAMETER + (q + HEX_RADIUS);
}

function squareToAxial(square: number): [number, number] {
  const row = Math.floor(square / HEX_DIAMETER);
  const column = square % HEX_DIAMETER;
  return [column - HEX_RADIUS, row - HEX_RADIUS];
}

function buildValidHexSquares(): number[] {
  const squares: number[] = [];
  for (let r = -HEX_RADIUS; r <= HEX_RADIUS; r += 1) {
    for (let q = -HEX_RADIUS; q <= HEX_RADIUS; q += 1) {
      if (isValidAxial(q, r)) {
        squares.push(axialToSquare(q, r));
      }
    }
  }
  return squares;
}

function eclipticRect(square: number): { x: number; y: number } {
  const [rank, file] = squareCoords(square, ECLIPTIC_SIZE);
  return {
    x: 44 + file * 64,
    y: 44 + (ECLIPTIC_SIZE - 1 - rank) * 64,
  };
}

function eclipticPoint(square: number): { x: number; y: number } {
  const rect = eclipticRect(square);
  return { x: rect.x + 32, y: rect.y + 32 };
}

function braceRect(square: number): { x: number; y: number } {
  const [rank, file] = squareCoords(square, BRACE_SIZE);
  const cell = 57.3333333333;
  return {
    x: 42 + file * cell,
    y: 42 + (BRACE_SIZE - 1 - rank) * cell,
  };
}

function bracePoint(square: number): { x: number; y: number } {
  const rect = braceRect(square);
  return { x: rect.x + 28.6666666667, y: rect.y + 28.6666666667 };
}

function moraineRect(square: number): { x: number; y: number } {
  const [rank, file] = squareCoords(square, MORAINE_SIZE);
  return {
    x: 44 + file * 64,
    y: 44 + (MORAINE_SIZE - 1 - rank) * 64,
  };
}

function morainePoint(square: number): { x: number; y: number } {
  const rect = moraineRect(square);
  return { x: rect.x + 32, y: rect.y + 32 };
}

function shadowPointRect(square: number): { x: number; y: number } {
  const [rank, file] = squareCoords(square, SHADOW_POINT_SIZE);
  const cell = 49.3333333333;
  return {
    x: 44 + file * cell,
    y: 44 + (SHADOW_POINT_SIZE - 1 - rank) * cell,
  };
}

function shadowPointPoint(square: number): { x: number; y: number } {
  const rect = shadowPointRect(square);
  return { x: rect.x + 24.6666666667, y: rect.y + 24.6666666667 };
}

function chessRect(square: string): { x: number; y: number } {
  const file = square.charCodeAt(0) - "a".charCodeAt(0);
  const rank = Number(square[1]) - 1;
  return {
    x: 44 + file * 64,
    y: 44 + (CHESS_SIZE - 1 - rank) * 64,
  };
}

function chessPoint(square: string): { x: number; y: number } {
  const rect = chessRect(square);
  return { x: rect.x + 32, y: rect.y + 32 };
}

function hexPoint(square: number): { x: number; y: number } {
  const [q, r] = squareToAxial(square);
  return {
    x: 350 + Math.sqrt(3) * (q + r / 2) * 31,
    y: 310 - 1.5 * r * 31,
  };
}

function hexPoints(point: { x: number; y: number }, radius: number): string {
  const points: string[] = [];
  for (let index = 0; index < 6; index += 1) {
    const angle = ((30 + index * 60) * Math.PI) / 180;
    points.push(`${point.x + Math.cos(angle) * radius},${point.y + Math.sin(angle) * radius}`);
  }
  return points.join(" ");
}

function renderSquareLabels(
  size: number,
  labels: string[],
  offset: number,
  cellSize: number,
  className: string,
): string {
  const parts: string[] = [];
  for (let file = 0; file < size; file += 1) {
    const x = offset + file * cellSize + cellSize / 2;
    parts.push(`<text x="${x}" y="${offset - 13}" text-anchor="middle" class="${className}">${labels[file]}</text>`);
    parts.push(`<text x="${x}" y="${offset + size * cellSize + 24}" text-anchor="middle" class="${className}">${labels[file]}</text>`);
  }
  for (let rank = 0; rank < size; rank += 1) {
    const y = offset + (size - 1 - rank) * cellSize + cellSize / 2 + 5;
    parts.push(`<text x="${offset - 15}" y="${y}" text-anchor="middle" class="${className}">${rank + 1}</text>`);
    parts.push(`<text x="${offset + size * cellSize + 15}" y="${y}" text-anchor="middle" class="${className}">${rank + 1}</text>`);
  }
  return parts.join("");
}

function isCornerHex(square: number): boolean {
  const [q, r] = squareToAxial(square);
  return [Math.abs(q), Math.abs(r), Math.abs(-q - r)].filter((value) => value === HEX_RADIUS)
    .length >= 2;
}

function cornerAngle(square: number): number {
  const point = hexPoint(square);
  return Math.atan2(point.y - 310, point.x - 350);
}

function angleAround(centerSquare: number, targetSquare: number): number {
  const center = hexPoint(centerSquare);
  const target = hexPoint(targetSquare);
  return Math.atan2(target.y - center.y, target.x - center.x);
}

function hexSquareName(square: number): string {
  const [q, r] = squareToAxial(square);
  return `${HEX_FILES[q + HEX_RADIUS]}${r + HEX_RADIUS + 1}`;
}

function buildTwinFlamesSquares(): number[] {
  return Array.from({ length: TWIN_FLAMES_CELLS }, (_, square) => square);
}

function twinFlamesCoords(square: number): [number, number] {
  let remaining = square;
  for (let row = 0; row < TWIN_FLAMES_ROWS; row += 1) {
    const length = TWIN_FLAMES_ROW_LENGTHS[row];
    if (remaining < length) {
      return [row, remaining];
    }
    remaining -= length;
  }
  return [0, 0];
}

function twinFlamesRowStart(row: number): number {
  return Math.max(0, TWIN_FLAMES_SHORT_SIDE - 1 - row);
}

function twinFlamesCoordsToSquare(row: number, col: number): number | null {
  if (row < 0 || row >= TWIN_FLAMES_ROWS || col < 0 || col >= TWIN_FLAMES_ROW_LENGTHS[row]) {
    return null;
  }
  let square = 0;
  for (let current = 0; current < row; current += 1) {
    square += TWIN_FLAMES_ROW_LENGTHS[current];
  }
  return square + col;
}

function twinFlamesAxial(square: number): [number, number] {
  const [row, col] = twinFlamesCoords(square);
  return [twinFlamesRowStart(row) + col, row];
}

function twinFlamesAxialToSquare(q: number, r: number): number | null {
  if (r < 0 || r >= TWIN_FLAMES_ROWS) {
    return null;
  }
  const col = q - twinFlamesRowStart(r);
  return twinFlamesCoordsToSquare(r, col);
}

function twinFlamesStep(square: number, direction: number): number | null {
  const [q, r] = twinFlamesAxial(square);
  const [dq, dr] = HEX_DIRECTIONS[direction];
  return twinFlamesAxialToSquare(q + dq, r + dr);
}

function twinFlamesNeighbors(square: number): number[] {
  return HEX_DIRECTIONS
    .map((_direction, index) => twinFlamesStep(square, index))
    .filter((neighbor): neighbor is number => neighbor !== null);
}

function twinFlamesIsEdge(square: number): boolean {
  return twinFlamesNeighbors(square).length < HEX_DIRECTIONS.length;
}

function twinFlamesPoint(square: number): { x: number; y: number } {
  const [q, r] = twinFlamesAxial(square);
  return {
    x: 350 + (q + r / 2 - 6.5) * Math.sqrt(3) * TWIN_FLAMES_HEX_SIZE,
    y: 310 + (r - 4) * 1.5 * TWIN_FLAMES_HEX_SIZE,
  };
}

function twinFlamesPlacementPoint(placement: TwinFlamesPlacement): { x: number; y: number } {
  const point = twinFlamesPoint(placement.square);
  return {
    x: point.x + (placement.piece === BLACK ? -11 : 11),
    y: point.y + 13,
  };
}

function twinFlamesSquareName(square: number): string {
  const [row, col] = twinFlamesCoords(square);
  return `${TWIN_FLAMES_FILES[row]}${col + 1}`;
}

function normalizeTwinFlamesPlacements(values: unknown): TwinFlamesPlacement[] {
  return (Array.isArray(values) ? values : [])
    .map((entry) => {
      if (!Array.isArray(entry) || entry.length < 2) {
        return null;
      }
      const square = Number(entry[0]);
      const piece = Number(entry[1]);
      if (
        !Number.isInteger(square) ||
        square < 0 ||
        square >= TWIN_FLAMES_CELLS ||
        (piece !== BLACK && piece !== WHITE)
      ) {
        return null;
      }
      return { square, piece };
    })
    .filter((entry): entry is TwinFlamesPlacement => entry !== null);
}

function normalizeTwinFlamesPlacementsRemaining(value: unknown): number {
  return Number(value) === 1 ? 1 : 2;
}

function twinFlamesScore(stones: number[]): number {
  const sizes = twinFlamesIslandSizes(stones);
  if (sizes.length === 0) return 0;
  if (sizes.length === 1) return sizes[0];
  return sizes[0] * sizes[1];
}

function twinFlamesIslandSizes(stones: number[]): number[] {
  const remaining = new Set(stones);
  const sizes: number[] = [];
  while (remaining.size > 0) {
    const start = remaining.values().next().value as number;
    remaining.delete(start);
    let size = 1;
    const stack = [start];
    while (stack.length > 0) {
      const square = stack.pop()!;
      for (const neighbor of twinFlamesNeighbors(square)) {
        if (remaining.has(neighbor)) {
          remaining.delete(neighbor);
          stack.push(neighbor);
          size += 1;
        }
      }
    }
    sizes.push(size);
  }
  return sizes.sort((a, b) => b - a);
}

function starPoints(
  point: { x: number; y: number },
  outerRadius: number,
  innerRadius: number,
  points: number,
): string {
  const values: string[] = [];
  for (let index = 0; index < points * 2; index += 1) {
    const radius = index % 2 === 0 ? outerRadius : innerRadius;
    const angle = ((-90 + (index * 180) / points) * Math.PI) / 180;
    values.push(`${point.x + Math.cos(angle) * radius},${point.y + Math.sin(angle) * radius}`);
  }
  return values.join(" ");
}

function squareCoords(square: number, size: number): [number, number] {
  return [Math.floor(square / size), square % size];
}

function reflectShadowPointSquare(square: number): number {
  return SHADOW_POINT_CELLS - 1 - square;
}

function isShadowPointPerimeter(square: number): boolean {
  const [rank, file] = squareCoords(square, SHADOW_POINT_SIZE);
  return (
    rank === 0 ||
    rank === SHADOW_POINT_SIZE - 1 ||
    file === 0 ||
    file === SHADOW_POINT_SIZE - 1
  );
}

function shadowPointNeighbors(square: number): number[] {
  const [rank, file] = squareCoords(square, SHADOW_POINT_SIZE);
  const neighbors: number[] = [];
  for (const [rankDelta, fileDelta] of BRACE_DIRECTIONS) {
    const nextRank = rank + rankDelta;
    const nextFile = file + fileDelta;
    if (
      nextRank >= 0 &&
      nextRank < SHADOW_POINT_SIZE &&
      nextFile >= 0 &&
      nextFile < SHADOW_POINT_SIZE
    ) {
      neighbors.push(nextRank * SHADOW_POINT_SIZE + nextFile);
    }
  }
  return neighbors;
}

function normalizeSquares(
  values: unknown,
  limit: number,
  fallback: () => number[] = () => [],
): number[] {
  const source = Array.isArray(values) ? values : fallback();
  return source
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 0 && value < limit);
}

function sortedUnique(values: number[]): number[] {
  return [...new Set(values)].sort((a, b) => a - b);
}

function sortedUniqueSquares(values: unknown, limit: number): number[] {
  return sortedUnique(normalizeSquares(values, limit));
}

function normalizePlayer(value: unknown): number {
  return Number(value) === 1 ? 1 : 0;
}

function nextPly(value: unknown): number {
  const current = Number(value);
  return Number.isFinite(current) ? current + 1 : 1;
}

function findBraceCaptures(
  movedTo: number,
  playerStones: Set<number>,
  opponentStones: Set<number>,
  pillars: Set<number>,
): number[] {
  const captured: number[] = [];
  const anvils = new Set([...playerStones, ...pillars]);
  for (let direction = 0; direction < BRACE_DIR_COUNT; direction += 1) {
    const adjacent = braceStep(movedTo, direction);
    if (adjacent === null || !opponentStones.has(adjacent)) {
      continue;
    }
    const beyond = braceStep(adjacent, direction);
    if (beyond !== null && anvils.has(beyond)) {
      captured.push(adjacent);
    }
  }
  return sortedUnique(captured);
}

function normalizeGyreTiles(values: unknown): number[][] {
  if (!Array.isArray(values)) {
    return [];
  }
  return values
    .map((tile) => {
      if (!Array.isArray(tile) || tile.length < 2) {
        return null;
      }
      const a = Number(tile[0]);
      const b = Number(tile[1]);
      if (!isValidHexSquare(a) || !isValidHexSquare(b) || a === b) {
        return null;
      }
      return normalizeGyreTile(a, b);
    })
    .filter((tile): tile is number[] => tile !== null)
    .sort(compareGyreTiles);
}

function normalizeGyreTile(a: number, b: number): number[] {
  return a < b ? [a, b] : [b, a];
}

function compareGyreTiles(a: number[], b: number[]): number {
  return (a[0] ?? 0) - (b[0] ?? 0) || (a[1] ?? 0) - (b[1] ?? 0);
}

function isSameGyreTile(a: number[], b: number[]): boolean {
  return a[0] === b[0] && a[1] === b[1];
}

function gyreOccupiedHexes(
  onyxTiles: number[][],
  alabasterTiles: number[][],
  skipTile: number[] | null = null,
): Set<number> {
  const occupied = new Set<number>();
  for (const tile of [...onyxTiles, ...alabasterTiles]) {
    if (skipTile && isSameGyreTile(tile, skipTile)) {
      continue;
    }
    occupied.add(tile[0]);
    occupied.add(tile[1]);
  }
  return occupied;
}

function isValidHexSquare(square: number): boolean {
  if (!Number.isInteger(square) || square < 0 || square >= HEX_CELLS) {
    return false;
  }
  return isValidAxial(...squareToAxial(square));
}

function buildInitialEclipticState(): EclipticState {
  return {
    white_obelisks: [9, 54],
    black_obelisks: [14, 49],
    current_player: 0,
    last_action: null,
    ply_count: 0,
  };
}

function buildInitialBraceState(): BraceState {
  return {
    white_stones: [1, 2, 3, 5, 6, 7],
    black_stones: [73, 74, 75, 77, 78, 79],
    pillars: [20, 22, 24, 38, 40, 42, 56, 58, 60],
    captured: [],
    current_player: 0,
    last_from: null,
    last_to: null,
    ply_count: 0,
  };
}

function buildInitialMoraineState(): MoraineState {
  return {
    white_light: [0, 2, 4, 6, 9, 11, 13, 15],
    black_light: [49, 51, 53, 55, 56, 58, 60, 62],
    white_heavy: [],
    black_heavy: [],
    current_player: 0,
    last_action: null,
    last_from: null,
    last_to: null,
    last_stop: null,
    last_collision: null,
    last_merged: false,
    ply_count: 0,
  };
}

function buildInitialShadowPointState(): ShadowPointState {
  return {
    white_stones: [],
    black_stones: [],
    shadowed: [],
    current_player: 0,
    last_action: null,
    ply_count: 0,
  };
}

function buildInitialVector5State(): Vector5State {
  return {
    black_stones: [],
    white_stones: [],
    current_player: 0,
    last_entry: null,
    last_to: null,
    ply_count: 0,
  };
}

function buildInitialGyreState(): GyreState {
  return {
    onyx_tiles: [],
    alabaster_tiles: [],
    current_player: 0,
    last_action_type: null,
    last_anchor: null,
    last_from: null,
    last_to: null,
    ply_count: 0,
  };
}

function buildInitialTwinFlamesState(): TwinFlamesState {
  return {
    black_stones: [],
    white_stones: [],
    blockers: [],
    current_player: 0,
    placements_remaining: 1,
    last_action: null,
    last_placements: [],
    ply_count: 0,
  };
}

function buildInitialChessState(): ChessState {
  return {
    white: {
      pawns: ["a2", "b2", "c2", "d2", "e2", "f2", "g2", "h2"],
      knights: ["b1", "g1"],
      bishops: ["c1", "f1"],
      rooks: ["a1", "h1"],
      queens: ["d1"],
      kings: ["e1"],
    },
    black: {
      pawns: ["a7", "b7", "c7", "d7", "e7", "f7", "g7", "h7"],
      knights: ["b8", "g8"],
      bishops: ["c8", "f8"],
      rooks: ["a8", "h8"],
      queens: ["d8"],
      kings: ["e8"],
    },
    current_player: 0,
    result: "*",
    fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    last_move: null,
    ply_count: 0,
  };
}

function isEclipticState(value: unknown): value is EclipticState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as EclipticState).white_obelisks) &&
      Array.isArray((value as EclipticState).black_obelisks),
  );
}

function isBraceState(value: unknown): value is BraceState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as BraceState).white_stones) &&
      Array.isArray((value as BraceState).black_stones) &&
      Array.isArray((value as BraceState).pillars),
  );
}

function isMoraineState(value: unknown): value is MoraineState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as MoraineState).white_light) &&
      Array.isArray((value as MoraineState).black_light) &&
      Array.isArray((value as MoraineState).white_heavy) &&
      Array.isArray((value as MoraineState).black_heavy),
  );
}

function isShadowPointState(value: unknown): value is ShadowPointState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as ShadowPointState).white_stones) &&
      Array.isArray((value as ShadowPointState).black_stones),
  );
}

function isVector5State(value: unknown): value is Vector5State {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as Vector5State).black_stones) &&
      Array.isArray((value as Vector5State).white_stones),
  );
}

function isGyreState(value: unknown): value is GyreState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as GyreState).onyx_tiles) &&
      Array.isArray((value as GyreState).alabaster_tiles),
  );
}

function isTwinFlamesState(value: unknown): value is TwinFlamesState {
  return Boolean(
    value &&
      typeof value === "object" &&
      Array.isArray((value as TwinFlamesState).black_stones) &&
      Array.isArray((value as TwinFlamesState).white_stones) &&
      Array.isArray((value as TwinFlamesState).blockers),
  );
}

function isChessState(value: unknown): value is ChessState {
  return Boolean(
    value &&
      typeof value === "object" &&
      typeof (value as ChessState).white === "object" &&
      typeof (value as ChessState).black === "object",
  );
}

function files(size: number): string[] {
  return Array.from({ length: size }, (_, index) =>
    String.fromCharCode("A".charCodeAt(0) + index),
  );
}

function escapeHtml(value: string | number): string {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function escapeAttr(value: string | number): string {
  return escapeHtml(value);
}
