import { renderDefaultReplay } from "./default.js";
import { normalizePlayerNames } from "./shared.js";

const rendererCache = new Map();

export function renderReplayScene(container, context) {
  const gameName = normalizeGameName(context.gameName);
  const gameMetadata = context.gameMetadata || {};
  const playerNames = normalizePlayerNames(gameMetadata.player_names);
  const rendererName = normalizeGameName(gameMetadata.replay_renderer || gameName);
  const renderContext = { ...context, gameName, gameMetadata, playerNames };
  const requestId = String(Number(container.dataset.rendererRequestId || 0) + 1);
  container.dataset.rendererRequestId = requestId;

  const cachedRenderer = rendererCache.get(rendererName);
  if (typeof cachedRenderer === "function") {
    cachedRenderer(container, renderContext);
    return;
  }
  if (!rendererName) {
    renderDefaultReplay(container, renderContext);
    return;
  }

  container.innerHTML = "<div class='empty-state'>Loading board renderer...</div>";
  loadRenderer(rendererName).then((renderer) => {
    if (container.dataset.rendererRequestId !== requestId) {
      return;
    }
    renderer(container, renderContext);
  });
}

function normalizeGameName(gameName) {
  return typeof gameName === "string" ? gameName.trim().toLowerCase() : "";
}

async function loadRenderer(rendererName) {
  const cachedRenderer = rendererCache.get(rendererName);
  if (typeof cachedRenderer === "function") {
    return cachedRenderer;
  }
  try {
    const module = await import(`./${rendererName}.js`);
    const renderer =
      typeof module.renderGameReplay === "function"
        ? module.renderGameReplay
        : renderDefaultReplay;
    rendererCache.set(rendererName, renderer);
    return renderer;
  } catch {
    rendererCache.set(rendererName, renderDefaultReplay);
    return renderDefaultReplay;
  }
}
