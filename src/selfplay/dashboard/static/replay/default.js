import { escapeHtml, formatSide } from "./shared.js";

export function renderDefaultReplay(container, context) {
  const position = context.position;
  if (!position) {
    container.innerHTML = "<div class='empty-state'>No replay position loaded.</div>";
    return;
  }

  const legalActions = Array.isArray(position.legal_actions) ? position.legal_actions : [];
  container.innerHTML = `
    <div class="replay-scene replay-scene-default">
      <pre class="board board-fallback">${escapeHtml(position.rendered || "No replay renderer available.")}</pre>
      <aside class="replay-aside">
        <div class="replay-aside-block">
          <div class="replay-aside-label">Renderer</div>
          <div class="replay-aside-value">${escapeHtml(context.gameName || "generic fallback")}</div>
          <p class="replay-aside-copy">
            This game is using the shared text viewer until it ships a dedicated replay renderer.
          </p>
        </div>
        <div class="replay-aside-block">
          <div class="replay-aside-label">Current Player</div>
          <div class="replay-aside-value">${escapeHtml(
            formatSide(position.player, context.playerNames),
          )}</div>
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
      </aside>
    </div>
  `;
}
