export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function normalizePlayerNames(playerNames) {
  if (Array.isArray(playerNames) && playerNames.length >= 2) {
    return [String(playerNames[0]), String(playerNames[1])];
  }
  return ["player 1", "player 2"];
}

export function formatSide(player, playerNames = null) {
  const resolvedNames = normalizePlayerNames(playerNames);
  if (player === 0) {
    return resolvedNames[0];
  }
  if (player === 1) {
    return resolvedNames[1];
  }
  return "unknown";
}
