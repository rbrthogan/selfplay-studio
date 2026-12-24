import { gobbletTable } from "../studio-gobblet.js";
import { renderDefaultReplay } from "./default.js";

const style = document.createElement("link");
style.rel = "stylesheet";
style.href = new URL("../studio-gobblet.css", import.meta.url).href;
document.head.append(style);

// Classic replays carry full saved states. Live model play also supplies
// the server's allowed actions and a callback for the human's turn.
export function renderGameReplay(container, context) {
  const { position, positionIndex, move, game, interactiveActions, interactiveDisabled } = context;
  const state = position?.state;
  if (state?.stacks?.length !== 16) return renderDefaultReplay(container, context);
  const holder = document.createElement("div");
  holder.className = "gobbletClassic";
  holder.dataset.player = state.current_player;
  const prior = game?.positions?.[positionIndex - 1]?.state;
  const legal = interactiveDisabled ? [] : interactiveActions?.map((row) => row.action);
  container.replaceChildren(holder);
  gobbletTable(holder, { ...state, winning: state.winning_cells, action_id: move?.action }, {
    prior, animate: Boolean(prior), player: state.current_player, legal,
    play: legal?.length ? context.onAction : undefined,
  });
}
