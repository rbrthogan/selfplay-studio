import { chessCells, chessNames, symbols } from "./studio-pieces.js";

// Use only legal UCI moves supplied by the built-in adapter. Selecting a source
// is a local interaction, so a complete move still consumes one tree decision.
export function chessOptions(labels, from, to) {
  return labels.flatMap((uci, index) =>
    uci.slice(0, 2) === from && (!to || uci.slice(2, 4) === to)
      ? [{ index, target: uci.slice(2, 4), promotion: chessNames[uci[4]] }]
      : [],
  );
}

export function playChess(holder, state, play) {
  const { labels, legal, frame } = state;
  const grid = document.createElement("div");
  grid.className = "chessTrial";
  const promotions = document.createElement("div");
  promotions.className = "chessPromotions";
  const squares = new Map();
  const sources = new Set(labels.map((label) => label.slice(0, 2)));
  let selected;

  function select(from) {
    selected = from;
    promotions.replaceChildren();
    const targets = new Set(chessOptions(labels, from).map((m) => m.target));
    for (const [address, button] of squares) {
      button.disabled = !sources.has(address) && !targets.has(address);
      button.setAttribute("aria-pressed", String(selected === address));
      button.classList.toggle("destination", targets.has(address));
    }
  }
  chessCells(frame.fen).forEach((piece, i) => {
    const file = String.fromCharCode(97 + (i % 8)),
      rank = 8 - (i >> 3);
    const address = file + rank;
    const square = document.createElement("button");
    const role = chessNames[piece.toLowerCase()];
    const white = piece && piece === piece.toUpperCase();
    square.type = "button";
    square.className = "square";
    square.dataset.square = address;
    square.classList.toggle("ivory", !!white);
    square.classList.toggle("dark", (i + (i >> 3)) % 2 === 1);
    square.textContent = symbols[role] || "";
    square.setAttribute("aria-label", address + (role ? (white ? " White " : " Black ") + role : " empty"));
    if (i % 8 === 0) square.dataset.rank = rank;
    if (rank === 1) square.dataset.file = file;
    square.onclick = () => {
      const moves = chessOptions(labels, selected, address);
      if (!moves.length) return select(address === selected ? null : address);
      if (moves.length === 1) return play(legal[moves[0].index]);
      // A promotion must be explicit, including choosing a queen.
      promotions.replaceChildren();
      for (const { index, promotion } of moves) {
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-label", "Promote to " + promotion);
        button.textContent = symbols[promotion];
        button.onclick = () => play(legal[index]);
        promotions.append(button);
      }
      promotions.firstElementChild.focus();
    };
    squares.set(address, square);
    grid.append(square);
  });
  select(null);
  holder.replaceChildren(grid, promotions);
}
