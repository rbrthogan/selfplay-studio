// Replay and play share the same validated, data-only outlines and public layers.
export const symbols = {
  king: "♚",
  queen: "♛",
  rook: "♜",
  bishop: "♝",
  knight: "♞",
  pawn: "♟",
  triangle: "▲",
  square: "■",
  diamond: "◆",
  star: "★",
  circle: "●",
  cross: "✚",
};
export const chessNames = { k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };

export function chessCells(fen) {
  return [...fen.replaceAll("/", "")].flatMap((s) => (Number(s) ? Array(Number(s)).fill("") : [s]));
}

export function visibleBoard(frame) {
  if (!frame.stacks && !frame.piece_types && frame.selected_cell == null) return JSON.stringify(frame.board);
  return JSON.stringify([
    frame.board,
    frame.stacks,
    frame.piece_shapes,
    frame.piece_types,
    frame.selected_cell,
  ]);
}

export function describePiece(frame, id) {
  const shape = frame.piece_shapes?.[frame.piece_types?.[id] - 1];
  const layers = frame.stacks?.[id];
  const pieces = layers?.map((rank) => "P" + (rank > 0 ? 1 : 2) + " size " + Math.abs(rank));
  return [
    shape?.name,
    pieces?.length > 1 ? "bottom to top " + pieces.join(", ") : pieces?.[0],
    frame.selected_cell === id && "selected",
  ]
    .filter(Boolean)
    .join(" · ");
}

const outlines = {
  triangle: [
    [0, -1],
    [1, 0.84],
    [-1, 0.84],
  ],
  square: [
    [-0.88, -0.88],
    [0.88, -0.88],
    [0.88, 0.88],
    [-0.88, 0.88],
  ],
  star: Array.from({ length: 10 }, (_, i) => {
    const radius = i % 2 ? 0.6 : 1;
    return [Math.sin((Math.PI * i) / 5) * radius, -Math.cos((Math.PI * i) / 5) * radius];
  }),
  diamond: [
    [0, -1],
    [1, 0],
    [0, 1],
    [-1, 0],
  ],
  cross: [
    [-0.35, -1],
    [0.35, -1],
    [0.35, -0.35],
    [1, -0.35],
    [1, 0.35],
    [0.35, 0.35],
    [0.35, 1],
    [-0.35, 1],
    [-0.35, 0.35],
    [-1, 0.35],
    [-1, -0.35],
    [-0.35, -0.35],
  ],
};

// Centre of one cell, in board units. A row of miniature counters exposes
// covered pieces in bottom-to-top order without competing with the top rank.
export function paintPiece(ctx, frame, id, first, second, win = false) {
  const stack = frame.stacks?.[id] || [];
  const role = frame.piece_shapes?.[frame.piece_types?.[id] - 1];
  const n = frame.board[Math.floor(id / frame.board[0].length)][id % frame.board[0].length];
  const rank = Math.abs(stack.at(-1));
  const size = rank ? 0.21 + (0.18 * rank) / frame.stack_levels : 0.39;
  const y = stack.length > 1 ? -0.083 : -0.024;
  function face(x, y, radius, fill, points) {
    ctx.beginPath();
    if (points) {
      for (const [dx, dy] of points) ctx.lineTo(x + radius * dx, y + radius * dy);
      ctx.closePath();
    } else ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
  }
  function counter(x, y, radius, owner, text, points) {
    const color = owner > 0 ? first : second;
    const shade = ctx.createLinearGradient(x, y - radius, x, y + radius);
    shade.addColorStop(0, "#ffffff50");
    shade.addColorStop(0.55, "#ffffff00");
    shade.addColorStop(1, "#00000020");
    face(x, y + radius * 0.15, radius, "#00000085", points);
    face(x, y + radius * 0.08, radius, color, points);
    face(x, y, radius, color, points);
    face(x, y, radius, shade, points);
    ctx.lineJoin = "round";
    ctx.lineWidth = radius * 0.05;
    ctx.strokeStyle = "#130b043d";
    ctx.stroke();
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(radius / 100, radius / 100);
    ctx.font = points ? "bold 88px system-ui, sans-serif" : "bold 129px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const rgb = color.match(/[0-9a-f]{2}/gi)?.map((h) => parseInt(h, 16));
    ctx.fillStyle = rgb && rgb[0] * 0.3 + rgb[1] * 0.6 + rgb[2] * 0.1 > 146 ? "#221f19" : "#fffbed";
    ctx.fillText(text, 0, 3, points ? 100 : 156);
    ctx.restore();
  }
  ctx.save();
  const shape = role?.shape;
  const points = Array.isArray(shape) ? shape : outlines[shape];
  const glyph = !points && shape !== "circle" ? symbols[shape] : "";
  counter(0, y, size, n, role?.mark || glyph || (rank ? String(rank) : ""), points);
  if (win || frame.selected_cell === id) {
    ctx.strokeStyle = win ? "#ffee73" : "#fffaf0";
    ctx.lineWidth = 0.036;
    ctx.beginPath();
    ctx.arc(0, y, size + 0.037, 0, Math.PI * 2);
    ctx.stroke();
  }
  const buried = stack.slice(0, -1);
  const gap = Math.min(0.246, 0.92 / buried.length);
  buried.forEach((v, i) =>
    counter((i - (buried.length - 1) / 2) * gap, 0.32, gap * 0.47, v, String(Math.abs(v))),
  );
  ctx.restore();
}

export function mountPiece(slot, frame, id, colors, changed, win) {
  const canvas = document.createElement("canvas");
  canvas.className = "publicPiece" + (changed ? " settledPiece" : "");
  canvas.setAttribute("aria-hidden", "true");
  canvas.width = canvas.height = 192;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(192, 0, 0, 192, 96, 96);
  paintPiece(ctx, frame, id, colors[0], colors[1], win);
  slot.append(canvas);
  const description = describePiece(frame, id);
  const title = [slot.getAttribute("aria-label"), description].filter(Boolean).join(" · ");
  if (!slot.hasAttribute("role") && slot.tagName !== "BUTTON") slot.setAttribute("role", "img");
  slot.setAttribute("aria-label", title);
  slot.title = title;
}
