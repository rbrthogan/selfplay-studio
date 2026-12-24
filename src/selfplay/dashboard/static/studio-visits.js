// Every search view can use this short list. For older reports and live
// training, the played move can be the only known count outside the top five.
export function rankedVisits(frame) {
  if (!Number.isFinite(frame?.total_visits) || frame.total_visits <= 0) return [];
  const seen = new Set(),
    rows = [];
  for (const { id, visits, value } of frame.candidates || []) {
    if (!Number.isInteger(id) || id < 0 || !Number.isInteger(visits) || visits < 1 || seen.has(id))
      continue;
    seen.add(id);
    rows.push({ id, visits, value, played: id === frame.action_id });
  }
  if (!seen.has(frame.action_id) && Number.isInteger(frame.action_id) && frame.visits > 0) {
    rows.push({ id: frame.action_id, visits: frame.visits, value: null, played: true });
  }
  return rows.sort((a, b) => b.visits - a.visits);
}

// A saved evaluation may include every legal action, even those the search
// never reached. Missing rows must never be treated as zero visits.
export function legalVisits(frame) {
  const values = frame?.distribution;
  if (
    !Array.isArray(values) ||
    !values.length ||
    values.length > 64 ||
    !Number.isSafeInteger(frame.total_visits) ||
    frame.total_visits < 1 ||
    frame.total_visits >= 2 ** 31 ||
    !Array.isArray(frame.candidates)
  )
    return [];
  const moves = new Map();
  let total = 0;
  for (const triple of values) {
    if (!Array.isArray(triple) || triple.length !== 3) return [];
    const [id, visits, value] = triple;
    if (
      !Number.isSafeInteger(id) ||
      id < 0 ||
      id >= 2 ** 31 ||
      moves.has(id) ||
      !Number.isSafeInteger(visits) ||
      visits < 0 ||
      (visits === 0 ? value !== null : !Number.isFinite(value) || Math.abs(value) > 1.00001)
    )
      return [];
    moves.set(id, { id, visits, value, played: id === frame.action_id });
    total += visits;
  }
  if (
    total !== frame.total_visits ||
    frame.visits <= 0 ||
    !moves.has(frame.action_id) ||
    moves.get(frame.action_id).visits !== frame.visits
  )
    return [];
  const ranked = [...moves.values()].sort((a, b) => b.visits - a.visits);
  const known = frame.candidates;
  if (
    known.length !== Math.min(5, ranked.filter((r) => r.visits > 0).length) ||
    known.some((entry) => !entry) ||
    known.some(
      ({ id, visits, value }, i) =>
        ranked[i]?.id !== id || ranked[i].visits !== visits || ranked[i].value !== value,
    )
  )
    return [];
  return ranked;
}

export function visitPercent(visits, total) {
  if (!(total > 0) || !(visits >= 0) || visits > total) return "—";
  if (visits === total) return "100%";
  if (!visits) return "0%";
  const rounded = Math.round((100 * visits) / total);
  return rounded === 0 ? "<1%" : rounded === 100 ? ">99%" : rounded + "%";
}

// Keep the real visit ranking out of the question. Ties for first are
// excluded so every prompt has one unambiguous answer.
export function predictions(frames, after) {
  const turns = [];
  for (let n = 1; n <= frames.length; n++) {
    const index = (after + n) % frames.length,
      f = frames[index];
    if (!index || index === after || !f.candidates?.length) continue;
    const rows = rankedVisits(f);
    if (rows.length < 2 || rows[0].visits === rows[1].visits || !rows.some((r) => r.played)) continue;
    turns.push(index);
  }
  return turns;
}

// The move list is ranked by visits, but the evaluation samples in action-ID
// order. Match the float32 weights and double cumulative sum used by NumPy.
export function selectionEvidence(frame, moves = legalVisits(frame)) {
  if (!moves.length || frame.total_visits > 2 ** 24) return null;
  const draw = frame.opening_draw;
  if (draw === undefined) {
    const leaders = moves.filter((m) => m.visits === moves[0].visits);
    if (
      leaders.length < 2 ||
      leaders.length !== frame.leader_tie ||
      Math.min(...leaders.map((m) => m.id)) !== frame.action_id
    )
      return null;
    return { kind: "tie", size: leaders.length };
  }
  if (!Number.isFinite(draw) || draw < 0 || draw >= 1 || frame.leader_tie !== undefined) return null;
  let sum = 0;
  const bands = moves
    .filter((m) => m.visits)
    .sort((a, b) => a.id - b.id)
    .map((move) => {
      const start = sum;
      sum += Math.fround(move.visits / frame.total_visits);
      return { ...move, start, end: sum };
    });
  for (const band of bands) {
    band.start /= sum;
    band.end /= sum;
  }
  if (bands.length < 2 || !bands.find((band) => draw < band.end)?.played) return null;
  return { kind: "sample", draw, bands };
}
