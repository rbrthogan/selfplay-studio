// Entry point for the standalone report. No API session, worker or network access.
import { $, Viewer, node, replayLink } from "./studio-board.js";
import { bindAnalysis, info, renderHeader, tab } from "./studio-report.js";
import { canPrint, openPrint } from "./studio-print.js";
import { compareGames, showGameContext } from "./studio-compare.js";

async function openReport() {
  const box = $("report-data");
  if (typeof DecompressionStream !== "function")
    throw new Error("Open this file in a current browser with gzip support.");
  const zipped = Uint8Array.from(atob(box.textContent), (c) => c.charCodeAt(0));
  const stream = new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip"));
  const { run, comparison, move, open_comparison } = await new Response(stream).json();
  box.remove();
  if (run.frame_table) {
    // Keep every game and every draw in order. Only identical display frames
    // share storage, so rendering and line counts use the ordinary replay API.
    for (const tape of run.evaluations) {
      if (tape) tape.frames = tape.frames.map((index) => run.frame_table[index]);
    }
    delete run.frame_table;
  }

  const viewer = new Viewer(async (path) => {
    const n = Number(path.split("/").pop());
    const game = run.evaluations[n - 1];
    if (!game) throw new Error("This older game has no complete replay.");
    return game;
  });
  bindAnalysis(viewer);
  viewer.onPosition = () => {
    $("offlinePrint").hidden = !canPrint(viewer);
  };
  $("offlinePrint").onclick = () => openPrint(viewer, info);
  renderHeader(run, viewer);
  tab("results");
  for (const id of ["viewDesign", "showSettings", "download"]) $(id).hidden = true;
  if (open_comparison && comparison.local.length === 1) comparison.focusPeer = comparison.local[0].id;
  showGameContext(
    run,
    () => comparison,
    (historyMetric) => compareGames({ ...comparison, historyMetric }, () => {}),
    comparison.curve && (() => comparison.curve),
  );
  $("compareGames").hidden = false;
  $("compareGames").onclick = () => compareGames(comparison, () => {});
  $("legacyRules").hidden = !run.legacy_ko;
  if (run.legacy_ko)
    $("legacyRules").textContent =
      "This Go result predates the simple ko fix. Some games can include immediate recaptures.";
  $("info").querySelector("button.dismiss").onclick = () => $("info").close();
  $("info").addEventListener("click", (e) => {
    if (e.target !== $("info")) return;
    const rect = e.target.getBoundingClientRect();
    if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom)
      e.target.close();
  });
  $("guide").onclick = () =>
    info(
      "Explore this report",
      "Choose a point on the plot or a game above the board. Each point represents a game from the final evaluation. Choose the same spot again to cycle through overlapping points.",
      "Press Space to play or pause. Pair Auto with Visits to see close choices before the piece lands. Select the move label or press R to replay that move slowly. Press F to expand the table. Press M for piece sounds. Use the arrow keys to step through moves. Select Visits to see where the search spent its time. Tap a percentage to explore the choices and try predicting the next search.",
      "Select Highlights or press H to jump to a close call or the biggest change in value. Choose Print to save this position as a PNG.",
      "Select Distinct move sequences to follow an opening across games. Choose a move to follow it or an outcome to replay one example.",
      run.retest
        ? "Choose Evaluation to see how Studio tested the saved model."
        : "Choose Training to see how the model learned.",
      comparison.local.length
        ? "Choose Compare to return to the two runs. Select Include historical games to see both on the same scale."
        : "Compare shows five historical games on this run’s reference scale.",
      "This file works offline. It includes the saved results and replays. No game code, training weights or sign-in are required.",
    );
  $("saveNumbers").onclick = () => {
    const link = node("a");
    link.download = "bushnell-metrics.json";
    const data = new Blob([JSON.stringify(run.metrics, null, 2) + "\n"], { type: "application/json" });
    link.href = URL.createObjectURL(data);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 3000);
  };
  document.title = run.title + " · Offline report · Selfplay Studio";
  $("experiment").hidden = false;
  $("loading").hidden = true;
  const n = run.evaluations.filter(Boolean).length;
  if (n < run.points.length)
    $("footnote").textContent =
      `${n} of ${run.points.length} games have a full replay. All contribute to the results.`;
  const initial = replayLink(location.hash);
  await viewer.sync(run, initial?.game ?? run.selected);
  async function position(target) {
    if (target && !target.id && (await viewer.openLinked(target))) return;
    if (target) $("footnote").textContent = "This position isn’t available. Showing the saved replay.";
    await viewer.openLinked({ game: run.selected, move: move ?? 0 });
  }
  if (initial) await position(initial);
  else if (Number.isInteger(move)) viewer.jump(move);
  if (!initial && comparison.focusPeer) $("compareGames").click();
  window.addEventListener("hashchange", () => {
    const target = replayLink(location.hash);
    if (target && $("info").open) $("info").close();
    position(target);
  });
}

openReport().catch((e) => {
  console.error(e);
  $("experiment").hidden = true;
  $("loading").hidden = false;
  $("loading").textContent =
    "This report could not open. Use a recent browser and check that the whole file was saved.";
});
