import assert from "node:assert/strict";
import test from "node:test";

import {
  amendments,
  citationRange,
  gameSections,
  nextRuling,
  retainedAnswers,
  withGameCode,
} from "../src/selfplay/dashboard/static/studio-rules.js";

test("confirmed rules in the editor cycle in source order without touching other lines", () => {
  const text = "△\n\n- A\u2028ignored\n- B\n";
  assert.deepEqual(nextRuling(text, [3, 5], 0), [3, 6]);
  assert.deepEqual(nextRuling(text, [3, 5], 3), [15, 18]);
  assert.deepEqual(nextRuling(text, [3, 5], 16), [3, 6]);
  assert.equal(nextRuling(text, [32], 0), undefined);
});

test("manual handoff preserves rulings and attaches only the returned code", () => {
  const design = "# Dials\n\n## Confirmed rules\n\n- **First move** — Blue starts.\n";
  const code = "const spec = {};\nfunction initial() {}\nfunction step(s, a) {}";
  const fence = "\x60\x60\x60";
  const expected = design + "\n" + fence + "selfplay-js\n" + code + "\n" + fence + "\n";
  assert.equal(withGameCode("", expected), expected);
  assert.equal(
    withGameCode(" ", code),
    "# My game\n\n" + fence + "selfplay-js\n" + code + "\n" + fence + "\n",
  );
  for (const text of [design.trimEnd(), design, design + "\n"])
    assert.equal(withGameCode(text, code), expected);
  for (const language of ["selfplay-js", "javascript", "js", ""]) {
    const reply = ["# Another title", fence + language, code, fence, "An explanation."].join("\r\n");
    assert.equal(withGameCode(design, reply), expected);
    assert.throws(() => withGameCode(design, reply + "\n" + reply), /one complete/);
    assert.throws(() => withGameCode(design, reply.split("\n").slice(0, -2).join("\n")), /one complete/);
  }
  assert.throws(() => withGameCode(design, "# Are draws allowed?"), /spec, initial and step/);
  assert.throws(() => withGameCode("🔵".repeat(16380), code), /64 KB/);
});

test("edit prose omits the attached code and export stamp, with either line ending", () => {
  const fence = "\x60\x60\x60";
  const code = "const title = '$1 ➤';";
  for (const newline of ["\n", "\r\n"]) {
    const source = [
      "# Play",
      "",
      fence + "selfplay-js",
      code,
      fence,
      "<!-- selfplay-rules-sha256: " + "c".repeat(64) + " -->",
      "",
    ].join(newline);
    const parts = gameSections(source);
    assert.equal(parts.main, "# Play");
    assert.equal(parts.start, source.indexOf(code));
    assert.equal(parts.code, code + newline);
    const plain = "# Play" + newline + "An ordinary " + fence + " fragment.";
    assert.deepEqual(gameSections(plain), { main: plain });
  }
});

const questions = [
  { key: "size", topic: "Board size" },
  { key: "who", topic: "First move" },
];
const revise = (
  source,
  values = [
    ["size", "5 × 5"],
    ["who", "Blue\nstarts."],
  ],
) => amendments(source, questions, new Map(values));

test("skipping every advisory question leaves the author's bytes intact", () => {
  const source = "# Project\n\nAn experimental board.   \n\n";
  assert.equal(revise(source, [["size", null]]), source);
});

test("a second revision updates each existing answer rather than stacking rulings", () => {
  const source = "# Crosscurrent\n\nPlayers take turns.";
  const once = revise(source);
  assert.equal(once.match(/## Confirmed rules/g).length, 1);
  assert.ok(once.endsWith("- **Board size** — 5 × 5\n- **First move** — Blue starts.\n"));
  assert.equal(revise(once), once);
  assert.equal(revise(once, [["size", "6 × 6"]]), once.replace("5 × 5", "6 × 6"));
});

test("duplicate plain and bold rulings are reconciled without editing other sections", () => {
  const source = [
    "# Instructions",
    "Board size: original",
    "",
    "## Confirmed rules",
    "- board SIZE: 4 × 4",
    "* **Board size** — 3 × 3",
    "Stalemate: a draw.",
    "",
    "## Another section",
    "First move: an example.",
  ].join("\n");
  assert.equal(
    revise(source),
    [
      "# Instructions",
      "Board size: original",
      "",
      "## Confirmed rules",
      "- **Board size** — 5 × 5",
      "Stalemate: a draw.",
      "- **First move** — Blue starts.",
      "",
      "## Another section",
      "First move: an example.",
      "",
    ].join("\n"),
  );
});

test("quoted text and code never receive edits", () => {
  const code = "~~~md\n## Confirmed rules\nBoard size: 2 × 2\n~~~";
  const source = code + "\n## Confirmed rules\n> First move: Yellow.\n" + code;
  const result = revise(source);
  assert.ok(result.startsWith(source));
  assert.equal(result.match(/Board size: 2 × 2/g).length, 2);
  assert.throws(() => revise("# Game\n~~~\n## Confirmed rules"), /code block/);
});

test("review leaves commented drafts intact and always writes visible rulings", () => {
  const source = [
    "# New draft",
    "Blue starts. Red starts. <!-- old notes",
    "## Confirmed rules",
    "- **First move** — White starts.",
    "-->",
  ].join("\n");
  const once = revise(source);
  assert.ok(once.startsWith(source));
  assert.ok(once.endsWith("- **First move** — Blue starts.\n"));
  assert.equal(revise(once), once);
  assert.throws(() => revise(source.slice(0, -3)), /comment/);
});

test("citations target the exact passage despite wrapped rows and Unicode line breaks", () => {
  const draft =
    "# 🔹 Project\n" + "Long paragraph ".repeat(100) + "\u2028Blank.\u2029Blue starts. Red starts.";
  const range = citationRange(draft, { line: 4, text: "Red starts." });
  assert.equal(draft.slice(...range), "Red starts.");
  assert.equal(citationRange(draft, { line: 4, text: "Missing." }), undefined);
  assert.equal(citationRange(draft, { line: 5, text: "Missing." }), undefined);
  const clipped = { line: 2, text: "Long paragraph …" };
  assert.equal(draft.slice(...citationRange(draft, clipped)), "Long paragraph ".repeat(100));
});

test("a cited correction retains provisional answers only for identical local questions", () => {
  const board = { key: "size", topic: "Board size", evidence: [{ line: 1, text: "5 × 5" }] };
  const editor = {
    before: "5 × 5\n",
    after: "\nA draw.",
    replies: new Map([[JSON.stringify(board), "Use a 5 × 5 board."]]),
  };
  const draft = "5 × 5\nBlue goes first.\nA draw.";
  const answers = retainedAnswers(editor, draft, [board]);
  assert.deepEqual([...answers], [["size", "Use a 5 × 5 board."]]);
  assert.equal(retainedAnswers(editor, "New game\n" + draft, [board]).size, 0);
  assert.equal(retainedAnswers(editor, draft, [{ ...board, evidence: [] }]).size, 0);
  assert.equal(retainedAnswers(null, draft, [board]).size, 0);
});
