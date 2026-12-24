// An author's decisions travel with their Markdown. No inferred answer is preselected.
import { $, node, icon } from "./studio-board.js";
import { button } from "./studio-report.js";
import { printPosition } from "./studio-delight.js";

// The same catalogue drives the quick picks and the full example list.
export const sampleGames = [
  { key: "four-in-a-row", title: "Four in a Row", detail: "Drop discs into columns and connect four." },
  { key: "orrery-offline", title: "Orrery", family: "Orrery", detail: "Turn the rings to line up three stones at the same hour." },
  { key: "lanterns-offline", title: "Lanterns", family: "Lanterns", detail: "Claim opposite corners of a small square." },
  { key: "go9x9", title: "Go 9×9", detail: "Surround territory on a small Go board." },
  { key: "chess", title: "Chess", detail: "Move six kinds of pieces and checkmate the king." },
  { key: "cairns-offline", title: "Cairns", detail: "Cover smaller pieces and reveal them again." },
  { key: "canopy", title: "Canopy", detail: "Nest smaller owls and line up three." },
  { key: "gobblet", title: "Gobblet", detail: "Cover smaller pieces and line up four visible ones." },
  { key: "cinder-run-offline", title: "Cinder Run", detail: "Drive, leave cover and fire sideways to catch the other tank." },
  { key: "relay-offline", title: "Relay", detail: "Jump over gaps and capture the opposing star." },
  { key: "orrery-ii-offline", title: "Orrery II", family: "Orrery", detail: "Line up three stones at each of two hours at once." },
];
export const sampleDrafts = [
  { key: "lanterns", title: "Lanterns", family: "Lanterns", detail: "A short, complete set of rules to build from." },
  { key: "rules-review", title: "Crosscurrent", detail: "Resolve conflicting rules about setup and turn order." },
  { key: "orrery", title: "Orrery", family: "Orrery", detail: "Describe a rotating board and a single winning line." },
  { key: "orrery-ii", title: "Orrery II", family: "Orrery", detail: "Try a different win condition on the same board." },
];

// A miniature of a legal position for each bundled board. These are stationery
// for the chooser. A user's rules are only played inside the game worker.
const prints = {
  gobblet: {
    game: "gobblet",
    board: ["..o.", "xxo.", ".oxx", "o..x"],
    stacks: [[], [], [-4], [], [4], [-2, 3], [-3], [], [], [-4], [2], [4], [-3], [], [], [1]],
    finish: ["#191b18", "#faf3df", "Forest", "#37705a", "#102a19"],
  },
  canopy: {
    game: "canopy",
    board: ["x.o", ".o.", "x.o"],
    stacks: [[3], [], [-1], [], [1, -2], [], [2], [], [-2]],
    finish: ["#ce451b", "#2168a0", "", "#28594f", "#102e2a"],
  },
  "four-in-a-row": {
    game: "connect4",
    board: [".......", ".......", "..xxo..", "..oxxo.", ".ooxox.", ".xoxxo."],
    finish: ["#201f1e", "#fff7e2", "", "#ff5025", "#d53913"],
  },
  "orrery-offline": {
    game: "designed",
    board_layout: "rings",
    board: ["ooxoxoxoxox.", "..x.x..x..o.", "...x......o."],
    finish: ["#ff5526", "#fff6de", "", "#292b26", "#0f100f"],
  },
  "lanterns-offline": {
    game: "designed",
    board: ["..ox.", ".xox.", "xo+..", "ox.xo", "..ox."],
    finish: ["#191b18", "#faf3df", "", "#3c7963", "#184e3a"],
  },
  go9x9: {
    game: "go9x9",
    board: [
      ".........",
      "....o....",
      "..xx..x..",
      "...xoo...",
      ".........",
      "...xxxx..",
      "..ooooo..",
      ".........",
      ".........",
    ],
    finish: ["#1b1916", "#fff4df", "", "#e9b65a", "#664111"],
  },
};
export function examplePrint(key) {
  const pattern = prints[key];
  if (!pattern) return null;
  const canvas = node("canvas");
  canvas.setAttribute("aria-hidden", "true");
  const tokens = { ".": 0, x: 1, o: -1, "+": 2 };
  const board = pattern.board.map((row) => Array.from(row, (value) => tokens[value]));
  printPosition(canvas, { board, stacks: pattern.stacks, board_layout: pattern.board_layout }, null, pattern.game, pattern.finish);
  return canvas;
}

// The optional stamp travels with the code block in an exported playable file.
// Keep it out of the prose when starting a new implementation.
export function gameSections(design) {
  const block =
    /^\x60{3}selfplay-js[ \t]*\r?\n([\s\S]*?)^\x60{3}[ \t]*\r?$(?:\r?\n<!-- selfplay-rules-sha256: [a-f0-9]{64} -->)?/m.exec(
      design,
    );
  if (!block) return { main: design };
  return {
    main: (design.slice(0, block.index) + design.slice(block.index + block[0].length)).trim(),
    code: block[1],
    start: block.index + block[0].indexOf("\n") + 1,
  };
}

export function jumpToRules() {
  const area = $("markdown");
  const { start } = gameSections(area.value);
  if (start == null) return;
  area.focus();
  revealCitation(area, [start, start]);
}

const kinds = {
  conflict: "Conflicting rules",
  scope: "Engine limit",
  missing: "Open rule",
  clarify: "Clarification",
};
const number = (n) => String(n).padStart(2, "0");
const required = (q) => q.kind === "conflict" || q.kind === "scope" || q.key.startsWith("chatgpt-");
const oneLine = (text) => text.replace(/\s+/gu, " ").trim();

// A chat's copy-code control often omits the fence. Keep the designer's
// original wording and rulings, even when the reply contains another title.
export function withGameCode(draft, reply) {
  const lines = reply.replace(/\r\n?/g, "\n").split("\n");
  const fences = lines.flatMap((line, i) => (/^\s*\x60{3}/.test(line) ? [i] : []));
  if (fences.length) {
    const [start, end] = fences;
    if (
      fences.length !== 2 ||
      !/^\x60{3}(?:selfplay-js|js|javascript)?$/i.test(lines[start].trim()) ||
      lines[end].trim() !== "\x60\x60\x60"
    )
      throw new Error("Paste one complete selfplay-js block or the JavaScript inside it.");
    // With no local draft, keep the title and written rules from a starter prompt.
    if (!draft.trim()) draft = lines.slice(0, start).join("\n").trim();
    reply = lines.slice(start + 1, end).join("\n");
  }
  if (!draft.trim()) draft = "# My game";
  const code = reply.trim();
  if (!/\bspec\b/.test(code) || !/\binitial\b/.test(code) || !/\bstep\b/.test(code))
    throw new Error(
      "Paste the game code with spec, initial and step. Choose Copy prompt to request it from your agent.",
    );
  if (code.includes("\0") || code.includes("<!-- selfplay:"))
    throw new Error("Remove null characters and built-in game markers from the code.");
  const blank = draft.endsWith("\n\n") ? "" : draft.endsWith("\n") ? "\n" : "\n\n";
  const text = draft + blank + "\x60\x60\x60selfplay-js\n" + code + "\n\x60\x60\x60\n";
  if (new TextEncoder().encode(text).length > 65536)
    throw new Error("The design and code together exceed 64 KB. Shorten them and try again.");
  return text;
}

// The reviewer uses Python's splitlines. Textareas normalize CRLF to LF but
// pasted text can still contain Unicode line or paragraph separators.
export function citationRange(text, { line, text: quote }) {
  const lines = text.split(/[\n\v\f\r\x1c-\x1e\x85\u2028\u2029]/);
  const value = lines[line - 1];
  if (!value || !quote) return;
  const offset = lines.slice(0, line - 1).reduce((sum, prior) => sum + prior.length + 1, 0);
  const position = value.indexOf(quote);
  if (position >= 0) return [offset + position, offset + position + quote.length];
  // The local reviewer truncates long lines for display only.
  if (quote.endsWith("…") && value.trimStart().startsWith(quote.slice(0, -1)))
    return [offset, offset + value.length];
}

export function nextRuling(text, lines, cursor) {
  const values = text.split(/[\n\v\f\r\x1c-\x1e\x85\u2028\u2029]/);
  const wanted = new Set(lines);
  let offset = 0,
    first;
  for (const [i, value] of values.entries()) {
    if (value && wanted.has(i + 1)) {
      const range = [offset, offset + value.length];
      first ??= range;
      if (offset > cursor) return range;
    }
    offset += value.length + 1;
  }
  return first;
}

function revealCitation(area, [start, end]) {
  area.setSelectionRange(start, end);
  // Measure wrapped rows at the editor's actual text width without mutating
  // its value or native undo history.
  const measure = node("textarea");
  const style = getComputedStyle(area);
  Object.assign(measure.style, {
    position: "fixed",
    visibility: "hidden",
    overflow: "hidden",
    width: area.clientWidth + "px",
    height: "0",
    minHeight: "0",
    border: "0",
    padding: style.padding,
    font: style.font,
    letterSpacing: style.letterSpacing,
    tabSize: style.tabSize,
  });
  measure.value = area.value.slice(0, start);
  area.after(measure);
  area.scrollTop = measure.scrollHeight - 2 * parseFloat(style.lineHeight);
  measure.remove();
}

// Keep explicit, provisional answers to other local conflicts during a
// targeted correction. A new draft or any change to a question resets it.
export function retainedAnswers(edit, text, questions) {
  const kept = new Map();
  if (!edit || !text.startsWith(edit.before) || !text.endsWith(edit.after)) return kept;
  for (const q of questions) {
    const reply = edit.replies.get(JSON.stringify(q));
    if (reply) kept.set(q.key, reply);
  }
  return kept;
}

// Match the forms accepted by studio.review._lines. Keep quoted examples and
// fenced code unchanged, even if they contain text that looks like a ruling.
const ruling = /^(?:[-*]\s+)?(?:\*\*([^*\n]{1,70})\*\*|([^*:\n—]{1,70}?))\s*(?:—|:)\s*\S/;
export function amendments(markdown, questions, answers) {
  const resolved = questions.filter((q) => answers.get(q.key));
  if (!resolved.length) return markdown;
  const replacements = new Map(
    resolved.map((q) => [q.topic.toLowerCase(), `- **${q.topic}** — ${oneLine(answers.get(q.key))}`]),
  );
  const seen = new Set(),
    lines = [];
  let inRules = false,
    comment = false,
    fence = "",
    insertAt = -1;
  for (const raw of markdown.trimEnd().split("\n")) {
    const line = raw.trim();
    // A previous draft may be hidden inside a multiline Markdown comment.
    // The local reviewer ignores it, so never put confirmed answers there.
    if (!fence && (comment || line.includes("<!--"))) {
      const wasHidden = comment;
      comment = line.lastIndexOf("<!--") > line.lastIndexOf("-->") || (comment && !line.includes("-->"));
      if (wasHidden || comment || line.startsWith("<!--")) {
        lines.push(raw);
        continue;
      }
    }
    const marker = line.match(/^(?:\x60{3}|~{3})/)?.[0];
    if (marker && (!fence || marker === fence)) fence = fence ? "" : marker;
    if (!fence && line.startsWith("#")) {
      inRules = line.toLowerCase() === "## confirmed rules";
    }
    const match = inRules && !fence && line.match(ruling);
    const key = match && (match[1] || match[2]).trim().toLowerCase();
    if (replacements.has(key)) {
      if (!seen.has(key)) lines.push(replacements.get(key));
      seen.add(key);
    } else {
      lines.push(raw);
    }
    if (inRules && !fence && line) insertAt = lines.length;
  }
  const additions = Array.from(replacements, ([key, value]) => !seen.has(key) && value).filter(Boolean);
  if (insertAt !== -1) lines.splice(insertAt, 0, ...additions);
  else {
    if (fence) throw new Error("Close the Markdown code block before adding rulings.");
    if (comment) throw new Error("Close the Markdown comment before adding rulings.");
    lines.push(
      "",
      "## Confirmed rules",
      "",
      "These rulings take precedence over the earlier wording.",
      "",
      ...additions,
    );
  }
  return lines.join("\n") + "\n";
}

function thumbnail(answer) {
  const match = answer.match(/\b(\d{1,2})\s*[x×]\s*(\d{1,2})\b/i);
  if (!match) return;
  const [a, b] = match.slice(1).map(Number);
  if (a < 1 || b < 1 || a > 19 || b > 19) return;
  const grid = node("span", "ruleGrid");
  const unit = Math.max(2, Math.floor(42 / Math.max(a, b)));
  grid.style.setProperty("--unit", unit + "px");
  grid.style.width = unit * a + 1 + "px";
  grid.style.height = unit * b + 1 + "px";
  grid.setAttribute("aria-hidden", "true");
  return grid;
}

export class RulesReview {
  constructor({ request, setDraft, draftText, refresh }) {
    this.request = request;
    this.setDraft = setDraft;
    this.draftText = draftText;
    this.refresh = refresh;
    this.dialog = $("rulesEditor");
    this.answers = new Map();
    $("ruleHint").onclick = () => this.open();
    $("rulingJump").onclick = () => {
      if (!this.digest || !this.local?.ruling_lines?.length) return;
      const area = $("markdown");
      const range = nextRuling(area.value, this.local.ruling_lines, area.selectionStart);
      if (!range) return;
      area.focus();
      revealCitation(area, range);
      if (this.local.ruling_lines.length > 1) $("rulingJump").lastElementChild.textContent = "Next";
    };
    $("askReviewer").onclick = () => this.consent();
    $("ruleNext").onclick = () => this.forward();
    $("ruleBack").onclick = () => this.back();
  }

  // An undo entry lives in this tab only. Never copy account details,
  // approval to send a request, or an unfinished plan request into it.
  snapshot() {
    if (!this.digest) return this.restoring;
    if (this.loading) return;
    return {
      digest: this.digest,
      local: this.local,
      report: this.report,
      answers: new Map(this.answers),
      index: this.index,
      accepted: this.accepted,
    };
  }

  invalidate({ replaced = false, restoring } = {}) {
    if (replaced) this.edit = null;
    this.restoring = restoring;
    this.digest = null;
    $("rulingJump").hidden = true;
    this.serial = (this.serial || 0) + 1;
    this.loading = false;
    this.accepted = false;
  }

  bind(info, account) {
    this.account = account;
    const show = info?.method === "chatgpt" && info.review;
    $("ruleHint").hidden = !show;
    const jump = $("rulingJump");
    const n = show ? info.review.ruling_lines?.length : 0;
    jump.hidden = !n;
    if (n && this.digest !== info.digest) {
      jump.firstElementChild.textContent =
        n === 1 ? "1 confirmed rule overrides earlier text" : `${n} confirmed rules override earlier text`;
      jump.lastElementChild.textContent = "Review";
    }
    if (!show) return;
    if (this.digest !== info.digest) {
      // Recheck the Markdown locally before trusting a previous answer.
      const saved =
        this.restoring?.digest === info.digest &&
        JSON.stringify(this.restoring.local) === JSON.stringify(info.review)
          ? this.restoring
          : null;
      this.restoring = undefined;
      this.digest = info.digest;
      this.accepted = saved?.accepted ?? false;
      this.local = info.review;
      this.report = saved?.report ?? info.review;
      this.answers = saved?.answers ?? retainedAnswers(this.edit, $("markdown").value, this.questions);
      this.index = saved?.index ?? 0;
      this.loading = false;
    }
    const count = this.questions.length;
    const urgent = this.questions.filter(required).length;
    const title = this.loading
      ? "Checking with ChatGPT…"
      : this.accepted
        ? "Rulings confirmed"
        : count
          ? `${count} rule question${count === 1 ? "" : "s"}`
          : this.report.source === "chatgpt"
            ? "ChatGPT review ready"
            : "No obvious gaps found";
    $("ruleHint").classList.toggle("attention", this.blocked);
    $("ruleHintTitle").textContent = title;
    $("ruleHintDetail").textContent = this.loading
      ? "Open to check progress or stop waiting."
      : this.accepted
        ? "Open review or edit the draft."
        : urgent
          ? this.questions
              .filter(required)
              .slice(0, 3)
              .map((q) => q.topic)
              .join(" · ")
          : count
            ? this.questions
                .slice(0, 3)
                .map((q) => q.topic)
                .join(" · ")
            : this.report.source === "chatgpt"
              ? this.report.summary
              : "Quick local check · Open review for a closer look.";
  }

  get questions() {
    return this.report?.questions || [];
  }
  get blocked() {
    return !this.accepted && this.questions.length > 0;
  }

  merge(report) {
    const topics = new Set(report.questions.map((q) => q.topic.toLowerCase()));
    const leftover = this.local.questions.filter((q) => required(q) && !topics.has(q.topic.toLowerCase()));
    this.report = { ...report, questions: [...report.questions, ...leftover] };
    this.accepted = false;
    this.answers.clear();
    this.index = 0;
    this.refresh();
  }

  open(report) {
    this.edit = null;
    if (report) this.merge(report);
    if (!this.dialog.open) this.dialog.showModal();
    if (this.loading) return this.waiting();
    this.show(this.accepted || !this.questions.length ? this.questions.length : this.index);
  }

  get canReview() {
    return this.account?.active && this.report.source !== "chatgpt" && !this.loading;
  }

  heading(topic, title) {
    this.dialog.scrollTop = 0;
    $("reviewError").hidden = true;
    $("ruleTopic").textContent = topic;
    $("ruleQuestion").textContent = title;
    $("ruleQuestion").focus({ preventScroll: true });
    $("ruleAnswers").replaceChildren();
    $("ruleSource").textContent = this.report.source === "chatgpt" ? "ChatGPT review" : "Local check";
    $("ruleNext").disabled = false;
    $("ruleBack").hidden = false;
    $("askReviewer").hidden = !this.canReview || this.mode === "consent" || this.answers.size > 0;
    this.nav();
  }

  nav(reveal = true) {
    const items = this.questions.map((q, i) => {
      const item = button("", () => this.show(i), "ruleStep");
      item.disabled = this.loading;
      item.setAttribute("aria-current", String(this.mode === "question" && i === this.index));
      const mark = node("span");
      if (this.answers.has(q.key)) mark.append(icon("check"));
      else mark.textContent = number(i + 1);
      item.append(mark, node("span", "", q.topic));
      return item;
    });
    $("ruleIndex").replaceChildren(...items);
    if (!reveal) return;
    $("ruleIndex")
      .querySelector("[aria-current=true]")
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  show(index) {
    this.index = index;
    if (index >= this.questions.length) return this.summary();
    this.mode = "question";
    const q = this.questions[index],
      area = $("ruleAnswers");
    this.heading(
      `${number(index + 1)} / ${number(this.questions.length)}  ·  ${kinds[q.kind]}`,
      q.question,
    );
    $("ruleSource").textContent = q.key.startsWith("chatgpt-") ? "ChatGPT review" : "Local check";
    $("ruleBack").textContent = index ? "Previous" : "Edit design";
    $("ruleNext").textContent = index === this.questions.length - 1 ? "Check answers" : "Next question";
    if (q.evidence.length) {
      const excerpts = node("div", "excerpts");
      for (const ref of q.evidence) {
        const quote = button("", () => this.editLine(ref), "excerpt");
        quote.title = "Edit this passage in your draft";
        quote.setAttribute("aria-label", `Edit line ${ref.line}. ${ref.text}`);
        quote.append(node("span", "", `L${ref.line}`), node("span", "", ref.text));
        excerpts.append(quote);
      }
      area.append(excerpts);
    }
    const field = node("textarea");
    field.id = "ruleRuling";
    field.placeholder = q.choices.length
      ? "Or write your own rule…"
      : "Write the rule as it should appear in the design…";
    field.rows = 3;
    field.maxLength = 800;
    field.setAttribute("aria-label", `Your ruling on ${q.topic}`);
    field.value = this.answers.get(q.key) || "";
    const choices = node("div", "rulings");
    const options = q.choices.map((value) => {
      const choice = button(
        "",
        () => {
          field.value = value;
          update();
        },
        "ruling",
      );
      const grid = thumbnail(value);
      if (grid) choice.append(grid);
      choice.append(node("span", "", value), node("i"));
      choices.append(choice);
      return choice;
    });
    if (options.length) area.append(choices);
    area.append(field);
    const skip = button(
      "Already covered or not applicable",
      () => {
        this.answers.set(q.key, null);
        this.advance();
      },
      "link skipRule",
    );
    if (!required(q)) area.append(skip);
    const paint = () => {
      const answer = this.answers.get(q.key);
      $("ruleNext").disabled = !this.answers.has(q.key);
      options.forEach((element, i) =>
        element.setAttribute("aria-pressed", String(answer === q.choices[i])),
      );
      skip.setAttribute("aria-pressed", String(answer === null));
    };
    const update = () => {
      const wasAccepted = this.accepted;
      const hadAnswer = this.answers.has(q.key);
      const text = oneLine(field.value);
      if (text) this.answers.set(q.key, text);
      else this.answers.delete(q.key);
      this.accepted = false;
      $("askReviewer").hidden = !this.canReview || this.answers.size > 0;
      // Keep the mobile question strip in place while someone types a ruling.
      if (hadAnswer !== this.answers.has(q.key)) this.nav(false);
      if (wasAccepted) this.refresh();
      paint();
    };
    field.onfocus = () => field.scrollIntoView({ block: "nearest" });
    field.oninput = update;
    paint();
  }

  editLine(ref) {
    this.dialog.close();
    const area = $("markdown");
    area.focus();
    if (!ref) return;
    const range = citationRange(area.value, ref);
    if (!range) return;
    if (this.report.source === "local") {
      const replies = new Map();
      for (const q of this.questions) {
        if (q.kind === "conflict" && !q.evidence.some((e) => e.line === ref.line))
          replies.set(JSON.stringify(q), this.answers.get(q.key));
      }
      this.edit = {
        before: area.value.slice(0, range[0]),
        after: area.value.slice(range[1]),
        replies,
      };
    }
    revealCitation(area, range);
  }

  summary() {
    this.mode = "summary";
    const count = this.questions.length;
    const solved = this.questions.filter((q) => this.answers.get(q.key));
    this.heading("Before implementation", count ? "Check your rulings" : "Ready for your review");
    const area = $("ruleAnswers");
    if (this.report.source === "chatgpt") area.append(node("p", "reviewNote", this.report.summary));
    if (count) {
      for (const q of this.questions) {
        const row = button("", () => this.show(this.questions.indexOf(q)), "checkAnswer");
        row.append(
          node("strong", "", q.topic),
          node("span", "", this.answers.get(q.key) || "Already covered or not applicable"),
          icon("write"),
        );
        area.append(row);
      }
      area.append(
        node(
          "p",
          "hint",
          solved.length
            ? "These answers update the Confirmed rules section and take precedence over earlier wording. You can edit the draft before starting."
            : "The original wording will stay in place.",
        ),
      );
    } else {
      area.append(
        node(
          "p",
          "reviewNote",
          this.report.source === "local"
            ? "The local check looks for common gaps in English rules. It can miss ambiguity. Check the first move, captures, ties and any situation where play could repeat."
            : "Read the interpretation above and edit the design if needed. No code has been requested.",
        ),
      );
      if (this.canReview) area.append(button("Review with ChatGPT", () => this.consent(), "wide"));
      $("askReviewer").hidden = true;
    }
    $("ruleNext").textContent = solved.length ? "Apply to draft" : "Return to draft";
    $("ruleBack").textContent = "Previous";
    $("ruleBack").hidden = !count;
  }

  advance() {
    const next = this.index + 1;
    const unanswered = this.questions.findIndex((q) => !this.answers.has(q.key));
    this.show(next >= this.questions.length && unanswered >= 0 ? unanswered : next);
  }

  back() {
    if (this.mode === "waiting") {
      // The service may already have accepted the request. Ignore its answer,
      // restore the local questions and leave plan use to a new explicit action.
      this.serial++;
      this.loading = false;
      this.refresh();
      return this.show(this.index);
    }
    if (this.mode === "consent") return this.show(this.index);
    if (!this.index) return this.editLine();
    this.show(this.index - 1);
  }

  async forward() {
    if (this.mode === "consent") return this.deep();
    if (this.mode === "question") return this.advance();
    if (this.mode !== "summary") return;
    const area = $("markdown");
    const source = area.value;
    let revised;
    try {
      revised = amendments(source, this.questions, this.answers);
    } catch (error) {
      return this.error(error.message);
    }
    if (new TextEncoder().encode(revised).length > 65536)
      return this.error("These answers would exceed 64 KB. Shorten the design or a ruling first.");
    const changed = revised !== source;
    if (!changed && this.local.questions.some(required))
      return this.error(
        "This ruling is already in the draft. Choose a different answer or edit the conflicting lines.",
      );
    this.dialog.close();
    if (changed) {
      const next = await this.setDraft(revised);
      if (!next || next.digest !== this.digest) return;
      area.scrollTop = area.scrollHeight;
    }
    // A confirmed answer may already be in the draft. Only remaining local
    // conflicts block it after every required review question has been answered.
    this.accepted = !this.local.questions.some(required);
    this.refresh();
    if (!this.accepted && changed) return this.open();
    // Applying from the bottom of a narrow composer can leave the Markdown
    // above the viewport. Expose the result without raising a touch keyboard.
    area.scrollIntoView({ block: "nearest" });
    const focus = matchMedia("(pointer: coarse)").matches ? $("ruleHint") : area;
    focus.focus({ preventScroll: true });
    focus.scrollIntoView({ block: "nearest" });
  }

  consent() {
    if (!this.canReview) return;
    this.mode = "consent";
    this.connection = this.account.active;
    const label = this.account.accounts.find((a) => a.id === this.connection)?.label;
    this.heading("One plan request", "Review the design with ChatGPT?");
    $("ruleAnswers").append(
      node("strong", "", label || "Your connected account"),
      node(
        "p",
        "reviewNote",
        "Send the current Markdown and review instructions to OpenAI once. ChatGPT will check for contradictions, edge cases and missing decisions. Plan or credit limits apply.",
      ),
      node("p", "hint", "No game will be built or trained. You will approve implementation separately."),
    );
    const link = node("a", "", "Manage usage ↗");
    link.target = "_blank";
    link.rel = "noreferrer";
    link.href = "https://chatgpt.com/settings/usage";
    $("ruleAnswers").append(link);
    $("ruleBack").textContent = "Back";
    $("ruleNext").textContent = "Use plan for review";
  }

  waiting() {
    this.mode = "waiting";
    this.heading("ChatGPT review", "Reading the rules…");
    $("ruleAnswers").append(
      node(
        "p",
        "reviewNote",
        "Close this panel to keep waiting in the background. Stop waiting to use the local check and discard the response. The request may still count toward your plan.",
      ),
    );
    $("ruleNext").disabled = true;
    $("ruleNext").textContent = "Review in progress";
    $("ruleBack").textContent = "Stop waiting";
  }

  error(message) {
    $("reviewError").hidden = false;
    $("reviewError").textContent = message;
    $("reviewError").scrollIntoView({ block: "nearest" });
  }

  async deep() {
    if (!this.canReview || this.loading) return;
    if (this.connection !== this.account?.active)
      return this.error("The account changed. Go back and review the new account.");
    this.loading = true;
    this.refresh();
    this.waiting();
    const digest = this.digest,
      serial = this.serial;
    try {
      const answer = await this.request("/review", {
        markdown: this.draftText(),
        use_chatgpt: true,
        expected_connection: this.connection,
      });
      if (this.digest !== digest || this.serial !== serial) return;
      if (answer.digest !== digest) throw new Error("The draft changed. Check the rules again.");
      this.loading = false;
      this.merge(answer);
      if (this.dialog.open) this.show(0);
    } catch (error) {
      if (this.digest !== digest || this.serial !== serial) return;
      this.loading = false;
      this.refresh();
      if (this.dialog.open) {
        this.show(this.index);
        this.error(error.message);
      } else {
        $("composeError").hidden = false;
        $("composeError").textContent = error.message;
      }
    }
  }
}
