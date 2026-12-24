// Examples are built only from local addresses, server IDs and numeric positions.
// A design or run title never becomes shell or Python source.
import { node } from "./studio-board.js";
import { info, button, GO_REFERENCE } from "./studio-report.js";

const LOCAL = /^http:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?$/;
const positive = (n) => Number.isSafeInteger(n) && n > 0;
const four = "# Four in a Row\n\n<!-- selfplay: connect4 -->";
const preview = "/markdown?device=gpu&search_device=same&profile=preview";

// Copy a training budget, never an implementation, account or checkpoint.
// Query parameters are numbers, known server constants and validated run IDs.
function comparisonExample(job) {
  const { profile, max_minutes: minutes, max_tier: tier, evaluation_games: games, metrics } = job;
  const seed = job.seed ?? metrics?.seed;
  if (job.retest_of || job.retest || !["preview", "extended", "curriculum"].includes(profile)) return;
  if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) return;
  if (!positive(games) || games > 10000 || games !== metrics?.games) return;
  if (!Number.isFinite(metrics.Mean_Tension) || !Number.isFinite(metrics.Mean_Effective_Decision_Volume))
    return;
  if (minutes != null && (!Number.isFinite(minutes) || minutes <= 0)) return;
  if (profile === "extended" && minutes == null) return;
  if (profile === "preview" && (minutes != null || tier != null)) return;
  if (tier != null && !["Nano", "Micro", "Small", "Medium", "Large", "XLarge", "XXLarge"].includes(tier))
    return;
  const query = new URLSearchParams({ device: "gpu", search_device: "same", profile });
  if (minutes != null) query.set("max_minutes", minutes);
  if (tier != null) query.set("max_tier", tier);
  query.set("evaluation_games", games);
  query.set("seed", seed);
  query.set("compare_with", job.id);
  const ref = metrics.reference?.reference_run;
  if (ref !== GO_REFERENCE && ref !== "human-games-20260813") {
    if (typeof ref !== "string" || !/^[0-9a-f]{32}$/.test(ref)) return;
    query.set("reference_id", ref);
  }
  const plan = profile === "preview" ? "preview" : minutes != null ? minutes + " min" : "no time cap";
  const label = games === 1 ? "1 evaluation game" : games + " evaluation games";
  return {
    key: "compare",
    title: "Compare a new file · " + plan,
    path: "/markdown?" + query,
    file: true,
    run: true,
    peer: job.id,
    plan,
    help:
      "Train a fresh player on the GPU with design.md. Same budget and seed, " +
      label +
      ". The model size and search can vary with the rules.",
  };
}

export function examplesFor(origin, job, replay = "", move = null, referenceUnavailable = false) {
  if (!LOCAL.test(origin)) throw new Error("Open Studio on this computer to use the local API.");
  const base = origin + "/api/studio";
  const list = [
    {
      key: "file",
      title: "Run a Markdown file",
      path: preview,
      file: true,
      run: true,
      help: "Put a playable design named design.md in your working folder. The preview requires a GPU for training and search.",
    },
    {
      key: "four",
      title: "Try Four in a Row",
      path: "",
      body: { markdown: four, device: "gpu", search_device: "same", profile: "preview" },
      run: true,
      help: "Run the built-in game on the GPU. No file or sign-in required.",
    },
    {
      key: "check",
      title: "Check my GPU",
      path: "/devices/check",
      body: { device: "gpu", search_device: "same" },
      help: "Test training and batched predictions while the worker is free. This creates no run.",
    },
    {
      key: "piece",
      title: "Test a custom piece",
      path: "/pieces/try",
      body: {
        piece: {
          name: "Glider",
          shape: [[0,-1],[1,1],[0,0.5],[-1,1]],
          mark: "G",
          moves: [{ offsets: [[0,-1]], range: 2, mode: "move" }, { offsets: [[1,-1],[-1,-1]], mode: "capture" }],
        },
        board: [[0,0,0],[0,0,-1],[0,1,0]],
        source: 7,
      },
      help: "Glider starts at cell 7. It can slide to 4 or 1 and capture on 5. Edit the shape or moves to test your own piece. No training or account needed.",
    },
    {
      key: "schema",
      title: "Read the piece schema",
      path: "/pieces",
      help: "See the fields and limits for each piece in spec.pieces.",
    },
    {
      key: "runs",
      title: "List my runs",
      path: "?brief=true",
      help: "Read a short summary of each local run, newest first.",
    },
  ];
  if (typeof job?.id === "string" && /^[0-9a-f]{32}$/.test(job.id)) {
    const prefix = "/" + job.id;
    list.push({
      key: "status",
      title: "This run · progress",
      path: prefix,
      help: "Read the current stage, training curve, saved games and available files.",
    });
    if (job.status === "completed") {
      const pair = comparisonExample(job);
      if (pair && !referenceUnavailable) list.splice(1, 0, pair);
      list.push({
        key: "metrics",
        title: "This run · metrics",
        path: prefix + "/metrics",
        help: "Read the final Bushnell metrics without repeating training.",
      });
      if (/^g[1-9]\d*$/.test(replay) && positive(+replay.slice(1))) {
        const game = +replay.slice(1);
        list.push({
          key: "game",
          title: "Game " + game + " · moves",
          path: prefix + "/games/" + game,
          help: "Inspect the recorded positions, move choices and visit counts for this evaluation.",
        });
        if (Number.isSafeInteger(move) && move >= 0) {
          list.push({
            key: "report",
            title: "Game " + game + " · report at move " + move,
            path: prefix + "/report.html?game=" + game + "&move=" + move,
            html: true,
            help: "Download the complete offline report at the displayed position. The command writes HTML to standard output.",
          });
        }
      }
    }
    if (/^s[1-9]\d*$/.test(replay) && positive(+replay.slice(1))) {
      const sample = +replay.slice(1);
      list.push({
        key: "sample",
        title: "Replay " + sample + " · moves",
        path: prefix + "/replay/" + sample,
        help: "Read the sampled game you’re watching, including any moves still arriving.",
      });
    }
  }
  return list.map((item) => ({ ...item, url: base + item.path, base }));
}

// Keep diagnostics on stderr. The client can redirect stdout directly to a JSON file.
const modelWarning = `sample = result.get("prediction_check")
if isinstance(sample, dict) and sample.get("source") in ("search", "replay"):
    size = sample.get("positions")
    counts = sample.get("policies"), sample.get("values")
    if (
        type(size) is int
        and 64 <= size <= 512
        and all(type(n) is int and 1 <= n <= size for n in counts)
    ):
        outputs = ("initial move scores", "position values")
        fixed = " and ".join(name for n, name in zip(counts, outputs, strict=True) if n == 1)
        span = sample.get("value_span")
        if counts[1] > 1 and type(span) is float and 0 < span <= 1e-6:
            note = "Provisional score. "
            note += f"Position values were nearly constant across {size} positions."
            if counts[0] == 1:
                note += " Initial move scores were constant."
            print(note, file=sys.stderr)
        elif fixed:
            note = f"Provisional score. The model gave identical {fixed} across {size} positions."
            print(note, file=sys.stderr)`;

export function codeFor(entry, language) {
  const { base, url, path, file, body, run, html } = entry;
  const post = Boolean(body || file);
  const metrics = run || entry.key === "metrics";
  const type = file ? "text/markdown" : "application/json";
  // Single quotes in POSIX shell strings close the current literal.
  const quoted = (text) => "'" + text.replaceAll("'", "'\\''") + "'";
  if (language === "curl") {
    const parts = ["curl -sS --noproxy '*' " + quoted(url)];
    if (post)
      parts.push(
        "-H 'X-Selfplay: studio'",
        "-H 'Content-Type: " + type + "'",
        "--data-binary " + (file ? "@design.md" : quoted(JSON.stringify(body))),
      );
    return parts.join(" \\\n  ");
  }
  if (language !== "python") throw new Error("Unsupported example format");
  const lines = [
    ...(file
      ? [
          entry.peer
            ? '"""Train a new player on the GPU (' + entry.plan + ') and compare it with a local run."""'
            : '"""Send a playable Markdown file to Studio and print the Bushnell metrics."""',
          "",
          "import argparse",
        ]
      : []),
    ...(html ? [] : ["import json"]),
    ...(metrics || html ? ["import sys"] : []),
    ...(run ? ["import time"] : []),
    ...(file ? ["from pathlib import Path"] : []),
    "from urllib.error import HTTPError, URLError",
    "from urllib.request import ProxyHandler, Request, build_opener",
    "",
    'base = "' + base + '"',
    "local = build_opener(ProxyHandler({}))",
    "",
    "",
    "def read(path, body=None):",
    "    req = Request(base + path, data=body)",
  ];
  if (post)
    lines.push(
      "    if body is not None:",
      '        req.add_header("X-Selfplay", "studio")',
      '        req.add_header("Content-Type", "' + type + '")',
    );
  lines.push(
    "    try:",
    "        with local.open(req, timeout=90) as response:",
    html ? "            return response.read()" : "            return json.load(response)",
    "    except HTTPError as exc:",
    '        raise SystemExit(exc.read().decode("utf-8")) from None',
    "    except (TimeoutError, URLError) as exc:",
    '        raise SystemExit(f"Could not reach {base}. Check that Studio is running. {exc}") from None',
    "",
    "",
  );
  if (file)
    lines.push(
      "parser = argparse.ArgumentParser(description=__doc__)",
      'parser.add_argument("design", type=Path, nargs="?", default=Path("design.md"))',
      'parser.add_argument("--port", type=int, help="Override the local Studio port")',
      "args = parser.parse_args()",
      "if args.port is not None:",
      "    if not 1 <= args.port <= 65535:",
      '        parser.error("Choose a local port from 1 to 65535.")',
      '    base = f"http://' + new URL(base).hostname + ':{args.port}/api/studio"',
      "design = args.design",
      'if design.suffix.lower() not in {".md", ".markdown"}:',
      '    parser.error("Choose a Markdown file.")',
      "try:",
      '    with design.open("rb") as source:',
      "        payload = source.read(65537)",
      "    if len(payload) > 65536:",
      '        parser.error("Choose a Markdown file up to 64 KiB.")',
      "except OSError as exc:",
      "    parser.error(str(exc))",
    );
  if (body) lines.push("payload = json.dumps(" + JSON.stringify(body, null, 4) + ").encode()");
  lines.push("result = read(" + JSON.stringify(path) + (post ? ", payload" : "") + ")");
  if (run)
    lines.push(
      'job = "/" + result["id"]',
      'print("Watch live", base.removesuffix("/api/studio") + "/#" + result["id"], file=sys.stderr)',
      'while result["status"] == "running":',
      "    time.sleep(1)",
      "    result = read(job)",
      'if result["status"] != "completed":',
      "    raise SystemExit(json.dumps(result, indent=2))",
      'result = read(job + "/metrics")',
    );
  if (metrics) lines.push(modelWarning);
  if (entry.peer)
    lines.push(
      'print("Compare", base.removesuffix("/api/studio") + "/#" + job[1:] + "/compare/' +
        entry.peer +
        '", file=sys.stderr)',
    );
  lines.push(html ? "sys.stdout.buffer.write(result)" : "print(json.dumps(result, indent=2))");
  return lines.join("\n");
}

export function apiGuide(origin, job, viewer, schema, download, referenceUnavailable) {
  const options = examplesFor(origin, job, viewer.last, viewer.cursor, referenceUnavailable);
  const wrap = node("div", "apiExamples");
  const pick = node("select");
  pick.setAttribute("aria-label", "API example");
  for (const { title, key } of options) pick.add(new Option(title, key));
  const help = node("p", "apiHint");
  const menu = node("div", "apiMenu");
  const method = node("span", "apiMethod");
  const script = node("pre", "apiScript");
  script.tabIndex = 0;
  script.setAttribute("aria-label", "Example code");
  const copy = button(
    "Copy code",
    async () => {
      const current = script.textContent;
      try {
        await navigator.clipboard.writeText(current);
        if (script.textContent === current) copy.textContent = "Copied";
      } catch {
        if (script.textContent !== current || !script.isConnected) return;
        const selection = getSelection();
        selection.selectAllChildren(script);
        copy.textContent = "Selected";
      }
    },
    "apiCopy",
  );
  copy.setAttribute("aria-live", "polite");
  const save = button(
    "Save .py",
    () => download(script.textContent + "\n", "studio-" + pick.value + ".py", "text/x-python"),
    "link",
  );
  let language = "python";
  const python = button("Python", () => show("python"));
  const curl = button("cURL", () => show("curl"));
  const hint = node("p", "apiNote");
  function show(next) {
    language = next;
    const entry = options.find((item) => item.key === pick.value);
    method.textContent = entry.body || entry.file ? "POST" : "GET";
    python.setAttribute("aria-pressed", String(language === "python"));
    curl.setAttribute("aria-pressed", String(language === "curl"));
    copy.textContent = "Copy code";
    save.hidden = language !== "python";
    script.textContent = codeFor(entry, language);
    script.scrollTop = 0;
    script.scrollLeft = 0;
    help.textContent = entry.help;
    const out = entry.html ? "report.html" : entry.run ? "metrics.json" : "result.json";
    hint.replaceChildren(
      language === "python"
        ? "Run the saved script in the same folder with Python 3.10 or later."
        : entry.run
          ? "Use a POSIX shell. The response includes the run ID. Select the run in Studio to copy its metrics request."
          : "Use a POSIX shell on this computer.",
    );
    if (language === "python")
      hint.append(
        node(
          "code",
          "",
          "python studio-" + pick.value + ".py" + (entry.file ? " design.md" : "") + " > " + out,
        ),
      );
  }
  menu.append(python, curl, method, copy);
  const foot = node("div", "apiActions");
  foot.append(save, schema);
  const more = node("details");
  more.append(
    node("summary", "", "Endpoints and plan access"),
    node(
      "p",
      "",
      "Requests stay on this computer. These examples never authorize a plan request. For prose, connect and approve a build in Studio. In your own client, authorize explicitly with use_chatgpt and the private local.key in X-Selfplay-User. Keep the key out of URLs and logs.",
    ),
    node(
      "pre",
      "",
      [
        "GET /{id}",
        "GET /{id}/replay/1",
        "GET /{id}/metrics",
        "GET /{id}/openings",
        "GET /{id}/games/1",
        "GET /{id}/lines",
        "GET /{id}/cutoffs",
        "POST /{id}/retest",
        "POST /{id}/stop",
        "POST /{id}/resume",
      ].join("\n"),
    ),
  );
  pick.onchange = () => show(language);
  show(language);
  wrap.append(pick, help, menu, script, hint, foot);
  if (referenceUnavailable && job?.status === "completed" && comparisonExample(job))
    wrap.append(
      node(
        "p",
        "apiNote",
        "The comparison script needs this run’s saved index reference, which is unavailable. Edit the design to choose another reference.",
      ),
    );
  wrap.append(more);
  info("Local API", wrap);
}
