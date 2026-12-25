# Selfplay Studio Guide

Selfplay Studio runs on your computer and trains one AI player on both sides of
a two-player board game. You can start with a [recorded example](#from-file-to-replay)
or [bring your own rules in Markdown](#design-formats-and-account-use).

Keep the terminal window open while Studio is running; you can close the browser
tab anytime during training and return to [http://127.0.0.1:8873/](http://127.0.0.1:8873/)
to check progress.

### Contents

**Setup & Hardware**
- [Install on a computer with a GPU](#install-on-a-computer-with-a-gpu) — Quick start, PyTorch builds, CLI install, and GPU verification

**Using Studio**
- [From file to replay](#from-file-to-replay) — Running your first game, steering replays, and playing moves against the model
- [Share a replay and results](#share-a-replay-and-results) — Offline HTML reports and opening explorer
- [Train longer after a preview](#train-longer-after-a-preview) · [What the plans measure](#what-the-plans-measure) — Preview vs. timed vs. full curriculum, replay tools, and training internals

**Writing & Testing Your Own Games**
- [Design formats and account use](#design-formats-and-account-use) — Plain English (ChatGPT or your own coding agent), embedded JS, built-ins, and sign-in
- [Review a design](#review-a-design) — Catching contradictions before you build
- [Which games fit](#which-games-fit) — Supported mechanics checklist, [custom pieces](#define-a-piece-once), [multi-step turns](#when-two-choices-make-one-turn), and [local engine checks](#local-engine-check)
- [Try the rules before training](#try-the-rules-before-training) — Interactive playtest, custom layouts, stone animations, and immediate-reply checks
- [Ring boards and replays](#ring-boards-and-replays) · [Take a game to another computer](#take-a-game-to-another-computer)

**Comparing Games & Checking Results**
- [Compare games](#compare-games) — Classic benchmarks, side-by-side runs, [replaying under both rules](#replay-a-game-under-both-rules), and [sharing comparisons](#share-the-comparison)
- [Change a rule and test it](#change-a-rule-and-test-it) — End-to-end rule-iteration workflow
- [Read the mastery curve](#read-the-mastery-curve) — How scores change as models grow
- [Check the model behind a score](#check-the-model-behind-a-score) · [Test a saved model](#test-a-saved-model)

**Automation & Benchmarks**
- [HTTP API](#http-api) — Python scripts, cURL, and every local server endpoint
- [Reproducing the checks from a checkout](#reproducing-the-checks-from-a-checkout) — Parity, throughput, and playing-strength benchmarks

---

## Install on a computer with a GPU

Pick **one** of the two quick-start paths below (both use Python 3.12, PyTorch
2.10.0, NumPy 2.4.3, and QuickJS-NG 0.18.0.2, with all browser assets bundled).
The first launch downloads several gigabytes of packages. Prebuilt wheels are
available for Apple silicon, Windows x64, and Linux (x86-64 or ARM64 with
glibc 2.28+).

- **Launcher ZIP:** Extract the whole folder and open **Start here.html** (works
  offline; a plain-text copy is in **Start here.md**). Editions with `with-uv`
  in the filename bundle `uv`—keep the `runtime` folder beside the launcher.
  Runs are saved under `~/Selfplay Studio/runs`.
- **Source checkout:** Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
  then launch from the repository root:
  - **macOS (Apple silicon):** Open `launch/Studio.command` *(use a native arm64 terminal so `uv` selects arm64 Python)*.
  - **Windows x64:** Open `launch/Studio.cmd`.
  - **Linux:** Run `sh launch/Studio.command`.

You can also start directly from a source checkout with one command (runs save
to `./runs`; pass `--root PATH` to open another library):

```sh
uv tool run --no-config --python 3.12 --torch-backend auto --with "torch==2.10.0,numpy==2.4.3,quickjs-ng==0.18.0.2" --from . selfplay studio --open
```

> **Tip for CLI examples:** Later CLI examples assume the
> [manual CLI install](#manual-installation-for-the-cli-or-a-custom-pytorch-build).
> From a source checkout without installing globally, keep the command above
> through `selfplay` and replace `studio --open` with the subcommand you want.

### Choose the PyTorch build

By default, the launcher asks `uv` to auto-detect your hardware (`--torch-backend auto`).
Sometimes auto-detection falls back to a CPU build. If you already know which
PyTorch backend matches your GPU driver, set `UV_TORCH_BACKEND` before launching
(see the [PyTorch 2.10.0 previous versions table](https://pytorch.org/get-started/previous-versions/)).

| Hardware | Backend value |
| --- | --- |
| **NVIDIA** (Windows or Linux x86-64) | `auto`, or explicitly `cu126`, `cu128`, or `cu130` |
| **AMD** (Linux x86-64) | `rocm7.1` on a supported ROCm system *(auto-detection needs `rocm_agent_enumerator`; upstream 2.10.0 ROCm wheels are Linux-only)* |
| **Apple silicon** (macOS) | `auto` *(includes [MPS](https://docs.pytorch.org/docs/stable/notes/mps.html); [PyTorch 2.10 macOS wheels](https://download.pytorch.org/whl/torch/) require Apple silicon)* |
| **CPU only** | `cpu` |

**Examples:**
- Linux (ROCm, extracted ZIP): `UV_TORCH_BACKEND=rocm7.1 sh "Start Studio.command"`
- Windows PowerShell (CUDA 12.8, extracted ZIP):

```powershell
$env:UV_TORCH_BACKEND = "cu128"
& ".\Start Studio.cmd"
```

**Test your GPU before opening Studio** by adding `--check-gpu` in the same
terminal (uses the same `UV_TORCH_BACKEND`, tests both training and search, prints
JSON, and exits without opening the browser):

| Launch method | macOS or Linux | Windows PowerShell |
| --- | --- | --- |
| Extracted ZIP | `sh "Start Studio.command" --check-gpu` | `& ".\Start Studio.cmd" --check-gpu` |
| Repository root | `sh launch/Studio.command --check-gpu` | `& ".\launch\Studio.cmd" --check-gpu` |

Once the check passes, run the same launcher without `--check-gpu`, then click
the device name in Studio and select **Require a GPU**.

<details>
<summary><strong>What the GPU diagnostic reports (native search &amp; Apple Winograd)</strong></summary>

`--check-gpu` reports whether optional compiled CPU helpers are active via
`native_tree_available` (tree search) and the specialized paths
`native_connect4_available`, `native_othello_available`, and
`native_grid_available`.

- On Apple silicon, `winograd_support` indicates whether this install can try
  FP32 Winograd for eligible models (distinguishing a missing extension, an
  unsupported runtime, or an explicit opt-out).
- The probe uses a tiny model, so its `inference_backend` can differ from full
  self-play; check **Learner time** during a real run to confirm the active
  backend.
- Portable Windows and Linux ZIPs (including `portable-with-uv`) use pure Python
  for tree traversal; native Windows x64, Linux x86-64, and Linux ARM64 builds
  from GitHub Actions include compiled search. See *Use a native wheel without
  a compiler* in the repository's `CONTRIBUTING.md`.

</details>

#### Remember a manual GPU build

If auto-detection worked, skip this. If you needed `UV_TORCH_BACKEND`, you can
save that choice so double-clicking the launcher reuses it automatically: create
one empty folder named `Studio-GPU-<backend>` (for example `Studio-GPU-cu128`,
`Studio-GPU-cu126`, `Studio-GPU-cu130`, or `Studio-GPU-rocm7.1`) right next to
the extracted launcher or at the root of a checkout.

**Windows x64 (PowerShell)** — creates the marker only if the GPU check passes:

```powershell
$env:UV_TORCH_BACKEND = "cu128"
& ".\Start Studio.cmd" --check-gpu
if ($LASTEXITCODE -eq 0) { New-Item -ItemType Directory -Path Studio-GPU-cu128 }
```

**Linux x86-64:**

```sh
UV_TORCH_BACKEND=rocm7.1 sh "Start Studio.command" --check-gpu && mkdir Studio-GPU-rocm7.1
```

Keep only one marker folder; remove it to reset. Setting `UV_TORCH_BACKEND`
always overrides the folder (including `UV_TORCH_BACKEND=auto`). Check your GPU
again when upgrading to a new ZIP. The browser's **Require a GPU** toggle is
stored separately.

### Upgrade or change computers

1. Stop or finish any active training before closing Studio.
2. **Launcher ZIP:** Extract the new ZIP into a fresh folder and run its
   launcher. Your runs stay in `~/Selfplay Studio/runs` (Windows:
   `%USERPROFILE%\Selfplay Studio\runs`).
3. **Source checkout:** Pull updates and relaunch.

Pass `--root /absolute/path/to/runs` to reopen an existing library. Keep
interrupted curricula at their original paths so they can resume cleanly. When
moving to a new computer, reinstall Studio, re-run the GPU check, and sign in
again if you use ChatGPT. Keep `~/.config/selfplay-studio` private.

### Manual installation for the CLI or a custom PyTorch build

If you want a persistent `selfplay` command—or need a custom PyTorch wheel—create
a dedicated virtual environment:

```sh
uv venv --seed --python 3.12 .venv-studio
```

Activate it (`source .venv-studio/bin/activate` on macOS/Linux, or
`.\.venv-studio\Scripts\Activate.ps1` in Windows PowerShell), install `torch`
using the [PyTorch installer](https://pytorch.org/get-started/locally/), then
install Studio from the release wheel (or `python -m pip install .` in a
checkout):

```sh
python -m pip install ./selfplay-0.2.0-py3-none-any.whl
selfplay devices --device gpu
selfplay studio
```

Run `selfplay` directly from this activated environment. Avoid running
`uv run --locked` inside it—that can overwrite your custom PyTorch build with
the default PyPI build (CPU-only on Windows, NVIDIA libraries on Linux x86-64
even on AMD GPUs).

### Verify acceleration

Inside Studio, click the device name in the top bar to open **Run settings**:

1. Set training to **Require a GPU** and search to **Same as training**.
2. Click **Test devices** (runs a quick backward pass, optimizer step, and
   batched search prediction in a separate process—no OpenAI calls, no saved run).
3. Click **Apply settings**.

Studio remembers your device picks in browser storage for that address (if your
GPU disappears after a restart, dropped designs pause for review instead of
silently falling back). The CLI equivalent is `selfplay devices --device gpu`.
Restart the Studio server if you change your installed PyTorch build or visible
GPUs.

| Device option | What it does |
| --- | --- |
| `gpu` | Require the first available GPU (fails fast if unavailable) |
| `cuda`, `cuda:0`, `cuda:1` | Select a visible GPU by index ([ROCm builds](https://docs.pytorch.org/docs/stable/notes/hip.html) use the same names) |
| `mps` | Require Apple GPU |
| `auto` | Use a GPU if available, otherwise fall back to CPU |
| `cpu` | Require CPU |
| `same` | *(Search only)* Use the same device as training (default) |

**What runs on GPU vs. CPU:** Neural network training and batched inference run
on your GPU; game rules, MCTS tree traversal, orchestration, and replay encoding
run on CPU. For tiny networks, GPU transfer overhead can dominate—you can try
`--search-device cpu` (or pick CPU search in the compute menu) while keeping
training on GPU. When they differ, **Compute** shows training first and search
second, and **Run details** / `accelerator_runtime` distinguish CUDA from ROCm.
Before calling ChatGPT on a GPU run, Studio automatically runs a small local GPU
smoke test so missing kernels fail before spending a request.

#### Model sizes, memory, and disk space

In **Run settings**, pick a staged plan and open **Model sizes and memory** to
preview estimated memory for different board dimensions or click a row to cap
the maximum tier. More **channels** let the network track more spatial patterns
at once; more **residual blocks** let it combine them deeper. Staged runs
automatically grow when progress plateaus, transferring weights and replay data
to the next tier (a maximum tier is a ceiling, not a target).

| Model size | Residual blocks | Channels | Trainable parameters (Four in a Row) |
| --- | ---: | ---: | ---: |
| Nano | 2 | 32 | 42,138 |
| Micro | 3 | 48 | 132,218 |
| Small | 4 | 64 | 305,370 |
| Medium | 8 | 128 | 2,381,658 |
| Large | 12 | 192 | 7,998,938 |
| XLarge | 16 | 256 | 18,926,682 |
| XXLarge | 24 | 384 | 63,791,450 |

*(Parameter counts depend on board dimensions, extra feature planes, and action space.)*

**Disk space:** Opening the composer or **Run settings** checks free space on
your runs volume and warns if an example staged run plus a 512 MiB safety margin
exceeds available space (the warning never blocks starting, though Studio will
halt if free space drops below the safety margin mid-run). Lowering the maximum
tier reduces temporary comparison checkpoints.

<details>
<summary><strong>Technical details: GPU transfer modes, memory formula, and Apple Winograd</strong></summary>

- **CUDA/ROCm transfer modes:** In device checks, `search_upload` reports
  `pinned` (async upload from page-locked host memory), `blocking` (CPU waits
  for copy), `unverified`, or `null` (CPU/Apple GPU). Both `pinned` and
  `blocking` run inference on the GPU.
- **Estimating memory from `GET /api/studio/system`:** `tier_specs` returns
  channels, blocks, simulations, batch size, `learner_bytes_per_cell`,
  `learner_fixed_bytes`, and `search_copy_bytes` per tier. For one FP32 learner
  batch, multiply `learner_bytes_per_cell` by padded grid height × width, add
  `learner_fixed_bytes` (conv kernels + AdamW moments), and add
  `search_copy_bytes` per frozen policy on the search device. These FP32
  subtotals include four saved feature maps per residual block; true peak memory
  is higher once stem, heads, normalization, gradients, and workspaces are
  included. Preview uses a separate tiny network; retesting skips training.
- **Apple Silicon native search:** On macOS 13+ arm64, the dual-build ZIP (or a
  source build with the Apple SDK) enables native search extensions. With
  PyTorch 2.10.0, eligible Small–XLarge models try validated FP32 Winograd on
  Metal, falling back to [MPSGraph](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph)
  and then PyTorch if validation fails (training always uses PyTorch; two tuned
  Large layouts keep their own selection rules). Disable Winograd with
  `SELFPLAY_MPS_WINOGRAD=off` or native Metal inference with
  `SELFPLAY_NO_METAL=1`. **Run details** shows the final evaluation backend, and
  `metrics.jsonl` records per-backend counts (e.g.
  `games_finished_metal_winograd_fp32`). See
  [search throughput vs. time to plateau](studio-performance.md#full-settings-and-larger-games).

</details>

---

## From file to replay

### 1. Open Studio and pick a starting point

Open [http://127.0.0.1:8873/](http://127.0.0.1:8873/) (to change port or runs
folder: `selfplay studio --port 8890 --root ./experiments`).

- On first visit, explore the included recorded replay, or click **Run example**
  to review and run it yourself.
- Click **New design** to write rules from scratch, click **load sample rules**,
  or choose **Browse all** for ready-to-play games and editable drafts.
- **Blank draft** clears the editor; **Undo replace** restores up to 12 previous
  drafts in the current tab (including matching local checks and pending review
  answers, without calling OpenAI). Save important drafts to disk before closing
  the tab.
- In a file with embedded code, click **Jump to code** to read it or **Edit
  written rules** to rebuild from prose.

### 2. Drop in a Markdown file

Drag any UTF-8 `.md` or `.markdown` file (up to 64 KiB) onto Studio:

- A **Preview** of a built-in or offline game starts immediately when the worker
  is idle.
- Longer runs and new plain-English prose pause for your review first.
- If a local check fails, click **Retry local check** after fixing, or **Edit
  this design** to reopen a failed build with its saved plan and devices intact.

### 3. Watch games and steer the tabletop

As training samples arrive—or when replaying finished games—you have full
control of the board:

- **Navigate:** Press **Space** to play/pause, **Left / Right arrows** to step,
  **R** (or tap the move label) to replay a single move in slow motion, and **F**
  to expand the tabletop.
- **Explore the 3D board:** Drag to rotate, toggle overhead view, change the
  board finish, or tap any piece to jump straight to the move that placed it.
  The dot marks the last placement; on rotating ring boards, a winning spoke
  lights up after the turn.
- **Inspect the AI's thinking:** Hover along the value timeline (shown from
  Player 1's perspective) to preview positions. Toggle **Visits** to see move
  search shares, and click any percentage or visit count to inspect candidate
  moves and Q-values.
- **Built-in puzzles:** For Four in a Row, Tic-tac-toe, and the bundled Lanterns
  and Orrery engines, click **How to play** beside the title for a quick
  interactive two-move puzzle (runs offline without touching your replay).

### 4. Track training progress

Switch to the **Training** tab to see how the network is learning:

- **Training loss & Learner time:** Click any model size under **Training loss**
  to filter the curve and **Learner time** breakdown (**Waiting for self-play**,
  **Training**, **Saving**, **Other**). The clock covers completed learner
  iterations (excluding setup, promotion matches, and final evaluation); self-play
  that overlaps a weight update counts under **Training**. The unfiltered view
  also lists how many games finished on each search backend.
- **First moves through training:** Collects up to 128 sampled opening searches
  across training (including both sides of a tier change). Press **Play** to
  watch opening preferences evolve, click a move to track its visit share, or
  click **See this move** to open the full training replay. *(Includes training
  exploration noise; separate from scored evaluation games.)*

### 5. Inspect results and cutoffs

Open the **Results** tab when evaluation finishes:

- **Decision volume vs. tension plot:** Click any point (or use arrow keys while
  focused) to load that game. A ring beneath the Bushnell index highlights games
  the model judged decisive from move one.
- **Explore the cutoff:** Select **Effective length → Explore the cutoff** to
  drag the decisiveness threshold slider and see how sensitive the score is
  (reuses saved games with fixed references; never alters saved metrics). Click
  the turn strip to jump to the first move past the cutoff.
- **All metrics / Design / Export:** View full numeric tables, inspect the
  exact rules and generated code, or download artifacts.

### 6. Branch and play from any position

Above a saved evaluation replay (or below the summary on small screens), click
**Play from here**—or open a move's visit count and choose **Try a different
move**—to test lines interactively. Click **Reset line** to return to the branch
point. Your original replay and scores stay untouched.

### 7. Manage runs, stop, and resume

Open **Runs** to revisit previous experiments. One worker runs at a time per
`--root` directory (shared by the web UI, CLI, and HTTP API).

- **Stop run** asks a staged learner to save a checkpoint and exit cleanly.
  **Force stop** terminates immediately and can lose work since the last
  checkpoint.
- **Resume** restores weights, optimizer state, replay buffer, and rules from
  the latest durable checkpoint (saved every 100 learner iterations and at chunk
  boundaries; full curricula also keep comparison opponents until safely
  checkpointed).
- Pressing `Ctrl+C` in the terminal stops the web server—stop active training in
  Studio first.

#### CLI quickstart

CLI commands print progress to `stderr` and write one JSON summary to `stdout`:

```sh
selfplay example --list
selfplay example > lanterns.md
selfplay design lanterns.md --device gpu > preview.json
selfplay design lanterns.md --device gpu --profile extended > staged.json
selfplay design lanterns.md --device gpu --profile curriculum --max-tier Large --max-minutes 45 --evaluation-games 64 > capped.json
selfplay resume-design RUN_ID > resumed.json
```

### Trying a move with the final model

On any completed local run (with its original rules, game logs, and final
weights), **Play from here** lets you play both sides or ask the trained model
to respond:

- **Show hints** runs one fresh search on a single CPU thread using the saved
  simulation budget, marking up to five top moves with their visit shares (plus
  the model's pick if it tied outside the top five). Hover or focus a move to
  see its visit count and Q-value (expected outcome for the side to move).
- **Let model play** plays the highest-visited move from that search (even
  during sampled opening turns, so it can differ from the original recording).
- Hints expire when the position changes. Because this runs on a single CPU
  thread, it leaves your GPU free for other training and never uses OpenAI.

---

## Share a replay and results

You can bookmark a position locally or package an entire run into a single file
that anyone can open offline:

- **Same computer:** Select a game and move, then click **Export → Copy link to
  position**.
- **Share with someone else:** Click **Export → Interactive report** to download
  a self-contained HTML file that opens directly at your selected game and move
  in any modern browser—no Studio install or internet required. Recipients can
  pick other games on the scatter plot, inspect search visits, view Training
  curves, check Strength tabs (if run), compare against the five classics, and
  export metrics JSON. Append `#game/22/move/8` to link directly to a move
  inside the file. *(To share editable rules they can retrain, export
  **Playable Markdown** separately.)*

### Opening explorer (**Distinct move sequences**)

In **Results**, click **Distinct move sequences** to explore how games branched
from move one:

- The chart reads left to right, one move at a time, with an orange line tracing
  your selected replay and a large counter showing how many distinct lines exist
  so far.
- Rows below show **Played** (game counts) alongside green dots for **Visits**
  (search share in the named replay; a dash means unrecorded). Game frequencies
  and visit shares can differ due to opening sampling, and games with variable
  setups can reach different boards after the same move IDs.
- Click any move to drill into a branch, or click an outcome to jump to a replay
  with that result. Every game counts, including repeats.

<details>
<summary><strong>Privacy, security, and size limits for offline HTML reports</strong></summary>

- **What is included:** Game title, board states, move labels, evaluation
  replays, scores, and training summaries. Check titles and labels before
  sharing.
- **What is excluded:** Original prose, rules source code, account info, model
  weights, local paths, other runs, and raw training samples.
- **Browser requirements:** Needs JavaScript and native gzip decompression (falls
  back to the flat board if WebGL is unavailable). Because the report runs the
  bundled viewer, only open reports from people you trust.
- **Size limits:** One export runs at a time. Single-file reports support up to
  64 MiB of evaluation logs, a 4 MiB game index, 128,000 total positions, and
  64,000 distinct board frames (identical frames are deduplicated while keeping
  distinct draws, visits, values, and outcomes). For larger runs, export the raw
  JSON and game logs instead. Legacy logs where move-cap games were folded into
  draws are separated on the exported copy when counts agree.

</details>

---

## Design formats and account use

Describe the starting layout, who moves first, legal actions, captures, edge
cases, draws, and win conditions—and include one short example of a winning
line. The first `# Heading` names the run.

Studio supports **deterministic, two-player, zero-sum, perfect-information**
games within these limits: boards up to **19 × 19**, up to **4,096** stable
action IDs, **20** extra feature planes, and **512** decisions per game
(blocked and off-board cells are supported).

Studio accepts four kinds of Markdown files:

| Format | How it works | Runs offline? |
| --- | --- | --- |
| **Plain-English prose (ChatGPT)** | Drop your `.md` file, resolve any review questions, click **Connect to ChatGPT**, sign in with an eligible plan, and choose **Build and playtest**. No separate Codex install or API key needed. An [agent build](#how-studio-checks-a-new-engine) uses up to 5 requests (check [Manage usage](https://chatgpt.com/settings/usage)). | Build uses OpenAI; all tests & training run locally |
| **Plain-English prose (your own agent)** | Click **New design → Copy prompt** (or run `selfplay design game.md --prompt > prompt.md`), paste into any coding agent, then return its output via **Paste code → Add to draft**. On an existing draft, Studio preserves your wording and adds only the code. | Yes (Studio sends nothing) |
| **Embedded JavaScript** | Include one fenced `selfplay-js` code block—see [examples/lanterns-offline.md](../examples/lanterns-offline.md) and [the rules contract](../src/selfplay/studio/rules.py). | Yes |
| **Built-in game** | A title plus a single HTML comment marker, like [examples/four-in-a-row.md](../examples/four-in-a-row.md). Remove the marker if you customize the rules. | Yes |

If training stops after a valid build and cannot resume, click **Reuse validated
rules** to start fresh without spending another ChatGPT request. Identical
previously built prose can also reuse its cached local engine if its hash
matches.

**Sandbox safety:** Custom JavaScript runs inside QuickJS with strict memory and
time limits and zero filesystem, network, or host access. Studio checks declared
examples, plays six seeded games, and verifies that any public state affecting
legal moves or winners is visible to the neural network. Validation catches many
bugs, but cannot guarantee intent—always inspect the code and playtest before
trusting results, and only run designs and checkpoints from people you trust.

### How Studio checks a new engine

With **Test against the written rules** checked (the default), approving a
ChatGPT build lets Studio run an automated four-step verification loop locally:

1. **Implement & smoke-test:** ChatGPT writes the JS engine; Studio validates
   the schema and plays six seeded games locally.
2. **Blind predictions:** In a fresh request (without seeing the generated code
   or sandbox outputs), ChatGPT predicts what should happen after 2–6 test move
   sequences based purely on your prose.
3. **Compare in sandbox:** Studio executes those sequences locally, checking
   turn, active player, occupied squares, legal moves, and outcome. Any mismatch
   is sent back for repair and re-verified.
4. **Final review:** ChatGPT reviews the prose, code, and test results—accepting
   the engine, fixing it, requesting extra checks, or pausing to ask you for a
   ruling.

A clean build usually takes 3 requests (capped at 5). Inspect the check history
under **Design**, or export verified test cases with **Export → Engine checks**
(`cases.json`). To use a lighter two-request limit (build + at most one repair),
uncheck **Test against the written rules**—or on the CLI, omit `--agent` from
`selfplay design game.md --device gpu --use-chatgpt --agent`.

### Local installation and sign-in

Studio's ChatGPT integration follows OpenAI's
[local application guide](https://developers.openai.com/siwc/token-sharing-open-source)
for [personal, user-controlled plan usage](https://openai.com/policies/sign-in-with-chatgpt-terms/).
Each person runs their own local copy; there is no API-key billing fallback, and
you should not expose Studio to a network, proxy other users, or share
credentials. For hosted or commercial deployments, see
[OpenAI's interest form](https://openai.com/form/sign-in-with-chatgpt-interest/).

<details>
<summary><strong>Where sign-in data is stored and how to remove it</strong></summary>

Each installation uses OpenAI's dynamic registration flow over a loopback
redirect on the same machine. Studio stores its installation ID, client
registration, verified account identity, tokens, and a local pairing key (for
additional local browsers/API scripts) in `~/.config/selfplay-studio`. Keep that
folder private.

Sign out from Studio to request token revocation and clear local tokens (if
revocation cannot be confirmed, disconnect the app in ChatGPT settings). To
remove all local identity data, sign out first and delete
`~/.config/selfplay-studio`. Your training runs stay untouched in your chosen
`--root` directory.

</details>

---

## Take a game to another computer

Click **Export → Playable Markdown** to bundle your written rules (including
confirmed rulings) together with the validated JavaScript engine (`game.md`).
Drop that single file into any other Studio installation to play and train
completely offline—no account, weights, or training history are included.

- Check that `rules_sha256` matches across reports to confirm both machines ran
  identical rules (the file hash itself changes because the code is embedded).
- The combined file must fit within 64 KiB and contain one valid code fence.
- Click **Edit full file** to edit embedded code directly, or **Design → Edit
  written rules** to start a new prose-only draft while keeping the original run
  intact.
- Editing a completed run carries over its training plan, caps, seed, and
  evaluation count while keeping the current computer's device choices.
- If a saved run has a corrupted status file, open its **Recovery** view to
  export any surviving designs, reports, or checkpoints.

---

## Review a design

Want to see Studio's rules checker in action? Open **New design → Rules review**
to load [Crosscurrent](../examples/rules-review.md), a deliberately contradictory
draft.

- **Local check (instant, offline):** Runs as you type and flags common
  contradictions or gaps in English rules—conflicting board sizes, ambiguous
  first players, impossible winning lines, or missing stalemate rules. Click a
  cited line to edit directly, pick a suggested ruling, or write your own.
  Clicking **Apply to draft** adds a `## Confirmed rules` section that overrides
  earlier wording; use **Review** / **Next** above the editor to step through
  rulings later. Click **Save draft** to download your edits.
- **Review with ChatGPT (optional, 1 request):** On a connected account, click
  **Review with ChatGPT** to catch subtler ambiguities or broken examples before
  building. This never authorizes implementation or training. If a material
  ambiguity surfaces later during building, Studio pauses with **Needs your
  input** and frees the GPU until you answer.

CLI equivalents (both output JSON):

```sh
selfplay review examples/rules-review.md
selfplay review game.md --use-chatgpt
```

*(Built-in, embedded, and cached games stay offline; the prose checker cannot
verify that hand-written JavaScript matches your text—always test with real
moves.)*

---

## Which games fit

Open **New design → Browse all** to playtest three local examples that stretch
the format: [Relay](../examples/relay-offline.md) (custom pieces jumping over a
blocked centre), [Cairns](../examples/cairns-offline.md) (stacking and sliding),
and [Chess](../examples/chess.md) (built-in Python adapter).

For prose drafts, Studio checks format fit locally as you edit. For embedded or
cached engines, **Check engine fit** validates declared examples, plays six
seeded games, and tests a short opening search—with no account or saved run.

### Design checklist

Use this table to see how a game mechanic maps onto Studio (other than the named
examples, these are patterns, not pre-built games):

| Game mechanic | Fit | Guidance |
| --- | --- | --- |
| Place stones to form lines (standard, misère, exact length) | **Direct** | Evaluate win/loss after placement; state how overlines count. |
| Gravity, drops, cascading flips, forced pushes | **Direct** | Apply all forced consequences inside a single `step` call. |
| Leapers, sliders, asymmetric pawns | **Piece API** | Define each role's offsets, range, and move/capture modes once. |
| Side flips, promotions, piece transformations | **Direct** | Update owner and piece type together; encode one-time rights. |
| Standard Chess | **Built in** | Dedicated 8 × 8 Python adapter with all six roles and promotions. |
| Chess variants (check, pins, castling) | **Custom rules** | Filter legal targets for king safety and track castling/history explicitly. |
| Publicly stacked pieces of increasing size | **Piece API** | Store full stacks; specify who wins if lifting exposes an opponent's line. |
| Equal-sized piles, queues, hidden types underneath | **Projection** | Encode in extra planes; the built-in stack renderer assumes increasing sizes and one visible type. |
| Capture chains, bonus turns, forced passes | **Direct** | Keep `player` unchanged until control passes; give genuine passes a stable action ID. |
| Multi-step turns (pick piece, then destination/ability) | **Check search** | Keep `player` and `turn` fixed mid-turn; expose phase and prior picks in `extra`. |
| Place two stones anywhere / move then block anywhere | **Check search** | Check opening search coverage; avoid duplicate orderings for identical pairs. |
| Public reserves, cooldowns, action points, resource tracks | **Projection** | Encode counts in `extra` and expose choices as actions (no dedicated inventory panel). |
| Public drafting from a fixed row | **Projection** | Display the draft row as board cells with a deterministic refill order. |
| Repetition, move clocks, territory scoring | **Custom rules** | Track history/counters inside bounds and define explicit draw/tiebreak rules. |
| Grids with holes, islands, obstacles, shrinking edges | **Direct** | Use empty (`0`), blocked (`2`), and off-board (`3`) cell codes on fixed dimensions. |
| Circular tracks and rotating rings | **Direct** | Use [ring boards](#ring-boards-and-replays) and apply rotations in `step`. |
| Hex/triangular adjacency, wraparound edges, portals | **Projection** | Compute neighbours in JS; custom boards render on a grid or rings. |
| Arbitrary graphs, branching paths, multiple boards | **Projection** | Map vertices to grid cells (edges/arrows are not drawn automatically). |
| Polyominoes / multi-cell pieces | **Projection** | Encode covered cells, anchor, and orientation; renderer draws one piece per cell. |
| Multi-floor boards or cube faces | **Projection** | Lay faces side by side within the 19 × 19 limit (no custom 3D camera). |
| Custom artwork, meshes, scripts, or animations | **Display limit** | Use built-in silhouettes, marks, and transitions; custom pieces/stacks render top-down. |
| Hidden hands, fog of war, hidden piece ranks | **Unsupported** | Both players and search need full state; make state public or use a different search model. |
| Simultaneous moves or sealed bids | **Unsupported** | Turning simultaneous play sequential changes strategy; redesign as turn-based first. |
| Dice, shuffled decks, random setup, stochastic combat | **Unsupported** | Rules and setup must be deterministic (hidden seeds still leak to tree search). |
| Solo puzzles, 3+ players, teams, shared wins | **Unsupported** | Must be two opposing players with win, loss, or draw outcomes. |
| Real-time play, continuous physics, unbounded maps | **Unsupported** | Needs discrete turns, deterministic rules, and a bounded board. |
| >19 × 19 board, >4,096 actions, >20 extra planes, >512 decisions | **Outside bounds** | Compress/factor the design, or build a custom Python adapter. |

### Define a piece once

You can describe custom piece shapes and movement rules cleanly in `spec.pieces`
and reuse Studio's movement helper (`studio.targets(spec, state, from)`). Click
**API → Test a custom piece** in Studio for ready-to-run Python/cURL calling
`POST /api/studio/pieces/try`.

Here is a "Glider" on a 3 × 3 board (zero-based row-major IDs; cell 7 is bottom
centre) that slides up to two spaces forward and captures diagonally—returning
`{"targets":[4,1,5]}`:

```json
{
  "piece": {
    "name": "Glider",
    "shape": [[0,-1], [1,1], [0,0.5], [-1,1]],
    "mark": "G",
    "moves": [
      {"offsets": [[0,-1]], "range": 2, "mode": "move"},
      {"offsets": [[1,-1],[-1,-1]], "mode": "capture"}
    ]
  },
  "board": [[0,0,0], [0,0,-1], [0,1,0]],
  "source": 7
}
```

Copy any `piece` object directly into `spec.pieces` in a `selfplay-js` game (in
[Relay](../examples/relay-offline.md), click **Jump to code** to see a full
example).

<details>
<summary><strong>Piece API schema, board codes, stacks, and runtime limits</strong></summary>

- **Visuals:** Unique `name` (≤32 chars), optional 1–2 character `mark`, and
  `shape` set to `circle`, `square`, `diamond`, `triangle`, `star`, `cross`, a
  chess role name, or 3–24 polygon points in `[-1, 1]` (origin at centre, +x
  right, +y down, implicitly closed). Names and shapes are visual only.
- **Movement groups:** Up to 8 groups per piece, each with 1–32 integer `[dx,dy]`
  offsets. A single offset jumps directly; setting `range` (1–18) repeats the
  step until hitting an occupied, blocked, or off-board square. `mode` is `both`
  (default), `move` (empty only), or `capture` (enemy only). Set `relative: true`
  to rotate offsets 180° for Player 2.
- **Board & piece-type encoding:** Flat `state.board` uses `1` (Player 1), `-1`
  (Player 2), `0` (empty), `2` (blocked), `3` (off-board). Store visible piece
  type in `state.pieceTypes` (`1` = first `spec.pieces` entry, `0` = no piece).
  `studio.targets(spec, state, from)` returns deduplicated targets; your game
  code still enforces special rules, captures, and wins.
- **Stacks:** Set `spec.stackLevels` (1–8) and provide `state.stacks` (one list
  per cell, bottom to top, e.g. `[1, -2, 4]` = P1 size 1 under P2 size 2 under
  P1 size 4; `[]` for empty). Top owner must match `state.board`. All ranks are
  public.
- **Network inputs:** The model gets 6 standard planes + `state.extra` + one
  plane per stack rank + one per visible piece type (each automatic plane uses
  `+1` current player, `-1` opponent, `0` empty). `extra` + stack planes + piece
  type planes must total ≤20. If `selectedCell` affects legality, encode it in
  `extra` too.
- **Runtime limits:** Markdown, serialized state, and spec ≤64 KiB each; JS
  source ≤128 KiB; QuickJS memory ≤64 MiB; 250 ms per step; 15 s total for local
  draft checks.

</details>

### When two choices make one turn

Sometimes a turn has too many pairs to list as single actions—for example,
placing two stones anywhere on a 9 × 9 grid gives 81 × 80 = 6,480 ordered pairs
(over the 4,096 custom limit; Chess uses its own 4,672-action Python adapter).

Instead, **factor the turn into two sequential decisions** (81 action IDs each):
keep `player` and `turn` fixed between the two picks, expose the in-progress
selection in `extra`, and increment `turn` only when the full turn completes.
(Search flips value perspective only when control passes to the opponent; forced
effects need no extra decision.)

Keep an eye on search depth when factoring turns: **Check engine fit** measures
how many opening choices the preview budget (12 simulations) can explore.

| Opening | Legal first choices | Visited in 12 sims | Reaches a completed turn at 12 / 24 / 96 sims |
| --- | ---: | ---: | --- |
| 3 × 3, two placements | 9 | 9 | yes / yes / yes |
| 5 × 5, two placements | 25 | 11 | no / no / yes |
| 9 × 9, two placements | 81 | 11 | no / no / yes |
| Cairns (pick then slide) | 6 | 6 | yes / yes / yes |
| Relay (pick then move) | 4 | 4 | yes / yes / yes |

Because the first simulation expands the root, 12 simulations can explore at
most 11 distinct opening moves. Play still works (each decision gets a fresh
search), but a shallow opening warns that scores may be noisy—try narrowing
choices, factoring by source piece, or increasing simulations per move.

---

## Local engine check

On any playable custom draft, click **Check engine fit** to validate and
benchmark your rules locally—no training, GPU inference, account, or saved run.
Studio also runs this timing pass automatically at the start of every fresh
training run and logs the results in **Run details** (resuming keeps the saved
choices).

<details>
<summary><strong>How Studio auto-tunes encoding and CPU workers</strong></summary>

Studio samples up to six positions across eight seeded games with uniform priors
and zero values, then benchmarks fast board packing and a bounded encoding cache
against the default encoder (checking byte-for-byte parity and rotating trial
order). A candidate is adopted only if it wins at least 4 of 5 trials with a
≥1.10× median speedup; your game code is never modified.

For Small and Medium tiers on Apple GPUs, when memory allows 48–63 concurrent
games, Studio also compares one vs. two CPU rule processes and enables two
workers (24 or 28 games each) if the median speedup is ≥1.25× with identical
input streams. Preview always uses fixed 12-game batches. Check **Learner time**
for actual end-to-end throughput.

</details>

---

## Try the rules before training

For a new prose design, **Playtest before training** is enabled by default:

1. Click **Build and playtest**. Studio generates and verifies the engine, then
   pauses so you can test moves yourself before spending GPU time.
2. Click **Try the rules** to play both sides (use mouse or arrow keys + Enter;
   click Undo to try other branches).
3. If something feels off, click **Edit and retest**—Studio carries your exact
   move sequence into the next draft and replays it automatically once the
   revised rules are built so you immediately see what changed.
4. When you're happy with the rules, pick **Preview**, a timed run, or **Full
   curriculum** and start training (no extra ChatGPT requests, even after
   signing out).

*(Uncheck **Playtest before training** and click **Build and preview** to jump
straight into a standard preview after building.)*

You can also click **Try the rules** anytime in the editor for any built-in,
embedded, or cached game without starting training.

### Checking immediate wins and defenses (**Check replies**)

On any open position with ≤64 legal moves (in **Try the rules** or **Play from
here**), click **Check replies** for an instant one-ply-each-way tactical scan
(up to 4,096 replies, completely offline and without a neural network):

- **★** wins immediately.
- **A number** shows how many opponent replies win immediately (click the move
  to highlight those winning replies).
- **○** has no immediate win for either side; **×** loses immediately; **=**
  draws; **+** keeps the same player on turn; **…** hits the move limit.

To investigate a finished game, open **Highlights** and select **Could Player 2
block the win?** (appears whenever the winner made the final move after a
non-forced opponent choice). Try different defenses, then click **Edit and
compare** (or **Retest this variation**) to carry that line into a rule edit.

> **Try it in Orrery:** Drop [examples/orrery-offline.md](../examples/orrery-offline.md),
> play outer 11 → outer 3 → middle 11 → middle 3 → inner 12. Player 1 wins at
> 1 o'clock **after** the ring rotates.

### Customizing board controls and stone animations

If you write `selfplay-js` rules directly, optional display hints make the
interactive board feel native:

- **Grid clicks (`actionLayout: "cells"`):** Maps action IDs `0 .. rows*cols - 1`
  to row-major squares; name any extra actions (like a swap or pass) in
  `actionLabels`:

```js
spec.actions = 50;
spec.actionLayout = "cells";
spec.actionLabels = { 49: "Swap colors" };
spec.playHint = "Place a stone and line up four to win.";
```

- **Column drops (`actionLayout: "columns"`):** Maps action IDs `0 .. cols - 1`
  to columns left-to-right for gravity games.
- **Color swaps:** Set `state.blackPlayer` to `0` or `1` (keep `state.board`
  encoded by player and expose color ownership in `extra` so the network sees it).
- **Sliding / pushing animations (`state.stoneMoves`):** Return `[source, dest]`
  pairs in row-major order (e.g. `[[4, 5], [5, null]]` slides square 4 to 5 and
  pushes 5 off the board; use `[]` when nothing moved). Inconsistent hints are
  ignored safely.

<details>
<summary><strong>Scripting playtests and reply scans via <code>POST /api/studio/try</code></strong></summary>

Send zero-based action IDs to reconstruct any position (send a shorter list to
undo; custom rules run in an isolated worker with an 8-second timeout). Responses
return `frame`, `legal`, `labels` (if declared), `player`, `turn`, and `outcome`
(`null`, `p1`, `p2`, `draw`, or `limit`).

```sh
python3 -c 'import json, pathlib; print(json.dumps({"markdown": pathlib.Path("examples/orrery-offline.md").read_text(), "moves": [11,3,23,15,24]}))' |
  curl -fsS -H 'X-Selfplay: studio' -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8873/api/studio/try
```

Add `"scan": true` to run the immediate-reply scan programmatically (cannot be
combined with `"agent": true`). After seven moves in Orrery, Player 1 has an
immediate win against all 29 defenses (39 wins in 812 replies); in Orrery II,
zero immediate wins exist:

```python
from pathlib import Path
import httpx

for name in ("orrery", "orrery-ii"):
    markdown = Path(f"examples/{name}-offline.md").read_text(encoding="utf-8")
    response = httpx.post(
        "http://127.0.0.1:8873/api/studio/try",
        headers={"X-Selfplay": "studio"},
        json={"markdown": markdown, "moves": [31, 9, 7, 34, 9, 7, 34], "scan": True},
        timeout=12,
    )
    response.raise_for_status()
    scan = response.json()["scan"]
    wins = [len(row["wins"]) for row in scan["rows"]]
    print(name, sum(bool(n) for n in wins), "moves exposed,", sum(wins), "winning replies")
```

Each entry in `scan.rows` returns `action`, `result` (`win`, `loss`, `draw`,
`again`, `limit`, `exposed`, or `open`), and winning response IDs in `wins`.

</details>

---

## Ring boards and replays

[Orrery](../examples/orrery.md) ([offline](../examples/orrery-offline.md)) and
[Orrery II](../examples/orrery-ii.md) ([offline](../examples/orrery-ii-offline.md))
demonstrate Studio's rotating clock-face board. Placing a stone at 11 o'clock on
the outer ring turns that ring one step clockwise so the stone lands at 12.

To build your own ring game in `selfplay-js`:

- Set `spec.boardLayout = "rings"` with 1–5 rings (`rows`, numbered outer to
  inner) and 4–16 sockets per ring (`cols`, starting at 12 o'clock and increasing
  clockwise). Cell ID = `ring * spec.cols + column`.
- Set `spec.actionLayout = "cells"` if actions pick sockets by cell ID before
  rotation.
- Return `state.board` **after** the rotation, plus `state.rotation = {ring: 0, steps: 1}`
  (positive = clockwise, negative = anticlockwise; omit when no ring turns).
- On a win, set `state.winningCells` to the winning cell IDs in the final
  position to light up the spoke.

These display fields never alter model inputs; invalid hints are ignored. See
the [two-hour Orrery playtests](studio-performance.md#what-changed-when-we-changed-one-rule)
for how changing one rule shifted average effective turns from <1 to ~26.

---

## Read the mastery curve

Open **Results → Mastery curve** to see how a game's Bushnell index evolves as
the AI plays more games and grows into larger networks:

- The horizontal axis shows cumulative self-play games on a logarithmic scale
  (every doubling takes the same width); dashed vertical lines mark model tier
  upgrades.
- Click any point for its tier, game count, and score, or open **All
  checkpoints** for the full table.
- Click **Compare with → All classic games** to overlay the bundled Nano–XL
  curves for Tic-tac-toe, Four in a Row, Checkers, Othello, and Go 9×9 (hover a
  legend entry to highlight one curve). All scores use the active run's
  reference axes.

**How to interpret drops:** A falling Bushnell index does not mean the AI got
worse—it often means search grew sharper and narrowed onto fewer viable lines.
Inspect decision volume, tension, entropy, **Distinct sequences**, and **Top
sequence** together. To measure actual playing strength, test against earlier
checkpoints or a reference opponent.

<details>
<summary><strong>Sampling schedule, checkpoint spacing, and the optional Adaptive opening check</strong></summary>

- **Standard opening sampling:** Every checkpoint uses the same evaluation game
  count, simulations, seed, move limit, cutoff, and reference. For the first *K*
  decisions, Studio samples proportionally from noise-free search visits, then
  plays greedily. *K* is fixed before measuring any model at 12% of the median
  decision count across completed games in the six seeded rules checks (rounded
  to the nearest integer, min 1 unless typical games end in 1 move, max 6, and
  never above a built-in checkpoint cutoff or declared custom opening). Click
  **Sampled opening** in Results to inspect how *K* was chosen.
- **Checkpoint selection:** Full curricula snapshot the first search model near
  one estimated replay buffer of play and at every doubling after that, evaluate
  every tier endpoint, and fill the widest log-scale gaps with up to as many
  extra checkpoints as trained tiers. If consistent game counts cannot be
  recovered from older archives, the x-axis falls back to optimizer updates.

### Optional opening diagnostic

An **Adaptive** opening check (available via CLI) tests how sensitive tier
endpoints are to late opening variety while keeping Standard curves untouched:

- Allows up to 12% of the final standard median real-turn length in sampling
  opportunities (min 1, stopping at half that length rounded up; at most one
  sample per real turn).
- Samples proportionally among contenders with ≥2 visits and ≥10% of the
  leader's visits, excluding moves with value ≤ −0.85 when the leader avoids a
  loss (and requiring ≥ +0.85 when the leader is winning). If the leader stands
  alone, plays it without spending an opportunity.

Add missing standard or adaptive tier points to a completed local curriculum:

```sh
python -m selfplay.studio.mastery PATH_TO_STUDIO_RUN
python -m selfplay.studio.mastery PATH_TO_STUDIO_RUN --openings
```

</details>

---

## Compare games

For the story behind the metric, read Robert Hogan's
[Creative invention with AI](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj).
For exact formulas and a worked example, see
[how scoring works](bushnell_metrics_calculation.md).

### Classic games benchmark

Open **Results → Classic games** to see where your game sits alongside
Tic-tac-toe, Four in a Row, Checkers, Othello, and Go 9×9:

- Switch views between **Bushnell index** (ranked scores), **Stakes vs tension**,
  and **Volume vs tension** (raw axes).
- Studio bundles **60 December 2026 measurements** (12 checkpoints per game from
  Nano to XL, 500 games each at 384 simulations per move, seed 7, Standard
  openings—30,000 evaluation games total).
- **Go 9×9 XL = 1.000** by definition on the default scale. Every game and every
  tier divides by that same checkpoint's decision volume and tension, so earlier
  Go tiers (or deeper games) can score above 1.0.

### Limitations to keep in mind

- **Not a playing-strength rating:** The Bushnell index measures self-play
  breadth and tension—not how strong the AI is or whether humans will enjoy the
  game.
- **Model confidence & cutoffs:** **Decisive from start** counts games where the
  best move's value stayed at or above the 0.85 cutoff from turn 1. Each such
  game contributes zero to both axes. This reflects model confidence, not a
  mathematical proof that the game is solved. If a score looks surprisingly low,
  compare **Effective length** against actual length and try **Explore the
  cutoff**.
- **Harmonic mean:** Click the `?` beside **Bushnell index** to inspect both
  normalized axes—whichever axis is lower pulls the combined score down more.
- **Win rates & repeats:** Seat win rates and line variety do not enter the
  formula directly, and every played game (including repeats) counts once.

<details>
<summary><strong>Notes on the bundled Checkers, Four in a Row, and August 2026 measurements</strong></summary>

- **Checkers rules:** The December 2026 run includes automatic draws for
  threefold repetition and 80 quiet king turns (164 wins, 325 repetition draws,
  11 no-progress draws, 0 move-limit hits across 500 XL games; an earlier run
  hit the 175-move cap 254 times). Move-cap games are tracked separately from
  draws.
- **Four in a Row concentration:** In 500 XL games, 482 followed one line (the
  top moves took 379, 376, and 382 of 383 visits on the first three turns).
  Exhaustively following all 96 visited 3-move openings weighted by probability
  yielded a 0.08896 index—matching the observed 0.08900. Adaptive sampling added
  later variety (58 distinct lines) and lowered the index by 20.5%; bundled
  curves keep Standard for consistent comparison across tiers.
- **Historical August 2026 table:** Still available via **Include historical
  games** (`human-games.json`, 500 games per game, Chess omitted because it did
  not converge). Those earlier runs had unverified training budgets and record
  decision volume and tension only; treat them as rough context.

</details>

### Compare two local runs side by side

Open **Compare** from any completed run:

- **My runs** lists your local runs recalculated on the current run's reference
  axes (original files stay untouched).
- **Two runs** puts any two designs or versions side by side:
  - **Game dynamics** compares decision volume, tension, effective turns, and
    Bushnell index as **Ratio** or raw **Change**.
  - **How long do choices matter?** plots what percentage of games stayed live
    at each turn (drag the marker or use arrow keys; switch between **Effective
    turns** and full **Turns played**).
  - **Seat outcomes** breaks down First seat wins, Second seat wins, and Draws
    (one dot per game up to 500 games) to spot first-player advantages.

### Replay a game under both rules

When comparing two completed custom games with different rules, expand **Replay
a game under both rules**:

1. Pick any recorded game from either run (if you launched via **Edit and
   compare** from a specific move, Studio jumps right back to that position).
2. Press Play or scrub the slider to watch both boards execute the exact same
   move sequence side by side until one game ends, changes turn order, or hits
   an illegal move.
3. Click **Play on** on whichever board is still alive to explore continuations
   yourself (no account or model needed; saved scores stay untouched).

*(Studio matches cell IDs automatically when both games declare cell layouts,
and warns if raw action numbers might map differently. Holding moves fixed shows
immediate rule impact; train a fresh model to see how strategy adapts.)*

### Share the comparison

- **Copy local link** creates a URL that reopens both runs (and any open shared
  replay position) in your local Studio library.
- **Save comparison** downloads a standalone offline HTML file containing your
  run's games, the second run's summary/turn counts/mastery curve, and—if you
  leave **Replay a game under both rules** open—the verified side-by-side board
  replay (close that panel before saving to omit it). Local IDs, timestamps,
  source rules, and the second run's full game log stay private on your machine.

---

## Change a rule and test it

Here is the fastest loop for iterating on a game design:

1. Open a finished custom run and click **Edit and compare** (or open **Design**
   and edit a copy; you can also drop a revised `.md` file into the open editor).
   Studio keeps your original run intact and carries over its training plan and
   seed. *(For files with embedded JS, click **Edit written rules** if you want
   to rebuild from prose.)*
2. Keep **Compare with** checked. If you inspected a specific game or defense,
   select **Replay game … to move …** (or **Retest your variation**) to replay
   those exact moves on the revised board before training.
3. Train the new version, then open **Compare** to inspect **How long do choices
   matter?**, replay the same moves under both rules, and **Save comparison**—or
   click **Edit again** to keep iterating.

From the CLI, pair a revision with an earlier run via `--compare-with` (or
`compare_with` in `POST /markdown`):

```sh
selfplay design examples/orrery-ii-offline.md --root runs --compare-with "$RUN_ID" --device gpu
```

For clean experiments, hold the training budget and search settings fixed, check
multiple seeds, and inspect actual games—not just summary numbers.

---

## Check the model behind a score

A high or low Bushnell score is only as trustworthy as the neural network that
played the games. During evaluation, Studio automatically inspects predictions
across up to 512 distinct board inputs (reusing search outputs at zero extra
cost) and displays the result under **All Bushnell metrics → Model check**.

**When a score is flagged Provisional:** Across ≥64 distinct board inputs,
Studio flags a run if the raw network returns identical initial move scores,
identical position values, or nearly constant position values (span ≤ `0.000001`).
Flagged runs are labeled **Provisional** in **Compare → My runs** and searchable
via `provisional` in **Runs**.

- **What to do:** Click **Model check → Set up fresh training** to launch a new
  draft with a different random seed linked back to the flagged run (reuses
  saved rules offline; re-evaluating the same checkpoint only tests evaluation
  settings). Note that varied predictions alone still don't guarantee strong
  play—always inspect real games.
- **Checking older local runs:** Run a read-only check (or add `--save` to write
  `prediction-check.json` beside the report):

```sh
python -m selfplay.studio.inspect_predictions "runs/.studio/$RUN_ID" --save
```

<details>
<summary><strong>Training-time model checks, replay diversity reserve, and value-head guard</strong></summary>

- **In-training warnings & pauses:** During staged training, Studio samples the
  learner during its first comparison match against an earlier checkpoint and
  flags flat predictions in **Run progress** / **Run details**. In full
  curricula, flat values (span ≤ `0.000001` over ≥64 inputs) reset the plateau
  streak, and four consecutive flat checks pause training for review.
- **Curricula `value_guard: 3`:** After a tier promotion, new residual blocks
  ramp up on a cosine schedule. Resumed checkpoints keep their original version.
- **Replay diversity reserve:** To prevent the learner from burning through
  positions from too few games, it maintains a rolling reserve based on the
  tier's games per iteration (*G*), capacity (*C*), replay window (*W*), passes
  (*P*), and batch size (*B*): up to `D = max(B, ceil(C × P / (W × G)))` draws
  per eligible game, spending only whole batches above `G × D`. **Run details**
  reports buffer counts and the minimum/average distinct games sampled per batch.
- **Value-head activity guard:** On each Torch batch, Studio checks the peak
  pre-ReLU activation per board across both value layers and adds a squared
  shortfall penalty below `0.1 × max(abs(norm_scale), 0.1)` so closed layers
  keep receiving gradients (clipped with the combined gradient; inference network
  unchanged). Logs record layer active fractions, peaks, extra loss, pre-clip
  grad norm, saturated outputs (>0.99), and first inactive-layer iterations
  (`value_repairs`).

</details>

---

## Test a saved model

Want more evaluation games, deeper search, or a different seed without
retraining? Open any completed local run and click **Evaluate again**:

- Choose the game count, simulations per move, **Sampled opening moves** (keep
  original, **Use standard**, `0` for deterministic, or a custom count), seed,
  and search device.
- Studio creates a new run linked to the original (`retest_of`), skipping
  training and OpenAI calls.
- Open **Compare → Two runs** to compare settings, or click **Copy the other
  run's evaluation settings** to match game count, simulations, opening moves,
  and seed across two different models.

CLI equivalent (omitted flags inherit from the source run; `--device` defaults
to `auto`):

```sh
selfplay retest "$RUN_ID" --root runs --games 500 --simulations 384 --seed 19 --device gpu > second.json
```

**Choosing seeds:** Training defaults to seed `7` (any integer `0` to
`2,147,483,647`; note that timed training is still non-deterministic across
hardware/worker timing). Each evaluation game *i* uses `seed + 193 × i`, so seeds
`7` and `19` give completely disjoint 500-game series (whereas `7` and `200`
overlap on 499 games).

---

## HTTP API

Studio's local server runs at `http://127.0.0.1:8873` (interactive schema at
[http://127.0.0.1:8873/openapi.json](http://127.0.0.1:8873/openapi.json)). Send
header `X-Selfplay: studio` on all `POST` requests.

The easiest way to script Studio is inside the app: click **API** to copy
tailored Python or cURL snippets for your current port, run, or move—or click
**Save .py** for a zero-dependency Python 3.10+ script. From any completed
training run, **API → Compare a new file → Save .py** downloads a script that
trains a revised `.md` file with the exact same budget, seed, and reference,
printing a comparison link and JSON metrics:

```sh
python3 studio-compare.py revision.md > metrics.json
```

### Quick examples from the terminal

Submit a playable Markdown file with the [bundled client](../examples/studio-file.py)
(pass `--port` if you started Studio on another port):

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```

Or call the HTTP endpoints directly with `curl`:

```sh
selfplay example > design.md
base=http://127.0.0.1:8873/api/studio
curl -fsS "$base/system"
curl -fsS "$base/markdown?device=gpu&profile=preview" \
  -H 'X-Selfplay: studio' -H 'Content-Type: text/markdown' --data-binary @design.md
```

Submitting a run returns HTTP `202` with a job `id` (view live at
`http://127.0.0.1:8873/#RUN_ID`; returns `409` if the worker is busy). JSON
submission example:

```sh
curl -fsS "$base" -H 'X-Selfplay: studio' -H 'Content-Type: application/json' \
  -d '{"markdown":"# Four in a Row\n\n<!-- selfplay: connect4 -->","device":"gpu","profile":"preview"}'
```

### Endpoint reference

All paths are relative to `/api/studio`:

| Method & path | Purpose |
| --- | --- |
| `GET /system` | Studio version, devices, examples, profiles, `tier_specs`, playtest capability, warm-preview default, and connection state |
| `GET /storage` | Free disk space (MiB), 512 MiB margin, and staged checkpoint estimates (no paths returned) |
| `POST /devices/check` | Smoke-test training & search (e.g. `{"device":"gpu","search_device":"same"}`); returns `409` if busy |
| `POST /inspect` | Local rules check, method, title, and hash for `{"markdown":"…"}` (offline) |
| `GET /pieces` | JSON Schema for a [custom piece](#define-a-piece-once) |
| `POST /pieces/try` | Compute move targets from `piece`, nested `board`, and row-major `source` |
| `POST /validate` | Validate playable custom rules (`{"markdown":"…"}`): digest, dimensions, pieces/stacks, 6-game sample, opening search |
| `POST /try` | [Try rules locally](#try-the-rules-before-training) with `{"markdown":"…","moves":[11,3]}` (add `"scan":true` for reply check) |
| `POST /review` | Local review questions for `{"markdown":"…"}` (add `"use_chatgpt":true` + owner header for 1 plan review) |
| `GET /prompt` · `POST /prompt` | Generate a local coding-agent prompt (starter or wrapping `{"markdown":"…"}`) |
| `POST /markdown` · `POST /` | Launch a run from raw Markdown + query options, or JSON body |
| `GET ?brief=true` | Run history, newest first |
| `GET /{id}` | Live stage, compute, loss history, model sizes, samples, report, artifacts, and resume state |
| `GET /{id}/replay/{sample}` | 1-based training/evaluation sample (including partial live games) |
| `GET /{id}/metrics` | Final JSON metrics (`409` until ready) |
| `GET /{id}/comparison` | Run summary, reference, classic/historical points, and local runs on the same scale (`demo` for bundled replay) |
| `GET /{id}/games` | Per-game scatter points for the results plot |
| `GET /{id}/turns` | Exact game-length histograms (`played` and `effective` arrays; `409` if unavailable) |
| `GET /{id}/lines` | All final move sequences (`[action_id, label, player]`; up to 64 MiB / 64k distinct / 128k total positions) |
| `GET /{id}/openings` | Up to 128 sampled first searches across training |
| `GET /{id}/cutoffs` | Cutoff sensitivity curve from `0.50` to `1.00` in `0.01` steps (streams up to 96 MiB) |
| `GET /{id}/games/{number}` | 1-based evaluation replay and search details |
| `POST /{id}/games/{number}/compare/{other}` | [Replay a game under both rules](#replay-a-game-under-both-rules) (`{}`); returns paired frames, shared actions, `fingerprint`, `mapping`, and `stop` |
| `POST /{id}/train` | Start training a `ready` build (`{}` keeps budget, or pass new `profile`); returns `202` |
| `POST /{id}/try` | Playtest a ready/completed custom run's verified rules (`{"moves":[31,9]}`; optional `"scan":true`) |
| `POST /{id}/games/{number}/try` | [Play alternatives](#trying-a-move-with-the-final-model) (`{"move":0,"moves":[],"agent":true}` or `"scan":true` with `agent` off) |
| `GET /{id}/report.html` | Download offline interactive report (optional `?game=3&move=7&compare=OTHER_ID`) |
| `POST /{id}/report.html?compare=OTHER_ID` | Export comparison report embedding one verified shared replay (`{"source":"this"\|"other","number":3,"move":9,"fingerprint":"…"}`) |
| `GET /{id}/{filename}` | Download a listed artifact (e.g. `game.md`, `cases.json`) |
| `POST /{id}/retest` | [Re-evaluate saved weights](#test-a-saved-model) (`{}` or `{"evaluation_games":500,"simulations":384,"seed":19,"search_device":"gpu"}`) |
| `POST /{id}/stop` · `POST /{id}/resume` | Stop or resume a run |

<details>
<summary><strong>API details: options, stop safety, ChatGPT auth headers, and pause-after-build</strong></summary>

- **Run options:** `device`, `search_device`, `profile`, `max_tier`,
  `max_minutes`, `evaluation_games`, `reference_id`, `seed`, `compare_with`, and
  `warm_next` (keeps a warm Python+PyTorch worker ready for 60 s after offline
  previews).
- **Safe stops:** Repeat `POST /{id}/stop` freely while checkpointing. Pass
  `{"attempt": TIMESTAMP}` (using `resumed`, else `train_started`, else
  `created`) to reject stale stops with `409`. Add `"force": true` only when
  `can_force_stop` is true (may discard work since the last checkpoint).
- **Needs input:** Contradictory prose returns HTTP `422` (CLI exit code `2`)
  with `detail.status = "needs_input"` and `detail.review.questions`; later
  build questions appear under `review.questions` in `GET /{id}`.
- **ChatGPT via API:** Connect in Studio first, then send the contents of
  `~/.config/selfplay-studio/local.key` in header `X-Selfplay-User` (never put
  it in URLs or logs). Opt in with `"use_chatgpt": true` (`?use_chatgpt=true`),
  and optionally `"build_mode": "agent"` (`&build_mode=agent`, up to 5 requests;
  default `direct` = up to 2). Pass `expected_connection` (from `chatgpt.active`
  in `GET /system`) to guard against account switches. Only plan actions require
  the owner header; use a trusted local machine.
- **Pause to playtest (`POST /api/studio` JSON only):** Add
  `"pause_after_build": true` (and optionally `"playtest_moves": [...]`, up to
  512 local action IDs). Once `GET /{id}` reports `status: "ready"`, test moves
  at `POST /{id}/try`, then launch training at `POST /{id}/train` with `{}` or a
  new `profile` (`preview`, `extended` + `max_minutes`, or `curriculum`).

</details>

---

## Train longer after a preview

Finished a fast Preview and want to see how the game holds up with a much
stronger player? Open the preview and click **Train longer** above **Results**:

- Choose **15 minutes**, **30 minutes**, **1 hour**, **2 hours**, or **Full
  curriculum** (timed runs add extra time for 500 evaluation games; a full
  curriculum can run for hours or days).
- Studio trains a fresh model from scratch using the saved rules and same
  training seed while keeping your preview in the library for comparison.
- Use **Evaluate again** instead if you just want more games from the existing
  weights, or **Resume** to continue an interrupted staged run.

---

## What the plans measure

| Profile | Self-play training | Default final evaluation |
| --- | --- | --- |
| **`preview`** | 120 games, 12 simulations/move, 80 updates on a small network | 32 games, 24 simulations/move |
| **`extended`** | 2 hours in 10-minute chunks (auto-picks up to 3 model sizes after probing) | 500 games at the final tier's search budget |
| **`curriculum`** | Probes the game, starts at ≤Medium, scales up through XLarge until the final plateau | 500 games at the final tier's search budget |

Both `extended` and `curriculum` use Studio's continuous AlphaZero learner:
actors finish each game on one frozen snapshot while the learner updates,
transferring weights and replay data across tier promotions with warm-up for new
blocks.

### Exploring training curves, replays, and exports

- **Loss & model growth:** On **Training**, switch between **Steps** (optimizer
  updates) and **Time** (elapsed wall clock, when timing is complete), click any
  tier to zoom in, toggle **Range** for min/max bands, and click **Model sizes**
  to inspect the interactive block-and-channel stack diagram:

![Inside the learner after Studio grew from Small to Medium](images/studio-growth.png)

- **Inspecting search & openings:**
  - Click any board percentage to view the position **before** the move, with
    visit counts and Q-values; switch to **All moves** (up to 64 legal moves) to
    see even unvisited replies.
  - **Opening draw** visualizes how a move with fewer visits got sampled from
    the opening wheel (**Draw again** samples locally without running the model;
    after the opening, highest visits wins with lowest action ID breaking ties).
  - **Predict the search** quizzes you on up to five turning points from the
    replay to see if you can guess which move got the most search visits.
  - **Highlights (`H`)** jumps to the biggest value swing, closest move split,
    unexpected choice, or finish. A diamond marks **Peak stakes** (the turn with
    the largest gap between best-move Q and average Q).
- **Playback polish:** Set playback speed to **Auto** to linger on big swings
  and close calls (briefly pausing before close choices when **Visits** is on).
  Press **M** (or the speaker icon) to toggle move and ring-rotation sounds
  (starts muted).
- **Exporting images & GIFs:** On grid and ring boards, **Export → Replay
  print** generates a 1,600 × 2,000 PNG (also available via **Print** in offline
  reports), and **Replay GIF** animates up to 42 moves around the current
  position at 640 × 800. Check titles and move labels before sharing.

### Reading **Against earlier versions** (plateau checks)

In **Training → Against earlier versions**, Studio tests the current model
against two earlier checkpoints (16 games each):

- Scores are percentage of available points (win = 1, draw / move limit = 0.5,
  loss = 0; 50% is even).
- A check counts toward a **plateau** (shaded column with green underline) when
  the current model scores **≤60%** against **both** earlier versions. Three
  consecutive plateau checks trigger growth to the next size—or finish the run
  at the top tier.
- After every promotion, the larger model gets three **warm-up** checks before
  plateau counting begins.

<details>
<summary><strong>Deep internals: curriculum buffer math, warm previews, env vars, and storage layout</strong></summary>

- **Replay-buffer unit of work (full `curriculum`):** Full curricula trigger
  checks by self-play volume rather than wall time. One buffer completes when
  `(games / G + decisions / D) / 2 ≥ 1`, where *G* is `games_per_iter × replay_window`
  and *D* is replay capacity in non-forced decisions (each game capped at
  `floor(2 × D / G)` decisions). Studio spaces checks between 1 and 4 buffers so
  comparison matches stay near ≤20% of combined time, while saving intermediate
  opponents and hourly checkpoints. `extended` uses the March 30 timed schedule
  (8 replay passes, 32 games/lag, 2 plateau confirmations, 120-minute cap);
  production `curriculum` uses 16 passes, 16 games/opponent, and 3 confirmations
  (see the [March 30 comparison](research_log.md#2026-03-30---on-the-2-hour-connect-4-curriculum-benchmark-tier-normalized-lag-is-the-best-default-no-bot-controller)).
- **Concurrent actors:** **Run details** lists games in flight per tier (e.g.
  `64 (2 × 32)` = two search workers advancing 32 games each; saved as
  `actor_widths` and `actor_processes`).
- **Warm previews:** Toggle **Run settings → Preview → Prepare next preview**
  (or set `SELFPLAY_WARM_PREVIEWS=1`) to keep one idle Python+PyTorch process
  warm for 60 s between back-to-back offline previews.
- **Apple Silicon tuning switches:** Set `SELFPLAY_OVERLAP=0` to disable
  overlapping frozen-policy search groups, or `SELFPLAY_MPS_PACKED_ADAMW=off` to
  disable grouped AdamW updates on Small/Medium FP32 models. See
  [timings and validation](studio-performance.md#which-improvements-matter).
- **Loss & growth fields:** Detailed status includes `growth` (tier, blocks,
  channels, simulations, parameter count), `scales` (`after_step` boundaries),
  weighted `loss_curve` (step range, mean/min/max), and `loss_elapsed`.
- **Outcome & Bushnell notes:** Outcome charts fold move-cap games into draws.
  The replay timeline is always from Player 1's perspective; volatility uses
  side-to-move values and does not enter the index. Evaluation games draw
  independently per game seed and include repeated lines. Default normalization
  uses December 2026 Go 9×9 XL (`decision_volume = 187.9669586320261`,
  `tension = 4.480952981300232`); runs using the old August default are
  recalculated on display without altering saved files. Pass
  `--reference summary.json` to normalize against another game.
- **Disk layout:** Every job lives under `ROOT/.studio/ID` with original rules,
  validated JS, config, checkpoints, samples, `games.jsonl`, and `summary.json`.
  Keep the root directory intact to resume runs. See also
  [Bushnell metrics](bushnell.md) and [automatic training](auto_training.md).

</details>

---

## Reproducing the checks from a checkout

If you installed a custom CUDA or ROCm PyTorch build in an activated virtual
environment, run Python directly from that environment so you don't overwrite
your Torch wheel:

```sh
selfplay devices --device gpu
python tools/benchmark_actors.py --device gpu --tier Small --seconds 60 --widths 16 32 64
```

In a locked development checkout, install once and run tests, parity benchmarks,
and release packaging:

```sh
uv sync --locked --extra dev
uv run --no-sync pytest -q
uv run --no-sync python tools/benchmark_studio.py --games 16 --steps 16 --repeat 3 --require-parity
uv run --no-sync python tools/benchmark_actors.py --device gpu --tier Small --seconds 60 --widths 16 32 64
SELFPLAY_NO_NATIVE=1 uv build --wheel
uv run --no-sync python tools/bundle_studio_release.py dist/selfplay-0.2.0-py3-none-any.whl
```

<details>
<summary><strong>Optional bundled-uv ZIPs, historical baselines, playing-strength benchmark, and browser bundle rebuilds</strong></summary>

- **Bundled `with-uv` ZIPs:** Download the matching **uv 0.13.15** wheel from
  [PyPI](https://pypi.org/project/uv/0.13.15/#files) (`macosx_11_0_arm64`,
  `win_amd64`, manylinux x86-64, or `manylinux_2_28_aarch64`) and pass
  `--uv-wheel PATH` to `tools/bundle_studio_release.py`. The packager verifies
  the pinned SHA-256 and embeds the binary, licenses, and SBOM. Bundled hashes
  detect file corruption—verify archive origin and signing separately.
- **Historical baseline comparisons** *(only when your Git checkout includes
  revision `e689014`; clean source exports omit that history)*:

```sh
uv run --no-sync python tools/benchmark_studio_baseline.py --preview --repeat 3 --require-parity
uv run --no-sync python tools/benchmark_studio_e2e.py --repeat 3 --require-parity
uv run --no-sync python tools/benchmark_replay.py
```

- **Two-hour playing-strength benchmark:** Compares staged Four in a Row
  training against the fixed depth-5 reference bot (takes ≥2 hours; keep the GPU
  idle):

```sh
python tools/benchmark_studio_strength.py --device gpu --root runs --workers 4
```

  Compare both the 120-minute normalized area under the curve and the 128-game
  final score in `strength.json` against `strength-baseline.json` (add
  `--fast-reference` to speed up CPU reference evaluation with position caching
  and native scorer; `--evaluate RUN_PATH --reuse-scores` resumes partial
  scoring). See [timings, parity checks, and methodology](studio-performance.md).
- **Rebuilding browser assets:** The tabletop uses Three.js primitives,
  procedural geometry, ApexCharts 4.7.0, and local fonts (all licenses ship
  beside the assets). Rebuild from `apps/studio-renderer` with `npm ci` and
  `npm run build`. The bundled demo replay is generated by
  `tools/bundle_studio_example.py`.

</details>
