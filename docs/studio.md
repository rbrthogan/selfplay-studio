# Selfplay Studio

Studio learns both sides of a two-player board game on your computer.
Start with a [recorded game](#from-file-to-replay) or [bring your own rules](#design-formats-and-account-use).
You can close the browser tab while training continues. Keep the terminal open
and return to [Studio](http://127.0.0.1:8873/) to check progress.

[Setup](#install-on-a-computer-with-a-gpu) · [Check the rules](#review-a-design) · [Training plans](#what-the-plans-measure) · [Compare games](#compare-games) · [Local API](#http-api)

## Install on a computer with a GPU

If the ZIP has `with-uv` in its name, extract the whole folder and keep `runtime`
beside the launcher. That edition includes uv for the platform in the filename.
For a standard ZIP or checkout, install a current
[uv](https://docs.astral.sh/uv/getting-started/installation/) first.
Choose **one** installation method. The first download can take several gigabytes.
Both quick starts use Python 3.12, PyTorch 2.10.0, NumPy 2.4.3 and QuickJS-NG 0.18.0.2.
The browser assets are included. The pinned Python packages have prebuilt wheels
for Apple silicon, Windows x64 and Linux on x86-64 or ARM64 with glibc 2.28+.
On Apple silicon, use a native terminal so uv can select arm64 Python.

- For the **launcher ZIP**, extract the whole folder and open **Start here.html**.
  The setup page works offline. A plain-text guide is in **Start here.md**.
  Runs live under `~/Selfplay Studio/runs`.
- For a **source checkout**, open `launch/Studio.command` on macOS, run
  `sh launch/Studio.command` on Linux, or open `launch/Studio.cmd` on Windows.
  The command below also works from the project root. Both methods use an isolated
  environment and store runs in `./runs`. Pass `--root` to use an existing library.

```sh
uv tool run --no-config --python 3.12 --torch-backend auto --with "torch==2.10.0,numpy==2.4.3,quickjs-ng==0.18.0.2" --from . selfplay studio --open
```

The CLI examples below assume the [manual installation](#manual-installation-for-the-cli-or-a-custom-pytorch-build).
From a checkout, keep the full command above through `selfplay` and replace
`studio --open` with the arguments from each example.

### Choose the PyTorch build

The launcher and source command ask uv to detect the hardware. This can select a CPU
build. If you already know which build your GPU and driver support, replace `auto`
after `--torch-backend` before the first launch. For the launchers, set `UV_TORCH_BACKEND`
in the terminal you use to start Studio. Check the [PyTorch 2.10.0 installation
options](https://pytorch.org/get-started/previous-versions/) for compatible builds.

| Hardware | Backend for this release |
| --- | --- |
| NVIDIA, Windows or Linux on x86-64 | `auto`, or specify `cu126`, `cu128` or `cu130` |
| AMD, Linux x86-64 | `rocm7.1` on a supported ROCm system. Automatic detection needs `rocm_agent_enumerator`. The upstream 2.10.0 ROCm wheel is Linux-only. |
| Apple silicon, macOS | `auto`. The macOS wheel includes [MPS](https://docs.pytorch.org/docs/stable/notes/mps.html). The [PyTorch 2.10 macOS builds](https://download.pytorch.org/whl/torch/) require Apple silicon. |
| CPU only | `cpu` |

For example, to select ROCm in the extracted ZIP on Linux, run
`UV_TORCH_BACKEND=rocm7.1 sh "Start Studio.command"`. For CUDA 12.8 in Windows
PowerShell, run these two commands in the extracted folder.

```powershell
$env:UV_TORCH_BACKEND = "cu128"
& ".\Start Studio.cmd"
```

To check the GPU **before opening Studio**, add `--check-gpu` when running the
launcher from a terminal. Use the same backend for the diagnostic and the app.

| From | macOS or Linux | Windows PowerShell |
| --- | --- | --- |
| Extracted ZIP | `sh "Start Studio.command" --check-gpu` | `& ".\Start Studio.cmd" --check-gpu` |
| Repository root | `sh launch/Studio.command --check-gpu` | `& ".\launch\Studio.cmd" --check-gpu` |

This installs the launcher dependencies if needed, tests training and search, prints
JSON and exits. Success requires a GPU. It opens no browser and starts no run. If uv
cannot find a matching torch wheel, compare the selected backend with the table above.
After a successful check, launch from the same terminal without `--check-gpu`
and select **Require a GPU** in Run settings.

The check reports the optional CPU extension for tree search in
`native_tree_available` and the specialised paths in
`native_connect4_available`, `native_othello_available` and
`native_grid_available`. On Apple GPU search, `winograd_support` checks
whether the installation can try FP32 Winograd for eligible models.
It distinguishes a missing extension, an unsupported runtime and an explicit
opt-out. The device probe uses a tiny model, so its `inference_backend`
can differ from self-play. Check **Learner time** to verify a run.
The portable Windows and
Linux ZIPs use Python for that work, including editions marked `portable-with-uv`.
The native Windows x64, Linux x86-64 and Linux ARM64 builds from GitHub Actions
include compiled search. Each build offers a ZIP with uv included.
GPU training and inference depend on a compatible PyTorch build and driver.
For the native launchers, see **Use
a native wheel without a compiler** in the repository’s `CONTRIBUTING.md`.

#### Remember a manual GPU build

Skip this if automatic detection works. If you had to choose a PyTorch build,
the launcher can reuse that choice when opened from a new terminal or by
double-clicking. Create one empty folder named `Studio-GPU-cu128` beside the
extracted launcher or at the root of a source checkout. Replace `cu128` with
the build you tested (`cu126`, `cu128`, `cu130` or, on Linux x86-64, `rocm7.1`).
These examples create the folder only if the ZIP's GPU check succeeds.

Windows x64, PowerShell

```powershell
$env:UV_TORCH_BACKEND = "cu128"
& ".\Start Studio.cmd" --check-gpu
if ($LASTEXITCODE -eq 0) { New-Item -ItemType Directory -Path Studio-GPU-cu128 }
```

Linux x86-64

```sh
UV_TORCH_BACKEND=rocm7.1 sh "Start Studio.command" --check-gpu && mkdir Studio-GPU-rocm7.1
```

The launcher only checks folder names. Remove the empty folder to reset or
set `UV_TORCH_BACKEND` to override it, including `auto` for automatic detection.
Keep only one marker. The choice applies to this installation. Check your GPU
again in a new ZIP. The browser's **Require a GPU** setting is separate.

### Upgrade or change computers

Finish or stop active training before closing Studio. Extract a new ZIP into a fresh
folder and start its launcher. The same user on the same machine keeps the library in
`~/Selfplay Studio/runs` (Windows `%USERPROFILE%\Selfplay Studio\runs`). From source,
update the existing checkout and relaunch. Both launchers accept `--root` with an
absolute path to an existing runs folder. Keep interrupted curricula at their original
paths to resume them. On another computer, install Studio, check the GPU again and
connect your own account if needed. Keep `~/.config/selfplay-studio` private.

### Manual installation for the CLI or a custom PyTorch build

For a persistent `selfplay` command, create an environment with
`uv venv --seed --python 3.12 .venv-studio`. Activate it with
`source .venv-studio/bin/activate` on macOS and Linux or
`.\.venv-studio\Scripts\Activate.ps1` in Windows PowerShell.

Install your chosen PyTorch build first using the [PyTorch installer](https://pytorch.org/get-started/locally/).
Studio requires only `torch` from that installer. The following commands assume the
environment is active and the release wheel is in the current directory.

```sh
python -m pip install ./selfplay-0.2.0-py3-none-any.whl
selfplay devices --device gpu
selfplay studio
```

From a checkout, use `python -m pip install .` in place of the wheel. Run `selfplay`
directly in this environment. A project sync such as `uv run --locked` can replace a
custom PyTorch build with the PyPI build from the development lockfile. On Windows
that build is CPU-only. On Linux x86-64 it pulls in NVIDIA libraries even on AMD systems.

### Verify acceleration

Open **Run settings** from the device name. Choose **Require a GPU** for
training and **Same as training** for search. Select **Test devices**, then
**Apply settings**. With **Auto**, a successful test may use the CPU.
Studio remembers the two device choices in local browser storage at this
address. If the required GPU is missing after a restart, a dropped design
opens for review. Choose an available device or reconnect the GPU before
training. Private browsing and disabled storage may limit this to one tab.
The training plan, budget overrides and reference stay in this tab.

**Test devices** exercises the chosen training and search devices. The test runs in a separate process. It sends nothing
to OpenAI and leaves the run library untouched. The CLI equivalent for the same
device is `selfplay devices --device gpu`.

For CUDA and ROCm search, `search_upload` reports how this test moved
positions onto the GPU. With `pinned`, PyTorch can queue a copy from
page-locked host memory. With `blocking`, the CPU waits for the copy.
Both use the GPU for predictions. The field reads `unverified` if the test
couldn't confirm the transfer mode and `null` for CPU or Apple GPU search.

The diagnostic runs a backward pass, checks that an optimizer update changes the network
and tests batched inference on the chosen search device. A strict GPU request fails early when
PyTorch cannot use that accelerator. Check the displayed torch version, GPU driver,
environment and visibility before trying again. Restart the local server after changing
the installed torch build or the visible devices.

| Setting | Meaning |
| --- | --- |
| `gpu` | Require the first available GPU |
| `cuda`, `cuda:0`, `cuda:1` | Select a visible GPU by index. [ROCm builds](https://docs.pytorch.org/docs/stable/notes/hip.html) use the same device names. |
| `mps` | Require the Apple GPU |
| `auto` | Pick a GPU if available, otherwise CPU |
| `cpu` | Require CPU |
| `same` | For search, use the training device. This is the default. |

GPU acceleration covers neural network training and batched inference. Game rules, tree
traversal, orchestration, metrics and replay encoding run on the CPU. For very small
networks the transfer and synchronization cost can dominate. Use the compute menu or
`--search-device cpu` to test CPU inference with GPU training. The summary records both
devices. If they differ, the live **Compute** value lists training first and
search second. **Run details** and the `accelerator_runtime` field in the
metrics distinguish ROCm from CUDA even though PyTorch uses `cuda:N` for
both. Before requesting a new implementation through ChatGPT, a GPU run
automatically tests one small training update and batched search predictions.
This catches missing kernels before sending the design. Larger models can
still need more memory than the device check.

In **Run settings**, choose a staged training plan and open **Model sizes
and memory**. Try different board dimensions to see how much each tier
would use. These dimensions affect the estimate only. Select a row to set a
maximum tier, or select it again to restore the default. **Sims** counts search
simulations per move. **Batch** counts examples per optimizer step.

Each channel lets the network track a different pattern across the board. A
residual block combines those patterns and passes the result to the next block.
A wider, deeper model can learn more complex positions, with more work per
move. Studio checks progress against earlier versions of the player. A staged
run can grow after repeated plateaus, transferring the weights and past games
to the next size. A maximum sets a ceiling. It does not force the run to
reach it.

| Model size | Residual blocks | Channels | Trainable parameters for Four in a Row |
| --- | ---: | ---: | ---: |
| Nano | 2 | 32 | 42,138 |
| Micro | 3 | 48 | 132,218 |
| Small | 4 | 64 | 305,370 |
| Medium | 8 | 128 | 2,381,658 |
| Large | 12 | 192 | 7,998,938 |
| XLarge | 16 | 256 | 18,926,682 |
| XXLarge | 24 | 384 | 63,791,450 |

These counts include the input and prediction layers for the 6 × 7 board.
Games with different board dimensions, observations or actions use different
counts. Bigger models need enough games and training time to benefit.

For the staged plans, `GET /api/studio/system` returns `tier_specs` keyed by tier.
Each entry lists channels, residual blocks, simulations per search and the learner
batch size. For one batch, multiply `learner_bytes_per_cell` by the observation
grid's height and width, including any padding. Add `learner_fixed_bytes` for the
residual convolution kernels and both AdamW moments. Add `search_copy_bytes` on
the search device for each frozen policy in use.

These FP32 subtotals include four saved feature maps per residual block. Peak
memory can be much higher because they exclude the stem, heads, normalization,
biases, gradients, workspaces and runtime overhead. Preview uses a separate
network. Testing saved weights skips training entirely.

**Disk space** is separate from GPU memory. Opening the composer or **Run
settings** checks free space where Studio saves runs. Staged plans show an
example in settings. The composer warns when this example and the 512 MiB
margin exceed free space. Studio can stop at an existing storage check
below that margin. The warning itself never disables Start.

The example counts residual convolution weights and optimizer data in
overlapping checkpoints at a busy tier. Automatic benchmarks illustrate
a Large cap. Studio can skip the example tier or use larger models. A
lower maximum can reduce the temporary files used for comparisons. Board
size, replay data, logs and other jobs can change the total substantially.
Keep extra space for saved results. Reopen settings for a fresh reading.

On Apple silicon, the dual-build ZIP chooses a native Python 3.12 wheel on macOS 13
or later. A source build with the Apple SDK can compile the same search extensions.
With PyTorch 2.10.0, eligible Small through XLarge models can use the native
FP32 Winograd calculation on built-in and custom boards. It checks each
frozen snapshot against PyTorch. A failed check tries
[MPSGraph](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph)
and then PyTorch on the selected accelerator. Training uses PyTorch.
The two tuned Large layouts retain their own selection rules.
Set `SELFPLAY_MPS_WINOGRAD=off` to disable Winograd or
`SELFPLAY_NO_METAL=1` to disable native GPU inference.

**Run details** reports the final evaluation backend. In continuous training
the `self_play` rows of each chunk’s `metrics.jsonl` also count the backend
at game completion, for example `games_finished_metal_winograd_fp32`.
[Compare search throughput](studio-performance.md#full-settings-and-larger-games)
separately from time to a training plateau.

## From file to replay

1. Open [Studio](http://127.0.0.1:8873/). To use a different local port or experiment
   directory run `selfplay studio --port 8890 --root ./experiments`.
2. On the first visit, explore a recorded example. **Run example** opens the included
   design to review before starting a fresh run. **New design** opens the editor.
   Write the rules or choose **load sample rules**. You can build with ChatGPT
   or use your own agent. Choose **Browse all** for ready-to-play examples and
   editable drafts. **Blank draft** starts over and **Undo replace** restores
   your previous draft. In a game that includes code, choose **Jump to code**
   to inspect it or **Edit written rules** to rebuild from the text.
3. Drop one UTF-8 `.md` or `.markdown` file of up to 64 KiB. A preview with known rules
   starts immediately when the worker is free. Longer runs and new prose wait for review.
   If a local check fails, **Retry local check** checks the draft again. You decide
   when to start it. **Edit this design** reopens a failed build with its saved
   training plan and devices, even if implementation stopped before producing code.
4. Watch the training samples as they arrive. Drag to turn a 3D board, switch to
   the overhead view or change the finish. Use Space to play or pause and the arrow
   keys to step. The timeline shows the value from Player 1's perspective. The dot on
   the board marks the last placement. Tap a piece to revisit its move, hover
   along the timeline to preview positions, or select the visit count for search details.
   Press **R** or tap the move label to replay that move once at a slower speed.
   With **Visits** on, the previous position shows the candidates before revealing
   the actual choice. On a rotating board, the hand follows the played socket.
   A full winning spoke declared by the rules lights up after the turn.
   For Four in a Row, Tic Tac Toe and the bundled Lanterns and Orrery code,
   **How to play** beside the title opens a short puzzle. Try either move
   on the diagram, then pick the other to compare the two finishes. Both
   moves start from the same position. The example runs offline and leaves
   your replay and score unchanged. Studio checks the code of custom
   games before showing a lesson, so different rules can share a name.
   Press **F** to expand the table. The status
   above it shows the current training tier, game count and a miniature loss
   curve when space permits. Select it to return to run progress. When the run
   finishes it links to the results and keeps the current game on the table.
   On **Training**, select a model size under **Training loss**. The first
   reading and the **Learner time** breakdown follow your selection. Choose
   **Waiting for self-play**, **Training**, **Saving** or **Other** to compare its share
   across sizes. The clock covers completed learner iterations, excluding setup,
   promotion matches and final evaluation. **Waiting for self-play** counts
   only the time the learner waits for game results. The GPU can be busy
   playing those games. When self-play overlaps a weight update, that time
   counts as **Training**. Positions per second counts fresh examples added
   to replay. Where the run recorded this information, the unfiltered view
   also shows how many self-play games finished on each search engine.
   Search can fall back partway through a game. Evaluation selects its own
   engine. Staged runs with matching timing records include these readings
   in offline reports and the API's `learner_times` field (`examples` and
   `search_backends` are optional).
   **First moves through training** collects the first search in up to 128
   recorded training games, including both sides of a change in model size.
   Press Play to watch them in order or select a model size to jump to its
   first recording. Each bar starts out showing the share of visits for
   the most visited move. Select a move to follow just that choice. Stripes
   mark an unknown count and empty bars mark zero visits. **See this move**
   opens the actual training replay in Studio. The offline report includes
   the visit counts. The sample is spaced by recording order and includes
   exploration noise. It is separate from the scored games.
5. On **Results**, select a point on the decision volume versus tension plot to load
   that evaluation game. A ring under the index highlights games the model
   judged decisive from move one. Select the ring to explore the cutoff.
   The keyboard arrows also change the selection when the plot
   has focus. **All metrics** shows the numeric summary. **Export** downloads individual
   artifacts. **Design** shows the input and implementation. Select **Effective
   length → Explore the cutoff** to see how much the score depends on the
   decisive threshold. The slider reuses the saved games and holds the reference
   values fixed. A strip shows how many turns count in the selected replay.
   The dark tick marks the saved length and the orange pointer follows your
   cutoff. Choose the strip to jump to the first move after those turns, or
   the final move if they all count. The saved metrics stay unchanged.
6. Select **Play from here** above a saved evaluation replay. On smaller screens it's in
   Results below the summary. Play both sides or choose **Let model play** for a
   fresh move by the final model. To replace the move you just saw, open its
   visit count and choose **Try a different move**. **Reset line** returns to the
   branch point. The original replay and its metrics stay unchanged.
7. **Runs** reopens prior results. **Stop run** asks a staged learner to checkpoint.
   **Force stop** can lose work since the last durable checkpoint. **Resume** uses
   saved weights, optimizer state, replay and implementation when a checkpoint exists.
   The standard staged plan saves full recovery state every 100 learner iterations
   and at chunk boundaries. A learner iteration can contain several optimizer updates.
   A forced shutdown can discard up to a checkpoint interval of training.
   The full curriculum also keeps earlier players for the comparisons that
   decide when to scale up or stop. Their temporary files can remain on disk
   until the next recovery checkpoint is safely in place. Studio cannot
   recover older comparisons that a previous version already discarded.

When an example replaces an unfinished draft in the editor, starting the example
returns the previous draft to **New design**. **Undo replace** restores up to
12 previous drafts in this tab. If the design and local check still match,
Studio also restores a completed review and pending answers. Restoring a draft
never sends a plan request. Save important drafts to disk before closing or
reloading the tab.

One worker runs at a time per root. Use the same root for the app, CLI and API.
Stopping the web server with Ctrl+C closes the interface. Use the run's stop control
for an independent worker. A CLI run prints the directory and progress to stderr
and writes a single JSON summary to stdout on success.

```sh
selfplay example --list
selfplay example > lanterns.md
selfplay design lanterns.md --device gpu > preview.json
selfplay design lanterns.md --device gpu --profile extended > staged.json
selfplay design lanterns.md --device gpu --profile curriculum --max-tier Large --max-minutes 45 --evaluation-games 64 > capped.json
selfplay resume-design RUN_ID > resumed.json
```

### Trying a move with the final model

This feature needs the completed local run with its original rules, game records
and final weights. The browser sends the game number, the starting move and
any actions you played. A short-lived worker checks the position and legal moves.
**Show hints** runs one fresh search on a single CPU thread with the saved
simulation budget. It marks up to five leading moves with their share of all
visits, plus the model’s pick if it tied outside the top five. On dense boards
or for moves outside the grid, use the list. Hover or focus a move for its
count and Q, the model’s estimated outcome for the player about to move.

Try any legal move, or choose **Let model play** to use that same search.
The model picks a most visited move even during the sampled opening, so its
choice can differ from the recording. Hide and reveal the hints as often as
you like. They expire when the position changes. The test leaves the GPU
free for training and makes no plan request.

## Share a replay and results

Open a completed evaluation and choose a game and a move. Use **Export → Copy link to position** for a bookmark on the same computer. To share the result with someone else, select **Export →
Interactive report** to save an HTML file that starts at that position. The
recipient can open the file in a current browser without installing Studio, including
with the computer offline. They can choose other games on the plot, inspect search
visits, switch to Training, compare against the five historical games and save the
metrics as JSON. If the run includes a completed strength test, the **Strength**
tab also shows its scores against the reference opponent. Use **Playable Markdown**
separately for a design they can retrain.

Select **Distinct move sequences** in Results to explore the openings. The chart
reads from left to right, one move at a time. Its orange line follows the selected
replay. At each move, the large number counts all the different sequences so far.
The rows below count how many games followed the same moves and what they played
next. **Played** counts games. Each green dot shows the **Visits** share from
one search in the named replay. A dash means that the search count wasn't
recorded. The game frequencies can differ from the visit shares through sampling.
For games with varying setup, the same moves can also lead to different boards.
Choose a move to follow a branch. Choose an outcome to open a replay with that
result. Repeated games count every time they were played.

Check the displayed game title, board states and move labels before sharing. They
appear in the file along with the evaluation replays, scores and training summaries.
It omits the original prose, rules source, account, model weights, paths, other runs
and training samples. The exported page runs the bundled viewer, so open files from
people you trust. It needs JavaScript and browser support for gzip decompression.
A browser without WebGL uses the flat board. For a direct link inside a report, append a fragment such as `#game/22/move/8` to its location.

The exporter allows one build at a time. For very large runs, use the JSON and
game records in **Export**. Single-file reports currently support up to 64 MiB of
evaluation logs and a 4 MiB game index. They can include up to 128,000 positions
when the display fits in 64,000 distinct frames. Counts include initial boards.
Identical frames share storage. Different opening draws, visit counts, values
or outcomes stay separate, even when the board is the same. Repeated games
still have their own replay numbers and count fully toward the score.
New evaluation logs omit spaces between JSON tokens to leave room for more
positions. Existing logs retain their original byte offsets and checksums.
Older summaries sometimes counted games stopped at the move limit as draws.
The exporter separates those outcomes on the report copy only when the cap
count and draw rate agree with the recorded games.
When an older record lacks some replays, the points and averages still include
those games. At least one complete replay is needed.

## Design formats and account use

Write the starting layout, who acts next, legal choices, captures, special cases,
draws and exact win conditions. Include a short example of a winning line. The first
Markdown heading names the experiment. Supported generated games have deterministic
rules, two players, zero-sum results and perfect information. The adapter represents
a board up to 19 × 19, up to 4,096 stable action IDs, 20 extra feature planes and
512 decisions per game. Off-board and blocked cells are supported. A design
outside these limits needs a different game adapter.

* **Prose.** Drop your file into Studio at `127.0.0.1`, resolve any open questions
  and choose **Connect to ChatGPT**. Select **Continue with ChatGPT** and sign in
  with an eligible account. Signing in keeps the draft local. To build the game,
  review the account and request limit and select **Build and playtest**.
  Studio includes the engine builder. No separate Codex install or API key is needed.
  An [agent build](#how-studio-checks-a-new-engine) can use up to five requests.
  Usage limits or credits may apply. Check
  [Manage usage](https://chatgpt.com/settings/usage).
* **Use your own agent.** In **New design**, choose **Copy prompt** and paste
  it into your coding agent. From a blank draft, the prompt asks the agent to
  help you describe the game. With written rules, it includes your current draft
  and Studio’s instructions. Studio generates the prompt locally. Only share
  rules you intend to give that agent. Use **Paste code → Add to draft** to
  bring the reply back. A blank draft accepts the title and rules above the
  code block. For an existing draft Studio keeps your wording and adds only
  the code. Review the result with **Try the rules**. The command line also
  accepts a written game via `selfplay design game.md --prompt > prompt.md`.
* **Embedded.** Include exactly one fenced `selfplay-js` block. See
  [Lanterns](../examples/lanterns-offline.md) for a complete example and
  [the rules contract](../src/selfplay/studio/rules.py) for the schema.
* **Built in.** Use a title and a marker alone, as in
  [Four in a Row](../examples/four-in-a-row.md). Remove the marker when changing the
  game. Studio rejects a marker mixed with new rules.

If training stops after a successful implementation and the checkpoint cannot
resume, choose **Reuse validated rules** to inspect the saved code. Starting
the new run uses that local engine without another plan request. The option
appears when the saved design and validated code still match the playable file.

Embedded and built-in designs run offline. An identical previously completed prose
design can reuse its local implementation if its hash still matches. Review that code
and the replay before trusting the interpretation. The worker runs JavaScript in
QuickJS with memory and execution limits and no exposed filesystem, network or host
functions. It checks declared examples and plays six seeded games. Across those
positions it compares what the network sees with the legal moves and the result
of each observed action. For example, a public switch that changes the winner must
appear on the board or in an extra feature plane. Validation catches many broken
implementations but cannot prove they match the design. Keep the software updated
and run only designs and checkpoints you trust.

### How Studio checks a new engine

**Test against the written rules** starts selected in the browser. Approving
the build lets Studio work in the background on this one design. OpenAI can
receive the Markdown, instructions, generated code, test positions, observed
results and validation errors. The model cannot browse local files or run shell
commands. The tests, self-play and training run locally.

1. ChatGPT writes the engine. Studio checks it and plays six seeded games.
2. In a separate request, ChatGPT reads the design and engine interface to
   predict what should happen after two to six sequences of moves. This
   request excludes the source and observed answers.
3. Studio plays those sequences in a fresh sandbox. It can check the player,
   turn, occupied cells, legal actions and result. If the answers disagree,
   Studio sends the evidence for a correction and reruns the same checks.
4. ChatGPT reviews the design, program and results. It can accept the engine,
   revise it, request additional positions within the limit or ask for a
   ruling. The build needs a successful review to start training.

A clean build normally takes three requests. Studio stops after five even
if the engine still needs work. Open **Design** for the check history.
**Export → Engine checks** saves the successful positions and results as
`cases.json`. A passing engine can still misinterpret a rule. Inspect examples
you know well with [Try the rules](#try-the-rules-before-training).

To use just the local validation and one possible repair, clear the checkbox.
This authorizes up to two requests. In a terminal, choose the agent explicitly
with `selfplay design game.md --device gpu --use-chatgpt --agent`.
Omit `--agent` to use the two-request limit. Neither mode grants permission
for a future run. A separate [rules review](#review-a-design) needs its own
approval.

### Local installation and sign-in

The integration follows OpenAI's [local application guide](https://developers.openai.com/siwc/token-sharing-open-source)
and is intended for [personal, user-controlled plan usage](https://openai.com/policies/sign-in-with-chatgpt-terms/).
The local app is free. Availability depends on your account and workspace. Do not expose
the service to a network, proxy other users' traffic, share credentials or charge for
plan access. Each person installs their own copy. There is no API-key billing fallback.

Each installation uses OpenAI’s [dynamic registration flow](https://developers.openai.com/siwc/token-sharing-open-source).
Use a browser on the same machine as Studio. The browser returns to a loopback
address. A hosted service spending subscriptions for other users would need a
different arrangement. For hosted or commercial use, see
[OpenAI’s interest form](https://openai.com/form/sign-in-with-chatgpt-interest/).

The sign-in opens OpenAI's consent page. Studio stores the installation ID, client
registration, verified account identity and tokens in the private user folder
`~/.config/selfplay-studio`. A separate local pairing key authorizes additional browsers
and API clients. Protect that directory. Sign out from Studio to request revocation
and clear the local tokens. If revocation could not be confirmed, disconnect the app
in ChatGPT settings. Signing in again requires fresh approval for an interrupted
build, even under the same account. Registration names are retained for reconnecting. To remove local
identity data, sign out first, then remove the Studio configuration folder. Runs remain
in the chosen root until you remove them.

## Take a game to another computer

Choose **Export → Playable Markdown**. An embedded game or built-in design is
already playable as `design.md`. After a successful implementation or cache hit,
Studio also saves `game.md` alongside the original prose. It contains the submitted
design, including confirmed rulings, and the validated JavaScript. Drop this file
into a new installation to run the same code offline. Check that `rules_sha256`
in both reports matches. The input file hash will change because the new file
includes the implementation. The file carries no Studio account, training history,
model weights or plan access. Review your own text before sharing it.

The combined file must fit the 64 KiB Markdown limit and contain a single valid
code fence. If the code contains a conflicting fence or the bundle is too large,
the separate design and implementation remain available. **Edit full file**
keeps embedded code in control of play. **Design → Edit written rules** starts a
new draft without that code and leaves the original run intact. Editing a
completed training run restores its training plan, limits, seed and evaluation
count. Studio keeps the devices you chose on this computer. Check **Run
settings** before starting. A rule change can lead to a different model size
and search budget even with the same time limit.

If a saved run has an unreadable status file, open its **Recovery** view. Use
**Export** for any remaining design, report or checkpoint files. Other runs stay
available in the library.

## Review a design

Select **New design → Rules review** to try [an inconsistent draft](../examples/rules-review.md).
The quick check runs locally as you type. It looks for common contradictions and omissions
in English prose, including conflicting board sizes, different first players, impossible
winning lines and disagreements over what happens when someone cannot move. It can miss
issues and can flag intentional exceptions. A clean check is no guarantee of consistency.

Select a source line to edit the draft directly, or choose a suggested ruling or write
your own. No choice is preselected. Skip an advisory question if the rules already cover
it. **Check answers** shows your decisions. **Apply to draft** adds a visible
`## Confirmed rules` section. These rulings override earlier wording. When you
change a rule in prose, choose **Review** above the editor to jump to the first
ruling. Use **Next** to step through the others. Edit or remove any ruling
that no longer applies. **Save draft** downloads the Markdown without changing the file
you dropped. Edits and pending answers in this dialog stay in memory until you save or submit.

For a closer look, select **Review with ChatGPT** on a connected account. This is a separate
opt-in. It sends the current prose and review instructions to OpenAI once. It can identify
ambiguous examples, special moves or conflicting ending conditions. It does not authorize
implementation or training. Close the panel to keep waiting, or choose **Stop waiting**
to discard a late answer and return to the local questions. A sent request can still
count toward your plan. Starting a build requires separate approval. If another material
question comes up during implementation, Studio records **Needs your input**, releases the
training slot and skips further requests. Answer it from that run and submit the updated
draft as a new run. No GPU training happens on the unresolved design.

```sh
selfplay review examples/rules-review.md
selfplay review game.md --use-chatgpt
```

The first command is local. The second explicitly requests one review on your connected
plan. Both return JSON. Built-in, embedded and cached games keep the offline validation
path. The prose checker cannot verify that an embedded program implements the author's
intent. Use declared examples and inspect actual play.

## Which games fit

Choose **New design → Browse all** and open [Relay](../examples/relay-offline.md),
[Cairns](../examples/cairns-offline.md) or [Chess](../examples/chess.md).
Select **Try the rules**. All three are playable locally. Try moving Relay's
Kite over the blocked centre or sliding a larger piece onto a smaller one in Cairns.

For a new written design Studio reviews the English text locally. It flags clear
conflicts with the game format and asks for a change before implementation.
Review can miss a requirement or misread a conditional. Review the cited lines.
An advisory about search or display leaves the design playable. For an embedded
or cached implementation, **Check engine fit** runs the example cases, six
seeded games and a small opening search in an isolated process. It saves no
run and uses no account. A passing sample cannot prove that every position
is legal, the prose was understood or the game can be learned well.

### Design checklist

The table describes what can be implemented. Apart from the named examples,
these are design patterns, not a catalogue of finished games. For a projection,
check that a player can read the position in **Try the rules**.

| Design request | Fit | How to implement it or what to change |
| --- | --- | --- |
| Place stones to make a line, misère lines, exact-length lines | Direct | Decide the result after placement. Specify how overlines count. |
| Gravity, drops, cascading flips, compulsory pushes | Direct | One action applies every forced effect in `step`. |
| Separate leapers, sliders and asymmetric pawns | Piece API | Give each role offsets, range and movement or capture modes. |
| Change sides, promote or transform a piece | Direct | Update owner and type together. Encode any once-only right. |
| Standard chess | Built in | The adapter supplies the six roles and legal moves, including promotion choices. |
| Chess variants with check, pins or castling | Custom rules | Filter target squares for king safety and handle exceptions and history explicitly. |
| Publicly covered pieces of increasing size | Piece API | Store all ranks. Specify what wins if lifting a piece exposes an opposing line. |
| Equal-sized piles, queues, separate types underneath | Projection | Use custom planes and rules. The rank renderer assumes increasing sizes and only one visible type. |
| Capture chains, bonus moves and forced passes | Direct | Keep the actor until control changes. Represent a genuine pass by a stable action ID. |
| Choose a source, destination and optional ability | Check search | Keep the player and turn fixed during selections. Expose phase and prior picks to the model. |
| Place two stones anywhere, move then block anywhere | Check search | Measure opening coverage. Avoid duplicate orderings for equivalent pairs. |
| Public reserves, cooldowns, action points and resource tracks | Projection | Encode counts in extra inputs and expose choices. A dedicated inventory display needs UI work. |
| Public drafting from a fixed row | Projection | Display the row as cells and use a known refill order. |
| Repetition, move clocks, territory scoring | Custom rules | Encode relevant history and counters within bounds. Define draw and tiebreak rules. |
| Discs on rectangles, gaps, islands, obstacles, shrinking edges | Direct | Use empty, blocked and off-board cell codes. Keep dimensions fixed. |
| Circular tracks and rotating rings | Direct | Use [ring boards](#ring-boards-and-replays). Apply the actual rotation in the rules. |
| Hex or triangular adjacency, wrapped edges and portals | Projection | Compute neighbours in the rules. Custom boards display on a grid or rings. |
| Arbitrary graphs, branching paths or multiple boards | Projection | Assign vertices to cells. Edges and connecting arrows do not draw automatically. |
| Polyominoes or multi-cell pieces | Projection | Encode covered cells, anchor and orientation. The renderer draws a piece per cell. |
| Multiple floors or cube faces | Projection | Lay floors or faces side by side within the size cap. No custom 3D camera. |
| Game-specific animation, meshes, images or scripts | Display limit | Use local silhouettes, marks and built-in transitions. Custom pieces and stacks use the top-down view. |
| Secret hands, hidden ranks, fog of war or memory-only contents | Unsupported | Both players and search must know all relevant state. Make it public or change the search model. |
| Simultaneous bids, sealed orders or simultaneous moves | Unsupported | Sequential disclosure changes the strategy. Get an explicit rules change first. |
| Dice, shuffled draws, uncertain combat or random setup | Unsupported | Specify deterministic effects and a fixed setup. A hidden seed still leaks information to search. |
| Solo puzzles, teams with independent players, three or more players, shared wins | Unsupported | Use two opposing decision makers with win, loss or draw outcomes. |
| Real-time races, continuous aim, physics or unbounded maps | Unsupported | Specify a bounded board, discrete decisions and deterministic timing. |
| More than 19 rows or columns, 4,096 action IDs, 20 extra inputs or 512 decisions | Outside custom bounds | Compress the layout, factor decisions, or change the limits in a dedicated adapter. |

### Define a piece once

Use **API → Test a custom piece** to get runnable Python and cURL for
`POST /api/studio/pieces/try`. The following JSON uses zero-based, row-major
cell IDs. Cell 7 is the middle cell on the last row. The Glider slides up
to 4 or 1 and captures diagonally on 5. The response is `{"targets":[4,1,5]}`.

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

Copy the `piece` object into `spec.pieces` in a `selfplay-js` game. In Relay,
choose **Jump to code** to find that list. When replacing a role, also update
the written rules and any test moves that no longer apply.

* Use a distinct name up to 32 characters and an optional mark of one or two
  letters or digits. Use `circle`, `square`, `diamond`, `triangle`, `star`,
  `cross`, a chess role name, or 3–24 points in the range −1 to 1. Coordinates
  start at the centre, with positive x right and positive y down. Close the
  polygon implicitly. Marks sit in the centre. Names and symbols confer no powers.
* Give each type up to eight movement groups with 1–32 integer `[dx,dy]`
  offsets each. A single offset jumps straight to its landing cell. Repeating
  the offset with `range` from 1 to 18 stops at the first occupied, blocked
  or missing landing cell. Intermediate cells within a jump are skipped.
  `mode` defaults to `both` for empty or enemy cells. Use `move` for empty
  cells and `capture` for enemies. `relative:true` rotates the offsets by
  180 degrees for the second player. The default orientation is fixed.
* The game uses a flat `state.board`. Use 1 for the first player, −1 for the
  second, 0 for empty, 2 for blocked and 3 for off-board. Store the visible
  type in `state.pieceTypes` using 1 for the first entry and 0 for vacant,
  blocked or missing cells. Call `studio.targets(spec, state, from)` for the
  same destination calculation as the API. It deduplicates targets. The game
  selects eligible sources, filters for special rules, sets `legal`, applies
  captures and declares outcomes. Custom movement can bypass the helper.
* For stacks set `spec.stackLevels` to 1–8 and supply `state.stacks` with
  one list per cell. `[1,-2,4]` is a first-player size 1 under a second-player
  size 2 under a first-player size 4. Use `[]` for an unoccupied cell. The
  exposed owner must match the board. The small counters show the covered
  ranks from bottom to top. All ranks are public.
* The model receives six standard planes, then `state.extra`, one plane per
  stack rank and one per visible piece type. Each automatic plane holds
  +1 for the current player, −1 for the opponent and 0 elsewhere. The last
  three groups together must fit 20 planes. The drawing and name are for
  people. Use `selectedCell` for a highlight and encode any selection that
  affects play in `extra` as well.
* Keep Markdown and each serialized state and specification within 64 KiB.
  The rules runtime caps JavaScript at 128 KiB, limits memory to 64 MiB
  and allows 250 ms per execution. The local draft check times out at
  15 seconds. Only public geometry, type IDs and layers reach the renderer.

### When two choices make one turn

Two clicks can represent one legal action. In Chess, selecting a source
narrows the highlights locally. Choosing a destination and any promotion
submits one move. Its dedicated 8 × 8 adapter has 4,672 policy entries.
That adapter has its own bounds.

For a custom design, an ordered pair on 81 empty spaces has 81 × 80 = 6,480
possible actions, over the policy limit. If order never matters there are
3,240 unordered pairs. Both versions are wide for a preview. Splitting
the turn uses 81 action IDs over two searches. Keep `player` and `turn`
unchanged between those decisions and increment `turn` only at the end.
The search changes value perspective when control passes to the opponent.
A forced effect consumes no extra choice.

**Check engine fit** measures one opening search using the preview training
budget, uniform move probabilities, zero estimated values and no exploration
noise. These are reproducible reference-search results for two placements
and the shipped examples.

| Opening | Legal first choices | Visited in 12 simulations | Reached a completed turn at 12 / 24 / 96 simulations |
| --- | ---: | ---: | --- |
| 3 × 3, two placements | 9 | 9 | yes / yes / yes |
| 5 × 5, two placements | 25 | 11 | no / no / yes |
| 9 × 9, two placements | 81 | 11 | no / no / yes |
| Cairns, pick then slide | 6 | 6 | yes / yes / yes |
| Relay, pick then move | 4 | 4 | yes / yes / yes |

The first simulation expands the root. The remaining 11 can visit at most
11 distinct opening choices. Even when the opening search sees no full turn,
play can proceed because each next decision gets a fresh search. Trained
priors and values change the paths. Treat a shallow opening as a warning
about score quality. Try narrowing choices, factoring by source or spending
more simulations per decision. More training games alone do not deepen
each search.

## Local engine check

On a playable custom draft, choose **Check engine fit** for a local test
without training, model inference, an account or a saved run. It uses
the embedded or previously saved rules. A prose-only design still needs
a playable implementation. The check never requests a build or repair.

Studio also times the engine automatically after validation. Open the
engine result in **Run details** to inspect the timings. Each fresh run,
including longer training, measures its own rules on the selected machine.
Resuming keeps the saved choices. Preview still trains its local player
after the engine check.

The test samples up to six positions along each of eight seeded games.
It runs searches with equal move probabilities and zero value estimates,
then compares ways to encode the resulting positions. Custom boards can
pack all the cells at once. A bounded cache can reuse input bytes for
repeated states. Studio compares every byte with the original encoder
and rotates the trial order. A candidate needs a median speedup of at
least 1.10× and a win in four of five trials. Inconclusive, slow or
inconsistent checks keep the default. The game code stays unchanged.

For Small and Medium on Apple GPUs, the memory estimate can leave space
for 48–63 concurrent games where rounding would give 32. In this case
Studio also tests one CPU process against two on the same rules. A median
speedup of at least 1.25× with matching input streams allows two workers
in staged training, each handling 24 or 28 games within the original
memory limits. Preview keeps its fixed 12-game training batches.
These CPU measurements exclude GPU inference and learning. Use **Learner
time** to check actual training throughput.

## Try the rules before training

For a new design written in prose, **Playtest before training** is on by default.
Choose **Build and playtest** to approve the build. Studio checks the
game, then waits. Choose **Try the rules** to play or **Edit this design**
to revise it. The training choices appear once the game is playable.
Start with **Preview**, choose a timed run or select **Full curriculum**.
You can close Studio and come back to the board. Trying moves and starting
training on this build work after sign-out. Rebuilding changed prose requires
a new approval.

To start a short preview automatically after a build, clear **Playtest before
training** and choose **Build and preview**. This always uses the standard
preview budget, even if an earlier draft had a longer time limit.

After playing a move, **Edit and retest** takes that sequence into the next
draft. Approve a revised build to see where the same moves now lead. Studio
retains the move IDs with the new build. If you reopen it later, it can
replay those moves without assuming what the earlier board looked like.
Training uses the devices shown above the start button. Changing the
defaults affects the next build.

Choose **Try the rules** in the editor for a built-in game, an embedded
implementation or a draft with a saved implementation. Play both sides.
Undo a move to explore another branch. This leaves the draft unchanged
and starts no training. A successful sequence checks those moves only.
Studio still runs its validation checks when you start training.

Select a legal space on the board, or use the arrow keys and press Enter.
If the rules allow a special move such as **Swap colors**, it appears alongside
the board. When a game tracks Black and White, the turn indicator shows which
player controls the current color. The stones keep their colors after a swap.

For custom rules, use `actionLayout: "cells"` when the first `rows * cols` IDs
select spaces in row-major order. Give every additional ID a short name in
`actionLabels`. For example, on a 7 × 7 grid these optional display hints let
players select cells 0 through 48 directly and use a separate button for 49.

```js
spec.actions = 50;
spec.actionLayout = "cells";
spec.actionLabels = { 49: "Swap colors" };
spec.playHint = "Place a stone and line up four to win.";
```

The rules still decide when each move is legal. For a color swap, set
`state.blackPlayer` to 0 or 1 and keep the board encoded by player. The
playtest and replay read this hint separately from the training inputs. Include
rule-relevant color ownership in `extra`. Labels can also name non-spatial
actions without setting `actionLayout`. Use up to 48 characters per label and
160 for `playHint`. The API returns `labels` in the same order as `legal`
when the game provides action names.

For a gravity game, use `actionLayout: "columns"` when IDs 0 through
`cols - 1` select columns from left to right. Label additional actions as
above. The rules decide whether a full column can be played. A downward
shift that ejects the bottom stone is shown only when the recorded cells agree.

The playable grid, replay, and exported clips use the same positions and motion.
Use `state.stoneMoves` on a resulting position to show how ordinary stones moved
on that decision. Each pair is a source and destination cell in row-major order.
For example, `[[4, 5], [5, null]]` on a 2 × 3 board moves the stone in the bottom
middle one space right and pushes its neighbor off the edge. Include the whole
chain, even when adjacent stones have the same color. Set `stoneMoves` to `[]`
on decisions without movement. Studio checks the moves against both boards and
discards inconsistent motion. When the field is omitted on a cell grid, Studio
can recognize a placement that pushes adjacent lines outward by one space.
Opaque action IDs alone never imply a direction or a square.

Select **Check replies** for a local rules check on any open position with
at most 64 choices. Studio tries each move and every immediate response, up to
4,096 replies. A ★ wins now. A number shows how many replies win for the
other player. Choose a numbered move to see those winning replies on the
board. A ring marks a move with no immediate win on either side. An × loses
on the move itself, = draws, + keeps the same player on turn and … reaches
the move limit. Non-spatial actions show the result on their button or in the move menu.

This checks one action per side. The rules can give a player another action,
or a win might require more than one reply. The check runs without a model
or an account. It is also available on **Play from here** in a saved evaluation.

To investigate a finish, open **Highlights** and select **Could Player 2
block the win?** The player number follows the game. This shortcut appears
when the winning player made the final move and the opponent had a recorded
choice immediately beforehand. A draw, a forced move or two consecutive
actions by the winner have no such decision to check.

Choose **Replay move** and **Play winning reply** to see how the finish
worked, or test a different defense. **Reset line** returns to the choices.
For a custom design, **Edit and compare** on the recorded line carries the
original finish into the draft. Make a different move and **Retest this
variation** carries your own moves instead. Change a rule and try them again.
This tests the immediate threat. A successful block can still lose later.

For [Orrery](../examples/orrery-offline.md), try the outside ring at 11,
then the outside at 3. Repeat 11 and 3 on the middle ring. Put the final
stone on the inside at 12. Player 1 wins at 1 o’clock, **after** the ring turns.

The local API accepts the same sequence of zero-based action IDs. Each
request reconstructs the game from its initial position. Send a shorter
list to undo. The response includes the visible position in `frame`,
`legal` action IDs, the zero-based player to move and the one-based turn.
The `outcome` is `null`, `p1`, `p2`, `draw` or `limit` at the decision cap.
Custom rules run in a separate worker. Each request must finish within
eight seconds. Prose without an implementation needs code first.

```sh
python3 -c 'import json, pathlib; print(json.dumps({"markdown": pathlib.Path("examples/orrery-offline.md").read_text(), "moves": [11,3,23,15,24]}))' |
  curl -fsS -H 'X-Selfplay: studio' -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8873/api/studio/try
```

To compare rules on the same board, use `scan: true` with both supplied
Orrery files. The position below follows seven legal placements. One spoke
lets Player 1 win immediately after **all 29** ways of defending. There are
39 such wins in 812 replies. Requiring two spokes removes every immediate
win in this position. The result says nothing about a longer sequence.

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

The `scan` object adds `player`, `replies` and `rows` to the result. Each
row contains the proposed `action`, its `result` and the list of winning
response IDs in `wins`. Results are `win`, `loss`, `draw`, `again` or `limit`
for outcomes of the proposed action. The remaining cases are `exposed` if the
opponent has an immediate win and `open` otherwise. The returned position
stays at the requested move. Send either `agent: true` or `scan: true` in
an evaluation request. Combining them returns HTTP 400.

## Ring boards and replays

Try [Orrery](../examples/orrery.md) as a written design or drop the
[offline version](../examples/orrery-offline.md) into Studio. Place a stone at
eleven o'clock on the outer ring. The ring turns one step and the stone lands
at twelve.

In **New design → Browse all**, choose **Orrery** or **Orrery II** under
**Playable games**. In the first version you win by owning all three stones
at one hour. [Orrery II](../examples/orrery-ii.md) requires two complete
lines at the same time. Both versions use the same 36 sockets and the same
rotation. **Undo replace** restores the last draft.
To run the revision locally without an account, drop
[orrery-ii-offline.md](../examples/orrery-ii-offline.md) on the table.

In the [two-hour playtests](studio-performance.md#what-changed-when-we-changed-one-rule),
the model saw fewer than one effective turn on average with one spoke and
nearly 26 with two. To try the change, finish an Orrery run, select **Edit and
compare**, then **Browse all → Orrery II** under **Playable games**. Try the new rule before starting the second run.
Select **Compare with Orrery** when it finishes.

For a ring board, set `spec.boardLayout = "rings"`. Rows count from the outer
ring inward (1–5 rings). Each row has the same number of sockets (4–16).
Column zero is at twelve o'clock, then columns increase clockwise. Cell IDs
start at zero and use `ring * spec.cols + column`. Set `spec.actionLayout = "cells"`
when each action selects a cell by that ID before the move.

Return the board **after** the move. If one ring turned, include
`state.rotation = {ring: 0, steps: 1}` for a one-step clockwise turn of the outer
ring. Use a zero-based ring and a nonzero integer step count smaller than a full
turn in either direction. Negative steps turn anticlockwise. Omit the hint on
moves without rotation. On a win, `state.winningCells` can list unique cell IDs
in the final position.

Replay frames expose `board_layout`, `action_layout`, `rotation` and `winning`
when applicable. Studio ignores invalid hints. These fields are for display
only and do not add model inputs.

## Read the mastery curve

**Results → Mastery curve** shows how a game changes as the model trains.
Select a point for its model size, game count and score. Choose **All checkpoints**
for the full table. Horizontal distance follows cumulative self-play games on a
logarithmic scale, so each doubling takes the same space. The dashed vertical
guides mark the last checkpoint before a model size change.

Each point uses the final evaluation’s game count, simulations per move, seed,
opening schedule, move limit, cutoff and reference. The last point uses the
same games as the score and replays above it. **Standard** sampling draws from
clean search visits for the first K decisions, then plays a most visited move.
Studio fixes K before measuring any model. It takes 12% of the median number
of decisions in the completed games from the six seeded rules checks, rounded
to the nearest whole decision. The minimum is one, with zero for games that
typically end in one decision. Without a completed check Studio uses one.
K cannot exceed six, the checkpoint’s temperature cutoff for built-in games,
or a custom game’s declared opening for designed games. A limit of zero
disables sampling. This leaves training exploration unchanged.

For example, the tic-tac-toe checks have a median of 8.5 moves, so only the
first move is sampled. The ceiling keeps long random games such as chess from
producing dozens of sampled moves. A move counts as one decision across both
players, including when a turn takes several decisions. Select **Sampled
opening** in Results to see the count and how Studio chose it. Historical
reports retain the opening they used.

New full curricula keep the probe’s starting tier. Studio retains the first
available search reference snapshot at about one estimated replay buffer of
self-play games and again at each doubling of that count. It measures every tier
endpoint, then fills the widest gaps on the log scale with up to as many extra
checkpoints as there are trained tiers. A three-tier run can therefore measure
up to six checkpoints. The axis shows actual counts at the saved weights.

Older reports with complete timing logs count games in completed learner
iterations. **All checkpoints** notes any extra games collected between updates.
If Studio cannot recover consistent game counts, the axis uses training updates
and the curve is available only within that run.

**Compare with → All classic games** overlays the available Nano–XL curves.
Choose **This run only** or another local curriculum for a closer look. Circles
mark the current run and diamonds mark other runs. Hover or focus a game in
the legend to follow its curve in a crowded plot. All indices use the current
run’s reference. Check the evaluation settings and the
overlap in game counts before interpreting a gap. Equal game counts can represent
different numbers of moves, updates and hours of training.

The index can fall as search concentrates on fewer moves. Check decision volume,
tension and entropy to investigate. **Distinct sequences** counts the different
complete lists of action IDs. **Top sequence** gives the share of games with the
most frequent list. To measure playing strength, look at results against other
checkpoints or a fixed opponent.

### Optional opening diagnostic

The **Adaptive** diagnostic is available from the command line. It measures
sensitivity to opening choices at tier endpoints. Existing adaptive samples stay
in the run data. Studio displays the published series throughout Results.

The adaptive rule (version 1) uses the median number of real turns in the
final standard evaluation to set one schedule for all tiers.

- Allow up to 12% of that length in sampling opportunities, rounded to the
  nearest whole number with a minimum of one. Stop at half that length,
  rounded up. At most one decision per real turn can use the allowance.
- Keep the most visited move. Consider alternatives with at least two visits
  and at least a tenth as many visits as the leader. A move whose search
  value is at or below −0.85 is excluded if the leader avoids that loss.
  When the leader reaches +0.85, alternatives must also reach +0.85.
- If the leader stands alone, play it and carry the allowance forward.
  Otherwise sample proportionally to the contenders’ visits. This spends
  one opportunity even if the leader is selected. Unused opportunities expire.

These are heuristics. The check cannot discover moves the search never visited
or estimate how often people choose them. The adaptive sample is reported
separately, with aggregate measures only. Preview, the two-hour benchmark and
single-model re-evaluations keep their original evaluation budgets.

For a completed local curriculum with its original checkpoints and games,
run `python -m selfplay.studio.mastery PATH_TO_STUDIO_RUN` to add missing
standard tier scores. Then run
`python -m selfplay.studio.mastery PATH_TO_STUDIO_RUN --openings` to add
the adaptive check. The directory contains `status.json` and `curriculum/`.
These steps preserve the original summary, weights and replays.

## Compare games

For the original experiment, read Robert Hogan’s
[Creative invention with AI](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj).
For the formula and a worked example, see [how scoring works](bushnell_metrics_calculation.md).

**Results → Classic games** compares the current result with Tic-tac-toe,
Four in a Row, Checkers, Othello and Go 9×9. Choose **Bushnell index** to
rank the scores, **Stakes vs tension** to plot mean stakes per turn against
tension, or **Volume vs tension** to see the raw Bushnell axes.

A **Nano–XL** result uses the full six-tier curriculum, seed 7, Standard
openings and 500 games per point at 384 simulations per move. Studio uses
the bundled measurements in `classic-games.json` first, then matching local
results. **Aug 2026** marks older samples with unverified training budgets.
Those samples include decision volume and tension only. Dashes indicate
missing measurements. **Compare games** keeps the original August table
available alongside local and paired comparisons.

The five bundled December 2026 curves include all six tier endpoints and
six intermediate checkpoints per game. The 60 measurements cover 30,000 games
at the recorded training game counts. **Go 9×9 XL scores 1.000** on the
default scale. Studio uses that checkpoint's decision volume and tension
as the reference for every game and every tier. Earlier Go scores can
exceed 1. The index describes self-play and does not measure playing strength.

The revised Checkers run used automatic draws for threefold repetition and
80 quiet king turns without progress. Of 500 final games, 164 ended in a win,
325 drew by repetition and 11 drew under the no-progress rule. None reached
the 512-move limit. In the earlier version, 254 reached the 175-move limit.
Games that reach a limit are counted separately from draws.

In Four in a Row, 482 of 500 final games followed one move sequence. Replaying
all the opening draws confirmed that the selected moves received 379, 376 and
382 of the 383 visits at the first three decisions along that line. Extending
the opening to six moves left 451 repeats. Adaptive produced 128 repeats but
lowered the score by 20.5% and usually sampled as late as move 18. The bundled
curves keep Standard so that comparisons use the same protocol at every tier.

On the frozen Four in a Row XL model, all 96 three-move openings with positive
visits were followed to the end using the same search. The dominant line had
96.89% probability. Weighting all 96 by their probabilities gave a Bushnell
index of 0.08896, close to the observed 0.08900. In 500 Adaptive games, the
first six moves were identical every time. The 58 complete lines came from
later decisions. Adaptive therefore measures sensitivity to other continuations
and can change the shape of the mastery curve.

The model size, search simulations per move and seed appear just below the index.
Select that line for the precise score and training totals. **Decisive from start**
counts games where the absolute value of the most visited move stayed at or above
the cutoff from the first turn. This measures the model’s confidence. It cannot
establish that a game is solved. Each such game contributes zero to both axes.

For a low index, compare **Effective length** with the actual length. Select
**Explore the cutoff** and raise it to see how the same games score with more
turns counted. Even at 1.00, exact values of +1 and −1 still qualify. Select the help
icon beside **Bushnell index** to compare the two scaled measures. The smaller one weighs more
in the result. Win rates and the number of distinct lines do not enter the
formula. Every recorded game counts once, including repeats.

Open **Compare** from a finished run or the example replay. Switch between the
Bushnell index, decision volume and tension. **My runs** lists finished local
runs with measurements. Select a title to open its report. Scores in this view
are recalculated on the current run's reference axes. This leaves the original
files untouched. When the current run has no valid reference, the two raw
measurements are still available.

Choose **Two runs** to put two designs or two versions of the same game
side by side. Pick the other run by name, plan and date. **Game dynamics**
starts with decision volume, tension, effective turns and the Bushnell
index. **Ratio** shows all four on one scale. **Change** shows differences
in their original units and remains available when a ratio is undefined.

Expand **How long do choices matter?** and drag the marker, hover over the
plot or use the arrow keys. At turn 12, for example, each percentage counts
games that reached at least 12 **Effective turns**. The count stops at the last
turn when the best move’s absolute value was below the decisive cutoff. A game
judged decisive from its first move contributes zero. Switch to **Turns played**
to count the whole game. If the two cutoffs differ or one is missing, Studio
offers only the full game length.

### Replay a game under both rules

To see what a single edit changed, choose two completed custom games with
different rules and expand **Replay a game under both rules**. Pick a game
from either run. The two boards usually start at the end of their shared
sequence. If you chose **Edit and compare** while inspecting a move, this
tab remembers the game and move across training and reloads. Expand the
replay to return to that position under both rules.
Press play to watch both or drag the slider to inspect a move. If one game
ends, a different player takes the turn or a move becomes illegal, the
replay stops there. **Play on** lets you try replies on the other board
when that game is still open. **Back to comparison** keeps your place.

For example, the same nine placements can complete one spoke in Orrery
and leave 27 legal replies in Orrery II. This replay holds the chosen moves
fixed. It can show that a win disappears. How a trained player adapts to
the new rule is a separate question for the next self-play run.

Studio checks the original moves, positions, player order and outcome against
the game record, then matches action IDs across compatible boards. When both
sets of rules declare cell actions, each ID names the same starting square
or socket. Otherwise a warning explains that the same number can mean
different moves. The saved rules run locally in the same isolated process
as **Try the rules**. The comparison and any moves you try leave both scores
untouched and use no account or model.

### Share the comparison

**Copy local link** reopens the two selected runs in this Studio library.
If the shared replay is open, it also remembers which game supplied the
moves and where you paused. Expand the replay to run the rules locally.
**Save comparison** downloads one interactive HTML file. It includes this
run’s recorded games and the other run’s title, settings, summary and turn
counts. When both runs have mastery curves, the file also includes the other
run’s checkpoint measurements. Close the comparison to see the replay at
the move you selected. Use **Compare** to bring it back.

Leave **Replay a game under both rules** open when you save to include that
line. Studio rechecks both rules locally and confirms that every shared
position matches the one you inspected. The file opens at your chosen move.
The recipient can replay both boards and drag the slider without installing
Studio. **Play on** and the game selector need the original app. Close the
shared replay before saving to omit the paired boards. Either way, local run
IDs, timestamps, rules and the other run’s full game log stay on your machine.

**Seat outcomes** breaks down **First seat wins**, **Second seat wins** and
**Draws**. Each model plays itself. These figures can help diagnose a
starting advantage. With up to 500 games per run, each dot represents one game,
grouped by outcome. Longer tests use bars. The table also gives the
training budget, seeds, search simulations and effective turns. A game
that reached the move limit counts as a draw. The comparison API includes
`outcomes` when the rates give exact game counts. Rounded or missing rates
can leave that field null. **Include historical games** adds five older
results to the same chart. An ordinary offline export includes the run
you export, the five historical points and the bundled classic measurements.
Other local runs stay private unless you explicitly add a companion.

**Historical games** uses August 2026 self-play for five established games,
each with 500 evaluations. The Chess experiment did not converge, so it is
excluded. Studio scores the historical measurements on the selected run's
scale. The August Go sample differs from the December Go 9×9 XL reference.
The source table recorded volume to three decimal places and
tension to four. Go tension uses its full saved precision. Source filenames
and numbers are in `human-games.json` in the Studio package.

Use these points for context. Training time and search budgets in the historical
table are unknown. Stronger players can explore a different mix of moves, even
with the same rules. For a design experiment, hold the budget and search
settings fixed, repeat across seeds and inspect the games behind the means.

## Change a rule and test it

1. Open a finished custom game and select **Edit and compare**. You can also
   open **Design** and edit a copy. To use a revision saved elsewhere, drop
   the Markdown file into the open editor. Studio keeps the original run intact
   and carries over its training plan and seed. Local device preferences still
   apply. A design with embedded code uses that code during play. To change
   rules in words, choose **Edit written rules** and review the new implementation.
2. Keep **Compare with** checked to pair the results. For a draft with
   working rules, select **Replay game … to move …** or **Retest your
   variation**. For new prose, Studio selects the playtest option when
   you bring moves into the draft. Approve the build and Studio replays
   them on the new board before training. Each trial starts from the
   initial position and applies the same action IDs. If a move has become
   illegal, you can start over. Start training when ready.
3. Choose **Compare** to open both results. **How long do choices matter?**
   shows the effect across games. Check the settings below the plot before
   interpreting a change. **Save comparison** preserves both summaries and
   the current game's replays. **Edit again** makes a new copy and pairs it
   with the version you just tested.

Comparing two runs and choosing the index reference are independent. In the
CLI, use `--compare-with` with the ID of an earlier result in the same library.

```sh
selfplay design examples/orrery-ii-offline.md --root runs --compare-with "$RUN_ID" --device gpu
```

In the API, use `compare_with` in the JSON body or as a query parameter for
`POST /markdown`. This sets the default comparison in Studio. Pick the budget,
seed, devices and reference separately for programmatic submissions. The new
run trains its own model from scratch. The link stays in local run details.
A comparison row includes `same_model: true` for a direct re-evaluation in
either direction.

## Check the model behind a score

Open **All Bushnell metrics** and look under **Model check**. During evaluation
Studio counts how many different sets of move scores and position values it
finds in up to 512 distinct network inputs. It reuses predictions from search.
This adds no searches and changes no moves. The counts are in
`metrics.prediction_check` in a completed run. Open **Runs** and search for
`provisional` to find flagged scores. The brief history API includes the
same counts in `prediction_check` alongside the index. In **Compare → My runs**,
each flagged result is marked **Provisional**, including runs you haven’t
opened yet.

Across at least 64 distinct inputs, Studio flags identical initial move scores,
identical position values or **nearly constant position values**. It compares
the highest and lowest raw values before tree search. A gap of at most
0.000001 qualifies, even if several values differ in their last digits.
The sample covers positions the search explored, including alternatives it didn’t play.

The exact counts in `policies` and `values` keep their original meaning. For
multiple distinct values with a gap in `(0, 0.000001]`, new checks also include
the gap as `prediction_check.value_span`. This is an absolute threshold
(`VALUE_SPAN_LIMIT`). It applies only to position values. Older checks
contain counts alone, so Studio cannot infer the gap for those runs.

Legal moves and search results can still differ. Treat a flagged score as
provisional. Train with another seed and compare results. Re-evaluating the
same checkpoint only tests the effect of evaluation settings. Seeing variation
also cannot establish that the model has learned good strategy.

If Studio has the playable rules, choose **Model check → Set up fresh
training** from a flagged result. This opens a draft with a different
seed and a link back to the original result. Review the budget before
starting. The draft uses the saved rules without a new account request.
You can change the suggested seed in run settings. A new training seed
also changes the evaluation draws and can change the initial estimate of
game length that Studio uses to size the replay buffer.

During staged training, Studio can also check predictions while the
learner plays an earlier version of itself. On a batched comparison,
**Run progress** flags the same patterns at the latest check for the
current model size. **Run details** identifies the first observed warning,
which can come later than the change in the model. The two numbers in each
comparison are points per game against earlier versions of the player,
with the more recent opponent first. Studio samples the learner during
that first match.
In full Studio curricula, a constant position value or a range of at most
0.000001 over at least 64 distinct search inputs resets the plateau streak.
Four consecutive such checks on one tier pause training for review, including
during warm-up or at the last tier. A varied sample starts a fresh streak.
Flat values can be legitimate in some games, so a pause alone cannot establish
that the model failed or learned perfect play. Studio checks the final model
separately. Stages without comparison games have no interim sample.

New full Studio curricula use `value_guard: 3`. After a promotion, new
residual blocks reach full strength on a cosine schedule. A resumed checkpoint
keeps its original schedule. A version 2 curriculum also keeps its earlier
training objective and replay settings. Preview and timed runs are unchanged.

**Replay diversity.** Capacity limits storage. It does not guarantee that the
learner has enough different games to sample. Previously the learner could
begin with a single batch of positions and spend nearly all the available
draws before another game finished. The learner now keeps a rolling reserve
based on the tier's games per iteration and the estimated game length.
It waits for more self-play whenever spending another batch would dip into
that reserve. Each game keeps its existing sampling budget and outcome weight.

For a tier with G games per iteration, capacity C, replay window W, P passes
and batch size B, the reserve counts up to
`D = max(B, ceil(C × P / (W × G)))` draws per eligible game.
The learner can spend the sum of these capped counts above G × D in whole
batches. A game with twice the expected length cannot fill two places.
The target game count is reduced when necessary to allow room for an incoming
game and whole-game eviction. The reserve controls readiness only. A sampled
batch can contain fewer games than the pool, and identical outcomes remain
valid. **Run details** shows games and positions still in the buffer, plus
the minimum and average number of distinct games actually sampled per batch
during the last learner iteration.

**Value head.** In each Torch batch Studio checks the strongest signal on
each board before each of the two value ReLUs. Each layer incurs a squared
shortfall below `0.1 × max(abs(normalization scale), 0.1)`. The two losses
are summed per board and averaged across the batch. Version 2 checked only
the batch average of the first layer's peaks. The extra gradient can reach
a closed layer even when the usual prediction loss cannot. The optimizer
clips the combined gradient. Search and inference use the same network as
before, and the guard makes no assumptions about game outcomes.

Training logs record both layers' active fractions and peaks, the extra loss,
the maximum gradient norm before clipping, and the fraction of outputs above
0.99 in absolute value. A completely inactive layer over an iteration with
at least 64 samples resets the plateau streak. The first such iteration per
tier is recorded in `value_repairs`. Version 1 entries show the earlier direct
bias adjustment. Versions 2 and 3 use only optimizer updates.

For an older run you trained locally, check the first 512 distinct inputs
encountered while replaying up to 8,192 recorded moves on CPU. In a checkout
with the Studio environment activated, use

```sh
python -m selfplay.studio.inspect_predictions "runs/.studio/$RUN_ID" --save
```

Omit `--save` for a read-only check. Saving writes `prediction-check.json`
alongside the original report. Studio verifies that the check matches that
report and includes the counts when you share a comparison. The original
scores, games and checkpoint stay unchanged. These checks cover recorded
positions and can differ from a sample taken during search.

## Test a saved model

Open a completed local run with its final checkpoint and select **Evaluate again**.
Choose how many games to play, how many search simulations to use per move, the
evaluation seed and the search device. The new run has its own replays, metrics
and copy of the model. Studio skips training and makes no ChatGPT request.
The evaluation uses the original rules, move limit and reference. **Sampled
opening moves** starts at the saved value. Select **Use standard** to apply
the current rule, enter zero for no sampling, or enter a fixed count up to the
move limit. The equivalent options are `--opening-moves` in `selfplay retest`
and `opening_moves` in the retest API. **Original settings** restores the
saved value. Different openings can affect both the score and game variety.

Open **Compare** in the new report to see it alongside its source. In **Two runs**,
choose **Copy the other run’s evaluation settings** to bring over the game count,
simulations, sampled opening moves and seed. Review them before starting. This can help separate the
effects of changing the model from changing the search budget. Open
**Evaluation → Open source run** to revisit the training curve.

For a new training run, set **Random seed** in **Run settings**, pass `--seed` to
`selfplay design`, or include `seed` in the launch request. The default is 7.
A seed can be any integer from 0 to 2,147,483,647. Repeating the seed alone
cannot reproduce a timed training run exactly. Device arithmetic, the order in
which workers finish and the time when checkpoints are saved can all vary.

Each evaluation game starts its own random stream. The first uses the evaluation
seed, the second uses that seed plus 193, and each later one adds another 193.
Changing 7 to 200 shifts the series by one game, reusing 499 seeds for two sets of
500. Use 7 and 19 for two disjoint series. A shared seed pairs random draws
across evaluations. Different visit counts can still lead to different moves.
Every game contributes to the score, including repeated lines.

The CLI accepts the `id` in a completed Studio report. For example, with
`RUN_ID` set to that value, the following command writes a second JSON report.

```sh
selfplay retest "$RUN_ID" --root runs --games 500 --simulations 384 --seed 19 --device gpu > second.json
```

Omitting the count, simulation budget or seed inherits that setting from the
selected evaluation. The search device defaults to `auto`. The report records
the source ID in `retest_of`, the original training seed in `training_seed` and
the evaluation seed in `seed`. Training totals still describe the saved model.
A standalone HTML report omits the local IDs.

## HTTP API

All requests go to the server on this machine. Send `X-Selfplay: studio` on POST.
Check the [OpenAPI schema](http://127.0.0.1:8873/openapi.json) for the full input shapes.

Select **API** in Studio to copy a Python or cURL example. The example uses the
address of the open Studio window. If you have an evaluation game selected, you
can save a request for the report at that exact move. **Save .py** downloads a
Python 3.10+ script that only uses the standard library. The file and built-in
examples start a GPU preview, print a live link to standard error and return
metrics on standard output. They cannot authorize account usage. The file
example accepts playable Markdown or a previously implemented design.

To script another playtest, open a completed training run, choose **API**
and select **Compare a new file**. Save the Python script beside your
revised playable Markdown. Run it on the machine with that Studio library.

```sh
python3 studio-compare.py revision.md > metrics.json
```

The script starts a fresh model on the GPU. It uses the original training
plan, time and size limits, evaluation count, seed and scoring reference.
The model size and number of simulations reached can vary. Choose a
preview to keep the test short. **No time cap** means the complete
curriculum. The terminal prints the live link at launch and a comparison
link on completion. If the [model check](#check-the-model-behind-a-score)
flags a sample, the Python examples print a provisional score warning to
standard error. Only the metrics go to `metrics.json`. This option
requires a saved training run with a known budget and a usable reference.
A retest of saved weights has no new training budget to copy.

Try the [included client](../examples/studio-file.py) in a second terminal
while Studio is open. It connects to port 8873 by default. If you launched
Studio with `--port 8875`, pass `--port 8875` to the client too.

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```

Or send a request from a POSIX shell and inspect the response immediately.

```sh
selfplay example > design.md
base=http://127.0.0.1:8873/api/studio
curl -fsS "$base/system"
curl -fsS "$base/markdown?device=gpu&profile=preview" \
  -H 'X-Selfplay: studio' -H 'Content-Type: text/markdown' --data-binary @design.md
```

For repeated offline previews, add `&warm_next=true` to the query string or
send `"warm_next": true` in the JSON body. This opts in for the minute
following that preview. The system response's `warm_previews` value gives
the default. An explicit `false` prevents a new worker from being prepared
after this job.

The server returns HTTP 202 and a job `id`. Use the same ID in the browser fragment
`http://127.0.0.1:8873/#RUN_ID` or in a request path. A busy root returns 409. To
submit JSON instead, use

```sh
curl -fsS "$base" -H 'X-Selfplay: studio' -H 'Content-Type: application/json' \
  -d '{"markdown":"# Four in a Row\n\n<!-- selfplay: connect4 -->","device":"gpu","profile":"preview"}'
```

| Method and path relative to `/api/studio` | Response |
| --- | --- |
| `GET /system` | Studio version, devices, examples, available profiles, tiers, playtest capability and connection state |
| `GET /storage` | Disk space in MiB on the run volume, the 512 MiB training margin and temporary checkpoint examples for staged plans. No paths or files are returned. |
| `POST /devices/check` | Tests one local update and predictions using e.g. `{"device":"gpu","search_device":"same"}`. Returns the devices and inference engine, or 409 while a run is active. |
| `POST /inspect` | Local rules review, method, title and hash for `{"markdown":"…"}`, without sending the design to OpenAI |
| `GET /pieces` | JSON Schema for one [piece definition](#define-a-piece-once) |
| `POST /pieces/try` | Compute targets from `piece`, a nested `board` and the row-major `source`. Applies the movement helper before game-specific constraints. |
| `POST /validate` | Send `{"markdown":"…"}` for a playable custom draft. Returns the digest, dimensions, piece types, stack levels, six-game sample and [opening search](#when-two-choices-make-one-turn). No training, sign-in or saved run. |
| `POST /try` | [Try the rules](#try-the-rules-before-training) with `{"markdown":"…","moves":[11,3]}`. Add `"scan":true` to check every immediate reply. Uses local rules and creates no run. |
| `POST /review` | Local questions for `{"markdown":"…"}`. Add `"use_chatgpt":true` with owner proof for one separate plan review of new prose. No job is created. |
| `GET /prompt` | Starter prompt for a coding agent, ready to ask for a new game idea. Generated locally. |
| `POST /prompt` | Coding agent prompt including the current `{"markdown":"…"}` draft. Generated locally. |
| `POST /markdown` or `POST` to the base | New run from a file plus query options, or JSON |
| `GET ?brief=true` | Run history, newest first |
| `GET /{id}` | Stage, compute, loss history, model sizes, samples, report, available artifacts and resume state |
| `GET /{id}/replay/{sample}` | One-based training or evaluation sample, including partial live games |
| `GET /{id}/metrics` | Final JSON, or 409 while unavailable |
| `GET /{id}/comparison` | Selected run, reference, historical points and completed local runs on that scale. Use `demo` for the bundled replay. |
| `GET /{id}/games` | Per-game points for the results plot |
| `GET /{id}/turns` | Counts by exact length in `played` and `effective` arrays. Entry `n` counts games of length `n`, including zero effective turns. Returns 409 when complete counts are unavailable. |
| `GET /{id}/lines` | All final games in order. Each move contains `[action_id, label, player]` with players numbered from 0 and up to 80 characters per label. Limits are 64 MiB of records, 64,000 positions across distinct move lists and 128,000 positions including repeats. |
| `GET /{id}/openings` | Up to 128 sampled first searches during training for Four in a Row, Tic-tac-toe and custom games with one action per cell. Each includes the one-based replay `sample`, model tier, action ID, visit counts and layout. The global `game` is null when the actor cannot know it. Read `replay/{sample}` for the recorded moves. |
| `GET /{id}/cutoffs` | Sensitivity of the result to the decisive cutoff, from 0.50 to 1.00 in steps of 0.01. Each row gives `cutoff`, `decisive`, `turns`, `volume`, `tension` and `index` using the displayed score's reference. Studio streams up to 96 MiB of records, with a 64 MiB limit per game. |
| `GET /{id}/games/{number}` | One-based evaluation replay and search details |
| `POST /{id}/games/{number}/compare/{other}` | [Replay a game under both rules](#replay-a-game-under-both-rules). Send `{}` for a one-based game. Returns paired positions in `pairs` starting with the opening, shared `actions`, a `fingerprint` of the shared line, original move count `recorded` and `mapping` (`cells` or `numbers`). `stop` is `null` after all actions, or `ended`, `player` or `illegal` at the first difference that blocks a move. |
| `POST /{id}/train` | Train a checked build in `ready` state. Send `{}` to keep its budget or choose a new `profile`. Returns 202 under the same run ID. A changed implementation or a busy worker returns 409. |
| `POST /{id}/try` | Try the verified rules of a ready or completed custom game. Send `{"moves":[31,9]}` with optional `"scan":true`. Returns the same position fields as `POST /try`. |
| `POST /{id}/games/{number}/try` | [Play an alternative](#trying-a-move-with-the-final-model). Send `{"move":0,"moves":[],"agent":true}` for the first move by the final model. `move` counts prior decisions in the recording. `moves` is the new sequence of action IDs after that point. Omit `agent` to play both sides. Add `"scan":true` with `agent` off for the [local reply check](#try-the-rules-before-training). |
| `GET /{id}/report.html?game=3&move=7` | Download the offline interactive report. Both parameters are optional. Games start at 1 and move 0 is the initial board. Add `&compare=OTHER_RUN_ID` to include a second completed run's summary and turn counts and open on the comparison. |
| `POST /{id}/report.html?compare=OTHER_RUN_ID` | Save one shared replay in the comparison. Send `{"source":"other","number":3,"move":9,"fingerprint":"…"}` with the fingerprint returned by the rules comparison. Use `this` if the moves came from the selected run. The server verifies the positions again before export. The optional query parameters `game` and `move` still set the main evaluation replay. |
| `GET /{id}/{filename}` | Download a file named in `artifacts`, including `game.md` and the agent’s `cases.json` when available |
| `POST /{id}/retest` | [Test the saved model](#test-a-saved-model) as a new run. Send `{}` for the previous budget and seed or e.g. `{"evaluation_games":500,"simulations":384,"seed":19,"search_device":"gpu"}`. Returns HTTP 202 and the new job ID. |
| `POST /{id}/stop` or `POST /{id}/resume` | Stop or continue a run |

Ordinary stop requests are safe to repeat while a checkpoint is being saved.
Optionally pass `{"attempt": TIMESTAMP}` with the first available field in
this order, `resumed`, `train_started`, then `created`. A stale attempt returns 409. Only the server
that launched the worker can interrupt a pending stop immediately. When
`can_force_stop` is true, sending `"force": true` in the same JSON object can
discard work since the last checkpoint.

For a concrete local contradiction, submission returns HTTP 422 with
`detail.status = "needs_input"` and `detail.review.questions`. The CLI prints the
same status and review as JSON, then exits with code 2. A later question from
implementation appears in `GET /{id}` under `review.questions`, with the same status.
Each item includes a topic, question, any verified line references and possible answers.
Add the rulings to the Markdown before resubmitting. Only plan actions require the
owner proof. Other local processes can read and control runs. Use a trusted machine.

Use `device`, `search_device`, `profile`, `max_tier`, `max_minutes`, `evaluation_games` and
`reference_id` for options. For a prose request on your own account, connect in Studio
first. Send the private contents of `local.key` in the `X-Selfplay-User` header.
Opt in with `"use_chatgpt": true` in JSON or `?use_chatgpt=true` on a Markdown upload.
The API defaults to `build_mode=direct`. It authorizes one implementation and up to one
repair. For the [agent build](#how-studio-checks-a-new-engine), also include
`"build_mode": "agent"` in JSON or append `&build_mode=agent` on a Markdown upload.
This authorizes up to five plan requests. Follow `build_steps`, `requests` and
`build_limit` in `GET /{id}`. Duplicate JSON fields and repeated plan options are
rejected. Both routes accept
`expected_connection` from `chatgpt.active` in the paired `GET /system` response to prevent
an unintended switch of accounts. Never put the key in URLs or logs or send it to other
hosts. Use a paired browser or your own code on this computer. Stop requests can prevent
further calls. A request already sent to OpenAI may count toward your plan.

For an optional playtest, check `pause_after_build` in `GET /system`.
For an approved prose build add `"pause_after_build": true` to the JSON
request to `POST /api/studio`. This option is available only in the
JSON body. The request can also carry `"playtest_moves": [31,9,7,34,9,7,34,20,22]`,
up to 512 action IDs. These moves stay local. Once `GET /{id}` returns
`status: "ready"`, send `{"moves":[31,9]}` to `POST /{id}/try` to
inspect a position. Send the full saved sequence to replay it. Check
`can_train` and send `{}` to `POST /{id}/train` to use the verified
rules and the original budget. To change the budget when starting, send
`{"profile":"extended","max_minutes":30}`, `{"profile":"curriculum"}` or
`{"profile":"preview"}`. Selecting a profile resets the evaluation count and
tier cap to the profile defaults. The game, seed, devices and run ID stay
the same. Trying the rules and starting training use no further ChatGPT requests.

## Train longer after a preview

Open a completed preview and choose **Train longer** above **Results**.
Select 15 minutes, 30 minutes, one hour, two hours or the full curriculum.
Check the device and confirm the start. Timed runs allow extra time for
500 evaluation games. The full curriculum can take hours or days.

Studio trains a fresh model on the saved rules using the same training seed.
The preview stays in the library for comparison. **Evaluate again** plays
new games with the existing model and skips training. **Resume** continues
an interrupted staged run from its checkpoint.

## What the plans measure

| Profile | Self-play | Final evaluation by default |
| --- | --- | --- |
| `preview` | 120 games, 12 simulations per move, 80 updates on a small network | 32 games, 24 simulations per move |
| `extended` | Two hours in ten-minute chunks. By default, Studio picks up to three sizes after testing the game. | 500 games at the last tier's search budget |
| `curriculum` | Probe, start no higher than Medium, scale through XLarge until the final plateau | 500 games at the last tier's search budget |

In **Training → Curriculum**, choose **Replay** next to a scale to play a training
sample from that network. Studio uses the first complete recording when available.
Pausing or selecting a recording keeps that move on screen when the final results
arrive. **Follow live** resumes automatic selection on a running experiment. New training
samples include the network tier, chunk, policy iteration and game seed. Select
the visit count to inspect those details. Replay numbers identify recordings.
Several games can run concurrently and finish in a different order.

The loss chart marks model changes with color and a dashed line. On a
complete recording with reliable timing, choose **Time** to see elapsed time
since the first loss reading, including pauses. **Steps** uses optimizer
updates. A larger network can take much longer per step. Short or resumed runs
and recordings with gaps in the clock use the step axis.

Select a model size to jump to its first reading. Select **Zoom Medium** or
another size to inspect that stage on its own. The mean view fits the visible
readings. Turn on **Range** to show the lowest and highest losses with the
same vertical scale across stages. The thin line on the strip follows the
current reading. Choose **All sizes** to see that point in the full run.

Select **Model sizes** below the loss chart to explore the learner at the
selected update. An orange line marks each size this run reached. Use the
arrow keys or select another size to compare the architecture and search
budget. Tap the stack to bring the blocks together or separate them. The
diagram shows the network’s shape. Each plate represents one residual
block and each dot on top represents four channels. The size selector only
changes the diagram. Set a training limit in **Settings → Maximum tier**.

![Inside the learner after Studio grew from Small to Medium](images/studio-growth.png)

The detail response and interactive report include a `growth` array for
compatible staged recordings. Each row gives the `tier`, `blocks`,
`channels`, `simulations` per move and the number of trainable `parameters`
for the game. A null count means that an older design lacks the necessary
dimensions. Use `scales` for the sizes actually reached and their
`after_step` boundaries. A run can finish below its configured maximum.

On long runs, the line averages iteration losses, weighted by the number of optimizer updates.
The band spans the lowest and highest recorded iteration loss in each
interval. Averages stop at each scale change. Hover, drag or press the arrow
keys to inspect an interval. **Latest** shows the last iteration.
Short previews and runs missing the full log use the recorded points.
The detailed status response includes `loss_curve` when the log is complete.
Each entry contains the first and last optimizer steps (inclusive), mean,
minimum and maximum. When the elapsed axis is available, `loss_elapsed`
holds the corresponding interval end times in seconds relative to the first
recorded bin. The original `losses` and `loss_steps` arrays are unchanged.

Select a piece to jump to the move that placed or changed it. The waveform and
its value readout use Player 1’s perspective. Toggle **Visits** over a replay to see
the visit shares of the five most visited actions
and the move played. All root visits contribute to the denominator. Those percentages
can sum to less than 100%. Each represents a share of search effort.
A dense grid uses small rings on the board and lists the shares by coordinate below it.
If 3D rendering is unavailable, the flat board still supports visit shares and finishes.
For action IDs that have no direct board coordinates, Studio displays the choices by ID.
For a custom design, [declare the cell mapping and name any extra moves](#try-the-rules-before-training).
Select the visit count for action values.
A custom game can include `winningCells` on a winning state. Use an array of unique
row-major cell indices starting at zero. Studio marks those cells individually,
so a win can involve both players' pieces or a shape such as a square. The viewer
ignores invalid annotations. The training input remains unchanged.

Select a percentage on the board to see the position **before** the move.
The rows show visits and the search estimate for each choice. Hover or focus
a row to locate the choice on the diagram. An unlisted played move keeps its
actual count even when its estimate was not recorded.

Select **All moves** to see every legal reply when the saved evaluation
contains the complete list. Drag across the diagram or use the arrow keys
on the list to inspect each move. Larger dots indicate more visits. An
empty circle records zero visits, so it has no search estimate. Return to
**Top moves** for the short list. Studio includes the complete list for
positions with up to 64 legal moves, within an offline report limit of
524,288 choices. Live training recordings and older reports use the short
list. Missing counts remain unknown.

**Opening draw** explains why a move with fewer visits can still be played.
Each slice covers that move’s share of the visits. Orange marks the move
played. The arrow shows the draw reconstructed from the evaluation seed.
**Draw again** samples an example from those same visits in green. **Reset**
returns to the original draw. Neither action runs the model or changes a
saved game. After the opening, the move with the most visits is played.
The smallest action ID breaks a tie.

Studio shows the strip for a completed evaluation with at least two visited
moves, a recorded game seed and complete counts for the sampled opening.
It verifies the choices against the game record first. The replay API and
offline reports include `opening_draw` for reconstructed draws and
`leader_tie` for verified ties after the opening.

**Predict the search**
offers up to five other positions from the replay that have a unique leader
and at least two visited choices. Pick on the board or use the buttons. The
question is which move got the most visits. The actual choice can differ.

Set playback speed to **Auto** to spend more time on swings in value,
surprising choices and close calls. With **Visits** on, Auto also shows
the leading choices on the board just before a close call. The top move
must have at least 10% of all visits and the runner-up at least 60% of the
leader's count. The move number stays on the current position. Press Space
to hold it, then use the right arrow to reveal the move. Select a percentage
to reveal it and inspect that search. Numbered speeds step at a steady pace.

Use the speaker button or **M** to turn on move sounds. You can hear where
a piece lands and when a rotating ring settles. Sounds start muted each time
you open Studio.

Press **H** or select **Highlights** beside the move number. Hover or focus a
position to read its value. Choose it to jump to the largest change between
searches, the closest pair of leading choices by visit share, an unexpected
move or the end of the game. The largest change compares the searches
before two successive moves from Player 1’s perspective.

For grid and ring boards, **Export → Replay print** makes a 1,600 × 2,000 PNG.
It includes the visible title, position, move and search shares in the current
board finish. The remaining visits are grouped as Other. An offline report
offers the same option through **Print**. Save the file or copy the image in
browsers with clipboard access.

Select **Replay GIF** in the print preview to animate a recording locally
at 640 × 800. The animation uses the captured board, rotation and search
shares. You can pause it, then choose **Save GIF**. For games over 42 moves,
Studio includes up to 42 moves around the selected position and shows the
range before saving. For a live game, only the moves available when you
opened Export are included. Both formats show the design title and move
labels. Check those before sharing.

A diamond on a saved evaluation replay marks **Peak stakes**. Select it to
jump to the first decision of that turn. The stakes of a decision equal the Q
value of the most visited move minus the visit-weighted average Q across all
legal moves. The stakes of a turn add up its decisions. The marker appears when
the recording contains a distinct positive peak. It is independent of the value
curve and does not indicate a guaranteed win or mistake.

Both staged plans use the continuous AlphaZero learner. Actors finish each
game on one frozen policy while the learner updates. Both plans transfer weights
and replay between sizes and warm up new residual blocks.

In **Training → Against earlier versions**, choose a model size and a check.
The square on the loss curve marks the version being tested. The circle and
diamond mark its recent and older opponents. Check numbers restart at each
size. **Start** means the model at the start of that size. A step label marks
a snapshot saved between checks. **Match details** lists the exact iterations,
step counts, games, decisions and match records when available.

The curve uses recorded optimizer updates because an iteration can include
several updates. The marks track the steps or times of the versions as you
change the selected check. Older archives without a complete mapping can
still show scores. Inspect a loss interval to see the lowest and highest
loss below the curve. **Range** controls the shading.

Each score is points earned as a percentage of the available points. Wins earn
one, draws half and losses zero. A score of 50% is even. The opponents change
at each check, so the chart measures progress against earlier versions of the
same model. The number of completed checks and the current plateau streak are
separate. Both scores must be at most 60% to extend the streak. A higher score
against either opponent resets it.

The dashed line shows the run’s plateau threshold. Hollow circles and
diamonds mark individual scores at or below it. A shaded column with a green
underline marks a check that counted toward a plateau. Warm-up checks and
model-check resets stay unshaded even when both scores are low.

New full curricula start each model size with a check after **one replay
buffer of new play**. Studio uses that buffer as a unit of work. Its size
depends on the model tier and the game probe. Replay reuse, inherited games
and parallel workers do not add credit.

- The game target G is the tier's games per iteration times the number of
  iterations in its replay window. Each game counts once, including draws
  and games that reach the move limit.
- The decision target D is the replay capacity in positions. Count one decision
  when a move has at least two legal actions. Forced passes contribute none.
  Cap each game at `floor(2 × D / G)` decisions so unusually long games have
  limited influence.
- One buffer completes when `(games / G + decisions / D) / 2` reaches one.
  A higher share on either side offsets a lower share on the other. The
  learner finishes its batch and waits for distinct saved opponents.

For example, Small with an 8,192-position buffer has G = 384, D = 8,192 and
a cap of 42 decisions per game. With eight decisions per game the first
check takes about 559 games. With 20 it takes about 397 games.

**Preview** reuses the local engine check's random games to estimate the
starting size and replay capacity. When preview games are available, their
decision counts refine the estimate. Open the engine details to see each
tier. A new full curriculum uses its own game probe and selected tier limits.
**Run details** shows those estimates. For a mean of C credited decisions
per game, the estimate is `ceil(2 / (1/G + C/D))`. The estimate can change
as players learn. After 32 games in a window, the live countdown uses
observed self-play volume and elapsed learner time. It excludes the matches
and the final evaluations. A short preview cannot predict the number of
checks until learning stalls.

Each check plays 16 games against each of two earlier versions. The first
check uses the midpoint and start. Subsequent checks look back two and four
buffers when available, using shorter distances until enough versions exist.
These rolling comparisons share some training history.

Studio aims to spend at most 20% of combined learner and comparison time
on matches. After a completed pair it divides match time by training time
per buffer, takes the median of up to the last three such ratios on this tier,
then rounds `4 × median` up to a whole number between one and four buffers.
The four-buffer limit can leave the actual share above 20%. Studio saves
intermediate opponents even when it spaces out checks. The next interval
is fixed before collection starts. Pausing and resuming preserves the
interval, opponents and counts. Time alone never triggers a volume check.

At the starting size, three consecutive plateau results trigger growth or
finish a single-size run.

After each promotion, the larger model gets three warm-up checks. Studio
shows both scores for each one and starts counting toward a plateau at check
four. Three consecutive qualifying results are still required, so the earliest
next promotion or final stop is check six. Warm-up follows the same self-play
volume rule as later checks. Only completed pairs count, and resuming a tier
preserves the count. The two-hour benchmark and existing runs keep their
saved schedules. A time limit can end a run during warm-up.

The two-hour benchmark retains its timed schedule and iteration-based
opponents. Checks can start after 20 minutes at each size. It needs two
consecutive plateau results and trains to the time limit at the final size.
Preview stays at one size.

**Run details** lists the total number of games in flight for each tier. For
example, `64 (2 × 32)` means two search processes can each advance 32 games. The
learner still trains a single model. Wider boards and larger action sets reduce
the number of simultaneous games to limit memory use. Studio saves these choices
as `actor_widths` and `actor_processes` and keeps them on resume. Each game's
network stays fixed until its last move. The recorded training replays sample one
slot, so a replay number can differ from the count of completed training games.

For back-to-back tests, choose **Run settings → Preview → Prepare next
preview**. After each successful offline preview, Studio starts one fresh
local Python process and imports PyTorch. It uses some CPU time and holds
memory for up to 60 seconds. It receives no draft and runs no GPU work while
idle. Only a new preview using built-in, embedded or cached rules can claim
it. The first preview, ChatGPT requests, staged runs and retests start normally.
The switch applies to this tab. The default is off. To set the default for
the server, launch it with `SELFPLAY_WARM_PREVIEWS=1` in its environment.

On Apple silicon, the continuous search worker can overlap independent
games using different frozen policies. Set `SELFPLAY_OVERLAP=0` to run
those groups sequentially. In staged training, the Small and Medium
float32 board models on PyTorch 2.10.0 can group AdamW updates to reduce
dispatch overhead. Set `SELFPLAY_MPS_PACKED_ADAMW=off` for the standard
optimizer. Set these environment variables before launching Studio. See
the [timings and validation](studio-performance.md#which-improvements-matter).

The [March 30 comparison](research_log.md#2026-03-30---on-the-2-hour-connect-4-curriculum-benchmark-tier-normalized-lag-is-the-best-default-no-bot-controller)
used eight replay passes, 32 games per lag, two consecutive plateau checks and a
120-minute budget. `extended` uses that schedule and continues training at the top
tier through the budget. The production `curriculum` plan uses 16 replay passes,
16 games per opponent and three consecutive plateau confirmations. Hourly
checkpoint saves preserve progress through a longer check interval. A full
run can take many hours. Override
`--max-minutes` to bound the training phase. Allow time for the last checkpoint,
lag checks and separate final evaluation. Custom budgets are marked in the result.

The outcome chart includes games that reached the move limit in the draw total.
In promotion matches, a game cut short by the limit also earns half a point.
March's original promotion code gave it zero. This matters for designs that
can reach the cap. A Four in a Row board fills before the 60-move limit.
The replay value curve stays in Player 1's perspective. The volatility metric uses
the network value for the side to move at each turn, as in the research formula.
It can be large even when the same player stays ahead. It does not enter the index.

During evaluation each game has its own random seed. Opening decisions sample from
the raw visit distribution. After the opening, the agent picks the most visited
move. A frozen policy can reuse the same search statistics for an identical position,
then draw an action independently for each game. A move sequence can repeat. Every
game contributes to the averages, including repeats. Removing duplicates would
give rare sequences too much influence.

The Bushnell index describes the agent's self-play. It is sensitive to strength,
search settings and rule interpretation. Inspect game length, truncation rate, distinct
games and outcomes before comparing runs. Keep the profile, evaluation budget and
normalization fixed. Stored `summary.json` includes the raw metrics, normalized
coordinates, devices, seed, implementation hash, Python, NumPy, PyTorch and chosen reference. The default
reference uses December 2026 Go 9×9 XL decision volume (187.9669586320261)
and tension (4.480952981300232). The index is the harmonic mean of the two ratios, or
zero when either ratio is zero or negative. Choose a completed run as reference in the compute
menu or pass `--reference summary.json` to normalize against another game.

When opening a run that used the old August default, Studio recalculates the
displayed index and mastery curve from the raw means on the Go 9×9 XL scale.
The API and exported reports use the same scale. The original files keep
their recorded values. Explicit custom run references still apply.

Each job has a private directory under `ROOT/.studio/ID`. The original design,
generated or embedded rules, JSON configuration, checkpoints, samples, raw
`games.jsonl` and summary remain there. Each evaluation record includes positions
and search statistics. Long runs and large boards can use substantial disk space.
Keep the root in place for resuming. See [Bushnell metrics](bushnell.md) and
[automatic training](auto_training.md) for research context.

## Reproducing the checks from a checkout

If you installed a custom CUDA or ROCm build in an activated environment,
keep using that environment. Check the device first and run the benchmark
tools directly with its Python. For example, from the checkout root run

```sh
selfplay devices --device gpu
python tools/benchmark_actors.py --device gpu --tier Small --seconds 60 --widths 16 32 64
```

For the locked development environment, install dependencies once, then
run the checks without changing the environment.

```sh
uv sync --locked --extra dev
uv run --no-sync pytest -q
uv run --no-sync python tools/benchmark_studio.py --games 16 --steps 16 --repeat 3 --require-parity
uv run --no-sync python tools/benchmark_actors.py --device gpu --tier Small --seconds 60 --widths 16 32 64
SELFPLAY_NO_NATIVE=1 uv build --wheel
uv run --no-sync python tools/bundle_studio_release.py dist/selfplay-0.2.0-py3-none-any.whl
```

For an optional platform ZIP, download the matching **uv 0.13.15** wheel from
[PyPI](https://pypi.org/project/uv/0.13.15/#files) and add `--uv-wheel PATH` to the
packaging command. Choose `macosx_11_0_arm64`, `win_amd64`, the manylinux x86-64 wheel
or `manylinux_2_28_aarch64`. The packager checks the pinned SHA-256, includes the
executable, licenses and component list, and writes a separate `with-uv` ZIP.
The launcher checks the local executable before use. Verify the archive itself from
a trusted source. The bundled hashes detect file damage and do not authenticate a
publisher. Review third-party notices and platform signing before distribution.

Only run these three historical comparisons if your local Git history contains
revision `e689014`. A clean source export omits that history.

```sh
uv run --no-sync python tools/benchmark_studio_baseline.py --preview --repeat 3 --require-parity
uv run --no-sync python tools/benchmark_studio_e2e.py --repeat 3 --require-parity
uv run --no-sync python tools/benchmark_replay.py
```

See [timings, parity checks and benchmark methodology](studio-performance.md).
The fixed-work check compares one-at-a-time and batched inference on identical
seeded games, optimizer updates and evaluation budgets. The baseline tool extracts
the original code from revision `e689014` into a temporary directory, runs each
variant in a fresh process and reports both compute and process time. Omit
`--preview` for the smaller 16-game test. Both checks compare training target
hashes, actions, visits, loss and metrics. Different accelerators and floating-point
orders can change close search decisions. A throughput ratio alone cannot establish
strength. The end-to-end benchmark compares the former train and Bushnell commands
with one offline Markdown run, including process launches, checkpoint writes and
report generation.

For a separate wall-clock test, `python tools/benchmark_studio_strength.py
--device gpu --root runs --workers 4` runs the staged Four in a Row benchmark,
evaluates Bushnell games and then scores saved snapshots against the fixed depth-5
opponent. This takes at least two hours. Compare both the 120-minute normalized area
under the score curve and the 128-game final expected score in `strength.json`.
The benchmark includes controller time. Match the original comparison by scoring the last
eligible snapshot within the 120-minute wall budget. Each score holds until the next actual
checkpoint time. Repeated checkpoints keep the larger match, including the 128-game final.
The chart uses the step integral, including time spent deciding promotions. The
training run must finish its full time budget and have a measured bootstrap and
at least one updated checkpoint. Studio flags shorter runs and different checkpoint
schedules. W / D / L counts wins, draws and losses in the final match. The historical
curve ships in `strength-baseline.json`. In the original archive, `tools/benchmark_march.py`
reproduces it from the two March logs. Keep other GPU workloads idle.

After training, `--fast-reference` optionally speeds up the CPU comparison. It
caches identical positions per frozen checkpoint and uses the native depth-five
opponent if compiled. On a single Apple silicon CPU thread with PyTorch 2.10.0,
it also tests an optimized convolution using private TorchScript interfaces and
falls back to the original evaluator if its bitwise checks fail. Leave this option
off to reproduce the unmodified reference evaluator. Use `--evaluate RUN_PATH
--reuse-scores` to finish a partial comparison from saved benchmark snapshots.

The bundled board uses Three.js primitives, original procedural geometry and
locally served fonts. To rebuild the renderer dependency, run `npm ci` and
`npm run build` in `apps/studio-renderer`. The script rebuilds Three.js and copies the classic
dashboard’s MIT-licensed ApexCharts 4.7.0. Their licenses and the font licenses ship
beside the assets. The example replay is generated from a completed public example
by `tools/bundle_studio_example.py`. No account data or runtime downloads are needed
to render it.
