# Architecture

[Selfplay Studio](studio.md) runs locally on the same computer that trains the
neural network. The browser UI, HTTP API, and CLI all read and write the same
run directory (`runs/.studio/<id>` by default).

## How a Markdown file becomes metrics

1. **Resolve the rules ([design.py](../src/selfplay/studio/design.py)):**
   Detects whether a Markdown file names a built-in game, embeds `selfplay-js`
   code, matches a previously validated cache entry, or contains new English
   prose (which an explicitly approved ChatGPT call—or your own coding
   agent—turns into JavaScript).
2. **Sandbox & adapt ([rules.py](../src/selfplay/studio/rules.py)):**
   Runs custom JavaScript inside a memory- and time-limited QuickJS context
   exposed through the exact same `Game` interface as built-in Python games.
   Studio checks declared examples and plays seeded smoke games before training.
3. **Train ([worker.py](../src/selfplay/studio/worker.py)):**
   Runs either a fast preview or [continuous staged training](auto_training.md),
   writing live progress, sample replays, and resumable checkpoints to disk.
4. **Evaluate & score ([bushnell_metrics_calculation.md](bushnell_metrics_calculation.md)):**
   Plays evaluation games with the trained model, computes decision volume,
   tension, and the Bushnell index, and builds a seekable index linking every
   scatter-plot point to its full game replay.
5. **Serve ([api.py](../src/selfplay/studio/api.py) & [studio.js](../src/selfplay/dashboard/static/studio.js)):**
   Streams progress and replays to the browser over loopback HTTP. Because the
   worker runs independently, closing your browser tab never interrupts training.

## Design goals

- Support a reusable AlphaZero-style pipeline for any deterministic two-player,
  turn-based, zero-sum game with a fixed action space and state encoding.
- Keep game rules cleanly isolated from search, training, logging, and UI code.
- Make training legible through replays, visit shares, value curves, and clear
  diagnostics.
- Run locally on Apple Silicon, NVIDIA CUDA, AMD ROCm, or CPU with PyTorch.

## Core packages

| Package | Responsibility |
| --- | --- |
| [`core`](../src/selfplay/core/) | Abstract `Game` interface and trajectory types |
| [`games`](../src/selfplay/games/) | Built-in rules, state encoders, parsers, and renderers |
| [`search`](../src/selfplay/search/) | Monte Carlo tree search (PUCT) + optional native C/Metal accelerators |
| [`models`](../src/selfplay/models/) | Residual policy/value neural networks across tiers (`Nano` → `XXLarge`) |
| [`training`](../src/selfplay/training/) | Continuous self-play, replay buffer, optimizer, evaluation, and checkpoints |
| [`instrumentation`](../src/selfplay/instrumentation/) | JSONL metrics, event streams, TensorBoard logs, and search diagnostics |
| [`bushnell`](../src/selfplay/bushnell/) | Evaluation game generation and Bushnell complexity metrics |
| [`studio`](../src/selfplay/studio/) | Markdown parsing, rules review, QuickJS adapter, job worker, and HTTP API |
| [`cli`](../src/selfplay/cli/) | Command-line interface (`selfplay`) |

## Key interface decision

Every game owns its own state representation through the
[`Game` contract](../src/selfplay/core/game.py): listing legal actions,
advancing positions, encoding canonical network inputs, and scoring terminal
states. See [Adding a built-in Python game](extending.md) if you want to
implement a native adapter.

## Training loop

Each synchronous iteration follows six steps:

1. Generate self-play games via MCTS guided by the current policy/value network.
2. Store encoded states, visit-distribution policy targets, legal-action masks,
   and game outcomes in the replay buffer.
3. Train the network on sampled batches from the replay buffer.
4. Save lagged snapshots and resume checkpoints on schedule.
5. Periodically evaluate against lagged checkpoints (or optional reference bots).
6. Write structured game records and metrics for inspection.

In [continuous training](../src/selfplay/training/continuous.py) (used by staged
Studio runs and `train-auto`), actor workers generate games on frozen snapshots
while the learner updates concurrently, and [batched search](../src/selfplay/search/batch.py)
groups inference across games sharing a policy version to keep the GPU busy.

## Instrumentation & artifacts

| Artifact | What's inside |
| --- | --- |
| `metrics.jsonl` | Per-iteration self-play, training, and evaluation metrics |
| `events.jsonl` | Structured lifecycle and curriculum event stream |
| `games/*.json` | Game traces with rendered positions and per-move search summaries |
| `tensorboard/` | Scalar training curves |
| `summary.json`, `games.jsonl` | Studio final metrics, exact reference values, and seekable evaluation replays |

## How built-in games exercise the interface

Three built-in adapters in [`src/selfplay/games/`](../src/selfplay/games/) show
how diverse mechanics fit one shared interface:

- **Checkers:** Models multi-jump captures as sequential same-player decisions
  while keeping captured pieces as blockers until the full jump sequence ends.
- **Connect 4:** Provides a compact, low-branching canonical encoding that
  cross-checks that search, training, and UI layers carry no Checkers-specific
  assumptions.
- **Continuum:** Exercises toroidal movement, permanent neutral obstacles, and a
  pie rule that swaps player ownership without adding special cases to the core
  training stack.

## Why AlphaZero first

Selfplay Studio exists to test **explicit, known game rules**. With a real rules
simulator, AlphaZero's direct tree search gives clean, debuggable move traces
and exact legality checks—making it much easier to diagnose broken rules than a
learned latent dynamics model. See [AlphaZero vs. MuZero](muzero_considerations.md)
for when MuZero would make sense.

## Research record

- Dated experiment results and ablations: [Research log](research_log.md)
- Forward roadmap and open questions: [Research plan](../selfplay-research-plan.md)
