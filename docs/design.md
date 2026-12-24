# Architecture

[Studio](studio.md) runs on the computer that trains the network. The browser,
HTTP API and CLI all use the same local experiment directory.

## From Markdown to metrics

1. [Design resolution](../src/selfplay/studio/design.py) identifies a built-in
   marker, embedded JavaScript rules or an exact implementation saved from a
   previous run. For new prose, an explicitly authorized request can generate
   rules through the user's ChatGPT connection.
2. The [game adapter](../src/selfplay/studio/rules.py) runs JavaScript in a
   resource-limited QuickJS context and implements the same game interface as
   the Python games. Studio checks the rules before training.
3. The [worker](../src/selfplay/studio/worker.py) plays a short preview or starts
   [continuous training](auto_training.md). It writes progress, replay samples
   and checkpoints under `runs/.studio/<id>` by default.
4. Final games use the trained policy. [Bushnell metrics](bushnell_metrics_calculation.md)
   summarize decisions and tension. A game index connects every point on the
   chart to a saved record.
5. The [local API](../src/selfplay/studio/api.py) serves the same run to the
   [browser](../src/selfplay/dashboard/static/studio.js). A tab can reconnect
   while its worker continues independently.

## Goals

- support a reusable AlphaZero-style pipeline for any two-player, turn-based, zero-sum game that
  can be expressed with a fixed action space and state encoder
- keep game rules isolated from search, training, logging, and CLI concerns
- make learning legible through metrics, replay logs, and human-inspectable game traces
- run locally on CPU or GPU with PyTorch and optional Lightning support

## Core packages

| Package | Responsibility |
| --- | --- |
| [`core`](../src/selfplay/core/) | Game interface and trajectory types |
| [`games`](../src/selfplay/games/) | Rules, encoders, parsers and renderers |
| [`search`](../src/selfplay/search/) | Monte Carlo tree search with PUCT |
| [`models`](../src/selfplay/models/) | Policy and value networks |
| [`training`](../src/selfplay/training/) | Replay, self-play, optimizer, evaluation and checkpoints |
| [`instrumentation`](../src/selfplay/instrumentation/) | JSONL, TensorBoard, replay logs and search diagnostics |
| [`bushnell`](../src/selfplay/bushnell/) | Evaluation games and gameplay metrics |
| [`studio`](../src/selfplay/studio/) | Markdown implementation, worker and HTTP API |
| [`cli`](../src/selfplay/cli/) | Command-line interface |

## Key Interface Decision

Each game owns its state representation. The [`Game` interface](../src/selfplay/core/game.py)
defines how to enumerate actions, advance a position, encode it for the network
and score the result. See the [extension guide](extending.md) for a new adapter.

## Training Loop

An iteration of the synchronous training loop works as follows.

1. Generate self-play games with MCTS guided by the current policy/value network.
2. Store state encodings, visit-based policy targets, legal-action masks, and final values in the
   replay buffer.
3. Train the current network on replay-buffer samples.
4. Save lag snapshots and resume checkpoints on the configured schedule.
5. Run infrequent baseline evaluations against random play, bootstrap checkpoints, or lagged
   checkpoints when those comparisons are due.
6. Save structured game records and iteration metrics for later inspection.

In [continuous training](../src/selfplay/training/continuous.py), actors generate
positions while the learner updates. A game finishes on the snapshot it started
with. [Batched search](../src/selfplay/search/batch.py) groups inference by policy
version so the device can evaluate several games together.

## Instrumentation

The research pipeline can record the following artifacts.

| Artifact | Contents |
| --- | --- |
| `metrics.jsonl` | Self-play, training and evaluation metrics at each iteration |
| `events.jsonl` | Structured event stream for later analysis |
| `games/*.json` | Game traces with rendered positions and per-move search summaries |
| `tensorboard/` | Scalar summaries for inspecting trends |

Studio also writes `summary.json`, `games.jsonl` and a seekable index of evaluation
games. The per-run settings and reference values stay with the results.

## Built-In Games

Three examples illustrate how the [built-in games](../src/selfplay/games/) exercise
different parts of the interface.

The checkers implementation treats a multi-jump capture as a sequence of same-player decisions
while preserving the official rule that captured pieces remain as blockers until the full capture
sequence completes. That design keeps the generic action interface simple without silently changing
the game dynamics.

Connect 4 exercises the same pipeline with a much smaller action space and a different style of
canonical encoding. It is a useful cross-check that the search, training, replay, and dashboard
layers do not accidentally depend on checkers-specific rules or side names.

Continuum stresses a different part of the interface again: toroidal orthogonal movement, permanent
neutral obstacles, and a pie rule that swaps control mapping after the opening. It is a good check
that replay serialization and the dashboard can expose game-specific spatial ideas without adding
special cases to the training or search stack.

## Why AlphaZero First

AlphaZero is the right first system here because the goal is to test explicit new game designs.
For that use case the rules are known, the transition function is available, and the fastest path to
debuggable research is to search directly over those rules. MuZero becomes attractive when the
environment dynamics are hidden, expensive, or intentionally learned.

See the [MuZero comparison](muzero_considerations.md) for further trade-offs.

## Research Record

The [experiment log](research_log.md) records results and failure modes.
The [research plan](../selfplay-research-plan.md) tracks remaining questions.
