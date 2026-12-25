# Measuring Studio

This document collects our empirical measurements of Selfplay Studio—from the
Orrery rule-change playtests to GPU speedups and two-hour playing-strength
checks.

> **Scale note:** Individual playtest logs below preserve the Bushnell scores
> recorded when those runs were executed. [Studio's current scale](bushnell_metrics_calculation.md)
> fixes Go 9×9 XL at `1.000`.

We keep three questions strictly separate:
1. **Throughput:** How fast does Studio complete the exact same search and training work?
2. **Playing strength:** How strong a player does it train in a fixed two-hour wall-clock budget?
3. **Game dynamics (Bushnell index):** How broad and tense is the resulting self-play?

A faster short preview does not prove stronger two-hour play, and neither speed
nor playing strength is the same as the Bushnell index.

### Jump to a section

| Topic | Section |
| --- | --- |
| **Orrery vs. Orrery II** — full playtests, crossover checks & caveats | [What changed when we changed one rule?](#what-changed-when-we-changed-one-rule) |
| **Apple Silicon speedup breakdown** — Othello, Go 9×9, Chess, Orrery & Winograd verification | [Full settings and larger games](#full-settings-and-larger-games) |
| **Short preview timings & learner bottlenecks** — Apple GPU, CPU, custom JS overhead | [Fixed work](#fixed-work) · [Where the learner spends time](#where-the-learner-spends-time) |
| **Two-hour playing strength** — Four in a Row vs. depth-5 reference opponent | [Playing strength](#playing-strength) |
| **Python version comparison & reproducing benchmarks** | [Python versions](#python-versions) · [Reproduce](#reproduce) |
| **Optional Apple GPU environment flags** (advanced tuning) | [Apple GPU options](#apple-gpu-options) |

## Apple GPU options

On a saved Go XL checkpoint, we compared register tiles, shared memory,
compact filter storage and mixed precision. The selected Metal kernel was
confined to that training run. In a separate test on a fixed Go XL workload,
concurrent training increased search time by 32–35%. Neither mixed precision
nor channels-last layouts gave a repeatable joint speedup.

On PyTorch 2.10.0, eligible synchronous MPS previews use grouped AdamW updates
and reuse a compiled Metal graph after the previous self-play round has drained.
Weights and prediction caches change on every round. The worker verifies each
replacement against PyTorch. The two supported preview layouts have 24 channels,
one residual block, and either 5 × 6 × 7 inputs with 7 actions or 6 × 3 × 12 inputs
with 36 actions. Disable the changes independently with
`SELFPLAY_MPS_PACKED_ADAMW=off` or `SELFPLAY_MPS_PREVIEW_REUSE=off`.
The packed optimiser switch also affects eligible curriculum stages.

The following experiments are **off by default**. Set the environment variable
before starting Studio. Start a fresh run for a different training schedule.
Extended training records its choices under `actor_search_options` in the run
status and preserves them on resume. The initial depth ramp never restarts on
resume. A changed schedule can affect replay order, training data and strength.

| Option | Scope and trade-off |
| --- | --- |
| `SELFPLAY_MPS_EVAL_OVERLAP=1` | On custom games with more active games than graph rows, gather the next evaluation inputs during inference. Only real pending work is eligible. `SELFPLAY_OVERLAP=0` disables the callback. |
| `SELFPLAY_MPS_LARGE_BATCH=24` | Extended Large on MPS with the matching 192-channel model. Validate a second 24-row graph against the 32-row graph on real inputs, then periodically recheck. An early mismatch keeps 32 rows. A later mismatch aborts the actor. Spot checks cannot guarantee identical play on every input. |
| `SELFPLAY_MPS_ACTOR_WINDOW=64` | Extended Large on MPS with 6 × 3 × 12 custom inputs, 36 actions and sufficient capacity. Run up to 64 games on 32-row batches. Use only with stateless rules. This takes precedence over adaptive batches. Games may finish on older weights. |
| `SELFPLAY_PROGRESSIVE_SEARCH=1` | Extended Four in a Row starting on Small with 64 slots on MPS. New self-play snapshots start at 32 simulations, rise to 64 at 72 seconds and return to 160 at 144 seconds. Full evaluation depth is unchanged. The early advantage did not consistently survive forced growth. |

## Full settings and larger games

The 23.67× command comparison below uses an old serial CLI and a short Four
in a Row preview. For larger games we took a different starting point, the
local Studio installation that ran the 36 h 09 min Othello curriculum. Its
workers used PyTorch on the M2 Max for search and lacked the optional native
extensions. The models, simulation budgets and size of the saved reports
matter for any estimate of elapsed time.

### What changed

* The native build runs the tree traversal in compiled code and can reuse a
  GPU execution plan. The Othello adapter also uses one bit per square to
  compute flips and play out branches. Only the exact built-in rules use it.
* For supported Apple GPU models, Winograd convolution shares calculations
  between adjacent squares. It transforms each frozen filter once, processes
  four-by-four patches in FP32 and trims incomplete patches at board edges.
  When three-by-three patches cover the same board with as few patches,
  supported shapes use 25 products per channel pair in place of 36. This
  covers grids with axes of 5, 6 or 9 on Large and XLarge, and 5 or 6 on
  Medium. The choice depends on shape and model size, including for custom
  games. Training and parameter updates still use PyTorch.
* The search budget accounts separately for the dense model outputs and
  the moves a position can offer. For example, chess keeps all 4,672 labels
  and can use a smaller upper bound on branches. Noise-free evaluation also
  retains recently used searches for identical game states, including their
  history. Each game samples its own move. The cache belongs to one fixed
  model and has a 16 MiB estimated budget.

Each column adds one change to the preceding one. Speeds are decisions
per second on the M2 Max with PyTorch 2.10.0, using the median time of
eight rounds per column. All stages used the same seeded, untrained
Medium weights, 256 simulations per decision and fixed widths. The last
five rounds put each version in each timing slot once. The starting engine
uses Python search and PyTorch. The next steps compile the search tree,
reuse an MPSGraph plan, speed up that game's board operations, then use
FP32 Winograd in place of MPSGraph.

| Game | Positions | Width | Start | Tree | GPU plan | Rules | Winograd | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Othello | 32 | 32 | 22.64 | 25.52 | 46.51 | 81.01 | 105.07 | 4.64× |
| Go 9×9 | 32 | 32 | 14.94 | 20.65 | 26.12 | 32.72 | 30.96 | 2.07× |
| Chess | 16 | 8 | 3.69 | 3.73 | 4.07 | 8.69 | 9.25 | 2.51× |
| Orrery, embedded rules | 32 | 32 | 21.98 | 27.83 | 48.62 | 55.62 | 64.52 | 2.93× |

All 112 decisions, visit counts and subsequent random draws matched
at every step. Maximum absolute root value difference was below 4e-8.
Individual timings varied. On Medium Go the last change was faster in
six of eight pairs yet 5.4% slower by the ratio of median times. The
table uses that ratio consistently. The totals only describe fixed
positions. End-to-end gains depend on the rules, model and training.

In another test, switching from four-square to three-square patch widths
gave median paired gains of 13.7% in Large Go and 14.6% in Medium Lanterns,
a custom 5×5 game. It won nine and ten of ten pairs respectively. Medium
Go and tic-tac-toe gave mixed results, so they keep the original patches.

Chess uses the registered Python game. A separate earlier measurement
with the same 16 positions changed width from one to eight and went from
1.09 to 9.53 decisions per second across both changes. It has a different
starting point from the fixed-width comparison.

### Complete games with saved Othello weights

An early eight-by-eight version of the GPU calculation, before the general
board and root-cache changes, ran the archived models on these workloads.
The comparison covers game generation and evaluation separately.

| Workload | Simulations per move | Original | Optimised | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 32 Medium self-play games | 256 | 38.05 s | 6.84 s | 5.56× |
| 32 Large self-play games | 384 | 92.22 s | 18.29 s | 5.04× |
| 16 XLarge self-play games | 384 | 67.32 s | 18.37 s | 3.66× |
| All 80 self-play games | Varies by tier | 197.59 s | 43.50 s | 4.54× |
| All 3,000 evaluation games | 384 | 1 h 53 min | 28 min 20 s | 4.00× |

All 80 self-play sequences matched. Self-play timing excludes model loading,
optimiser updates and strength checks. Evaluation includes setup and
reporting for six panels of 500 games, one standard opening and one
adaptive opening panel per tier. All 500 archived XLarge game sequences
matched. The largest absolute difference in the Bushnell index across
panels was 0.000042 or less. Small floating-point changes can still change
the course of a search or training run.

After generalising the GPU calculation, the same 80 games took 60.29 s
on the final build, a **3.28×** gain over the original installation.
This sums the per-tier medians of three trials against the single 197.59 s
reference. All 4,877 moves matched every time. To check the difference
from the early 43.50 s timing, we alternated the early and final builds
within each tier on a further two passes included in those medians.

| Paired replay | Early GPU | Final GPU |
| --- | ---: | ---: |
| First | 63.62 s | 60.22 s |
| Second, reversed order | 66.38 s | 62.94 s |

Both versions varied across the day. The final build was faster in these
two pairs. That does not establish a stable speed difference between them.

**One internal visit changed.** The 3.28× comparison measures time to
generate the same moves. A separate replay also recorded every root visit
count, value and next random draw. With FP32 Winograd, all played moves and
random draws matched, but one Medium search out of 4,877 decisions changed
a visit. In game 9, move 8, one of 256 simulations moved from action 53
to action 38. Action 53 was still played. The absolute root value difference
there was 0.001153, above the benchmark's 0.00001 limit. The benchmark
therefore withheld the Medium speed ratio. This matters because the
learner uses the visit distribution as a training target.

For closer reproduction, set `SELFPLAY_MPS_WINOGRAD=off`. With the native
tree, board changes and MPSGraph, all 4,877 moves, visit distributions
and subsequent random draws matched the original in that check. Root
values were within 0.00000012. The trace took 102.66 s versus 256.39 s
on the original engine, **2.50× faster**. This includes the cost of
recording visits and has its own baseline. Neither backend guarantees
identical play on unseen positions. The default uses validated FP32
Winograd on eligible models and falls back when validation fails.

A full curriculum includes learning and checkpoint matches. The old run
spent 27 h 40 min waiting for fresh games and 3 h 10 min in learner updates.
These clocks overlap actor work. Checkpoint comparisons also take time,
and the number of checks until a plateau varies. Keep these measures
separate when projecting elapsed time.

### How Studio verifies FP32 search on Apple silicon

The default Winograd check limits the change in the probabilities that tree
search uses. It allows a shift of at most **0.02 percentage points** in
the probability of any group of legal moves on each tested board. It also
limits absolute position value error to **0.0002** and rejects values
outside the network's range of −1 to 1. These are engineering limits for
frozen search models. They do not change the learner or its loss function.

The check subtracts the PyTorch logits from the GPU logits. A common shift
in every score leaves softmax unchanged. A quarter of the range of those
differences bounds the total variation distance between the two move
distributions. This holds for every possible legal subset, including when
the highest-scoring actions are illegal. It also works on synthetic inputs
where there is no corresponding game state or legal move list.

* Check a fixed binary batch and include the first live boards in a second
  batch. If either measurement uses more than half of its allowance, check
  up to eight batches. The local generator leaves game and training seeds
  alone. The optional two-buffer queue still requires identical bits.
* On a finite mismatch, models with eight or more residual blocks can
  try **Metal hybrid FP32**. MPSGraph computes the stem and the first
  `max(6, blocks // 2 + 1)` residual blocks. Winograd finishes the stack
  and the Metal prediction heads score the board. The two stages share
  a GPU buffer. Only the second stage can skip empty rows. The hybrid
  runs one batch at a time and keeps the existing game order.
* Every replacement must pass the inputs that rejected its predecessor.
  Smaller models and older extensions can still use MPSGraph. A device
  error or a non-finite result skips the hybrid attempt. If MPSGraph
  also fails, search uses PyTorch. The warning identifies the failed
  check and Studio counts games by the backend that finished them.
* Set `SELFPLAY_MPS_WINOGRAD=strict` to restore the previous per-logit
  and value comparison with absolute and relative tolerances of 0.00002.
  Set `SELFPLAY_MPS_WINOGRAD=off` to disable both Winograd paths.

On 20 December 2026, Studio used full Winograd for the saved Checkers and
Four in a Row models from Small through XLarge. The strict setting selected
MPSGraph for Small and hybrid FP32 for the other tiers. On 512 distinct
positions per game at each tier, all 4,096 predictions agreed with PyTorch
on the top legal move. The largest measured total variation was 0.00378
percentage points and the largest value error was 0.0000324 or less.

With the same seeds, exploration noise and simulation budgets, all 176
search decisions and the root visit counts for every action matched the
strict setting. These are spot checks. Small differences can still change
the course of a close search or a longer training run.

### Full-depth Checkers on the two Apple GPU backends

On 23 December 2026 we compared Winograd directly with MPSGraph on an M2 Max.
Each pair used the same saved Checkers model, 16 actor slots, current draw
rules and 384 simulations per turn. Both started with empty replay and a
fresh optimiser. The times include self-play and learner updates through the
first 18% of one buffer. They exclude promotion matches and final evaluation.

| Tier | MPSGraph | Winograd FP32 | Positions per second | Progress per second |
| --- | ---: | ---: | ---: | ---: |
| Large | 12 min 16 s | 6 min 04 s | 13.40 → 27.57 | 2.02× |
| XLarge | 16 min 24 s | 8 min 12 s | 8.93 → 18.12 | 2.01× |

Progress gives equal weight to completed games and decisions with multiple
legal moves, with a limit per game. The ratios use actual progress at the
first update past the threshold. Each setting ran once, with the backend
order reversed between tiers. A full curriculum can need a different
number of checks and include other costs.

In a separate search test on the same saved positions, all 768 chosen moves
matched across Medium, Large and XLarge. Four positions had different root
visit counts. The observed speed ratios were 1.41×, 1.88× and 1.98×,
respectively. Both tests measured the same backend change. Use either the
search ratio or the training ratio for the work it represents.

### Medium with full training

A fresh Othello run on the same M2 Max stopped after Medium on 16 December
2026. Both runs used seed 7, a 128-channel network with eight blocks,
32 actors, 256 simulations per move, the same optimiser and replay settings,
and the same three consecutive plateau confirmations. No timer ended
the stage. The first run switched to rolling buffers partway through
Medium. The second used them from the start. The counts reflect the games
and checks needed in each run, so compare both elapsed time and throughput.

| Medium | Previous | Optimised |
| --- | ---: | ---: |
| Elapsed including strength checks | 12 h 11 min 28 s | 3 h 01 min 51 s |
| Strength checks | 30 | 32 |
| Games in learner iterations | 16,362 | 16,879 |
| Positions | 994,572 | 1,026,548 |
| Weight updates | 62,168 | 64,155 |
| Positions per second in learner iterations | 25.52 | 110.34 |
| Waiting for games | 10 h 08 min | 1 h 41 min |
| Updating weights | 41 min | 53 min |
| Time per weight update | 39.7 ms | 49.7 ms |

Medium finished **4.02× faster**. Throughput rose **4.32×** when counting
learner iterations including waits and updates, excluding strength checks
and setup. Most of the time saved came from waiting less for games. Weight
updates took longer. Of the 16,879 games, 16,849 ended on the Winograd
path and 30 on the MPSGraph fallback. Game-end counts do not measure
the fraction of individual predictions.

The Medium checkpoint and the next tier's starting state both loaded.
Large had zero updates. The next stages and final evaluation did not run
on those new weights. With the previous Large and XLarge workload,
the median replay timings imply **8.8 to 9.3 more hours**, including
the measured 28-minute evaluation. One estimate scales waits and checks
by the speed of self-play and holds update time fixed. The other also
accounts for Medium's observed change in waiting per position, update
time and check duration. Varying the timings from the early trial through
all three final trials gives about 10.6 to 12.5 hours including Medium.
These scenarios assume the previous volumes. The actual number of
strength checks and games needed to finish can vary.

### Sharing the Apple GPU between search and training

The learner updates weights while a separate actor searches for moves.
Giving the GPU to just one process at a time made each update faster,
but finishing both jobs took longer. Exclusive turns reduced combined
throughput by 6.7% on Othello and 5.8% on Orrery in four paired checks
per game on the M2 Max. The two processes still run together.

The queue works inside the search process. For groups of 32 games
using a verified Metal Winograd FP32 model, the GPU can score the first
16 distinct boards while the CPU prepares the remaining boards. Two
sets of input and output buffers let the next prediction start before
the previous scores are read. The engine returns results in the
original order and retains the same limits on games, simulations,
replay and learner updates. Search falls back to one batch when there
is too little independent work. Other devices, ordinary evaluations,
FP16, MPSGraph and the wider actor experiment keep their existing paths.

The scheduler compares time per distinct board on ordinary self-play
turns, with no extra searches. Groups with at least 28 active requests
start with two buffers. Each of four pairs compares one turn with a
split and one without, alternating which runs first. Only turns of
four or more logical batches averaging at least 24 new boards count.
To switch, at least three pairs must favour the same option and the
median ratio of split to unsplit cost must fall outside 0.95–1.05.
After 512 logical batches the scheduler compares the options again.
It rechecks sooner if the cost per board differs from the reference by
more than one third on two consecutive qualifying turns. This helps
when a burst of learner work starts or ends.

Both buffers must reproduce the full model's sample scores bit for bit
before use. Set `SELFPLAY_MPS_QUEUE=off` to disable the queue. The
existing `SELFPLAY_OVERLAP=0` switch also disables it. A native extension
built before the queue was added keeps the single-batch path.

**Short paired comparisons after the Medium run** measured the time
to finish both 128 searches at 256 simulations per move and eight
weight updates at batch size 256. The actors and learners started
each trial with the same respective seeded Medium models. The learner
used its own fixed examples and two setup updates. Four pairs alternated
which version ran first. Times are medians, and the gain is the median
of the four paired ratios. The comparison used a fresh seed of 137.

| Game | One batch | Automatic | Paired speed | Pairs faster |
| --- | ---: | ---: | ---: | ---: |
| Go 9×9 | 4.72 s | 2.40 s | 1.97× | 4/4 |
| Chess | 10.58 s | 8.16 s | 1.29× | 4/4 |
| Lanterns | 0.76 s | 0.68 s | 1.11× | 4/4 |
| Orrery | 1.14 s | 0.90 s | 1.27× | 4/4 |
| Orrery II | 1.86 s | 1.32 s | 1.42× | 4/4 |
| Othello | 1.25 s | 1.22 s | 1.03× | 3/4 |

The three custom games use embedded JavaScript rules. All six tests
used 32 slots per actor. Studio can assign fewer slots, especially
when a game has many actions or a high move limit. The benchmark
checks decisions, visits, values, reply order, subsequent random draws,
prediction counts, losses and updated weights. Activation and speed
depend on the machine, model, number of active games and time spent in
the rules. These tests exclude setup, policy publication, strength checks
and final evaluation. They cannot be multiplied into the earlier 4.02×
Medium result.

Separate self-play checks used fixed weights and 32 complete games each.
Moves, visits and training examples matched exactly with the queue on
and off. Othello took 12.43 s → 8.40 s for 1,960 moves, Lanterns
7.86 s → 5.65 s for 626 moves and Orrery II 12.30 s → 9.88 s for 946 moves.
The original engine took 49.44 s for the same archived Othello games.
This is a 5.89× elapsed-time comparison for the same played moves,
using one original trial and two per new setting. One move had different visit counts.
The queue alone preserved all search results in this comparison.

**Archived Othello with training active** used those same 32 games
alongside 122 updates on separate examples. The two jobs finished in
20.28 s → 18.81 s, a 7.8% increase in throughput. Both pairs improved.
The updates took 10.09 s → 10.03 s within those intervals. The learner's
losses and updated weights matched between timings. The actor kept
the archived weights throughout and never used the learner's updates.
This check excludes publication, strength matches and evaluation.

In a separate search-only trace, the share of elapsed time covered by
Metal commands went from 56% to 79% for Go, 39% to 62% for Orrery II
and 62% to 84% for Othello. These intervals include device stalls.
They indicate gaps between commands and cannot measure individual
GPU core occupancy.

The saved Othello run has 32 slots for Medium and Large, and 16 for
XLarge. Forcing two groups of eight on the 16-slot XLarge fixture
increased command coverage from 81% to 98%, yet 32 decisions took
1.70 s → 2.15 s. Testing both schedules on ordinary turns brought
Othello and Go back to within 1% of baseline. Only Orrery II showed a
clear gain at this width. The 16-slot path remains unchanged.

The tool below uses temporary models in memory. Pass a registered game
name or a trusted Markdown design with embedded rules to `--game`.
Use `--compare sharing` for exclusive versus concurrent execution, or
`--compare queue` to keep both workers running while testing the new
queue. The latter reports no ratio if the actor kept one batch. The CPU
option only supports the sharing comparison.

```sh
python tools/benchmark_gpu_sharing.py --game go9x9 --compare queue --seed 137
python tools/benchmark_gpu_sharing.py --compare queue --seed 137 \
  --game src/selfplay/studio/examples/orrery-ii-offline.md --output orrery-queue.json
python tools/benchmark_gpu_sharing.py --game othello --compare sharing --decisions 256
```

### Games with many move labels and few legal moves

The rules supply the legal moves at each position. For example, a custom game
with 1,024 possible move IDs can return `[0, 1023]` on one turn and hundreds
of choices on the next. Studio keeps all 1,024 model scores. Designers do
not need to provide a maximum. Studio ignores any old `spec.maxLegalActions`
field. Duplicate or out-of-range IDs still fail validation.

For custom games with at least 512 IDs, Studio observes the largest legal list
during validation and search. It allows extra room when estimating training
memory. If a later position needs more space, Studio resizes the transition
cache and can queue new searches until existing ones finish. Every move stays
available and every search keeps its simulation budget. This is an estimate,
so searches already in flight can temporarily use more memory than planned.
Evaluation continues to budget for all possible IDs.

New Apple GPU runs can also use spare slots when long games limit a worker to
fewer than eight games. A resumed run keeps the widths it saved. In replay,
binary action masks with at least 512 entries take one byte per entry and
return to float32 for training. Other masks keep their original representation.

| Game | Policy scores | Moves budgeted per position | Medium games per worker | Search throughput | Replay array saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkers | 1,024 | 49 | 4 → 16 | 2.76× | 30.0% |
| Chess (512-move cap) | 4,672 | 432 | 4 → 5 | 1.17× | 32.6% |
| Lanterns with sparse IDs | 1,024 | 64 | 4 → 32 | 2.85× | 34.9% |

These are single-worker search results on an M2 Max. Each row gives the median
of four paired comparisons at 256 simulations per decision, seed 919. Each
pair used the same weights and positions. All 160 moves, visit counts, policy
targets, values and next random draws matched. More concurrent games may
finish in a different order during training. Full training speed remains
unmeasured for these changes.

The Lanterns test maps cell i to ID 42 × i. Studio observed 24 legal moves
at most and budgeted for 64. Standard Lanterns uses 25 labels.
Replay measurements count the arrays for 128 positions per game. Tic-tac-toe,
Four in a Row, Othello, Go 9×9, standard Lanterns, Orrery and Orrery II used
the same space as before. Sampled batches, losses and weights matched in
every game through three small CPU updates.

### Checking for perfect play

For games capped at 16 moves or fewer, Studio checks the final model once
and reports **Model without search**. This does not affect training, promotion
or the regular evaluation. The check compares the highest-scoring legal
move in every reachable decision state with the best achievable outcome
against optimal replies. Equal scores favour the lowest legal move ID.
Choosing any move tied for the best outcome counts as correct.

**Perfect play** requires zero mistakes in an exhaustive check. The report
also records whether the model can guarantee the optimal starting result
as each player. A model can pass that second test and still make mistakes
in positions it normally avoids. A plateau in training alone proves neither.

For any trusted saved checkpoint, run either check from the repository root.

```sh
python tools/verify_policy.py path/to/final.pt
python tools/verify_policy.py path/to/final.pt --search --seconds 25
```

Both use a frozen CPU model. The second uses the saved simulation count,
a fixed seed, zero temperature and no root noise. The verdict applies to
that policy and those rules. The check requires a deterministic, acyclic,
two-player zero-sum game with one start and hashable full states. It tracks
extra turns and distinct histories, even when the network sees the same
board. A failure includes an example move sequence and optimal alternatives.

The automatic check allows five seconds, 25,000 states, 100,000 edges and
an estimated 64 MiB for the graph. The time limit is checked between rule
and inference calls. The command defaults to ten seconds and a depth of 64.
Cycles, unsupported games and incomplete checks give **inconclusive**.

### Try it with your own game

Use a trusted checkpoint and its recorded games, a registered game name,
or Markdown with embedded rules. Fixture mode uses untrained weights and
never requests a game from an external service. Examples for an activated
environment follow.

```sh
python tools/benchmark_search.py RUN/checkpoints/final.pt RUN/games.jsonl --widths 16 32 --require-parity
python tools/benchmark_search.py --fixture gobblet --tier Medium --positions 128 --widths 16 32 --repeat 4 --device mps --seed 7 --require-parity
python tools/benchmark_search.py --fixture canopy --tier Medium --positions 128 --widths 32 64 --repeat 4 --device mps --seed 7 --require-parity
python tools/benchmark_search.py --fixture go9x9 --tier Medium --widths 16 32 --device mps --require-parity
python tools/benchmark_search.py --fixture chess --tier Medium --widths 1 8 --positions 16 --require-parity
python tools/benchmark_search.py --fixture src/selfplay/studio/examples/orrery-offline.md --tier Medium --widths 16 32 --require-parity
```

Gobblet has 320 policy labels. At most 106 can be legal together, even
when ignoring opposing blockers. The bound counts visible sources and
available reserve sizes, and excludes friendly tops that are too large to
cover. An exhaustive check lives in `tests/test_gobblet_game.py`. Using the
bound increases the Medium GPU batch from 16 to 32. For the seeded 128
positions above, median search time on Apple silicon with Metal Winograd
FP32 was 3.017 s at width 16 and 1.709 s at width 32 across four paired
runs. Actions, visit counts, root values and subsequent random draws matched
at 256 simulations per decision. These figures measure frozen-model search.

Canopy has 108 policy labels and at most 40 legal moves per decision.
Accounting for this bound raises the Medium GPU batch from 32 to 64.
On Apple silicon with Metal Winograd FP32, median time for the 128
decisions above fell from 0.604 s to 0.298 s across four pairs. Moves,
visits, root values and subsequent random draws matched at 256 simulations
per decision. This measures search alone with frozen weights.

These commands create new position samples. Use the same seed, number of
positions and search budget on both sides. The tool warms up each backend,
starts with an empty prediction cache and alternates the order of widths.
The JSON includes the active backend, timing, model calls, move and visit
hashes, next random draws and root values. The parity check compares runs
within an invocation. To compare two builds or backends at the same width,
save the first JSON report and supply it with `--reference` on the second
invocation. A different sample, seed, model or search configuration fails
the workload check. A mismatch in actions, visits, subsequent random draws
or a root value difference above `1e-5` suppresses the ratio. New reports
also separate move, visit and random draw checks. The first value
mismatch includes the decision number and, for same-length complete
games, the game and move numbers. All three are one-based.

```sh
SELFPLAY_MPS_WINOGRAD=off python tools/benchmark_search.py --fixture othello --tier Medium --widths 32 --positions 32 --repeat 3 --device mps --require-parity > graph.json
python tools/benchmark_search.py --fixture othello --tier Medium --widths 32 --positions 32 --repeat 3 --device mps --reference graph.json --require-parity
```

For a short test closer to training, play a cohort directly from a saved
checkpoint. Use the same command with each build and compare the two JSON
files. No new run or training log is created.

```sh
python tools/benchmark_search.py MODEL.pt --self-play-games 32 --require-parity > original.json
python tools/benchmark_search.py MODEL.pt --self-play-games 32 --reference original.json --require-parity
```

This uses the model's training simulation count, exploration noise,
temperature schedule, move cap, seed and inference width. Each game starts
in its own actor slot at iteration one. Results are ordered by slot even
if the games finish in another order. The clock includes generation of
training examples. It excludes loading, warm-up, optimiser updates,
promotion checks and evaluation. A truncated game or a different number
of turns prevents a speedup claim. Use trusted checkpoints only.

To isolate Winograd, rerun with `SELFPLAY_MPS_WINOGRAD=off` in the worker
environment. `SELFPLAY_NO_METAL=1` disables the native GPU backend.
Neither switch disables compiled tree search. Use the actual backend reported
by each run. A new snapshot can fall back if its validation fails.

## Fixed work

The preview uses Four in a Row, 120 self-play games with 12 simulations per
decision, 80 optimizer steps and 32 Bushnell games with 24 simulations per
decision. The opening lasts three moves. All comparisons use the same seed and
the original code at `e689014b0480b58ba9152564107931c7bff3a7fe`. The benchmark
runs both variants on the same host, alternates the order and reports medians.
Phase medians do not necessarily add to the median total.

### Apple GPU

This comparison placed both training and search on the Apple M2 Max GPU
(38 GPU cores, 32 GiB unified memory), using the native build with MPSGraph, CPython 3.10.15, PyTorch 2.10.0 and NumPy
2.2.6. Each side ran the same work on that GPU. The three pairs of commands
included startup and file writes. The original CLI took 69.62, 68.81 and
66.80 seconds. Studio took 3.01, 2.94 and 3.08 seconds. The medians imply a
**22.83× end-to-end speedup**. All 695 evaluation actions and visit counts
matched, along with every reported metric within tolerance.

| What was timed | Original | Studio | Speedup |
| --- | ---: | ---: | ---: |
| Self-play | 39.291 s | 1.260 s | 31.17× |
| Optimizer | 0.738 s | 0.573 s | 1.29× |
| Bushnell games and aggregation | 26.468 s | 0.237 s | 111.59× |
| Combined compute | 67.672 s | 2.078 s | 32.57× |
| Benchmark process including imports and setup | 69.099 s | 3.601 s | 19.19× |
| Real commands through the saved report | 68.810 s | 3.014 s | 22.83× |

The first five rows use a separate instrumented benchmark with the standard
optimizer. Studio's single-command preview also avoids loading the graph
compiler during optimizer construction. The end-to-end test excludes initial
installation and prose generation. Only the evaluation phase of this small
GPU test cleared 100×. A preview is faster in absolute time on the CPU here.
A full run uses larger models and much more search.

The earlier build took 5.438 s against 102.524 s in another session (18.85×).
Both the control and Studio ran faster in the later test. Ratios above compare
only the paired measurements within the same session.

### Apple GPU with grouped weight updates

On 13 December we repeated the full command test after grouping the
optimizer work for all 21 weight and bias tensors. The four pairs used
the same configuration and machine. Each command started in a fresh process.

| Pair | Original | Studio |
| --- | ---: | ---: |
| 1 | 71.066 s | 3.343 s |
| 2 | 69.917 s | 2.932 s |
| 3 | 70.800 s | 3.013 s |
| 4 | 69.544 s | 2.864 s |
| **Median** | **70.358 s** | **2.972 s** |

The ratio of medians was **23.67×**. All 2,780 evaluation moves and visit
counts matched across the four pairs. All metrics agreed within tolerance.
Against the previous session Studio saved 41 ms on the median. The original
commands took 1.55 seconds longer, which also increased the ratio. Treat
the sessions separately.

To isolate the optimizer change, we also tested the two paths back to back
in the current worker. In six paired previews of each game, the grouped
updates saved a median 146 ms in training on Four in a Row and 136 ms on
Orrery. Both games matched on moves, visits, predictions, losses, weights,
gradients and optimizer state. These checks include tracing and exclude
interpreter startup. The end-to-end comparison above uses uninstrumented
commands. Set `SELFPLAY_MPS_PACKED_ADAMW=off` to use separate updates.

### CPU

These measurements use the same Mac, one PyTorch CPU thread, CPython
3.10.15, PyTorch 2.10.0 and NumPy 2.2.6. The Studio build included the optional
native search extension. The original commands took 9.32, 9.05 and 9.18 seconds.
Studio took 2.18, 2.19 and 2.18 seconds.

| What was timed | Original | Studio | Speedup |
| --- | ---: | ---: | ---: |
| Self-play | 3.899 s | 0.510 s | 7.65× |
| Optimizer | 0.533 s | 0.535 s | 1.00× |
| Bushnell games and aggregation | 2.749 s | 0.156 s | 17.68× |
| Combined compute | 7.187 s | 1.199 s | 5.99× |
| Benchmark process including imports and setup | 8.629 s | 2.545 s | 3.39× |
| Real commands through the saved report | 9.181 s | 2.182 s | 4.21× |

On both devices the first five rows come from three pairs with
`tools/benchmark_studio_baseline.py --preview`. Training target hashes and
evaluation actions and visits matched. Loss and metric checks use relative
and absolute tolerances of `1e-5`. The final row uses three command pairs with
`tools/benchmark_studio_e2e.py`. The original CLI needed separate `train` and
`bushnell` invocations with a matching TOML configuration. Studio accepts the
offline Markdown in one `design` invocation. This comparison includes interpreter
starts, model setup, checkpoint writes, replay data and the final report. All
741 CPU evaluation decisions matched, including visit counts. The benchmark
excludes dependency installation, browser rendering and network requests to
implement prose.

### Repeated previews in the local app

**Prepare next preview** can start a fresh process in advance for the next
offline preview. It imports the libraries, waits for up to 60 seconds and
receives the new job only after local validation. The feature is off by default.

On the same M2 Max, three paired requests per device alternated launch order.
The ready process followed a Lanterns preview in a fresh library. The timed
request was Four in a Row in both cases. Timing starts at the local launch
request and ends when Studio records the result. It excludes prior setup,
HTTP transport and display. These numbers measure time saved between requests
and are separate from the command timings above.

| Device | New process median | Ready process median | Difference |
| --- | ---: | ---: | ---: |
| Apple GPU | 2.807 s | 2.135 s | 0.672 s |
| CPU | 2.024 s | 1.283 s | 0.742 s |

Preparing the process took about 0.86 seconds on GPU runs and 0.85 on CPU
runs. Starting a new design immediately can leave less time for preparation.
All three pairs on each device produced identical weights, recorded losses,
evaluation moves, visit counts and scores. The Apple GPU produced 695
evaluation moves per trial and the CPU produced 741.

### What would it take to reach 100×?

The newer four-pair comparison sets a target of **0.704 seconds**, a
hundredth of 70.358 seconds. From 2.972 seconds that takes another **4.22×**
speedup. The earlier three-pair test had a 0.688-second target and a
3.014-second Studio median.

A separate test with the app already running, before grouping the weight
updates, shows why optimizing search alone would have fallen short then. Subtract the time spent in
self-play and evaluation from each of the three ready-process GPU requests.
The remaining times were **0.731, 0.720 and 0.723 seconds**. The weight
updates alone took 0.544, 0.554 and 0.556 seconds respectively. The rest
includes setup, saving and other work outside the three timed phases.
Faster learning and less overhead would also help. This calculation holds
those costs fixed and uses the app's request clock. It sets no lower bound
on a future command.

### Games supplied as Markdown with embedded rules

The old program did not have the same embedded rule interface. For these
two Apple GPU previews, the control ran the current rules and learner with
serial PyTorch inference. The second version used batched Studio inference.
The timer covers the worker from reading Markdown to writing the report,
excluding interpreter startup and imports. Each design ran three times
per version. The training decisions, evaluation moves, visits and reported
metrics passed the comparison on every pair.

| Design | Training decisions | Evaluation decisions | Serial median | Studio median | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orrery | 1,772 | 524 | 57.358 s | 2.482 s | 23.11× |
| Lanterns | 1,790 | 494 | 53.883 s | 2.378 s | 22.66× |

### Which improvements matter

- Independent games can ask the network for predictions in a batch. Each search
  still receives the configured number of simulations. A continuous game keeps
  the policy it started with, including across learner updates.
- When a search reaches a cached position or terminal board it can keep
  going immediately. Independent games fill the remaining GPU slots. Each
  search has at most one unanswered prediction. In a separate 64-game test
  of the Large model with 384 simulations and width 32, this reduced network
  calls from 9,490 to 4,333 and time from 45.38 to 22.64 seconds. Both versions
  used MPSGraph. All 1,878 actions and visit counts matched.
- An immutable policy can reuse identical neural inputs. A noise-free evaluation
  can also reuse the tree statistics for an identical position. Each game keeps
  its own temperature and random choices. A rolling queue keeps the batch full
  even when games share long opening sequences.
- Replay tracks each game's remaining sample budget. Sampling by weight class
  avoids scanning the full buffer for each draw. `tools/benchmark_replay.py`
  measures this narrow operation. Its ratio cannot be applied to a full run.
- Resuming a checkpoint restores AdamW moment tensors to the parameter device
  and ordinary scalar step counters to the CPU. This avoids a GPU read for
  every parameter at every step. Fused and capturable optimizers manage their
  own counter placement. The next steps on the three archived MPS tiers
  reproduced the previous weights exactly.
- A preview has no optimizer to resume. Its lightweight driver calls the
  same PyTorch AdamW routine directly with a fixed learning rate. In 80
  controlled Apple GPU steps, the optimizer counters and weights matched
  stock AdamW. The staged learner still has full checkpoint state.
- Preview can group all 21 parameter updates on the two verified MPS
  tensor layouts. The six-pair test used fresh workers. Learning saved
  a median of 146 ms in Four in a Row and 136 ms in Orrery. The complete
  workers, including imports, improved in five of six pairs for Four
  and all six for Orrery. All 28 workers, including the initial check
  pair on each game, matched on predictions, actions, visits, gradients
  and final state. A further 80 steps with random gradients matched the
  standard optimizer bit for bit on each layout. Set
  `SELFPLAY_MPS_PACKED_ADAMW=off` for individual updates.
- Apple GPU training can keep the batch normalization counters on the host.
  Checkpoint transfers retain the source tensors until all nonblocking
  copies finish. Synchronizing once per snapshot reduced the time to save
  model weights from 17.9 to 5.3 ms on Small and 37.4 to 17.9 ms on Medium.
  Including optimizer state, saves went from 33.5 to 9.7 ms and from 76.6
  to 35.4 ms. The timer begins with a synchronized device and includes
  transfer, serialization and replacing the checkpoint file.
- Four in a Row uses a compact native position key and constructs the
  full input planes once per accelerator batch. Increasing cache capacity
  would change the order in which the independent games finish. The cache
  therefore charges each compact key as if it still held all five float32
  planes. Two frozen-actor tests covered 85 Small games and 80 Medium games.
  All 4,349 moves, visit counts, values and replay examples matched after
  aligning cache eviction. This checks a given schedule of model versions.
  Concurrent training can publish weights at different times between runs.
- The continuous Apple GPU search worker can overlap groups of games
  using two different model versions. After aligning eviction, enabling
  overlap reduced the median for the same Small trace from 5.20 to 4.97
  seconds and for Medium from 11.30 to 10.90 seconds. All three repeats
  per tier retained the same trace. `SELFPLAY_OVERLAP=0` disables this.
- On Apple GPU with PyTorch 2.10.0, staged Small and Medium models
  can group aligned parameter tensors after gradient clipping. Four
  paired checks per tier matched weights, gradients and optimizer state
  through a save, reload and four more updates. The median training
  step improved by 1.21× on Small and 1.05× on Medium. Full saves
  took about 7% longer. `SELFPLAY_MPS_PACKED_ADAMW=off` selects
  stock AdamW. These checks and the overlap measurements were made
  after the first optimized two-hour run.
- The portable launcher works without a compiler. Source builds can compile the
  native tree search. On Apple silicon, the dual-build ZIP can also select
  the native build. Check `evaluation_backend` in the summary JSON.
- Different floating-point evaluation orders can alter close search decisions.
  The tools include per-pair differences and `--require-parity` for this reason.

### Where the learner spends time

The **Training** tab summarizes each completed iteration using one clock.
The two-hour runs above and below produced these shares, rounded separately.

| Four in a Row run | Model | Iterations | Waiting for games | Updating weights | Checkpoints | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | Small | 1,140 | 94.4% | 4.8% | 0.7% | 0.1% |
| First | Medium | 345 | 96.9% | 2.9% | 0.1% | 0.0% |
| First | Large | 206 | 96.4% | 3.4% | 0.2% | 0.0% |
| Optimized | Small | 52,689 | 35.2% | 44.9% | 18.9% | 1.0% |
| Optimized | Medium | 4,753 | 61.8% | 27.5% | 10.4% | 0.3% |

The learner can wait while actors run simulations on the GPU. Updates and
self-play also overlap. A given percentage of waiting does not translate
directly into the same potential reduction in elapsed time. Checkpoints
include publishing weights for the actors. Other work includes moving
completed games into the replay buffer. These figures cover all completed
iterations, including the final seconds of shutdown. They exclude setup,
controller matches, the final scoring pass and incomplete iterations.

### How much did deferred readback help?

When two policies share the Apple GPU, a worker can submit the second
prediction and wait until it needs the answer. In Four in a Row this cut
the median time for one worker from 4.38 to 3.53 seconds on Small
and from 10.59 to 9.84 on Medium. With two simultaneous workers,
times went from 4.62 to 4.50 seconds and from 14.52 to 14.42.
Each test used four timed pairs. The graph audits matched ordered inputs
and outputs.

With two workers and a learner, Small took 5.104 versus 4.938 seconds
at the median. Deferred readback won 2 of 2 pairs.
With two workers and a learner, Medium took 16.539 versus 16.513 seconds
at the median. Deferred readback won 1 of 2 pairs.
These times include the final learner updates. The workers followed fixed
saved weights. A live run can publish different weights at different times,
and checkpoint writes, promotion and scoring fall outside this test.

Three attempts to combine requests across workers removed 2.8–5.2%
of dispatches. Each took longer overall. Half precision failed all eight
model checks and changed the top move in 22 of 109,712 comparisons before search.
These trials provide no basis for a further whole-run speedup claim.

### Which GPU changes passed the first checks?

We also tested smaller changes on this Mac with the same PyTorch version.
For each pair we checked decisions, prediction values and learner state
where applicable. This screen compares each candidate with the current
implementation. It sits outside the historical command timings.

- The Apple match evaluator used to reload two players even when both were
  already on the GPU. PyTorch reports `mps:0` for a tensor placed on `mps`.
  With the saved Medium and Large players and no games, three setup checks
  took 129–140 ms each. Reusing the loaded players took 0.4–0.6 ms.
- A separate test changed the order of checkpoint loading. Moving the
  network to the accelerator after loading its weights avoids uploading
  random parameters. Median Small, Medium and Large load times fell from
  27.5, 50.6 and 86.9 ms to 17.2, 34.2 and 65.1 ms. All 36 pairs improved
  and matched on model tensors, predictions and random states. This
  isolates loading a player from checkpoint bytes already in memory.
- The standalone device test used the preview driver for one real AdamW
  update. The Studio subprocess saved 484 ms and the CLI saved 494 ms
  in median paired time. All eight timed pairs improved. Separate checks
  matched the actual update, optimizer state and prediction bytes.
  Preflight before an account-backed build still uses the full optimizer.
- Returning predictions as two separate GPU outputs slowed the Four in
  a Row preview shape and saved at most 15.3 microseconds per request on
  the other shapes. We kept the single output buffer.
- The faster gradient clipping variants that changed the order of reductions
  failed the exact value check. We discarded them. Two alternatives kept the
  original order and matched through nine learning and restore steps per tier.
  The better of those two measured 1.042× on Small and 1.006× on Medium for
  the learner step over six paired trials. Both remain experiments.
- Staging checkpoint transfers and reusing a ZIP writer each helped in
  isolation. For 20 paired publications per tier, the median paired ratio
  for the staged transfer and save was 1.46× on Small and 1.14× on Medium.
  The alternative ZIP writer measured 1.27× and 1.32× in a separate test.
  Both wrote identical bytes. The shipping path still uses PyTorch's public
  checkpoint writer. These files are essential for recovering training.
- Using a reusable transfer buffer to save weights also helped when
  tested together with replay sampling, learning and the final write
  barrier. On Small the whole window fell from 1.999 to 1.882 s
  (8 of 8 pairs faster). On Medium it fell from 3.666 to 3.585 s
  (7 of 8 faster). One more pair per tier checked recovery. All 36
  windows matched the recorded states. Actors and evaluation were
  outside this timing, so the change remains experimental.

### How much did faster handling of custom rules help?

Studio can now check board cells and legal actions in the native search
extension and read small move-score vectors directly in legal action order.
The Python path still supports larger action spaces, custom policy mappings
and installations without the extension.

Across three custom games, the median paired ratio was **1.023×** for the
whole command, including fresh Python imports. The new implementation was
faster in 19 of 24 pairs. Each game had four training seeds (7, 41, 97 and 311)
and both timing orders. Each pair followed an independent check of network
inputs, training data, weights, moves, visits and measurements. Repeating an
order changes timing uncertainty without adding a new training outcome.

| Offline preview | Prior median | New median | Median paired ratio | Pairs faster |
| --- | ---: | ---: | ---: | ---: |
| Orrery | 3.396 s | 3.325 s | 1.024× | 7 of 8 |
| Orrery II | 4.312 s | 4.200 s | 1.031× | 7 of 8 |
| Lanterns | 3.311 s | 3.281 s | 1.020× | 5 of 8 |

These are incremental changes to the current native build measured on the
same M2 Max. The previous historical comparisons cover different work.

### Did spare GPU capacity help?

These checks use fixed workloads. Each ratio divides the control time by
the candidate time within a pair. They are separate from the historical
end-to-end comparison.

- For the built-in game, predicting possible future moves in spare Apple GPU
  slots won seven of eight preview timings. The median paired ratio was
  1.027×, below our 1.03× threshold. Training self-play alone improved
  by 1.064×. Eight timed pairs span four seeds in both orders after four
  separate instrumented checks. They exclude Python startup.
- Two workers sharing the GPU with an active learner benefited more.
  Using the same schedule of model versions, all four pairs per tier
  were faster. The median paired ratios were 1.108× on Small and 1.137×
  on Medium. These trials covered 245 and 112 optimizer updates respectively.
  The preview and training experiments remain outside the normal workflow.
- On Orrery II a Large model could use 24 GPU rows for smaller requests and
  32 otherwise. In two pairs of 84 games at 384 simulations, both paths matched
  on 2,622 decisions and 775,597 network inputs. The paired ratios were
  1.098× and 1.125×. These tests used fixed weights and included graph setup.
  Most smaller graph shapes changed some position values, even in full
  precision. The model’s initial move scores were constant across all
  recorded positions. We tested the same idea on other players below.

### Does changing the batch size change the predictions?

We tested three Large and three Medium checkpoints on every distinct
board from their original evaluations, plus 4,096 positions from legal
random moves for each fixture. For each network we compared the same
inputs at widths 20 and 24 against width 32. The counts include both
candidate widths. We required byte-identical policy logits and values.

| Model | Comparisons | Changed | Median ratio per GPU call |
| --- | ---: | ---: | ---: |
| Large · Four in a Row | 20,316 | 0 | 1.49–1.54× |
| Large · Orrery | 8,938 | 0 | 1.50–1.54× |
| Large · Orrery II | 33,860 | 0 | 1.51× |
| Medium · Four in a Row | 23,584 | 23,584 | Withheld |
| Medium · Orrery | 8,938 | 8,938 | Withheld |
| Medium · Orrery II | 33,860 | 1,214 | Withheld |

The first run stopped when the Medium Four model failed verification
against the CPU, including at the existing width of 32. A diagnostic
confirmed that all three widths passed the same tolerance against the
PyTorch MPS reference used by Studio. The table comes from a second,
exploratory run using that live reference for all six players. It also
reproduced every available Large prediction fingerprint from the first run.

The largest change on Medium was under 0.000008. No change affected the
model’s top unmasked move, but small changes can affect subsequent search.
We excluded all Medium candidates. For the passing Large cases the clock
covers 72 calls per side in four alternating pairs, excluding compilation.
A faster GPU call affects only part of the time spent playing a game.

### Do those smaller batches help over complete games?

We tried two 32-slot self-play workers with learned move scores that varied
from board to board. When a GPU request fit in 24 rows, one version used
a smaller graph. Otherwise it used the regular 32-row graph. A second
version used 20 rows for its smaller requests. All three kept the same
game queue, search budget of 384 simulations and seeds.

| Saved Large model | Games | Decisions | Predictions | Up to 24 rows | Up to 20 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orrery | 84 | 714 | 30,806 | 1.136× | 1.108× |
| Four in a Row | 54 | 1,646 | 107,380 | 1.134× | 1.126× |

The ratios measure self-play throughput in two opposite timing orders.
All eight pairs improved. Each version matched every prediction byte,
move, visit count and training example. The counts include moves still
in progress when the target number of games finished. We included
GPU setup, checks and one refresh using the same weights. The learner
did no updates and the test excluded Python startup and final scoring.
A follow-up used **two different Large models per game**. Each game
already in progress kept its starting model. New games picked up the
replacement weights. Across four timed pairs per design the median
throughput gain was **13.0% for Orrery and 14.6% for Four in a Row**.
All eight pairs improved. With two separate verification pairs included,
the paths agreed over 840 finished games, 15,920 decisions and 1,103,532
neural inputs. We counted each pair once, including work on unfinished
games. The worker followed a fixed publication schedule without concurrent
learning. Periodic checks alone could miss a changed prediction between
checks, so the smaller batches remain experimental.

### Can the CPU work while the GPU evaluates positions?

In a test of the saved Large Orrery II player, the CPU prepared the next
batch of ready positions while the GPU scored the current batch. With 384
simulations per move it took **5.57 s** to search 132 positions, down from
**6.81 s**. All four paired timings improved, with a median paired ratio
of 1.228×. A separate set of 66 positions measured 1.310×. The tests
checked the recorded moves, visits and values and the exact sequence of
requests. Each position came from a different game. They measure a single
decision in each game, excluding startup and score calculation.

A training experiment predicted which rule calls to prepare in advance.
The median ratios were 1.230× and 1.245× on two groups of 32 positions.
The second group moved 10,233 calls off the critical path and ran seven
unneeded calls. Extra calls could change the result of a stateful rules
program. Studio leaves this shortcut off.

## Python versions

For the version check, both offline games ran through the real Studio command on
the CPU. The times below are median compute seconds for the same preview budget,
with three repetitions in the first group and four in the second. This check
preceded the native search measurements above.

| CPython | PyTorch | NumPy | Four in a Row | Lanterns |
| --- | --- | --- | ---: | ---: |
| 3.10.15 | 2.10.0 | 2.2.6 | 2.110 | 1.715 |
| 3.11.18 | 2.10.0 | 2.2.6 | 1.963 | 1.624 |
| 3.12.16 | 2.10.0 | 2.2.6 | 1.967 | 1.709 |
| 3.12.16 | 2.15.0 | 2.5.5 | 1.711 | 1.800 |
| 3.13.18 | 2.15.0 | 2.5.5 | 1.737 | 1.809 |
| 3.14.11 | 2.15.0 | 2.5.5 | 1.734 | 1.833 |
| 3.15.3 | 2.15.0 | 2.5.5 | 1.754 | 1.786 |

Compare interpreters within each library group. Actions and visit counts
matched within groups. Changing the tensor library versions changed some games.
The launcher uses 3.12 and pins the same PyTorch, NumPy and QuickJS versions as the
3.12 development environment. See `tools/benchmark_python.py --help` to repeat
the sweep with installed interpreters.

## Playing strength

The [archived March experiment](research_log.md#2026-03-30---on-the-2-hour-connect-4-curriculum-benchmark-tier-normalized-lag-is-the-best-default-no-bot-controller)
used a two-hour budget. Small, Medium and Large use 160, 256 and 384 simulations
per decision. This makes the score a measurement of the staged player with its
search budget. The project keeps the depth-five opponent out of training and
promotion decisions. It only plays against saved checkpoints afterwards.

The historical target is a final expected score of **0.4141**, from 49 wins,
8 draws and 71 losses, and a normalized area under the curve of **0.3173**.
A win scores one, a draw scores one half and a loss scores zero. The curve holds
each score from the time that checkpoint became available until the next sample.
The clock includes time spent comparing earlier checkpoints to decide whether to
increase network size. The final score uses the last available checkpoint inside
the 120-minute budget, even if a newer model was saved for Bushnell evaluation.

The March experiment trained on MPS with four independent CPU self-play workers.
The new Studio path batches games and can run search on the GPU. Different
concurrency changes the random streams and when new weights enter play.
Scores can vary with the run, hardware and openings. The March final score's estimated between-game standard error is 0.0423,
treating games as independent. This omits variation from retraining, and different
iterations can draw different openings even with the same seed. A single run
cannot prove statistical equivalence.

### First two-hour GPU run

The first Studio run trained on Apple MPS with 16 games in flight. It played
4,820 training games and completed 5,182 optimizer updates. Changes from Small
to Medium and Medium to Large followed updates 3,749 and 4,674. The last
eligible Large model, saved at 119:59, scored **0.4297** from 54 wins, 2 draws
and 72 losses. Its time-averaged score was **0.3455**. The first run sampled
by wall time and used slightly older Medium lag opponents. Both differences
are flagged in Studio.

The separate 500-game Bushnell evaluation used the model saved during final
shutdown, 14 seconds beyond the score cutoff. It produced decision volume
18.1189, tension 0.3638 and an index of 0.0580. No games hit the move cap.
The retrospective strength calculation excludes this later model.

### Optimized two-hour GPU run

The second run used two groups of 32 games for Small and Medium, with a
frozen policy per game. It promoted to Medium after update 204,527, about
80 minutes into the run. The controller kept it on Medium for the remaining
time. At 119:59 its 256-simulation player scored **0.8008** against the same
depth-five opponent, with 100 wins, 5 draws and 23 losses. Its normalized
area under the curve was **0.6861**. The first run and the March trial finished
on Large, with 384 simulations. The checkpoint-dependent opening draws also
differ between these three measurements.

The optimizer and search shared the GPU. The controller used lags of 48 and
96 checkpoints on Small, then 40 and 80 on Medium. To keep the lag comparisons
available, Studio saves weights at each iteration but writes the full replay,
optimizer and recovery state every 100 iterations and at chunk boundaries.
This reduces overhead and increases the amount of work at risk after a crash.

The following counts include only work credited to a completed learner iteration
by the two-hour cutoff. Initial Studio completed 4,812 games and 5,178 optimizer
steps. Optimized Studio completed 132,108 games and 216,766 optimizer steps.
The overall ratios (27.45× and 41.86×) include a different mix of model sizes.
Comparing throughput within a tier controls for network size and search budget.

| Model | Initial games | Optimized games | Games per minute, relative to initial | Updates per minute, relative to initial |
| --- | ---: | ---: | ---: | ---: |
| Small | 2,729 | 117,061 | 16.14× | 20.52× |
| Medium | 1,221 | 15,047 | 10.04× | 10.78× |
| Large | 862 | — | — | — |

These rates count minutes inside training chunks, including startup and shutdown.
The two-hour budget also includes the controller and gaps between chunks.
Total work displayed in the final report includes shutdown and any additional
games collected by then. That gives 132,145 games and 216,781 updates.

The final model played 500 Bushnell games in 35.82 seconds. Player 1 won
483 games. There were 5 draws and 12 Player 2 wins, with 486 distinct move
sequences. All 500 contributed to the means. Decision volume was 3.2739,
tension 0.0303 and the index 0.00842. In 341 games the model rated the
outcome decisive from the first move and never dipped below the 0.85 cutoff.
Those games count as zero effective turns. See the [sensitivity example](bushnell_metrics_calculation.md)
before interpreting that score as a property of the game design.

### A second optimized run reached Large

With training seed 41, Studio moved to Medium after about 30 minutes and
Large after 82. The last eligible model was Large at 119:55, iteration
1,377. It scored **0.7461** from 88 wins, 15 draws and 25 losses. Its
time-averaged score was **0.6892** across the two hours. Both optimized
runs exceeded both March targets. Each used 896 test games across 25
checkpoints and the original opponent seed 7. The change to training seed 41
coincided with a newer build, so this check cannot isolate the effect of
training randomness.

The second run credited 67,987 games and 99,867 optimizer updates to
31,590 complete iterations inside 120 minutes. It reached larger networks
sooner, which helps explain why its total was lower. The following comparison
holds the model size and simulation budget fixed within each row. Rates use
time in training chunks and include their startup and shutdown costs.

| Tier | First Studio games/min | Seed 41 games/min | Game ratio | Update ratio |
| --- | ---: | ---: | ---: | ---: |
| Small | 90.45 | 1,467.04 | 16.22× | 20.79× |
| Medium | 39.56 | 376.48 | 9.52× | 12.76× |
| Large | 16.74 | 133.10 | 7.95× | 8.49× |

At Large the learner spent 1,719.77 seconds waiting for more self-play
data, 77.84% of its timed iterations. Search and training can overlap on
the GPU. The wait measures one consumer of the queue and tells us where to
investigate throughput. GPU utilization requires a separate measurement.

The final report includes shutdown work, bringing its totals to 68,017
games and 99,877 updates. The separate 500-game Bushnell evaluation used
384 simulations per turn. Its mean decision volume was 2.7761 and tension
was 0.0391, for an index of 0.00816. The result belongs to this player
and evaluation setup. It illustrates how much the index can differ from
a longer training run even when the rules stay fixed.

### Rerunning the March recipe

We also trained the March 30 tier-normalized lag recipe once from commit
`b859e413af86` on the same Mac. It ran the chosen training arm alone, with an
MPS learner and four CPU search workers, seed 7 and ten-minute chunks.
The original model files were unavailable. The archival score above remains
the target. This separate trial supplies fresh weights for common openings
and a real count of the training work.

| Work completed by 120 minutes | March rerun | First Studio | Optimized Studio |
| --- | ---: | ---: | ---: |
| Training games credited to completed iterations | 4,237 | 4,812 | 132,108 |
| Learner iterations | 1,883 | 1,689 | 57,436 |
| Optimizer updates | 5,375 | 5,178 | 216,766 |
| Replay samples drawn | 753,024 | 910,208 | 29,312,640 |
| Seconds inside training chunks | 5,404.56 | 6,751.12 | 7,084.55 |
| Seconds spent on promotion checks | 1,759.16 | 445.44 | 110.84 |
| Last model in budget | Medium | Large | Medium |

At equal wall time, optimized Studio credited **31.18× as many games** and
**40.33× as many optimizer updates** as the March rerun. These are throughput
ratios for a changing mixture of model sizes. A promotion check in the March
rerun was still running when the budget expired. Its last eligible model
was Medium at 119:08. Work after 120 minutes counts toward neither the table
nor the matched playing-strength comparison.

| Tier | March games/min | Optimized games/min | Game ratio | Update ratio |
| --- | ---: | ---: | ---: | ---: |
| Small | 70.96 | 1,459.56 | 20.57× | 26.23× |
| Medium | 17.12 | 397.30 | 23.21× | 25.46× |

These rates only use time inside the training chunks. Small used 160 search
simulations per move and Medium used 256. The number of moves per game,
when each model becomes available to the actors and the number of replay
samples available to the learner all affect the ratios. A strict speed test
instead fixes the work, as in the paired preview at the top of this page.

### Playing both seats on the same openings

We froze a common test in advance. The three players each faced the same
deterministic depth-five opponent. We forced three opening moves, then gave
each learned model 384 simulations per decision with no search noise or
sampling. All three faced the same tie-breaking seeds (panel seed 19).
Each opening was played twice with the seats reversed.

| Budget | Openings | March rerun | First Studio | Optimized Studio | Gain over March rerun |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 min | 64 | 15.6% | 27.0% | 66.4% | +50.8 points |
| 60 min | 64 | 35.5% | 48.4% | 77.7% | +42.2 points |
| 90 min | 64 | 45.3% | 48.4% | 79.3% | +34.0 points |
| 120 min | 343 | 38.8% | 45.5% | **80.9%** | **+42.1 points** |

At two hours, the optimized model scored 555 of 686 possible points.
The first Studio player earned 312 and the fresh control 266. Combining
both seats for each opening, optimized Studio scored more than the fresh
March model on 244 openings, the same on 77 and less on 22.

| Seat at 120 minutes | March rerun | First Studio | Optimized Studio |
| --- | ---: | ---: | ---: |
| First player | 28.3% | 28.7% | 77.7% |
| Second player | 49.3% | 62.2% | 84.1% |

A second program checked the checkpoint hashes and ages, replayed all
3,210 games, checked the first terminal positions and recomputed the results.
The last row uses every ordered opening. It describes these trained weights
against one opponent and tie-breaking schedule. It does not measure variance
from retraining. The original March weights were unavailable.

The earlier rows reuse a fixed subset of 64 openings. The latest eligible
checkpoints for March, first Studio and optimized Studio were respectively
28.57, 29.99 and 25.18 minutes at the first cutoff, 59.80, 59.96 and 55.61 at
the second, and 82.76, 89.82 and 86.12 at the third. On those exact 64 openings
at the two-hour endpoint, scores were 43.8%, 52.7% and 87.1%. Compare like
subsets when reading the trajectory. In a follow-up comparison, the optimized
25.18-minute checkpoint scored 66.4% on the same 128 games where the
119.13-minute March checkpoint scored 43.8%. Summing both seats per opening,
Studio led on 30, tied on 23 and trailed on 11. The shorter checks cannot
establish the time it takes to reach a given strength.

### How early did Studio reach the March result?

The follow-up uses all 343 openings in both seats for **each** checkpoint,
including the six scheduled snapshots from the first half hour. A separate
program checked the 4,116 additional games against their saved weights,
actions and first terminal positions. The opponent, tie schedule, scoring
and search depth match the two-hour panel above. The times below include
the controller and use the true age of each model. The scheduled 25- and
30-minute samples arrived after those cutoffs.

| Studio age | Tier | Wins | Draws | Losses | Score | Openings ahead / tied / behind March |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4.997 min | Small | 267 | 64 | 355 | 43.6% | 117 / 140 / 86 |
| 9.998 min | Small | 377 | 49 | 260 | 58.5% | 176 / 102 / 65 |
| 15.002 min | Small | 363 | 46 | 277 | 56.3% | 178 / 97 / 68 |
| 20.000 min | Small | 423 | 30 | 233 | 63.8% | 194 / 102 / 47 |
| 25.177 min | Small | 429 | 64 | 193 | 67.2% | 204 / 80 / 59 |
| 30.175 min | Small | 507 | 33 | 146 | 76.3% | 238 / 70 / 35 |
| 119.989 min | Medium | 542 | 26 | 118 | 80.9% | 244 / 77 / 22 |

The first sample already exceeded the 119.13-minute March result of
38.8%. It had 299 points to March’s 266. Every later measured score was
also higher. This is exploratory evidence from training seed 7 on one game
and one opponent. We had seen smaller comparisons before choosing the
follow-up. We cannot infer the exact minute when Studio caught up or
guarantee the same result from a fresh training run.

### A second run on the same openings

We specified a second training seed and six early samples before starting
the follow-up. There was room for a second Studio run but too little free
space to repeat the historical controller safely. As planned for that
case, the same March player trained with seed 7 remains the reference.
The new Studio build trained with seed 41. The fixed panel used seed 19,
343 ordered openings and both seats. All 4,802 fresh games passed replay
checks, along with 1,372 retained two-hour reference games. Each search
used 384 simulations regardless of network size.

| Studio age | Tier | Wins | Draws | Losses | Score | Openings ahead / tied / behind March |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4.9988 min | Small | 297 | 51 | 338 | 47.0% | 142 / 113 / 88 |
| 9.9981 min | Small | 338 | 53 | 295 | 53.1% | 151 / 120 / 72 |
| 15.0045 min | Small | 395 | 60 | 231 | 62.0% | 194 / 88 / 61 |
| 20.0033 min | Small | 457 | 56 | 173 | 70.7% | 218 / 84 / 41 |
| 25.1395 min | Small | 445 | 47 | 194 | 68.3% | 209 / 87 / 47 |
| 30.1418 min | Small | 471 | 30 | 185 | 70.8% | 216 / 84 / 43 |
| 119.9234 min | Large | 523 | 41 | 122 | 79.2% | 236 / 88 / 19 |

The five-minute player scored 322.5 points against 266 for the March
player. At the two-hour endpoint it scored 543.5 points, compared with
555 for the earlier optimized build. Its score was 81.9% from the first
seat and 76.5% from the second. Its margin over March was positive in
both seats. Those are scores against a fixed opponent, separate from the
Bushnell games where one model takes both seats.

The model published at 20.0033 minutes missed the exact 20-minute cutoff.
Both the 25- and 30-minute slots were also late. The reader distinguishes
sample times from the last checkpoint that was available by a deadline.
A second training seed on a later build gives one additional observation.
It does not replace a second matched March control.

### How much did four fresh starts learn in the first five minutes?

**None of the four players reached the March score at 72 or 144 seconds.
Three did at five minutes.** We picked 72 seconds in advance because it
is one hundredth of a two-hour budget. The target was 266 points in 686
games (38.8%), the score of the March rerun’s last eligible checkpoint at
119 minutes 8 seconds. The optimized two-hour control scored 555 (80.9%).

| Training budget | Seed 7 | Seed 41 | Seed 97 | Seed 311 | Median | At least 266 points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 seconds | 220 | 207.5 | 243 | 155.5 | 213.75 (31.2%) | 0 of 4 |
| 144 seconds | 256 | 257.5 | 239 | 253.5 | 254.75 (37.1%) | 0 of 4 |
| 300 seconds | 357 | 349 | 316 | 249.5 | 332.5 (48.5%) | 3 of 4 |

**Time to match the March score.** Five minutes was the first tested
budget at which a majority reached the target. That is **1/24 of the
two-hour budget**. We did not test between 144 and 300 seconds. One
player still missed at five minutes. This ratio describes a training
budget on a strength test. The command timings above measure the time
to finish a fixed amount of work.

Each column follows one new training run. Even the starts with seeds 7
and 41 used new weights. They can differ from the earlier runs because the
workers collect games and publish new models asynchronously. All 12 players
were Small. The clock included starting the training workers and publishing
the weights. Each row uses the newest model both trained and available by
the deadline. The clock excluded imports, the initial game probe, scoring
and shutdown.

Each player faced the same depth-five opponent on 343 ordered openings
from both seats with 384 simulations per turn. A win earned a point and
a draw half a point. We checked all 8,232 new games and 1,372 control games.
Two of the four five-minute players beat March in each seat separately.
The player from seed 97 made up a small first-seat deficit in the second.
The scores also fell twice between successive checkpoints, by four points
each time. One fixed panel and one March player cannot tell us when either
recipe first reached this score. The result gives no 100× speedup for
training or for the full command.

### Can more games in the first 72 seconds improve play?

Shorter searches improved the median score by **84.75 out of 686 points
(12.4 percentage points)** in four new pairs. Two players reached the
March two-hour score of 266 with shorter searches. None of their four
counterparts did. We trained each pair from the same starting weights,
with 160 or 64 simulations per self-play decision. All eight players
were ready within 72 seconds. Each used 384 simulations in the test.

| Training seed | 160 sims | 64 sims | Change | First seat | Second seat | Openings improved / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 314 | 196 | 256.5 | +60.5 | +14.5 | +46 | 129 / 139 / 75 |
| 159 | 195.5 | 304.5 | +109 | +25.5 | +83.5 | 155 / 115 / 73 |
| 265 | 161.5 | 285.5 | +124 | +31 | +93 | 164 / 127 / 52 |
| 358 | 248.5 | 219.5 | −29 | +2 | −31 | 100 / 114 / 129 |

The seat columns show point changes. Each opening combines both seats.
The shorter searches produced a median **2.90× as many games** and
**2.72× as many optimizer updates** within the same time. Most of the
score difference came in the second seat, including the loss for seed
358. The result met both thresholds set in advance, a gain of at least
three percentage points in the median paired score and improvement on
at least three seeds. We checked all 5,488 games plus the 686 March
control games.

This tests a change in how Studio learns. It does not shorten the measured
time for identical work. Four starts per setting on one game leave open
whether the effect lasts through larger models. Studio still uses the
standard training schedule.

### Did mirrored examples help at 72 seconds?

Three of four players gained points when the learner saw some examples
flipped left to right. The **median paired gain was 47.75 points out of
686 (7.0 percentage points)**. The mean gain was only 12.25 points
(1.8 percentage points) because one player lost 177.5 points.

| Training seed | Ordinary | Mirrored | Change | First seat | Second seat | Openings improved / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 979 | 198.5 | 265.5 | +67 | +25.5 | +41.5 | 148 / 115 / 80 |
| 323 | 265.5 | 294 | +28.5 | +22.5 | +6 | 139 / 95 / 109 |
| 846 | 183 | 314 | +131 | +77.5 | +53.5 | 165 / 107 / 71 |
| 264 | 239 | 61.5 | −177.5 | −32 | −145.5 | 43 / 95 / 205 |

Two mirrored players reached 266, compared with none of the ordinary
players. A score of 265.5 misses the threshold by half a point. The weak
player in the last pair scored 44 points from the first seat and 17.5
from the second. Its 52 wins and 19 draws account for all 61.5 points.
The same training settings gave a wide range of results.

Both players in each new pair started with the same weights and used
64 simulations per self-play decision. For the mirrored player, each
sampled example had an independent half chance of being flipped. We
reversed the board planes, move targets and legal columns together,
keeping the player and value unchanged. Both players used 384 simulations
in the test. The four pairs contributed 5,488 games. We replayed those
games and the 686 March controls.

The trial passed its planned threshold of at least 20.58 points of
median gain and three improved pairs. Four in a Row is symmetric.
For a new design, a reflection can change a move's meaning. Studio
keeps ordinary training examples by default.

### What happened with 32 simulations?

Four further pairs used mirrored examples in both arms. We halved only
the number of training simulations and kept the 72-second cutoff. We
scored all eight players with 384 simulations on the same 686 games.

| Training seed | 64 simulations | 32 simulations | Point change |
| --- | ---: | ---: | ---: |
| 338 | 251 | 290 | +39 |
| 327 | 199 | 376 | +177 |
| 950 | 299 | 251.5 | −47.5 |
| 288 | 295.5 | 313 | +17.5 |

The median paired gain was **28.25 points** or **4.1 percentage points**.
Three of four players improved, meeting the same advance criterion.
Three reached the March score with 32 simulations and two reached it
with 64. One player lost 47.5 points. These four pairs only measure the
first 72 seconds of Small. They tell us little about the later stages
or the time to finish a fixed set of searches. Studio retains the full
multistage schedule.

### Why did one early player score just 61.5 points?

We checked 1,303 common positions after seeing the results, including
343 opening sequences and 960 midgames. The mirrored player trained with
seed 264 still ranked moves differently on different boards. Its
outcome estimates all rounded to **+0.029353**. The first activation
in the part of the network estimating the outcome was zero in every
cell on every board. Each of the 15 other players had at most one
board with no active cell. Differences as small as 0.0000000075
between output values can conceal this problem if we count only
exact matches.

That observation explains the flat estimates. It cannot establish
whether mirroring caused the problem, or how many points the player
lost because of it. All scores above include this player.

### How much the player changes the index

We re-evaluated both final models with 256 and 384 simulations per move, using
two disjoint sets of game seeds. This follow-up came after seeing the original
results. All eight tests used the same design, 18 sampled opening moves,
a 0.85 decisive cutoff, the same reference axes and 500 games per test.
These are the saved shutdown models. The strength tests use earlier weights
inside the time limit.

| Player | Sims per move | Seed | First player wins | Decisive at start | Effective turns | Bushnell index |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First, Large | 256 | 7 | 68.8% | 0 | 22.822 | 0.05844 |
| Optimized, Medium | 256 | 7 | 96.6% | 341 | 4.050 | 0.00842 |
| First, Large | 256 | 19 | 66.8% | 0 | 22.798 | 0.05814 |
| Optimized, Medium | 256 | 19 | 96.0% | 343 | 4.382 | 0.00899 |
| First, Large | 384 | 7 | 60.8% | 0 | 23.918 | 0.05803 |
| Optimized, Medium | 384 | 7 | 97.4% | 388 | 3.178 | 0.00682 |
| First, Large | 384 | 19 | 61.2% | 0 | 23.262 | 0.05602 |
| Optimized, Medium | 384 | 19 | 96.4% | 390 | 3.728 | 0.00714 |

An independent replay checked the rules, all 106,226 moves, visit budgets
and the scores. Of the 65,521 sampled moves, 16,489 differed from what greedy
play would have picked. Retesting each model with its original settings
reproduced the recorded moves and visit counts. The first-player advantage
held across both seeds and search budgets. These are measurements of two
specific players. The gap cannot be attributed to model size alone.

The effective-length rule explains much of the difference. For instance, for
the optimized model with 384 simulations and seed 7, changing the cutoff to
0.90 gives zero games decisive at the start, 7.85 effective turns and an index
of 0.01445. Counting all turns would give 0.03956. The 500 winners and move
sequences stay exactly the same. A designer can [test a saved model](studio.md#test-a-saved-model)
to repeat these comparisons on other games.

## What changed when we changed one rule?

In [Orrery](../examples/orrery-offline.md), you place a stone on one of
three rings. That ring turns one hour clockwise. Three matching stones at
the same hour make a spoke. In the first design one spoke wins. In
[Orrery II](../examples/orrery-ii-offline.md) you need **two at once**.

The original game often looked decided before the second player got a turn.
We trained a fresh model on the revised rule and played another 500 games.
In 481 retests play continued after the first spoke. Its owner eventually
lost **199** of those games. Those counts follow the recorded moves. A player
trained on the other rule could choose differently.

| What we measured | One spoke | Two spokes |
| --- | ---: | ---: |
| Games judged decisive throughout | 458 of 500 | 0 of 500 |
| At least 17 effective turns | 0 of 500 | 483 of 500 |
| Average turns played | 12.876 | 28.118 |
| Average effective turns | 0.916 | 25.560 |
| Distinct move sequences | 35 | 497 |
| Mean decision volume | 1.526 | 102.839 |
| Mean tension | 0.0137 | 0.5346 |
| Bushnell index | 0.00388 | 0.20571 |

**Treat the two-spoke index as provisional.** We replayed all 14,059 moves
through the saved network. It returned the same initial scores for the
36 moves on all 12,834 distinct board inputs. Its estimates of the outcome
varied, and the search also used legal moves and wins. After the opening,
search chose a different move from the network’s initial favorite on
4,900 of 6,528 turns where both had a unique favorite and there was a choice.
The original one-spoke network gave different scores for all 373 distinct
inputs. The contrast could reflect differences in the players as well as
in the rules. You can check the immediate effect of the rule directly.
In game 3 the same ninth move ends the original game and leaves 27 legal
replies under the new rule.

We also checked every recorded board for immediate wins and winning replies.
After the three sampled opening moves there were 12,533 turns in Orrery II
with at least two legal moves. Search took an immediate win on all 459
occasions where one was available. On a further 2,530 turns, some legal
choices would lose now or allow a winning reply and others would avoid
both. It avoided both on 2,507 of those turns. On **6,005 of the 12,533**
turns, multiple moves tied for most visits and their order broke the tie.
Finding a forced win in one move tells us little about longer plans.

Each version used one two-hour Apple GPU run, training seed 7 and a Large
final model. Both seats use the same model within each game. We sampled
the first three moves from the search visits, then picked the most visited
move. Each search used 384 simulations. The table uses evaluation seed 7,
the same normalization for both games and a decisive cutoff of 0.85.
An effective turn count of 17 means the search still saw a close position
on turn 17 or later.

Changing only the evaluation seed to 19 gave indices of **0.00368** and
**0.20603** across a further 500 games each. This checks how much sampled
openings matter. Both players still come from a single training seed per
design. A higher index alone cannot establish that people will enjoy the game.

### What happened with a fresh two-spoke player?

A second two-hour run trained from scratch with seed 41. The game-length
probe kept seed 7. The learner reached Large after starting at Medium.
Over 500 new games with evaluation seed 41, the average last turn rated
close was **26.91**, compared with **25.56** in the first two-spoke run.
The second index of **0.21912** is also provisional.

The network returned a single initial move-score vector across 13,376
different boards in all 14,640 moves. Its outcome estimates still varied.
Search took 395 of 398 immediate wins after the opening and avoided an
immediate loss or winning reply on 2,787 of 2,800 turns with both safe
and unsafe options and no winning move.

We also checked the training checkpoints. We passed the retained examples
from each through its model in training mode, one batch per checkpoint.
Across both training seeds, both sizes and all 1,137 examples, the two
policy channels stayed inactive. The policy loss sent no gradient back
through those channels. Only its final bias received a gradient in the
policy head. This test describes four saved batches. It cannot date the
failure, identify its cause or recover every earlier training update.

### How much comes from the rule itself?

We held each saved model fixed, switched the win condition in the game engine
and ran 500 games per combination. The search used the new win condition
from the first move. For each model all 500 pairs happened to share the
same three opening moves. Comparing the two different models directly
gave zero matched openings, despite their identical seeds.

| Model trained for | One spoke, effective turns | Two spokes, effective turns | Change |
| --- | ---: | ---: | ---: |
| One spoke | 0.916 | 19.258 | +18.342 |
| Two spokes | 13.100 | 25.560 | +12.460 |

Both models played longer with the new rule. Mean tension rose from 0.014
to 1.129 with the first model and fell from 0.606 to 0.535 with the second.
The model trained for one spoke had never learned to play past its original
win condition. The other gave constant initial move scores. Their estimates
may be unreliable under different rules. We kept both crossovers out of the
index comparison. The check replayed all 2,000 games and reproduced four
archived games per model with exact search results.

We recalculated effective turns at cutoffs of 0.65, 0.75, 0.85, 0.90 and
0.95. Both models kept more turns under the revised rule at all five cutoffs.
The increase ranged from 16.54 to 18.95 turns for the first model and
12.37 to 13.36 for the second. The reported indices use 0.85 throughout.

### What if both games start alike?

The original model always opened at Inner 7. We fixed that first placement,
then tried all 35 legal second moves and all 34 legal third moves in both
designs. From move four, each model played both seats with 384 simulations
per decision. We gave every opening the same weight.

In **1,148 of 1,190** pairs, play lasted longer with two spokes. After move
20, the original game was still going in 167 openings and the revised game
in 1,162. Forcing the first three moves changes the sample. We kept these
games out of both Bushnell scores.

To try the experiment, [check the replies](studio.md#try-the-rules-before-training)
on one position, then train both designs and open [Two runs](studio.md#compare-games).
Use **How long do choices matter?** to see how much of the difference stays
when you count every turn played. Model timing and sampled moves can vary
between runs.

## Reproduce

See the [Studio guide](studio.md#reproducing-the-checks-from-a-checkout) for setup.
The historical tools require the original Git object locally. The source export
omits the old history. For a history-independent comparison, run the serial and
batched paths on a single checkout with `tools/benchmark_studio.py`.

In the activated GPU environment, run

```sh
selfplay devices --device gpu
python tools/benchmark_studio_baseline.py --preview --repeat 3 --require-parity
python tools/benchmark_studio_e2e.py --repeat 3 --require-parity
python tools/benchmark_studio_strength.py --root runs --device gpu --workers 4
```

In the locked development checkout, prefix the Python commands with
`uv run --no-sync`. For the fixed-work tools, specify `--device mps` or `--device cuda:0` to test
one accelerator. Use `--search-device cpu` to train on that accelerator and do
search on the CPU. Review `differences` before interpreting any reported ratio.
The staged run takes at least two hours plus Bushnell evaluation and the CPU
reference matches. Keep the accelerator free of competing jobs.

### Optional CUDA graph experiment

On an NVIDIA machine with CUDA-enabled PyTorch, use a frozen Four in a Row
checkpoint to compare eager evaluation with graph replay. For a first check,
run

```sh
python tools/benchmark_cuda_graph.py --checkpoint path/to/final.pt --gpu 0 --games 96 --repeat 1
```

Timing covers loading weights, graph capture, comparing the first two replays
and writing the report. It excludes process startup and the final comparison.
A speed ratio requires at least three graph replays and exact agreement on
recorded games, move counts,
visit vectors and metrics. Use three or more repeats for a timing comparison.
The experiment is isolated from Studio. It does not change training or enable
CUDA graphs in the app. No physical NVIDIA result is available yet.

### Optional CUDA and ROCm overlap experiment

On NVIDIA and AMD machines, [compare eager evaluation with CPU search during
inference](studio-cuda-rocm.md). A separate benchmark checks that recorded
games, search visits, predictions and scores agree before reporting a timing
ratio. The test supports custom games and Four in a Row. CPU fixtures cover
the scheduler and failure cases. We still need physical CUDA and ROCm results.

A [separate learner benchmark](studio-cuda-rocm.md#replay-uploads-during-training)
tests whether page-locked memory speeds up training batches on the same
devices. It runs without a saved model.
