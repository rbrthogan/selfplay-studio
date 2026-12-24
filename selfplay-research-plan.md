# Selfplay Research Plan

**Status:** Refreshed March 30, 2026

This file is the forward-looking research roadmap for `selfplay`.

Retrospective experiment notes, dated findings, and implementation learnings now live in
[`docs/research_log.md`](docs/research_log.md). The production auto-curriculum flow lives in
[`docs/auto_training.md`](docs/auto_training.md).

## Goal

Build an auto-curriculum self-play system that can onboard a new deterministic two-player
perfect-information board game with minimal hand-tuning, then use the shape of training progress as
a signal for game complexity and interestingness.

The broader project goal is unchanged: use that pipeline to evaluate human-designed and
LLM-generated games, not just to solve a fixed benchmark suite.

## Current Baseline

As of March 30, 2026, the project already has the following pieces in place:

- `GameProbe` and `selfplay probe` for cheap game characterization.
- A seven-tier capacity ladder from `Nano` through `XXLarge`.
- Tier config generation and sweep tooling.
- Continuous training as the default pipeline.
- `selfplay train-auto` as the production auto-curriculum entry point.
- Tier-to-tier transfer for staged growth.
- Checkpoint-lag monitoring for curriculum decisions.
- Automatic reference-bot monitoring when a game has a known bot.

The most important current result is that, on the March 30, 2026 two-hour Connect 4 curriculum
benchmark, `tier_normalized_lag` was the best no-bot controller among the tested options. That is
the current default working hypothesis, not the final word.

## Working Assumptions

These are the assumptions the plan should optimize around until new evidence overturns them:

- Wall-clock is the primary budget axis for curriculum benchmarking.
- Reference bots are validation tools when available, but should not be required for the controller.
- Staged growth is a serious default candidate; "start large from scratch" is no longer the safe
  assumption.
- Internal loss and entropy metrics are useful diagnostics, but not yet trusted enough to replace
  lag-based control in production.
- The plan should describe future work only; dated results belong in the research log.

## Priority Roadmap

| Priority | Work Item | Why It Matters | Success Signal |
|---|---|---|---|
| `P0` | Validate `tier_normalized_lag` on a second bot-backed game | Connect 4 alone is not enough to trust the default controller | Same controller is competitive without game-specific tuning |
| `P0` | Clean staged-capacity ablation on starting tier | The current default still does not know the best first tier | A clear recommendation for `Small` vs `Medium` vs `Large` starts |
| `P1` | Improve auto-curriculum observability | `train-auto` is usable, but the dashboard story is still incomplete | Parent-run timeline is easy to inspect and review |
| `P1` | Recalibrate search budgets across tiers | March sweeps suggest search budget is still a major confounder | Revised ladder wins on bot-relative strength per wall-clock |
| `P2` | Expand benchmark set beyond Connect 4 and checkers | The controller needs coverage across more game types | Same recipe survives a broader benchmark mix |
| `P3` | Turn curriculum traces into complexity metrics | This is the bridge to game evaluation and invention | Complexity ranking is stable and informative under fixed budgets |
| `P4` | Meta-learning and cross-game initialization | Valuable, but only after the base curriculum is trustworthy | Faster adaptation on held-out games |

## Phase 1: Make The Auto-Curriculum Default Trustworthy

### 1.1 Validate The No-Bot Controller On Another Game

The highest-priority research task is to validate the current controller on a second game that has a
usable external reference bot. Connect 4 is the current control game, but it is still only one data
point.

Preferred validation properties:

- different horizon from Connect 4
- different draw structure
- stable external opponent
- minimal bespoke tuning

Candidate targets remain:

- Othello
- a bot-backed checkers setup, if we can make the reference path practical
- Hex, if the bot integration cost is acceptable

Success criterion:

- the production `train-auto` recipe can run unchanged or with only probe-derived configuration
- retrospective bot evaluation shows the controller is at least as good as a fixed schedule on
  common-horizon wall-clock AUC and final expected score

### 1.2 Decide The Best Starting Tier

Staged growth looks promising, but "start at the probe tier and promote upward" is still too vague.
The open question is now narrower:

- when should we start at `Small`?
- when should we skip directly to `Medium`?
- is `Large` ever the right starting point on local hardware?

The next ablation should hold these constant:

- game
- wall-clock budget
- search ladder
- replay policy
- promotion controller

and vary only the initial tier and transition path.

Primary metrics:

- benchmark wall-clock AUC
- final reference-bot expected score when available
- time spent per tier
- number of promotions
- useful learner iterations per wall-clock

### 1.3 Finish The Production UX Around `train-auto`

The training flow is already usable from the CLI, but the observability gap is now the limiting
factor for everyday iteration.

Near-term product work:

- stitch stage chunks into one parent-run dashboard timeline
- surface curriculum decisions and promotion reasons more clearly
- make resume state legible from the parent manifest alone
- keep docs aligned with the actual controller defaults

This is not cosmetic. Research throughput depends on being able to review a multi-stage run quickly
without reconstructing it by hand.

## Phase 2: Reduce Confounders In Tier And Controller Experiments

March experiments showed that apparent capacity gains can actually be search-budget effects. That
means tier research is still vulnerable to misattribution.

The next round of controller work should treat these as coupled, but separable, axes:

1. model capacity
2. search budget
3. replay throughput
4. controller dwell / promotion logic

Research rule for this phase:

- do not claim a tier or controller improvement unless search and wall-clock accounting are held
  constant enough to support the claim

Planned outputs:

- a revised default search ladder if the heavier-search recipe keeps winning on wall-clock
- a short benchmark template for staged-vs-fixed comparisons
- explicit guidance on when to compare by learner time and when to compare by true benchmark
  wall-clock

## Phase 3: Reconnect Training To Complexity Measurement

Once the curriculum controller is stable enough to trust, the next goal is to convert run traces
into repeatable complexity signals.

The plan is to use two evaluation modes.

### 3.1 Fixed-Budget Screening

For many candidate games, run a bounded auto-curriculum budget and record:

- tier path taken
- time to first promotion
- time to final plateau
- lag-based strength trajectory
- reference-bot trajectory when available

This is the cheap screening mode for game generation.

### 3.2 Full Benchmark Runs

For a smaller set of promising games, run the full curriculum and extract richer signals:

- maximum tier reached
- dwell time by tier
- benchmark wall-clock AUC
- final external-bot strength when available
- residual policy entropy and value loss as secondary diagnostics

The practical goal is not to estimate a single "true complexity" number. It is to get a stable
ranking that is useful for selecting games worth deeper analysis.

## Phase 4: Expand The Benchmark Suite

The benchmark set still needs broader coverage before the complexity claims are credible.

Priority order:

1. Othello
2. Hex
3. Breakthrough
4. Nine Men's Morris
5. Amazons or another large-action-space stress test

Why these matter:

- Othello gives a strong, well-understood medium-complexity target.
- Hex tests topology and connection-style strategy.
- Breakthrough is decisive and tactically sharp.
- Nine Men's Morris tests multi-phase rules.
- Amazons stresses action-space explosion.

The key requirement is not just adding games. It is validating that the same curriculum logic
survives across different game families without becoming a pile of per-game exceptions.

## Deferred Work

These remain interesting, but they should not be the main focus until the curriculum baseline is
better calibrated:

- replacing lag-based control with internal convergence metrics
- large-scale distributed self-play
- cross-game shared trunks
- Reptile / MAML-style meta-learning
- universal observation encodings aimed at cross-game transfer

Those ideas depend on a trustworthy base pipeline. Right now the leverage is still in getting the
single-game curriculum and benchmark methodology right.

## Next Review Questions

When reviewing this plan, the questions worth answering are:

1. Which second bot-backed game should become the next controller validation target?
2. Do we want the next ablation to optimize for the best starting tier, the best search ladder, or
   the best promotion dwell rule?
3. Is the current plan drawing the line correctly between production defaults and open research?
4. Are any deferred items actually urgent enough to move back into the near-term roadmap?
