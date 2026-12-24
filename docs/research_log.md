# Research Log

This is the working research log for the `selfplay` system. It is meant to capture what actually
happened during development and training, not just the intended design.

The goal is to preserve lessons that should transfer to future games and future agent families.
Entries should prefer concrete observations over vague impressions.

## Related Docs

- Forward plan: [`../selfplay-research-plan.md`](../selfplay-research-plan.md)
- Production auto-curriculum flow: [`auto_training.md`](auto_training.md)
- System architecture overview: [`design.md`](design.md)

## Log Conventions

- `Observation`: what we saw in code, metrics, replays, or wall-clock behavior
- `Interpretation`: what the observation likely means
- `Transfer`: what should carry over to other games or future systems
- `Next`: the follow-up change that now looks justified

## Retrospective Notes Migrated From The Prior Plan Draft

The earlier version of [`../selfplay-research-plan.md`](../selfplay-research-plan.md) had started to
accumulate retrospective implementation notes and sweep learnings. Those belong here instead, so the
plan can stay forward-looking.

### Implementation Snapshot Preserved From The Old Plan

- `GameProbe` and `selfplay probe` were implemented to estimate branching factor, average game
  length, draw rate, and a rough state-space proxy before training.
- The original four-tier ladder was expanded to a seven-tier ladder
  (`Nano -> Micro -> Small -> Medium -> Large -> XLarge -> XXLarge`) because the old ladder was too
  coarse in the higher-complexity range.
- `selfplay sweep` and downstream sweep-analysis tooling were added to compare tier behavior on
  shared plots.
- Early full-tier sweeps were run on tic-tac-toe and Connect 4 to establish baseline ladder
  behavior before the later controller benchmarks.

### Early Lessons Worth Keeping

- Identical plateaus across adjacent small tiers are evidence of false convergence, not proof that
  the smaller tier is sufficient.
- Value-loss behavior is phased: early movement can reflect the policy target shifting rather than
  clean value improvement, so naive plateau tests are unreliable.
- Replay data should survive staged promotions unless there is clear evidence that inherited data is
  actively harmful.
- Some early apparent capacity wins were later shown to be at least partly search-budget effects;
  see the March 22, 2026 tic-tac-toe search-budget entry below.

These notes are intentionally brief because the later dated entries contain the stronger and more
current evidence.

## 2026-03-14 - Promotion gating must be real, not cosmetic

**Observation**

- The current AlphaZero loop now restores the incumbent weights after a rejected challenger.
- This happens in the main training loop, not just in dashboard reporting.
- Rejected challengers therefore do not silently become the next self-play policy.

**Interpretation**

- This is the behavior we actually want from AlphaZero-style gating.
- If promotions do not happen, the incumbent can stall for many iterations even while candidate
  checkpoints continue to be generated.

**Transfer**

- Any future game with many draws or noisy evaluation needs a promotion rule that is strict enough
  to prevent regressions but not so strict that the incumbent never moves.

**Next**

- Keep treating promotion criteria as a first-class research parameter, not a fixed constant.

## 2026-03-14 - Shared evaluation openings matter

**Observation**

- Comparative evaluation was noisier than expected because `vs_previous` and `vs_bootstrap`
  consumed RNG independently.
- That meant different opponent suites could see different random opening plies even when the
  underlying opponent weights were identical.
- Evaluation is now seeded deterministically per `(iteration, game_index, candidate_player)`.

**Interpretation**

- Arena variance was partly coming from different sampled openings, not just different models.
- In a draw-heavy game this can easily hide or invent apparent progress.

**Transfer**

- Comparative arenas for future games should use shared seeds, paired openings, or both.
- If we later add an opening-book mode, the same principle still applies: challenger and incumbent
  should face matched starting positions.

**Next**

- Add a standalone arena command so checkpoint-vs-checkpoint validation does not need to be routed
  through the training loop.

## 2026-03-14 - Draw-heavy replay is probably drowning early signal

**Observation**

- Earlier checkers runs frequently produced roughly `45%` to `83%` draw rates.
- The current heavier MPS run (`checkers-mps-staged-promote3`) logged `32` self-play games on
  iteration 1 with:
  - `draw_rate = 0.78125`
  - `decisive_rate = 0.21875`
  - `truncated_rate = 0.15625`
- Truncated games are currently assigned value target `0`, the same as true draws.

**Interpretation**

- Draws are not useless: the policy head still learns from MCTS targets, and the value head needs
  to understand neutral positions.
- But when weak play and move-limit truncation produce too many zero outcomes, the decisive-value
  signal becomes sparse and easy to swamp.

**Transfer**

- Games with long horizons or natural draw tendencies will likely need replay balancing.
- Truncations should probably be tracked separately from true solved draws in both metrics and
  training policy.

**Next**

- Add outcome-aware replay sampling or per-example weighting.
- Consider distinct handling for truncated games instead of treating them as ordinary draws.

## 2026-03-14 - Loss curves alone are not enough to judge progress

**Observation**

- In the stricter gated runs, training loss sometimes rose even when the candidate looked
  non-losing in arena slices.
- In the current corrected run, iteration 1 training metrics were healthier:
  - `total_loss = 0.3908`
  - `policy_loss = 0.3265`
  - `value_loss = 0.0643`
- We are using `AdamW`.

**Interpretation**

- AlphaZero targets are non-stationary because replay contents and MCTS policies change over time.
- A rising loss can indicate worse fitting, but it does not automatically mean weaker play.
- Arena results remain the real decision signal.

**Transfer**

- For future games, optimize primarily for stable arena improvement, not for a monotonic training
  loss plot.
- Keep losses, replay composition, and arena results visible together.

**Next**

- Continue using the dashboard to show optimization and arena metrics side by side.

## 2026-03-14 - The decisive-game floor was too strict for checkers

**Observation**

- One earlier challenger benchmarked at `4W-18D-2L` over `24` games against the old accepted
  champion under deterministic evaluation.
- On decisive games that is `4/6 = 0.667`, but the older rule required at least `6` decisive games
  before promotion could happen.
- That made the gate reject challengers that were modestly better but still trapped in many draws.

**Interpretation**

- The original promotion rule was too conservative for this game and this compute budget.
- In practice it froze the incumbent too often.

**Transfer**

- Promotion criteria should reflect the expected draw structure of the game.
- A single global arena threshold is not enough; decisive-game minimums matter just as much.

**Next**

- Current long run uses `promotion_min_decisive_games = 3` with a screen before the full arena.

## 2026-03-14 - Random opening plies are not random starting boards

**Observation**

- `random_opening_moves` currently randomizes the first few plies from the standard start state.
- It does not randomize the initial board layout.

**Interpretation**

- Replay and evaluation records should still show the standard initial position even when random
  openings are enabled.

**Transfer**

- If future game research needs true randomized starting states, that should be a distinct feature
  with its own interface and validation rules.

**Next**

- Keep the current opening-randomization mode for now.
- Add a separate starting-position randomizer only if a game specifically benefits from it.

## 2026-03-14 - Local iteration cadence matters

**Observation**

- Heavier local runs on MPS improve signal quality but can slow iteration cadence substantially.
- On the current `checkers-mps-staged-promote3` run, self-play clearly dominates the first-iteration
  wall clock; training is comparatively quick once examples exist.

**Interpretation**

- There is a real local-research trade-off between stronger per-iteration evidence and the ability
  to run many experiments in one evening.

**Transfer**

- Future game onboarding should start with a schedule that is cheap enough to iterate on locally,
  then scale up once promotion and evaluation are behaving sensibly.

**Next**

- If the current schedule remains too slow without producing promotions, reduce self-play or SGD
  before reducing evaluation rigor.

## Open Questions

- Should replay sampling explicitly downweight draws or upweight decisive outcomes?
- Should truncations become a separate target class or at least a separately weighted outcome?
- Should evaluation use paired openings or a small opening book instead of pure random prefixes?
- Should the project grow a standalone `arena` CLI for checkpoint-vs-checkpoint benchmarking?

## 2026-03-15 - Completed promote3 run: one promotion, then stall

**Observation**

- `checkers-mps-staged-promote3` finished `12` iterations with only `1` accepted promotion.
- Iteration `2` promoted, but iterations `3-12` all rejected.
- The accepted checkpoint stayed fixed at iteration `2` for the remainder of the run.
- Self-play remained draw-heavy after the promotion, typically around `56%` to `84%` draws.

**Interpretation**

- The system is not completely broken: it can produce and promote an improved challenger.
- But after that first improvement, later challengers are not finding enough decisive advantage over
  the incumbent to keep moving the frontier.

**Transfer**

- Promotion count is a better top-line health metric than loss alone for this class of system.
- When a run gets exactly one promotion and then stalls, the next changes should target signal
  quality and evaluation legibility, not just more iterations.

**Next**

- Diagnose whether the stall is mainly coming from truncation noise, draw-dominated replay, or both.

## 2026-03-15 - Truncations are still too prominent

**Observation**

- Even after the earlier gate improvements, self-play truncation rates still reached values like
  `0.15625`, `0.125`, `0.21875`, and `0.1875` in later promote3 iterations.
- Evaluation average lengths versus previous checkpoints often sat near the move cap, for example
  around `125` to `145` plies in short screen slices.
- Until now, evaluation summaries did not expose truncated-game counts directly.

**Interpretation**

- Some of the apparent draw volume is likely artificial move-cap truncation rather than meaningful
  neutral play.
- Treating truncated games as ordinary draws makes both training targets and promotion evidence
  noisier than they should be.

## 2026-03-22 - Tier transfer must preserve function without killing new capacity

**Observation**

- The original sweep carry-forward path copied overlapping weights into the larger model and then:
  - zero-padded widened channels and hidden units
  - zeroed the entire residual branch of newly inserted blocks
- That preserved the forward pass at transfer time, but it made the added capacity effectively dead:
  - widened channels were disconnected from the loss
  - inserted residual blocks had exact identity output and zero gradient to their internal weights
- This means the original `micro -> small -> medium -> ...` sweep results were not a valid test of
  true capacity scaling, because the extra width/depth was not being activated correctly after the
  transfer.

**Interpretation**

- There are two different transfer problems:
  - width growth should use a function-preserving widening transform, not zero-padding
  - depth growth in a ResNet should start near identity without zeroing the whole new branch
- For width, the right family of methods is Net2Net / Network Morphism: duplicate parent channels
  and split downstream weights so the represented function is preserved.
- For depth, the right family of methods is residual scaling: keep the new residual block randomly
  initialized, but gate its contribution from `0` toward `1` over a short warmup.
- Exact function preservation on the transfer boundary is useful for testing and debugging, but exact
  equality is not the main objective. The real objective is: start very close to the old function
  while keeping new capacity trainable.

**Transfer**

- Future architecture growth should treat width and depth separately.
- Width growth:
  - use Net2Wider-style duplication and downstream weight splitting
  - do not introduce fresh zero channels into an otherwise trained representation
- Depth growth:
  - inserted residual blocks can start with zero residual scale at transfer step `0`
  - but the branch weights themselves must remain trainable and should be warmed in over the first
    few iterations rather than hard-zeroed
- Any temporary transfer state must survive:
  - run manifest creation
  - checkpoint save/load
  - reference snapshot save/load
  - interrupted resume

**Next**

- The scaler now widens trunk/value dimensions with function-preserving duplication instead of
  zero-padding.
- Newly inserted residual blocks now keep their random weights and use a temporary scheduled
  residual scale:
  - exact identity at transfer step `0`
  - then logarithmic growth from a small scale to `1` over the configured warmup window
- Sweep evidence collected before this fix should not be trusted as a pure test of larger tiers.

**References**

- Net2Net: Accelerating Learning via Knowledge Transfer
  - https://arxiv.org/abs/1511.05641
- Network Morphism
  - https://arxiv.org/abs/1603.01670
- Identity Mappings in Deep Residual Networks
  - https://arxiv.org/abs/1603.05027
- Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks
  - https://arxiv.org/abs/2002.10444
- ReZero is All You Need: Fast Convergence at Large Depth
  - https://proceedings.mlr.press/v161/bachlechner21a.html

**Transfer**

- Any future game with long forced lines or repetition risk should track truncations as a first-class
  outcome in both replay and arena reporting.

**Next**

- Current code now logs truncated counts in evaluation summaries.
- New diagnostic run `checkers-mps-diag-movecap` raises move caps without changing replay sampling.

## 2026-03-15 - Replay now needs outcome-aware diagnostics

**Observation**

- The previous system sampled the replay buffer uniformly, regardless of whether examples came from
  decisive games, true draws, or truncated games.
- That meant a draw-heavy buffer could dominate training even when decisive examples were the scarce
  signal we most needed.

**Interpretation**

- Uniform replay is probably too blunt for this checkers setup.
- We need to know not just how many examples are in the buffer, but what fraction are decisive,
  draw, and truncated.

**Transfer**

- For future games, replay composition should be logged from the start. Otherwise it is too easy to
  misread a “stable” loss curve that is actually fitting mostly neutral outcomes.

**Next**

- Current code now records replay composition metrics and supports `outcome_weighted` replay
  sampling.
- New diagnostic run `checkers-mps-diag-balanced` applies:
  - decisive sampling weight `1.0`
  - draw sampling weight `0.35`
  - truncated sampling weight `0.15`

## 2026-03-15 - Immediate diagnostic experiment plan

**Experiment A: move-cap isolation**

- Config: `configs/checkers_mps_diag_movecap.toml`
- Purpose: test whether higher self-play and evaluation move caps materially reduce truncation and
  improve arena decisiveness without changing replay sampling.
- Success signal:
  - lower `truncated_rate`
  - higher decisive-game counts in `vs_previous`
  - fewer “screen reject with only one decisive game” outcomes

**Experiment B: balanced replay**

- Config: `configs/checkers_mps_diag_balanced.toml`
- Purpose: test whether downweighting draw and truncated examples lets challengers improve more
  consistently after the first promotion.
- Success signal:
  - higher buffer decisive fraction in sampled training data
  - lower value-head stagnation
  - more frequent promotions or stronger `vs_previous` decisive scores

## 2026-03-15 - Canonical state without canonical actions was a real bug

**Observation**

- `encode_state` canonicalizes checkers positions to the side-to-move by rotating the board for
  player `1`.
- Until now, policy targets, legal-action masks, and evaluator logits remained in native action id
  space instead of the same canonical frame.
- That means two equivalent canonical board positions could still be trained against rotated action
  targets depending on which player they came from.

**Interpretation**

- This is a genuine learning bug, not just a tuning issue.
- It weakens policy learning directly and is a better explanation for stalled improvement than “just
  do more SGD”.

**Transfer**

- Any game that canonicalizes the observation must also define how actions and policy vectors are
  canonicalized.
- This belongs in the generic `Game` contract, with identity defaults for games that do not need a
  transform.

**Next**

- The generic `Game` interface now supports canonical action/policy mappings.
- Checkers overrides that mapping with a `180`-degree action transform.
- Re-run diagnostic training from the accepted checkpoint before drawing conclusions about network
  size or optimizer choice.

## 2026-03-15 - Buffer mix and SGD mix are different diagnostics

**Observation**

- Outcome-weighted replay was already implemented, but the training metrics only exposed the raw
  replay-buffer composition.
- That meant we could see a buffer that was `~90%` draws without seeing whether SGD batches were
  still mostly draws after weighting.

**Interpretation**

- Raw buffer composition answers "what data exists"; sampled batch composition answers "what the
  optimizer actually trained on".
- We need both. Otherwise a replay-balancing experiment can appear to do nothing even when the
  sampled batches changed materially.

**Transfer**

- Future games should always log both stored replay mix and sampled replay mix whenever training
  uses anything other than uniform replay.

**Next**

- Training metrics now record `sampled_decisive_fraction`, `sampled_draw_fraction`, and
  `sampled_truncated_fraction`.
- The dashboard now surfaces the decisive share that SGD actually sees.

## 2026-03-15 - True draws and truncations must stay separate in metrics

**Observation**

- Self-play and evaluation metrics were recording truncated games with value target `0`, which meant
  `draw_rate` included both true draws and move-cap truncations.
- We were also logging truncation separately, so the headline draw metric could be misleading.

**Interpretation**

- This made the dashboard harder to trust and obscured whether the system was learning genuinely
  neutral play or just hitting the move cap.

**Transfer**

- Any future game with artificial termination criteria needs "draw" and "truncated" to be distinct
  first-class metrics, even if both currently map to the same value target.

**Next**

- Self-play and evaluation summaries now count only true draws in `draw_rate`.
- Truncations remain tracked independently through `truncated_games` and `truncated_rate`.

## 2026-03-15 - Post-fix diagnostic should re-test promotion before bigger architecture changes

**Observation**

- The canonical-action bug was large enough that pre-fix stalled runs are not trustworthy evidence
  against the current network size or optimizer schedule.
- The one-iteration post-fix smoke run finished cleanly and looked sane, but it was too small to
  judge learning.

**Interpretation**

- The next useful experiment is not "make the network larger" yet.
- It is "repeat the balanced replay diagnostic with the corrected action space and enough volume to
  see whether promotions resume."

**Transfer**

- When a core data/target consistency bug is fixed, re-baseline with the same approximate schedule
  before changing multiple knobs at once.

**Next**

- Run `configs/checkers_mps_postfix_balanced.toml` from the accepted checkpoint at promote3
  iteration `2`.

## 2026-03-15 - The first post-fix challenger promoted immediately

**Observation**

- The first iteration of `checkers-mps-postfix-balanced` promoted against the incumbent from
  promote3 iteration `2`.
- Screen result versus previous was `3W-3D-0L`, which was enough to advance to the full arena.
- Full arena versus previous finished `8W-16D-0L`.
- Full arena versus bootstrap matched that same `8W-16D-0L`.
- The self-play batch for that iteration was healthier than the earlier stalled runs:
  - `24` games
  - `2683` examples
  - `draw_rate = 0.667`
  - `decisive_rate = 0.333`
  - `truncated_rate = 0.0`
- Replay weighting materially changed what SGD saw:
  - raw buffer decisive fraction `0.155`
  - sampled decisive fraction `0.411`

**Interpretation**

- This is the strongest evidence so far that the canonical-action fix addressed a real blocker.
- The weighted replay path is also doing something meaningful now: SGD is training on a much more
  decisive mix than the raw buffer would suggest.
- The system still draws a lot, but it is now capable of producing a challenger that beats the
  incumbent decisively enough to promote under a non-trivial arena.

**Transfer**

- When policy targets are coherent, even a modest network and local MPS budget can resume visible
  progress.
- Outcome-weighted replay is easier to trust once sampled-batch composition is logged explicitly.

**Next**

- Let the post-fix run continue for several more iterations before deciding whether larger model or
  search changes are necessary.

## 2026-03-16 - Connect 4 is a useful control game for the generic pipeline

**Observation**

- Connect 4 was added as a plug-and-play game with its own renderer and then run through the same
  self-play, training, replay, and dashboard pipeline as checkers.
- A quick `30`-iteration local run finished with no draws and no truncations, and a deeper `64`
  iteration run on MPS produced `640` self-play games and `11,273` training examples.
- In the deeper run, the accepted checkpoint at iteration `63` remained clearly strong in a larger
  post-hoc arena:
  - `61W-0D-3L` versus random over `64` games
  - `50W-0D-14L` versus bootstrap over `64` games

**Interpretation**

- The current generic AlphaZero loop is not only "working for checkers"; it transfers cleanly to a
  second game with different move structure and a much shorter horizon.
- Connect 4 removes most of the draw-heavy and move-cap pathology that dominated recent checkers
  diagnosis, so it is a better control environment for validating generic training and evaluation
  mechanics.

**Transfer**

- Future game onboarding should include at least one decisive, short-horizon control game so
  generic pipeline bugs can be separated from game-specific pathologies.
- Connect 4 is a good default benchmark for validating new self-play, replay, promotion, and
  dashboard changes before drawing conclusions from draw-heavy games.

**Next**

- Keep using Connect 4 as the first end-to-end validation target when promotion logic or generic
  training infrastructure changes.

## 2026-03-16 - Promotion should be confidence-based and budget-aware

**Observation**

- The old gate made a binary decision from a fixed local arena slice using a threshold on
  `vs_previous` score.
- In the deeper Connect 4 run, iteration `64` was rejected in-run after going `3W-0D-5L` in the
  built-in `8`-game arena against the accepted iteration `63`.
- A larger post-hoc rematch on the same checkpoints told a different story:
  `35W-1D-28L` over `64` games, which is a match score of `55.6%` on decisive games and `55.5%`
  on per-game points.

**Interpretation**

- The problem was no longer "the candidate cannot beat the incumbent"; it was "the arena sample is
  too small to distinguish a modest edge from noise."
- A fixed small arena can reject challengers that are probably better, especially once models are
  close and improvements become incremental rather than dramatic.

**Transfer**

- Promotion should ask whether the observed edge is statistically separated from the no-edge
  baseline, not just whether one short slice happened to clear a hard threshold.
- Evaluation should keep sampling until either the confidence interval separates or the configured
  budget is exhausted, then fall back to the best point estimate.
- Score intervals and Elo-style intervals should be logged and shown in the dashboard so promotion
  decisions are explainable after the fact.

**Next**

- The default promotion mode is now confidence-based, with batched arena expansion, score/Elo
  interval reporting, and a max-budget point-estimate fallback.
- Re-run deeper Connect 4 training under the new gate and compare promotion stability against the
  earlier fixed-sample run.

## 2026-03-17 - The XL checkers run looks underpowered no longer, but the ablation is not clean

**Observation**

- The current `checkers-xl` run has reached accepted iteration `168` after `13.65` hours, which is
  about `4.82` minutes per iteration on local MPS.
- The latest accepted checkpoint is materially ahead of the run-start anchor:
  `17W-5D-0L` over `24` games at iteration `168`.
- It is still moving late in training rather than stalling early.
  The run has logged `84` accepted promotions through iteration `169`, including `23` promotions in
  the late `126-169` window.
- Optimization looks much healthier than in the earlier compact checkers runs:
  - `total_loss` fell from `1.103` at iteration `1` to `0.525` at iteration `168`
  - `policy_loss` fell from `0.830` to `0.357`
  - `value_loss` fell from `0.273` to `0.168`
- The minima for total, policy, and value loss all occurred at iteration `169`, not early in the
  run.
- Start-anchor strength kept improving deep into training.
  The rolling `10`-evaluation average for `vs_bootstrap` win rate rose from about `0.404` by
  iteration `25` to about `0.558` by iteration `150`.
- The latest accepted promotion was still positive against the previous incumbent:
  `6W-14D-3L` at iteration `168`, a promotion score of `0.5625`.
- Long-horizon noise is reduced but not gone.
  In the late `126-169` window, self-play still averaged `0.160` truncated rate and `121.6` plies.

**Interpretation**

- This run does not look oversized in the simple sense of "more model than the training signal can
  use."
  Losses are still falling, the start-anchor gap is still widening, and accepted improvements are
  still arriving late.
- The earlier compact post-fix checkers models were probably leaving strength on the table.
- But this is not yet a clean model-size-only result.
  Relative to the earlier `64x4` run, `checkers-xl` also changed:
  - batch size from `64` to `128`
  - value/policy head size from `128` to `256`
  - run length from `50` iterations to `200`
- That means the current evidence is "the earlier setup was too small and/or too optimization-light"
  more than "depth alone was the bottleneck."
- The promotion gate is still budget-limited.
  Only `4` of the `84` promotions were confidence-separated; the other `80` advanced on
  max-budget point estimates.
  So the frontier is still moving through many small, noisy steps rather than through clearly
  separated jumps.

**Transfer**

- In draw-heavy games, larger networks can make optimization look much more normal without obviously
  overfitting.
- But architecture claims should not be trusted unless replay, search, and sampled SGD budget are
  matched too.
- "Oversized" should be judged on stable arena gain per unit compute, not raw parameter count.
  On cadence alone, XL is expensive: roughly `2.4x` slower per iteration than the earlier `64x4`
  run.

**Next**

- Run a clean ablation that holds search, replay weighting, and sampled examples per iteration
  fixed while varying only network depth/width.
- Benchmark accepted XL iteration `168` in a post-hoc arena against the accepted `64x4` and strong
  `32x2` checkpoints before making XL the default checkers recipe.

## 2026-03-22 - Tic-tac-toe medium behavior is mostly reproducible with a small model plus more search

**Observation**

- We ran a direct search-budget ablation from the completed transfer-fixed `tictactoe/small`
  checkpoint:
  - control branch: same small model, same replay buffer, `64` MCTS simulations, resumed for
    iterations `501-600`
  - search-heavy branch: same small model, same replay buffer, `200` MCTS simulations, resumed for
    iterations `501-600`
- We compared those branches against the first `100` iterations of the transfer-fixed
  `tictactoe/medium` run.
- The `small + 200 sims` branch matched the `medium` tier surprisingly closely:
  - value loss over the last `10` iterations:
    - `small + 64 sims`: `0.155`
    - `small + 200 sims`: `0.062`
    - `medium`: `0.057`
  - policy loss over the last `10` iterations:
    - `small + 64 sims`: `0.757`
    - `small + 200 sims`: `0.713`
    - `medium`: `0.697`
  - self-play policy entropy at branch start:
    - `small + 64 sims`: `0.741`
    - `small + 200 sims`: `0.628`
    - `medium`: `0.596`
- The immediate entropy drop happened before the branch had time to materially retrain, so it is a
  direct search-budget effect.
- The value-loss improvement then followed over the next `100` iterations, which is consistent with
  stronger search producing better self-play targets and state distributions even though the value
  target itself is still just game outcome.
- All three branches remained flat on sparse `lag_10` monitoring (`0.5` throughout), so this
  ablation was informative about optimization and target quality, not decisive playing strength.

**Interpretation**

- The earlier "medium breakthrough" signal in tic-tac-toe was not primarily a larger-network
  effect.
  A small model with more search reproduced most of the same loss and entropy behavior.
- That strongly suggests the smaller tiers were search-limited, not just model-limited.
- The most plausible ladder-level reading is that the current sweep recipe is under-searching more
  broadly, not just at the `small -> medium` boundary.
- For simple games, the current tier ladder is probably under-spending on search in the lower
  tiers.
  The network can make better progress if MCTS sharpens the policy target more aggressively.
- The result does not prove that architecture is irrelevant.
  A bigger model may still matter later or on harder games, but in this case search budget explains
  most of the observed medium-tier change.

**Transfer**

- The autotuned AlphaZero ladder should not assume that search can scale gently with model size.
  On some games, small models may need relatively heavy search to generate learnable targets.
- The working default should probably move toward more search at every tier, with the largest
  relative increases in the smaller tiers.
- Value-loss drops observed after a tier jump should not be attributed to model size unless search
  and replay conditions are controlled.
- For efficiency tuning, the relevant comparison is gain per wall-clock:
  - `small + 64 sims`: about `2.18s` per iteration
  - `small + 200 sims`: about `4.21s` per iteration
  - `medium`: about `7.04s` per iteration
  On tic-tac-toe, `small + 200 sims` reached near-medium optimization behavior at materially lower
  cost than `medium`.

**Next**

- Repeat the same ablation on Connect 4 before changing the default ladder, since tic-tac-toe is
  short and near-solved.
- Draft a revised tier ladder with higher search budgets across all tiers, with lower-capacity
  models getting more search relative to their size.
- Validate that revised search-heavy ladder on Connect 4 before treating it as the default
  autotuned recipe.
- Add a plot or dashboard view that can compare branch experiments against tier runs on aligned
  local iteration axes.

## 2026-03-25 - Higher search appears to improve wall-clock learning on tic-tac-toe, but lag-10 could not validate strength

**Observation**

- We ran a boosted-search tier sweep on tic-tac-toe using the revised MCTS ladder
  (`64, 96, 160, 256, 384, ...`) and compared it against the earlier transfer-fixed baseline on
  cumulative iteration wall time.
- On that wall-time-aligned comparison, the boosted-search run reached lower value loss, lower
  policy loss, and lower policy entropy earlier than the older search recipe.
- The proxy curves then moved back toward a similar regime later in training rather than opening a
  dramatic permanent gap on those metrics alone.
- The old sparse `lag_10` monitor remained too flat and too noisy to decide whether the faster
  early learning translated into stronger final play.

**Interpretation**

- This is a plausible case where wall-clock sample efficiency improved even though the later proxy
  metrics did not separate cleanly.
- In self-play, that kind of earlier improvement can matter in a compounding way because the system
  then spends more of the run generating training data from stronger play.
- But the available monitor at the time (`lag_10`) was too weak to prove the final-strength claim.

**Transfer**

- Wall-clock-aligned comparisons are more informative than raw iteration-count comparisons when a
  change alters search budget and therefore per-iteration cost.
- Faster early improvement in self-play should be treated as a potentially real strength advantage,
  not dismissed just because later loss curves become visually similar.
- That said, proxy curves are not enough: a fixed external reference is needed to make strong
  claims about final playing strength.

**Next**

- Prefer bot/reference evaluation over lag-only monitors when comparing tier ladders or search
  budgets.
- Re-run the search-heavy sweeps under bot evaluation so the strength question is measured against
  a stable opponent rather than a moving lag checkpoint.

## 2026-03-26 - Reference bots are now the default useful monitor, and the active search-heavy sweep is Connect 4 only

**Observation**

- The tier builder now selects `evaluation.reference_bot = "auto"` for games that have a known
  reference bot and disables checkpoint-lag monitoring in those cases.
- Regenerated tic-tac-toe sweep configs immediately produced `vs_bot` metrics against the perfect
  minimax bot, which confirmed that the new evaluation path was live and much more informative than
  the previous `lag_10` monitor.
- After that confirmation, the search-heavy sweep was restarted again as Connect 4 only so that
  the remaining local compute would be spent on the more informative game.
- Current active run root: `runs/sweeps_500_searchboost_20260324`.
  At the time of this entry it contained only Connect 4 tiers, with:
  - `nano`, `micro`, `small`, and `medium` completed
  - `large` running
- All completed Connect 4 tiers in that sweep are logging `vs_bot_*` evaluation metrics against
  the `connect4_depth5` alpha-beta bot.

**Interpretation**

- A fixed reference bot is materially more useful than `lag_10` for tier and search-budget
  experiments.
- Tic-tac-toe remains useful as a fast sanity check, but once the generic lesson is visible it is
  not the best place to spend the main experimental budget.
- Connect 4 is currently the right game for deciding whether the heavier-search ladder is actually
  a better default recipe per unit wall-clock.

**Transfer**

- Whenever a reasonable reference bot exists, it should be the default external monitor for sweep
  analysis.
- Lag-only monitoring is still useful for invented games with no bot, but it should not be treated
  as equivalent evidence when a stable external opponent is available.
- Short solved or near-solved games are good for fast iteration, but they should hand off quickly
  to a more informative control game once the main mechanism is understood.

**Next**

- Let the Connect 4 search-heavy sweep finish through `large`.
- Compare old-search and boosted-search Connect 4 runs on wall time using the bot monitor rather
  than `lag_10`.
- Decide whether the boosted search ladder should replace the previous default based on bot-relative
  strength gained per unit wall-clock.

## 2026-03-28 - Continuous Connect 4 training works, and staged capacity looks promising over a 1-hour wall-clock budget

**Observation**

- We ran a fixed-budget Connect 4 benchmark in continuous mode with bot evaluation scheduled from a
  sidecar roughly every 5 minutes.
- Three 1-hour arms were compared:
  - `Medium` from scratch for 60 minutes
  - staged `Small 10m -> Medium 20m -> Large 30m`
  - `Large` from scratch for 60 minutes
- All three arms produced usable training traces, checkpoints, and external bot evaluations against
  the `connect4_depth5` reference bot.
- On the last completed bot evaluation for each arm:
  - `Medium 60m` finished around expected score `0.156`
  - staged `Small -> Medium -> Large` finished around expected score `0.250`
  - `Large 60m` finished around expected score `0.188`
- The staged arm also reached the lowest policy loss by the end of the 1-hour comparison, while
  `Medium` from scratch accumulated many more learner iterations than either arm involving `Large`.

**Interpretation**

- The continuous pipeline is now viable for this style of wall-clock benchmarking.
- For Connect 4 on current hardware, staged growth looks more useful than jumping straight into a
  large model from scratch.
- This is consistent with the idea that a smaller or medium model can generate stronger data
  earlier per unit wall-clock, then hand off that competence to a larger model later.
- The result is directionally encouraging, but it does **not** yet tell us the best curriculum.
  The open question is now more specific: what tier should we start from, and what signal should
  trigger each transition?

**Transfer**

- The practical value of staged training now looks real enough to treat as a serious default
  candidate rather than just an implementation curiosity.
- Starting too small is still likely to waste time, while starting too large appears to spend too
  much wall-clock on slow early learning.
- The promising regime is probably "start at a competent middle tier, then grow when progress
  flattens or when the larger model becomes cost-effective."
- Transition policy is now the main unknown:
  - fixed wall-clock durations may be good enough
  - but performance-triggered transitions may be better if they can be made robust

**Next**

- Treat staged growth as a promising strategy for Connect 4 and similar games under tight local
  hardware limits.
- Determine the best starting tier for the staged curriculum rather than assuming `Small`.
- Determine the best transition rule:
  - fixed time budget
  - fixed iteration budget
  - or a metric-triggered rule based on external bot progress or another stable monitor
- Re-run the staged-vs-scratch comparison after the next round of efficiency work so the curriculum
  search is not confounded by avoidable systems overhead.

## 2026-03-30 - On the 2-hour Connect 4 curriculum benchmark, tier-normalized lag is the best default no-bot controller

**Observation**

- We ran a 4-arm, 2-hour staged-curriculum benchmark on Connect 4 in continuous mode with bot
  evaluation done retrospectively from saved checkpoints rather than inline during training.
- The compared controllers were:
  - fixed `%` wall-clock schedule
  - tier-normalized lag schedule
  - wall-clock lag schedule
  - hybrid bounded plateau
- The first retrospective plot was misleading on the x-axis because it used accumulated training
  time and dropped the controller / lag-eval gaps between chunks.
- After rebuilding the comparison on true benchmark wall-clock and normalizing AUC to the common
  `120m` horizon, the ranking was:
  - `tier_normalized_lag`: `AUC120 = 0.3173`, final expected score `0.4141`
  - `fixed_percent`: `AUC120 = 0.3130`, final expected score `0.3789`
  - `wallclock_lag`: `AUC120 = 0.3116`, final expected score `0.2773`
  - `hybrid_bounded_plateau`: `AUC120 = 0.2728`, final expected score `0.3047`
- The top three controllers were fairly close on AUC, but `tier_normalized_lag` had both the best
  common-horizon AUC and the best final score.

**Interpretation**

- The main lesson is not that complicated hybrid logic won. It did not.
- The robust default is to promote based on tier-relative checkpoint lags rather than fixed
  wall-clock alone or a more brittle health-gated plateau controller.
- This is especially useful because it stays bot-free for the actual transition decision, which is
  the requirement for games where no external bot exists.
- A fixed external bot remains valuable as validation when available, but it should not be required
  to run the curriculum itself.

**Transfer**

- For no-bot games, the default internal curriculum signal should be tier-normalized lag rather
  than the old fixed `lag_10` style monitor.
- The practical default horizons are:
  - `lag_short = 2 x replay_window_iterations`
  - `lag_long = 4 x replay_window_iterations`
- This errs on the side of longer, more stable horizons and avoids the short-lag noise we saw
  earlier.
- Bot-progress plots and AUC comparisons should use benchmark wall-clock, not just accumulated
  learner time, whenever controller overhead can differ across arms.

**Next**

- Treat tier-normalized lag as the default no-bot curriculum controller unless a later benchmark
  clearly beats it.
- Validate the same controller on another game with a bot, then carry it unchanged into games that
  do not have bots.
- Keep retrospective bot evaluation as the comparison path for curriculum benchmarks; do not put
  bot eval back into the live controller loop.
- Write user-facing documentation for the production auto-curriculum flow so standard training no
  longer depends on benchmark-specific knowledge.
