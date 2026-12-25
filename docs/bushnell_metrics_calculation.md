# How Studio Calculates the Bushnell Index

For the story behind the metric—and how it helped diagnose a broken opening in
Gyre—read Robert Hogan's [Creative invention with AI](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj).
This page explains the intuition first, then gives the exact equations used in
Selfplay Studio.

### Contents

- [The idea in plain English](#reading-a-studio-result)
- [Worked example (Four in a Row)](#worked-example-four-in-a-row)
- [Step-by-step calculation](#step-by-step-calculation)
  - [1. Generate evaluation games](#1-generate-evaluation-games)
  - [2. Per-turn entropy (breadth of choices)](#2-per-turn-entropy)
  - [3. Per-turn stakes (cost of choosing wrong)](#3-per-turn-stakes)
  - [4. Effective game length (turns that still matter)](#4-effective-game-length)
  - [5. Per-game & aggregate coordinates](#5-per-game-and-aggregate-coordinates)
  - [6. Normalize against Go 9×9 XL & compute the index](#6-compute-the-bushnell-index)
- [Research plotter, multi-step turns & JSON fields](#research-plotter-and-advanced-details)

---

## Reading a Studio result

The Bushnell index captures two things about a game when an AI plays against
itself:

1. **Decision volume:** How many moves does tree search seriously consider on a
   typical turn, multiplied by how many turns the game stays undecided?
2. **Tension:** How much expected score do you lose if you pick a plausible
   alternative instead of the best move, multiplied by how many turns the game
   stays undecided?

Studio averages both raw scores across **all** evaluation games (including
repeated move sequences), divides each average by a fixed reference game, and
takes the **harmonic mean** of the two ratios. Using a harmonic mean means a
game has to score well on *both* axes—high branching with nothing at stake (or
high stakes in a 3-move opening trap) gets pulled down.

**The reference scale:** By default, both denominators come from the
**December 2026 Go 9×9 XL** checkpoint in
[classic-games.json](../src/selfplay/studio/classic-games.json) (500 games at
384 simulations per move). By definition, Go 9×9 XL has ratio `1.0` on both axes
and a Bushnell index of **1.000**. Every game and every model tier divides by
those same two numbers, so scores can exceed `1.0`.

> **Keep in mind:** The index measures the self-play dynamics of a specific
> trained model, search budget, and opening schedule. It does not directly
> measure playing strength or human fun, and win rates do not enter the formula
> (check first-seat vs. second-seat win rates separately for fairness).

### Worked example (Four in a Row)

Here is a two-hour Four in a Row run evaluated over 500 games (values rounded
for display):

| Measurement | Raw mean | Go 9×9 XL reference | Normalized ratio |
| --- | ---: | --- | ---: |
| **Decision volume** | `18.11887` | `187.96696` | `x = 0.09639` |
| **Tension** | `0.36379` | `4.48095` | `y = 0.08119` |

```text
x = mean_decision_volume / reference_decision_volume
y = mean_tension / reference_tension
bushnell_index = 2 * x * y / (x + y)   if min(x, y) > 0 else 0
```

Plugging in `x = 0.09639` and `y = 0.08119` gives **0.08814**.

Studio saves the exact denominators under `reference` and the score under
`bushnell_index` in `summary.json`. Changing the reference in **Compare**
recalculates displayed scores without modifying saved files (runs from the older
August default are automatically shown on the Go 9×9 XL scale). Code lives in
[reporting.py](../src/selfplay/studio/reporting.py),
[human-games.json](../src/selfplay/studio/human-games.json),
[generation.py](../src/selfplay/bushnell/generation.py), and
[metrics.py](../src/selfplay/bushnell/metrics.py).

---

## Step-by-step calculation

### 1. Generate evaluation games

`selfplay bushnell` loads a trained checkpoint and plays evaluation-only
self-play games, writing one JSON object per game to `games.jsonl`. Each turn
records:

- `legal_actions`: legal action IDs (aligned with the arrays below)
- `mcts_visits`: **raw** MCTS visit counts before temperature sampling
- `q_values`: MCTS action values for each legal move
- `value`: root value reported by search
- `action`, `player`, `move_index`, `real_turn_index`, and `action_label`

*(Normally `move_index` and `real_turn_index` match; they differ when one game
turn is factored into multiple sequential model decisions.)*

Two details keep the measurements clean:

- **No exploration noise:** Search runs with `add_exploration_noise=False`, so
  visit counts reflect trained policy and search rather than injected Dirichlet
  noise.
- **Sampled opening, greedy middle/endgame:** Move selection uses
  `temperature = 1.0` for the first `opening_moves` decisions (proportional to
  raw visits) and `temperature = 0.0` afterward (`argmax`). By default,
  `opening_moves` is ~12% of the median decision count across six seeded rules
  checks (rounded, min 1 unless typical games end in 1 decision, max 6, and
  capped by any checkpoint or custom opening limit). Pass `--opening-moves` to
  override or reproduce an exact historical run.

### 2. Per-turn entropy

On each turn, Studio converts positive visit counts (`visits_i > 0`) into a
probability distribution—unvisited legal moves contribute zero mass:

```text
p_i = visits_i / sum(positive visits)
H_turn = -sum(p_i * log2(p_i))      # Shannon entropy in bits (0.0 if no positive visits)
```

*(The legacy diagnostic `effective_branching_factor = 2 ** H_turn` is still
logged as `Average_Effective_Branching_Factor`, but the Bushnell x-axis uses
Shannon entropy `H_turn` directly.)*

### 3. Per-turn stakes

On the same turn, let `Q_best` be the Q-value of the most visited move, and
`V_root` be the visit-weighted average Q-value across all visited moves:

```text
best_index = argmax(mcts_visits)
Q_best = q_values[best_index]
V_root = sum(p_i * q_values_i)
S_turn = Q_best - V_root
```

`S_turn` is not clamped; in normal search it is typically non-negative.

### 4. Effective game length

Effective game length trims the "already-over" tail of a game once search is
permanently convinced of the outcome:

```text
decisive_t = abs(Q_best_t) >= 0.85   # DECISIVE_THRESHOLD = 0.85
```

Studio finds the first zero-based turn index where `decisive_t` becomes `True`
and stays `True` for every remaining turn:

- If such a turn exists: `L_eff = first permanent decisive index` (so if turn
  `0` is already permanently decisive, `L_eff = 0.0`; if turn `3` is,
  `L_eff = 3.0`).
- If the game never becomes permanently decisive: `L_eff = total number of turns`.

<details>
<summary><strong>How sensitive is this to the 0.85 cutoff?</strong></summary>

In one 500-game Four in a Row run, the most visited opening move had `|Q| = 0.87735`
in every game. At cutoff `0.87`, `|Q|` stayed above the threshold for the entire
game in 310 games; at `0.88`, zero games had `L_eff = 0`. Under the standard
`0.85` cutoff, 341 games had `L_eff = 0` (index `0.00975`); raising the cutoff
to `0.90` on those same games gave `0.01590` with fixed references. In Studio,
**Effective length → Explore the cutoff** lets you sweep this threshold live
without changing saved metrics. Comparing games under a different cutoff
requires recomputing the reference games under that cutoff too.

</details>

### 5. Per-game and aggregate coordinates

For each game, average entropy and stakes across all turns, then scale by
effective game length:

```text
H_avg = mean(H_turn)
S_avg = mean(S_turn)

x_raw_game = L_eff * H_avg    # contributes to Mean_Effective_Decision_Volume
y_raw_game = L_eff * S_avg    # contributes to Mean_Tension (alias: Mean_Accumulated_Stakes)
```

*(Unscaled `Mean_Shannon_Entropy` and `Mean_Stakes` are also logged separately
as diagnostics.)*

`aggregate_metrics()` then averages per-game values across the entire run:

- `decision_volume` = mean(`x_raw_game`)
- `tension` = mean(`y_raw_game`)
- `entropy` = mean(`H_avg`)
- `stakes` = mean(`S_avg`)
- `effective_game_length` = mean(`L_eff`)
- Outcome rates from Player 0's perspective: `P0_Win_Percentage`,
  `P0_Draw_Percentage` (includes truncated/no-winner games), `P0_Loss_Percentage`.

### 6. Compute the Bushnell index

Divide by the fixed Go 9×9 XL reference means (`x_ref`, `y_ref`) and take the
harmonic mean:

```text
x = decision_volume / x_ref
y = tension / y_ref
bushnell_index = 2 * x * y / (x + y)   if min(x, y) > 0 else 0
```

In plot summaries this is stored as `points[].decision_tension_harmonic_mean`
and printed in terminal tables as `Harm`.

---

## Research plotter and advanced details

<details>
<summary><strong>Loading inputs &amp; normalizing in <code>tools/plot_bushnell_metrics.py</code></strong></summary>

### Loading inputs for the research plotter

`tools/plot_bushnell_metrics.py` scans `output/bushnell` by default. For each
run directory:

1. If `games.jsonl` exists, it recomputes metrics from the first `max_games`
   rows (default `500`).
2. Otherwise it falls back to `summary.json`.
3. It skips excluded games (`gyre_rob`, `gyre_variant4`).

### Normalizing the research plot

The [research plotter](../tools/plot_bushnell_metrics.py) uses the same fixed
Go 9×9 XL means as Studio even when Go isn't in the plot, so adding a game
never shifts existing scores. Older plots normalized by the maxima within the
plotted set—check `normalization.decision_tension.x_reference_game` and
`y_reference_game` in `game_tension_vs_decision_volume.json` before comparing,
or pass that JSON to Studio with `--reference`.

### Secondary plot

The plotter also renders `stakes_vs_shannon_entropy.png`, normalizing each axis
by the largest entropy and largest stakes among comparison-group games
(`entropy_stakes_harmonic_mean`). Treat this as diagnostic context; the main
Bushnell index is `decision_tension_harmonic_mean`.

</details>

<details>
<summary><strong>Factored turns (Twin Flames)</strong></summary>

### Factored Twin Flames turns

Twin Flames factors a single player turn into up to two sequential placement
decisions for training and search (the opening Black placement is 1 turn; each
subsequent turn has 2 placements sharing the same `real_turn_index`, giving 66
model decisions across 34 real turns on the standard small board).

Before computing length, decisiveness, entropy, stakes, or coordinates, Bushnell
metrics collapse decisions sharing a `real_turn_index` back into one real turn
along the played path:

```text
H_turn = H(a) + H(b | chosen a)
effective_branching_factor_turn = 2 ** H_turn
S_turn = S(a) + S(b | chosen a)
```

Value and `Q_best` for decisiveness come from the first decision (start of the
real turn). Legacy logs without `real_turn_index` group consecutive decisions by
the same player.

</details>

<details>
<summary><strong>Fields to read in <code>game_tension_vs_decision_volume.json</code></strong></summary>

### Fields to read in the summary JSON

Primary fields:

- `normalization.decision_tension`: reference values and reference games
- `plots.tension_vs_decision_volume_human` / `..._with_evolved`: output plots
- `points[].decision_volume` / `points[].tension`: raw axes
- `points[].decision_volume_normalized` / `points[].tension_normalized`: plotted axes
- `points[].decision_tension_harmonic_mean`: final Bushnell index

Diagnostic / legacy fields (not the Bushnell index):

- `Average_Effective_Branching_Factor` (legacy width)
- `Average_Value_Volatility` (legacy volatility)
- `Average_Decisiveness_Percentage` (legacy root-value decisiveness)
- `Mean_Shannon_Entropy`, `Mean_Stakes` (unscaled per-turn averages)

</details>
