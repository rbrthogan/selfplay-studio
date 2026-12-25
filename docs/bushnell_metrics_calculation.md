# How Studio calculates the Bushnell index

Robert Hogan’s [Creative invention with AI](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj)
explains why he developed the index and how he used it to test new games.
This guide covers the calculation in the current version of Studio.

## Reading a Studio result

The Bushnell index combines two measurements of a player’s self-play.
**Decision volume** grows when search seriously considers several moves.
**Tension** grows when the most visited move has a higher estimated value
than the visit-weighted average. Both include the length of time the game
remains undecided. Model strength, search settings and the opening schedule
can change the result for the same design.

Studio averages each raw measurement over **all** evaluation games, including
repeated sequences. It divides each mean by a fixed reference and takes the
harmonic mean of the two ratios. A low ratio on one axis pulls the index down.

The default reference is the **December 2026 Go 9×9 XL** result from the
[classic games](../src/selfplay/studio/classic-games.json). It covers 500
games with 384 simulations per move. Both ratios for that checkpoint are
exactly 1, so its Bushnell index is **1.000**. The same two denominators
apply to all games and model sizes. A score can exceed 1.

Here is a two-hour Four in a Row run with 500 evaluation games. Numbers are
rounded for display.

| Measurement | Raw mean | Studio default reference | Ratio |
| --- | ---: | --- | ---: |
| Decision volume | 18.11887 | Go 9×9 XL · 187.96696 | 0.09639 |
| Tension | 0.36379 | Go 9×9 XL · 4.48095 | 0.08119 |

```text
x = mean_decision_volume / reference_decision_volume
y = mean_tension / reference_tension
bushnell_index = 2 * x * y / (x + y) if min(x, y) > 0 else 0
```

This example scores **0.08814**. A non-positive coordinate gives zero. Studio
saves the exact denominators under `reference` and the result under
`bushnell_index` in `summary.json`. If you change the reference, **Compare**
recalculates every displayed index using the selected run’s denominators.
Studio also recalculates results that used the old August default from their
raw means. It preserves custom references and leaves saved files unchanged.
With no valid reference, compare the raw axes.

[Studio reporting](../src/selfplay/studio/reporting.py) reads the
[default reference values](../src/selfplay/studio/human-games.json).
[Generation](../src/selfplay/bushnell/generation.py) and
[metrics](../src/selfplay/bushnell/metrics.py) supply the shared calculations
below. Sections 2 and 8 explain how the separate research plotter chooses its
input files and scale.

## 1. Generate Evaluation Games

`selfplay bushnell` loads a checkpoint and plays evaluation-only self-play games. The generated
record for each game is written as one JSON object per line in `games.jsonl`.

For each turn, generation logs:

- `legal_actions`: legal action ids, in the same order as the arrays below
- `mcts_visits`: raw MCTS visit counts for those legal actions
- `q_values`: MCTS action values for those legal actions
- `value`: root value reported by search
- `action`: selected action
- `player`, `move_index`, `real_turn_index`, and `action_label`

`move_index` counts the decisions encoded for AlphaZero. `real_turn_index` counts turns in the
rules of the game. These are normally identical, but they differ when a real turn is factored into
multiple model decisions.

Two details matter for the metric:

- Visit counts are raw legal-action counts before temperature is applied to pick the move.
- Search runs with `add_exploration_noise=False`, so the distribution reflects the trained policy
  and search, not forced evaluation noise.

The move-selection temperature only affects which game line is played:

- `temperature = 1.0` while `move_index < opening_moves`
- `temperature = 0.0` after that

Standard evaluation samples about 12% of the median decision count in six
seeded random rules checks, rounded to the nearest whole decision. Only
completed games contribute. Use at least one decision unless the typical
game ends in a single decision, and at most six. With no completions use
one. The checkpoint cutoff or custom design can set a lower limit, including
zero. Studio reuses its validation games across all checkpoints. Standalone
checkpoint evaluation runs the checks once unless `--opening-moves` is set.
An explicit count bypasses the heuristic. To reproduce a historical score,
pass its saved `opening_moves` along with the same model, seed and search budget.

## 2. Load inputs for the research plotter

`tools/plot_bushnell_metrics.py` scans run directories under `output/bushnell` by default.

For each run directory:

1. If `games.jsonl` exists, the plotter recomputes metrics from it.
2. It uses only the first `max_games` rows. The default is `500`.
3. If `games.jsonl` is absent, it falls back to `summary.json`.
4. It skips excluded games: `gyre_rob` and `gyre_variant4`.

This means the plot should be treated as a recomputation from the first 500 game records whenever
the raw game log is available.

## Factored Twin Flames Turns

Twin Flames remains factored into sequential placement decisions for training and search. Bushnell
metrics collapse those records back into real player turns before calculating game length,
decisiveness, entropy, stakes, or the aggregate coordinates.

The opening Black placement is one real turn. Every later player turn contains up to two placement
decisions and both records receive the same `real_turn_index`. On the standard small board with four
blockers, a complete game therefore has 66 model decisions but 34 real turns.

For a factored real turn with decisions `a` and `b` on the played path:

```text
H_turn = H(a) + H(b | chosen a)
effective_branching_factor_turn = 2 ** H_turn
S_turn = S(a) + S(b | chosen a)
```

This is the chain-rule, pathwise estimate available from normal evaluation logs. It measures the
conditional second placement actually reached; it does not run extra counterfactual searches after
every possible first placement. The turn's value and best-move Q for volatility and effective-length
calculations come from the first decision, which is the state at the start of the real turn.

Legacy Twin Flames logs without `real_turn_index` are handled by grouping consecutive decisions by
the same player. Other games retain their existing one-record-per-turn behavior.

## 3. Per-Turn Entropy

For a turn, the code converts positive visit counts into a probability distribution. A positive
visit count means `visits_i > 0`, so the move received at least one MCTS visit. Moves with
`visits_i == 0` remain legal moves, but they contribute no probability mass to these calculations.

```text
p_i = visits_i / sum(positive visits)
```

If no legal move has a positive visit count, entropy is `0.0`.

The turn entropy is Shannon entropy in bits:

```text
H_turn = -sum(p_i * log2(p_i))
```

The older effective branching factor diagnostic is:

```text
effective_branching_factor = 2 ** H_turn
```

That diagnostic is still reported as `Average_Effective_Branching_Factor`, but it is not the x-axis
used by the current Bushnell plot.

## 4. Per-Turn Stakes

For the same turn, the code finds the Q-value attached to the move with the highest raw visit count:

```text
best_index = argmax(mcts_visits)
Q_best = q_values[best_index]
```

The root search value is the visit-weighted average Q-value over the same positive visit counts:

```text
V_root = sum((visits_i / sum(positive visits)) * q_values_i)
```

The turn's stakes are:

```text
S_turn = Q_best - V_root
```

The implementation does not clamp this value. In normal search output it should usually be
non-negative, but the formula itself is exactly the difference above.

## 5. Effective Game Length

Effective game length removes the tail of a game after search believes the result is permanently
decisive.

For each turn:

```text
best_abs_q_t = abs(Q_best_t)
decisive_t = best_abs_q_t >= DECISIVE_THRESHOLD
```

`DECISIVE_THRESHOLD` is currently `0.85`.

The code finds the first zero-based turn index where `decisive_t` is true and stays true for every
later turn. If that index exists:

```text
L_eff = first permanent decisive index
```

If the game never becomes permanently decisive:

```text
L_eff = number of turns
```

This is intentionally written as an index because that is what the code returns. If turn `0` is
already permanently decisive, `L_eff` is `0.0`; if turn `3` is the first permanent decisive turn,
`L_eff` is `3.0`.

**How sensitive is this to the cutoff?** In one 500-game Four in a Row run,
the most visited opening move had an absolute value of 0.87735 in every game.
At 0.87, the value stayed above the cutoff for the rest of 310 games. At 0.88,
the opening alone ruled out a zero effective length in all 500. The standard
0.85 cutoff gave 341 games of zero effective length and an index of 0.00975.
At 0.90 the same games would give 0.01590 with both reference values held
fixed. Studio's **Effective length → Explore the cutoff** shows this diagnostic
without changing the score. Comparing games under a new definition would
also require recalculating the reference games under that definition.

## 6. Per-Game X And Y

For each game, the code first averages the per-turn components across all turns in the game:

```text
H_avg = mean(H_turn)
S_avg = mean(S_turn)
```

Then it scales both by effective game length:

```text
x_raw_game = L_eff * H_avg
y_raw_game = L_eff * S_avg
```

In code and JSON output:

- `x_raw_game` contributes to `Mean_Effective_Decision_Volume`
- `y_raw_game` contributes to `Mean_Tension`
- `Mean_Accumulated_Stakes` is currently a compatibility alias for `Mean_Tension`

The mean entropy and mean stakes are also reported separately as `Mean_Shannon_Entropy` and
`Mean_Stakes`, but those are unscaled components. They are not the main x/y plot coordinates.

## 7. Aggregate Raw Game Coordinates

For a run, `aggregate_metrics()` averages the per-game values:

```text
raw_x = mean(x_raw_game over games)
raw_y = mean(y_raw_game over games)
```

The run point stores:

- `decision_volume = raw_x`
- `tension = raw_y`
- `entropy = mean(H_avg over games)`
- `stakes = mean(S_avg over games)`
- `effective_game_length = mean(L_eff over games)`

It also reports outcome percentages from player zero's perspective:

- `P0_Win_Percentage`
- `P0_Draw_Percentage`
- `P0_Loss_Percentage`

Records with no winner count as draws, including truncated Bushnell games.

## 8. Normalize the research plot

The [research plotter](../tools/plot_bushnell_metrics.py) uses the same fixed
Go 9×9 XL means as Studio, even if the plot has no Go run. Adding another
game leaves existing indices unchanged. The axes extend to fit values above 1.

Older plots used separate maxima from the plotted games. Check
`normalization.decision_tension.x_reference_game` and
`normalization.decision_tension.y_reference_game` in
`game_tension_vs_decision_volume.json` before comparing plots. Supply that
JSON to Studio with `--reference` to use the same denominators.

## 9. Compute The Bushnell Index

The index combines the normalized decision volume and tension.

```text
decision_tension_harmonic_mean = harmonic_mean(
    decision_volume_normalized,
    tension_normalized,
)
```

For finite coordinates `x` and `y`, this gives the following rule.

```text
bushnell_index = 2 * x * y / (x + y)
```

The harmonic mean gives more weight to the smaller scaled measure. A game with
high decision volume and near-zero tension therefore gets a low score.
Win rates do not enter the formula. Look at outcomes by seat separately when
checking for a first-player advantage.

The plot summary stores the index in this field.

```text
points[].decision_tension_harmonic_mean
```

The terminal table prints it as `Harm`.

## Secondary Plot

The plotter also renders `stakes_vs_shannon_entropy.png`.

For this secondary plot only, the plotter uses the largest entropy and
the largest stakes among games assigned to comparison groups. These
two maxima can come from different games.

- `entropy_normalized = entropy / entropy_reference`
- `stakes_normalized = stakes / stakes_reference`
- `entropy_stakes_harmonic_mean = harmonic_mean(entropy_normalized, stakes_normalized)`

This secondary harmonic mean is useful diagnostic context, but the Bushnell index for the main
game-complexity comparison is `decision_tension_harmonic_mean`.

## Fields To Read In The Summary JSON

After running `tools/plot_bushnell_metrics.py`, the most useful fields in
`game_tension_vs_decision_volume.json` are:

- `normalization.decision_tension`: raw reference values and reference games
- `plots.tension_vs_decision_volume_human`: human-only x/y plot
- `plots.tension_vs_decision_volume_with_evolved`: human plus evolved-games x/y plot
- `points[].decision_volume`: raw x before normalization
- `points[].tension`: raw y before normalization
- `points[].decision_volume_normalized`: plotted x
- `points[].tension_normalized`: plotted y
- `points[].decision_tension_harmonic_mean`: final Bushnell index

Legacy or component fields that should not be confused with the final index:

- `Average_Effective_Branching_Factor`: old width diagnostic
- `Average_Value_Volatility`: old volatility diagnostic
- `Average_Decisiveness_Percentage`: old root-value decisiveness diagnostic
- `Mean_Shannon_Entropy`: unscaled x component
- `Mean_Stakes`: unscaled y component
