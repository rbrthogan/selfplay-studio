# Task: Implement Self-Play Pipeline and Gameplay Complexity Metrics for AlphaZero Agents

Current calculation reference: see
[`bushnell_metrics_calculation.md`](bushnell_metrics_calculation.md). This file is the original
implementation brief plus revision notes, not the current step-by-step source of truth.

## 1. Background & Objective
We are building a framework to evaluate the empirical complexity of newly invented 2-player board games. The goal is to identify games that fit the "minutes to learn, a lifetime to master" paradigm (similar to Othello or Go) while filtering out trivial games (like Tic-Tac-Toe).

Theoretical state-space complexity is misleading because it includes terrible moves that humans quickly learn to ignore. Instead, we measure the complexity of **actual representative play**.

Your task is to write a Python pipeline that first generates 1000 highly diverse, master-level self-play games using a trained AlphaZero-style model, and then parses the logs from these games to compute two specific metrics: **Effective Branching Factor (Decision Width)** and **Value Volatility (Tension Length)**.

---

## 2. Task 1: Pipeline Setup & Self-Play Generation
If a trained AlphaZero model plays deterministically, it will play the exact same game 1000 times. However, we are in the *evaluation* phase, not the training phase, so we **MUST NOT use Dirichlet noise**, as that artificially forces blunders and corrupts the MCTS visit counts.

Instead, you will generate **1000 self-play games** using pure **Temperature Annealing** to simulate how human Grandmasters play: deeply studied, varied openings followed by ruthless, deterministic calculation.

### A. Temperature Annealing (The "First K Moves" Rule)
* **Moves $0$ to $K$ (The Opening):** Set the temperature to $\tau = 1$. The engine samples moves proportionally to their MCTS visits. This ensures the 1000 games organically branch into different viable opening theories.
* **The K Threshold:** Set $K$ to roughly **10% to 15%** of the expected average game length (e.g., $K=4$ for Connect 4, $K=8$ for Othello).
* **Moves $K+1$ to the end (Mid/Endgame):** Drop the temperature to $\tau \to 0$ (deterministic play). The engine explicitly selects the move with the highest visit count: `argmax`.

### B. The Crucial Logging Rule
To calculate our metrics accurately, the logging must be pristine.
* **DO NOT** log the final probabilities after the temperature $\tau$ is applied.
* **DO** log the raw, unadulterated **MCTS visit counts** for each legal move after the search is complete, but *before* applying temperature to select the final action. Because we are not using Dirichlet noise, these raw visits will naturally and correctly squash terrible moves to zero.
* **DO** log the value network's evaluation float $v(s_t)$ for that turn.

---

## 3. Expected Data Structure (Pipeline Output)
The generation pipeline should output a dataset (e.g., a list of dictionaries, a JSON file, or a pandas DataFrame) representing the 1000 completed games.

For each game, there is a sequence of turns. For each turn $t$, the log must contain:
* `mcts_visits`: A list or array of integer visit counts for each legal move (raw counts, pre-temperature).
* `value`: A float representing the value network's evaluation of the board state $v(s_t)$, typically bound between $[-1, 1]$.

---

## 4. Task 2: Calculate Effective Branching Factor
This metric measures how many *meaningful* choices a player faces on an average turn. Since the pristine MCTS naturally ignores bad moves, we calculate the Shannon entropy directly from the recorded MCTS visit distribution.

**Implementation Steps:**
1.  For a given turn, normalize the `mcts_visits` array into a probability distribution $p$:
    $$p(a) = \frac{\text{visits}(a)}{\sum \text{visits}}$$
2.  Calculate the Shannon entropy $H(s)$ in base 2. Ensure your code safely handles cases where $p(a) = 0$ (since $0 \log_2 0$ should evaluate to $0$):
    $$H(s) = -\sum_{a} p(a) \log_2 p(a)$$
3.  Convert the entropy into the Effective Branching Factor $W(s)$:
    $$W(s) = 2^{H(s)}$$
4.  **Aggregation:** Calculate the mean $W(s)$ across all turns in all 1000 games. This single scalar represents the **X-Axis (Decision Width)** of our game.

---

## 5. Task 3: Calculate Value Volatility & Decisiveness Threshold
This metric measures the tension of the game. A deep game features swinging evaluations and outcomes that remain in doubt until late in the match.

**Implementation Steps:**
1.  **Average Volatility:** For a single game of length $T$, calculate the absolute change in the value evaluation from one turn to the next:
    $$\Delta v_t = |v(s_{t+1}) - v(s_t)|$$
    Calculate the mean $\Delta v_t$ across the game.
2.  **Decisiveness Threshold:** Define a constant `DECISIVE_THRESHOLD = 0.85`. Find the turn index $t^*$ where the absolute value of the evaluation $|v(s_t)|$ crosses `DECISIVE_THRESHOLD` **and never drops below it for the remainder of the game**.
    * Convert $t^*$ into a percentage of the total game length: $\frac{t^*}{T}$.
    * If the threshold is never permanently crossed (e.g., a sudden draw), the decisiveness threshold is **1.0** (100%).
3.  **Aggregation:** Calculate the mean Average Volatility and the mean Decisiveness Threshold percentage across all 1000 games. The mean Decisiveness Threshold will serve as the **Y-Axis (Tension Length)** of our game.

---

## 6. Required Output
Please provide a Python module that contains:
1.  The generation pipeline function demonstrating the temperature annealing schedule (First K Moves) and the strict logging of raw MCTS visits.
2.  Clean, well-documented, numerically stable functions (using `numpy`) to calculate the entropy and effective branching factor from the resulting visits array.
3.  Functions to process a single game's value array to find the volatility and decisiveness threshold.
4.  A main processing loop that aggregates the metrics over the dataset and prints/returns a dictionary with the final coordinates for plotting:
    * `Average_Effective_Branching_Factor`
    * `Average_Value_Volatility`
    * `Average_Decisiveness_Percentage`



***

# ADDENDUM: Revision to Complexity Metrics

**Context for the Agent:** We are updating the methodology for calculating the X and Y axes.
1. We are replacing "Value Volatility" ($\Delta v$) with "Accumulated Stakes" ($S_t$) to better capture the hidden "razor's edge" danger of a game.
2. We are scaling both the X and Y axes by the "Effective Game Length" ($L_{eff}$) to account for the fact that a large decision space over a long game is vastly more complex than a large decision space over a short game.

Please apply the following updates to the original task description.

### Update 1: Changes to Data Logging (Task 1)
In addition to logging the raw `mcts_visits`, the pipeline **must** now also log the raw MCTS Q-values for each move.
* **New Expected Data Structure per turn:**
  * `mcts_visits`: Array of integer visit counts for each legal move.
  * `q_values`: Array of floats representing the MCTS evaluated Q-value for each corresponding legal move.

### Update 2: Calculate Effective Game Length ($L_{eff}$)
Before calculating the final X and Y axes for a game, you must determine its Effective Game Length. This strips away the "dead" turns at the end of a game that is already effectively decided.
1. Define a constant `DECISIVE_THRESHOLD = 0.85`.
2. Find the turn index $t^*$ where the absolute value of the best move's Q-value ($|Q^*|$) crosses `DECISIVE_THRESHOLD` and never drops below it.
3. If the threshold is never permanently crossed (e.g., a draw), $t^*$ is the total number of turns $T$.
4. **Effective Game Length:** $L_{eff} = t^*$

### Update 3: The New X-Axis (Effective Decision Volume)
We still calculate the Shannon entropy $H(s)$ of the raw MCTS visits for each turn to measure decision width.
1. Calculate the mean entropy $H_{avg}$ across all turns in the game.
2. **The New X-Axis Metric:** Calculate the total strategic volume of the decisive portion of the game:
   $$X = L_{eff} \times H_{avg}$$

### Update 4: The New Y-Axis (Accumulated Stakes / Lethality)
We are discarding the old $\Delta v$ (Value Volatility) metric. We will now measure the "Stakes" of each turn—how much value the engine risks losing if it plays a plausible alternative instead of the optimal move.
1. For each turn, identify the optimal move (the index with the highest `mcts_visits`). Record its Q-value as $Q^*$.
2. Calculate the Root Search Value ($V_{root}$) by taking the visit-weighted average of all Q-values:
   $$V_{root} = \sum_{a} \left( \frac{\text{visits}(a)}{\sum \text{visits}} \times \text{q\_values}(a) \right)$$
3. Calculate the Stakes for the turn:
   $$S_t = Q^* - V_{root}$$
4. Calculate the mean stakes $S_{avg}$ across the game.
5. **The New Y-Axis Metric:** Calculate the accumulated drama/tension over the decisive portion of the game:
   $$Y = L_{eff} \times S_{avg}$$

### Update 5: Output and Normalization
The main processing loop should now aggregate these new $X$ and $Y$ values across the 1000 games.
* Return:
  * `Mean_Effective_Game_Length`
  * `Mean_Effective_Decision_Volume` (The Raw X-Axis)
  * `Mean_Accumulated_Stakes` (The Raw Y-Axis)
  * `P0_Win_Percentage`
  * `P0_Draw_Percentage`
  * `P0_Loss_Percentage`

`P0_Draw_Percentage` includes records with no winner, including truncated Bushnell games.

*(Optional Plotting Step)*: If plotting the games, normalize all final $X$ and $Y$ coordinates by dividing them by the respective $X$ and $Y$ scores generated by the 9x9 Go baseline model, placing 9x9 Go exactly at coordinate (1.0, 1.0).
