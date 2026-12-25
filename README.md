# Selfplay Studio

Playtest a two-player board game on your computer. Give Studio the rules in
Markdown, watch it learn both sides, then change a rule and replay the same moves.

[**Watch the film · 76 seconds**](https://rbrthogan.github.io/selfplay-studio/) · [Run locally](#run-it-locally) · [Read the method](#the-method)

[![Play the Selfplay Studio film about Four in a Row and Orrery](docs/poster.jpg)](https://rbrthogan.github.io/selfplay-studio/)

## Run it locally

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/).
2. [Download the source ZIP](https://github.com/rbrthogan/selfplay-studio/archive/refs/heads/main.zip) and unzip it, or clone this repository.
3. Start Studio from the extracted folder.

| Platform | How to start |
| --- | --- |
| Mac with Apple silicon | Open `launch/Studio.command` |
| Windows x64 | Open `launch/Studio.cmd` |
| Linux x86-64 or ARM64 with glibc 2.28+ | Run `sh launch/Studio.command` |

Keep the terminal open. The first launch downloads Python and PyTorch.
Allow several minutes and a few gigabytes of disk space. [Studio](http://127.0.0.1:8873/)
opens in your browser with a recorded game. The included games need no account.

[GPU setup](docs/studio.md#install-on-a-computer-with-a-gpu) · [First playtest](docs/studio.md#from-file-to-replay) · [Film transcript](docs/film.md)

## The method

<a href="https://substack.com/@roberthogan2/note/p-198251727?r=w7vj"><img align="right" width="32%" src="docs/images/creative-invention.jpg" alt="Read Creative invention with AI on Substack"></a>

[**Creative invention with AI**](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj)<br>
Robert Hogan on Substack

Could AI invent a game as deep as Go? See how the Bushnell index helped
uncover a first-player advantage in Gyre, an AI-designed game, and what
happened when the rules changed.

## Compare with the classics

Open **Results → Classic games** to compare your design with Tic-tac-toe,
Four in a Row, Checkers, Othello and Go 9×9. Studio includes 12 checkpoints
per game, each tested over 500 games at 384 simulations per move.

The **Bushnell index** measures how many moves are worth considering and how
much the choice matters. **Go 9×9 XL sets the reference at 1.000** for every model size.
Scores can exceed 1. A higher index does not imply a stronger player.

[Explore the scores](https://rbrthogan.github.io/selfplay-studio/#classics) · [Scoring](docs/bushnell_metrics_calculation.md) · [Limitations](docs/studio.md#compare-games) · [Raw data](src/selfplay/studio/classic-games.json)

## Change one rule

In [Orrery](examples/orrery-offline.md), you win by lining up three stones
on a spoke. In [Orrery II](examples/orrery-ii-offline.md), you need two spokes.
In this [playtest](docs/studio-performance.md#what-changed-when-we-changed-one-rule),
move nine won the original game. The same move left **27 legal replies** in Orrery II.

![The same position in both versions of Orrery, with the winning spoke highlighted on the left](docs/images/studio-change.png)

1. With **Preview** selected, drag `examples/orrery-offline.md` into Studio.
2. In **Results**, select a game to replay. Turn on **Visits** to see
   [which moves the model considered](docs/images/studio-search.png).
3. Choose **Edit and compare → Browse all → Orrery II**. Try the same moves
   under the new rule, then [compare the two games](docs/studio.md#change-a-rule-and-test-it).

## Bring your own game

Start with [a short example](examples/lanterns.md). Describe the board, turns,
legal moves and how the game ends. Studio supports [two-player games](docs/studio.md#which-games-fit)
with no hidden information or chance, where one player's gain is the other's loss.

- **With ChatGPT**, sign in with an eligible plan and choose **Build and playtest**.
  This sends your design to OpenAI and can use up to five requests.
  [Account and data details](docs/studio.md#design-formats-and-account-use)
- **With your own coding agent**, choose **New design → Copy prompt**.
  Bring back its answer with **Paste code → Add to draft**.

Try both sides before training. **Export** saves a
[playable game](docs/studio.md#take-a-game-to-another-computer) or
[an offline report](docs/studio.md#share-a-replay-and-results) with replays.

<details>
<summary><strong>From a file to JSON</strong></summary>

With Studio running on port 8873, the [Python client](examples/studio-file.py)
requires a GPU and prints a live replay link. The final metrics go to `metrics.json`.

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```

With the [installed CLI](docs/studio.md#manual-installation-for-the-cli-or-a-custom-pytorch-build),
you can skip the server. Replace `RUN_ID` with the first summary’s `id` to
[test the saved model again](docs/studio.md#test-a-saved-model).
Use `--device auto` to allow CPU fallback.

```sh
selfplay design examples/lanterns-offline.md --device gpu > metrics.json
selfplay retest RUN_ID --device gpu --simulations 384 --games 500 --seed 19 > second.json
```

See the [local API](docs/studio.md#http-api) for more examples.

</details>

[Studio guide](docs/studio.md) · [Examples](examples/) · [Benchmarks](docs/studio-performance.md) · [Contributing](CONTRIBUTING.md) · [Research](docs/research.md)
