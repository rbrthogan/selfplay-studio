# Selfplay Studio

Playtest a board game from a Markdown file. Watch one model learn both sides on
your computer, inspect why it chose a move, then change a rule and replay the
same position.

[**Watch the film · 1 min 16 sec**](https://rbrthogan.github.io/selfplay-studio/) · [Transcript](docs/film.md) · [Run locally](#run-it-locally) · [Classic games](#compare-with-the-classics) · [Examples](examples/) · [Guide](docs/studio.md)

[![Play the Selfplay Studio film. Four in a Row and Orrery illustrate how a rule change affects a game.](docs/poster.jpg)](https://rbrthogan.github.io/selfplay-studio/)

## Run it locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then
[download and extract the source](https://github.com/rbrthogan/selfplay-studio/archive/refs/heads/main.zip)
or clone the repository. Open the [launch](launch/) folder.

| Platform | Start from the checkout |
| --- | --- |
| macOS on Apple silicon | Double-click **Studio.command** |
| Windows x64 | Double-click **Studio.cmd** |
| Linux on x86-64 or ARM64 with glibc 2.28+ | Run `sh launch/Studio.command` from the repository root |

The first launch downloads Python and PyTorch. Keep the terminal open.
[Studio](http://127.0.0.1:8873/) opens in your browser.
A checkout saves runs in `./runs`. To require acceleration, click the device name
and choose **Require a GPU** and **Same as training** for search. Select
**Test devices**, then **Apply settings**. You can also add `--check-gpu` to the
launcher command. The [GPU guide](docs/studio.md#install-on-a-computer-with-a-gpu)
covers Apple silicon, CUDA and ROCm, including how to choose a build before downloading.

To try a game without training, open [Four in a Row](examples/four-in-a-row.md),
[Canopy](examples/canopy.md) or [Cinder Run](examples/cinder-run-offline.md)
and choose **Try the rules**. These designs run locally without an account.

## Change one rule

1. Drop [Orrery](examples/orrery-offline.md) into Studio. The rules are included,
   so it starts without an account. Each stone turns its ring one hour clockwise.
   Align all three stones at the same hour to win.
2. Watch the self-play. Turn on **Visits** to see how often search explores each
   move. Select a percentage to inspect the choice. In **Results**, select a
   point on the plot to replay that game.
3. If a move wins the game, open **Highlights**. Choose **Could Player 2
   block the win?** when available. Try a defense and see the winning
   replies marked with a star.
4. Choose **Edit and compare → Browse all → Orrery II** under **Playable games**. Now a win needs two complete
   spokes at once. Try your move again, then train a fresh model.
   In **Compare**, open **Replay a game under both rules**.

![The same nine moves in Orrery and Orrery II. The first ends in a win. The second leaves 27 legal moves.](docs/images/studio-change.png)

In this [recorded playtest](docs/studio-performance.md#what-changed-when-we-changed-one-rule),
the ninth move won the original game. Under the new rule the other player
had **27 ways to reply**. Select **Play on** to try one. With both boards
open, **Save comparison** gives you a [replay to share](docs/studio.md#share-the-comparison).

The **Bushnell index** combines decision volume and tension. It measures
how widely search explores moves and how much the leading move improves on
the search average while the outcome is still in doubt. Inspect the games
behind the score and [check the model](docs/studio.md#check-the-model-behind-a-score).
A preview runs 120 training games and 32 evaluations. For comparisons,
use [staged training](docs/studio.md#what-the-plans-measure) and keep the search
budget and reference fixed. See [how scoring works](docs/bushnell_metrics_calculation.md).

## Compare with the classics

Open **Results → Classic games** to compare your design with Tic-tac-toe,
Four in a Row, Checkers, Othello and Go 9×9. Studio includes 12 measurements
per game from Nano to XL. Each used 500 evaluation games at 384 simulations
per move. You can compare the curves without training the classics again.

**Go 9×9 XL scores 1.000 by definition.** Studio divides both measurements
by their respective Go 9×9 XL means. The reference stays fixed from Nano
to XL, so a score can exceed 1. A higher score does not imply a stronger
player.

[Explore the six model sizes](https://rbrthogan.github.io/selfplay-studio/#classics) · [Full results](src/selfplay/studio/classic-games.json) · [Evaluation method and limits](docs/studio.md#compare-games)

![Four in a Row in Studio. Visit shares appear over candidate moves and the selected game is highlighted on the decision volume versus tension plot.](docs/images/studio-search.png)

## Bring your own game

Describe the starting position, turn order, legal moves and end conditions in
[a Markdown file](examples/lanterns.md). Studio supports deterministic two-player
zero-sum games with perfect information. See [which games fit](docs/studio.md#which-games-fit)
and how to [define custom pieces](docs/studio.md#define-a-piece-once).

- **Review the rules.** Try this [inconsistent draft](examples/rules-review.md).
  Resolve conflicting rules in the editor before you approve a build.
- **Build from prose.** Select **Connect to ChatGPT**, sign in with your eligible
  plan and choose **Build and playtest**. The [built-in agent](docs/studio.md#how-studio-checks-a-new-engine)
  implements and tests the rules, then reviews or repairs them. It can use up to
  five plan requests. No separate Codex installation or API key is needed.
  [Account and data details](docs/studio.md#design-formats-and-account-use)
- **Play before training.** [Playtest before training](docs/studio.md#try-the-rules-before-training)
  is on by default. Try moves on both sides. **Edit and retest** takes your moves
  into the next draft. Choose **Start preview** to train locally on the saved rules.
- **Train longer.** On a completed preview, choose [Train longer](docs/studio.md#train-longer-after-a-preview).
  Pick a duration and confirm. Studio trains a fresh model on the same rules
  and keeps your preview for comparison. This uses no further ChatGPT requests.
- **Use your own agent.** Choose **New design → Copy prompt**. Paste it into
  your coding agent and return with **Paste code → Add to draft**. Start from
  a blank page or include the rules you have already written. Embedded rules
  and [built-in games](examples/four-in-a-row.md) work offline after setup.
  To rewrite an embedded game in words, choose **Design → Edit written rules**.

**Export** saves [playable Markdown](docs/studio.md#take-a-game-to-another-computer),
a JSON summary or an [interactive HTML report](docs/studio.md#share-a-replay-and-results)
with replays and training curves. The report opens offline.

## From a file to JSON

With Studio on port 8873, this [Python client](examples/studio-file.py) uses the
[local API](docs/studio.md#http-api), requires a GPU,
prints a live replay link and writes only the final metrics to standard output.

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```

To repeat the test on a revised file, open the completed run and choose
**API → Compare a new file → Save .py**. The script keeps the budget
and prints a link to the comparison alongside the new results.

For the [installed CLI](docs/studio.md#manual-installation-for-the-cli-or-a-custom-pytorch-build),
run a design without the web server. Replace `RUN_ID` with the `id` in the first
summary to [evaluate the same saved model](docs/studio.md#test-a-saved-model) again.

```sh
selfplay design examples/lanterns-offline.md --device gpu > metrics.json
selfplay retest RUN_ID --device gpu --simulations 384 --games 500 --seed 19 > second.json
```

Use `--device auto` to allow CPU fallback. In Studio, **API** provides Python and
cURL examples with the current port, run and replay.

[Contributing](CONTRIBUTING.md) · [Benchmarks](docs/studio-performance.md) · [Research commands](docs/research.md) · [Architecture](docs/design.md) · [Experiment log](docs/research_log.md)
