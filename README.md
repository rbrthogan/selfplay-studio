# Selfplay Studio

Write the rules of a two-player board game in plain English Markdown. Selfplay
Studio turns your rules into a playable game, trains an AlphaZero-style AI on
both sides right on your computer, and shows you how the game actually plays.
Spot broken openings, change one rule, and see what happens.

[**Watch the film · 76 sec**](https://rbrthogan.github.io/selfplay-studio/) · [How it works](#how-it-works) · [Classic scores](#how-it-measures-depth) · [Run it locally](#run-it-locally) · [Docs](#where-to-find-the-details)

[![Play the 76-second Selfplay Studio film about Four in a Row and Orrery](docs/poster.jpg)](https://rbrthogan.github.io/selfplay-studio/)

---

## Change one rule, see what happens

Say you invent a game called [Orrery](examples/orrery-offline.md). Three
concentric rings form a clock face. Whenever you place a stone, its ring turns
one hour clockwise, carrying every stone on it. Line up three stones on a spoke
to win.

It sounds promising until you let an AI play it 500 times against itself. In our
playtest, **Player 1 won all 500 games**, and most games were effectively
decided before Player 2 had a chance.

Now change a single sentence: in [Orrery II](examples/orrery-ii-offline.md),
you need **two** complete spokes at once. Replay the exact same moves and watch
the game transform:

![The same nine moves in Orrery and Orrery II: Player 1 wins on move 9 in Orrery, while Orrery II leaves 27 legal replies](docs/images/studio-change.png)

Move nine used to end the game on the spot. Under the new rule, it leaves
**27 legal replies**. With a freshly trained model, Player 1's win rate drops
from 100% to 54%, and games stay genuinely contested for an average of 26 turns
instead of less than one ([full playtest and caveats](docs/studio-performance.md#what-changed-when-we-changed-one-rule)).

---

## How it works

Everything runs locally on your machine: a browser tabletop backed by PyTorch
training on your Mac, NVIDIA, or AMD GPU (or CPU).

![Four in a Row in Selfplay Studio showing candidate move visit shares on the 3D board, the value timeline, and the Bushnell index scatter plot](docs/images/studio-search.png)

A game design can be as short as a few lines of English. Here is the entire
rulebook for [Lanterns](examples/lanterns.md):

```markdown
# Lanterns

On a five-by-five square board, the centre cell is a blocked lantern.
Starting with Blue, take turns placing a stone on any empty square.
Claim two diagonally opposite corners of any 2×2 square while your opponent
owns both remaining corners of that square to win. Only the player making
the last placement can win. Filling the board without winning is a draw.
```

From there, the loop is simple:

1. **Start from rules.** Drop in plain-English Markdown, an [offline example](examples/README.md) with embedded rules, or a built-in classic. Studio checks English drafts for contradictions before building.
2. **Playtest by hand first.** Try both sides on the board yourself and run a quick check for immediate forced wins before spending GPU time.
3. **Watch one model learn both sides.** Start with a fast **Preview** (a couple of minutes), or run a staged curriculum that scales the neural network up automatically whenever progress plateaus.
4. **Inspect, tweak, compare.** Turn on **Visits** to see which moves the AI considered, branch from any turn to test a defense, edit a rule and replay the same moves side by side, or export an offline HTML report you can share with anyone.

---

## How it measures depth

To tell a shallow opening race apart from a rich, tense game, Studio computes
the **Bushnell index**, named after Nolan Bushnell's adage (*"easy to learn, a
lifetime to master"*).

It combines two things measured during self-play over the turns where the
outcome is still in doubt:

- **Decision volume:** how many moves the search seriously considers.
- **Tension:** how much is at stake if you pick an alternative to the best move.

Both axes are anchored to **Go 9×9 (XL) = 1.000**, giving you an immediate
benchmark for where a new game lands against the classics:

| Classic game | Bushnell index (XL) |
| --- | ---: |
| **Go 9×9** | **1.000** *(reference)* |
| **Checkers** | **0.611** |
| **Othello** | **0.456** |
| **Four in a Row** | **0.089** |
| **Tic-tac-toe** | **0.013** |

Each score comes from 500 self-play games at 384 simulations per move. Studio
bundles 12 checkpoints per classic game (from Nano to XL) so you can compare
your own designs right inside **Results → Classic games**. Scores can exceed
1.0, and the index describes self-play dynamics rather than raw playing
strength.

[Explore the interactive chart](https://rbrthogan.github.io/selfplay-studio/#classics) · [How scoring works](docs/bushnell_metrics_calculation.md) · [Limitations](docs/studio.md#compare-games) · [Raw data](src/selfplay/studio/classic-games.json)

### The story behind the project

<a href="https://substack.com/@roberthogan2/note/p-198251727?r=w7vj"><img align="right" width="32%" src="docs/images/creative-invention.jpg" alt="Read Creative invention with AI on Substack"></a>

[**Creative invention with AI**](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj)<br>
Robert Hogan on Substack

Could AI invent a board game as deep as Go? This essay walks through why the
Bushnell index was built, how it caught a hidden first-player advantage in
[Gyre](docs/games/gyre.md) (an AI-designed game), and how iterative rule tweaks
pushed it toward a genuinely tense contest.

<br clear="right">

---

## Run it locally

No account or API key is needed to run Studio and playtest the included games.

1. **Install [uv](https://docs.astral.sh/uv/getting-started/installation/)** (handles Python and PyTorch automatically).
2. **[Download the source ZIP](https://github.com/rbrthogan/selfplay-studio/archive/refs/heads/main.zip)** and unzip it, or `git clone` this repository.
3. **Launch Studio** from the extracted folder:

| Platform | How to start |
| --- | --- |
| **Mac (Apple silicon)** | Open `launch/Studio.command` |
| **Windows (x64)** | Open `launch/Studio.cmd` |
| **Linux (x86-64 or ARM64, glibc 2.28+)** | Run `sh launch/Studio.command` |

Keep the terminal window open while you use the app. The first launch downloads
Python 3.12 and PyTorch (allow a few minutes and several gigabytes of disk
space). Once ready, [Studio](http://127.0.0.1:8873/) opens in your browser with
a recorded game ready to explore.

*Using an NVIDIA or AMD GPU, or want to verify acceleration first? See the [GPU setup guide](docs/studio.md#install-on-a-computer-with-a-gpu).*

### Your first two-minute playtest

Once Studio is open, try the Orrery rule change yourself (no sign-in required):

1. With **Preview** selected, drag `examples/orrery-offline.md` onto the Studio window (or open **New design → Browse all → Orrery**).
2. Once the short run finishes, click any dot on the **Results** scatter plot to replay that game, and toggle **Visits** to see what the AI weighed on each turn.
3. Click **Edit and compare → Browse all → Orrery II** to test the exact same moves under the two-spoke rule, then train a fresh model and compare both runs side by side.

### Bringing your own game

Studio supports deterministic, two-player, zero-sum board games with perfect
information (no hidden cards or dice). Start from a short example like
[examples/lanterns.md](examples/lanterns.md) and describe the board, turns,
legal moves, and end conditions.

To turn plain English into playable rules, choose whichever workflow you prefer:

- **With ChatGPT inside Studio:** Click **Connect to ChatGPT**, sign in with an eligible ChatGPT plan, and choose **Build and playtest**. Studio sends your draft to OpenAI (up to 5 requests to implement, test, and review the rules) and runs all training locally. See [account and data details](docs/studio.md#design-formats-and-account-use).
- **With your own coding agent (Claude, Codex, Cursor, etc.):** Click **New design → Copy prompt**, paste it into your agent, and bring its code back with **Paste code → Add to draft**. Nothing is sent anywhere by Studio.
- **Offline / hand-written rules:** Embed a `selfplay-js` block directly in Markdown, as in [examples/lanterns-offline.md](examples/lanterns-offline.md).

Once built, **Export** lets you save a self-contained [playable Markdown file](docs/studio.md#take-a-game-to-another-computer) (runs offline on any machine) or an [interactive HTML report](docs/studio.md#share-a-replay-and-results) with replays and charts that anyone can open in a browser.

<details>
<summary><strong>Scripting, CLI, and local HTTP API</strong></summary>

With Studio running on port 8873, send any playable Markdown file from the
terminal and get a live replay link plus final JSON metrics:

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```

If you install the [CLI](docs/studio.md#manual-installation-for-the-cli-or-a-custom-pytorch-build),
you can run designs and re-evaluate saved models without starting the web server
(pass `--device auto` to allow CPU fallback):

```sh
selfplay design examples/lanterns-offline.md --device gpu > metrics.json
selfplay retest RUN_ID --device gpu --simulations 384 --games 500 --seed 19 > second.json
```

In the Studio UI, click **API** for ready-to-copy Python and cURL snippets, or
see the [full HTTP API reference](docs/studio.md#http-api).

</details>

---

## Where to find the details

| If you want to… | Go here |
| --- | --- |
| Set up Apple Silicon, NVIDIA CUDA, or AMD ROCm, or install the CLI | [Setup & GPU guide](docs/studio.md#install-on-a-computer-with-a-gpu) |
| Learn every Studio feature, replay tool, comparison view, and training plan | [Studio guide](docs/studio.md) |
| Write custom games, pieces, stacks, ring boards, or check which rules fit | [Writing games for Studio](docs/studio.md#design-formats-and-account-use) |
| Browse all included games (offline, built-in, and prose examples) | [Example games](examples/README.md) |
| Read the exact math behind the Bushnell index | [How scoring works](docs/bushnell_metrics_calculation.md) |
| Automate playtests with Python, cURL, or the local server | [HTTP API reference](docs/studio.md#http-api) |
| Inspect speed benchmarks, playing strength, and the Orrery experiments | [Benchmarks & measurements](docs/studio-performance.md) |
| Explore Gyre and the other custom game designs | [Game design archive](docs/games/README.md) |
| Run the research CLI, TOML configs, auto-curriculum, or standalone arcade | [Research commands](docs/research.md) · [Architecture](docs/design.md) |
| Read the film transcript or browse all documentation | [Film transcript](docs/film.md) · [All docs](docs/README.md) |
| Contribute, run tests, or build release ZIPs | [Contributing](CONTRIBUTING.md) |
