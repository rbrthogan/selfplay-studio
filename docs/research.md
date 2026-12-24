# Research commands

Studio and the research CLI share the same games, search and training code. To start
from a Markdown design, use the [Studio guide](studio.md). For training from a TOML
configuration, running checkpoint matches or playing a published model, use this page.

Run commands from the repository root. In an activated Python environment,
install the project with its development and optional Lightning dependencies.

```sh
python -m pip install -e ".[dev,lightning]"
```

## Train a model

Choose a [configuration](../configs/) that suits your machine. Check the training device
and iteration count in the file before starting. Some experiments run for hours.

```sh
selfplay train --config configs/checkers_small.toml
```

Other starting points include [Four in a Row](../configs/connect4_small.toml)
and [Continuum](../configs/continuum_small.toml).

## Train a model that grows

The [staged curriculum](auto_training.md) probes the game and increases network
capacity when progress stalls. The two commands below default to Apple MPS
for both training and search. For NVIDIA or AMD with a compatible PyTorch build,
append `--training-device cuda:0 --search-device cuda:0`. On CPU, append
`--training-device cpu --search-device cpu`. Use the same options on resume.

```sh
selfplay train-auto connect4 --max-tier XLarge
```

For monitoring alongside the trainer, use `maintain-auto`. It checks completed
chunks on a separate thread in the same process. The trainer waits for the
watcher before it exits.

```sh
selfplay maintain-auto othello --max-tier XLarge
```

## Inspect and play

Use the paths reported by your run in place of the sample checkpoint and replay below.

```sh
selfplay play --config configs/checkers_small.toml --checkpoint checkpoints/latest.pt --human black
selfplay replay runs/checkers-small/games/selfplay_iter_001_0000.json
selfplay dashboard --root runs
```

Open the [classic dashboard](http://127.0.0.1:8000/classic) for training telemetry,
checkpoint comparisons and archived game records. Individual runs can also write
TensorBoard summaries.

## Play against saved models

The standalone arcade lists bots from completed runs in `runs/` and local checkpoints
in `checkpoints/published/`. To add the best checkpoint from one run, replace `RUN_ID`
with its directory name.

```sh
selfplay publish-best runs/RUN_ID
```

Build the web app with Node.js and serve it alongside the Python API.

```sh
cd apps/playground-web
npm ci
npm run build
cd ../..
selfplay play-app --root runs --port 8011
```

Open the [arcade](http://127.0.0.1:8011/). For hot reload, leave the Python server
running and start `npm run dev` in `apps/playground-web` in another terminal. Use the
[Vite development server](http://127.0.0.1:4173/).

## Further reading

- [Training architecture](design.md) and [the game interface](extending.md)
- [How Bushnell metrics are calculated](bushnell_metrics_calculation.md)
- [Historical results](research_log.md) and [the research roadmap](../selfplay-research-plan.md)
- [AlphaZero and MuZero](muzero_considerations.md)
