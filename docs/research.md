# Research CLI & Standalone Arcade

Selfplay Studio and the research CLI share the same game engines, MCTS search,
and PyTorch training stack.

- **Want to test a game described in Markdown?** Use the [Studio guide](studio.md).
- **Want to train built-in games from TOML configs, run `train-auto`, inspect
  runs in the classic dashboard, or play saved bots in the standalone arcade?**
  Start here.

## Setup

From the repository root in an activated Python environment, install the
package with its development and optional Lightning dependencies:

```sh
python -m pip install -e ".[dev,lightning]"
```

## Train from a TOML config

Pick a [config file](../configs/) that fits your hardware (check its device and
iteration count first—full configs can run for hours):

```sh
selfplay train --config configs/checkers_small.toml
```

Other quick starting points: [Four in a Row](../configs/connect4_small.toml)
and [Continuum](../configs/continuum_small.toml).

## Train a model that grows automatically

The [auto-curriculum](auto_training.md) probes the game and scales network
capacity up whenever progress plateaus. Both commands below default to Apple
MPS; append `--training-device cuda:0 --search-device cuda:0` for NVIDIA/AMD
(with a matching PyTorch build) or `--training-device cpu --search-device cpu`
for CPU, and pass the same flags when resuming.

```sh
# Trainer only
selfplay train-auto connect4 --max-tier XLarge

# Trainer + background chunk evaluation monitor
selfplay maintain-auto othello --max-tier XLarge
```

## Inspect and play

Play against a checkpoint, inspect a game replay, or open the classic dashboard. Replace the paths below with the ones printed by your run:

```sh
selfplay play --config configs/checkers_small.toml --checkpoint checkpoints/latest.pt --human black
selfplay replay runs/checkers-small/games/selfplay_iter_001_0000.json
selfplay dashboard --root runs
```

Open [http://127.0.0.1:8000/classic](http://127.0.0.1:8000/classic) for
training telemetry, checkpoint comparisons, and archived game replays. Runs can
also log TensorBoard summaries.

## Play saved models in the standalone arcade

The arcade serves bots from completed runs in `runs/` and checkpoints published
under `checkpoints/published/`. First publish a run's best checkpoint:

```sh
selfplay publish-best runs/RUN_ID
```

Then build the frontend (requires Node.js) and start the local arcade server:

```sh
cd apps/playground-web
npm ci
npm run build
cd ../..
selfplay play-app --root runs --port 8011
```

Open [http://127.0.0.1:8011/](http://127.0.0.1:8011/). For frontend hot reload,
keep `selfplay play-app` running and run `npm run dev` in `apps/playground-web`
(opens at [http://127.0.0.1:4173/](http://127.0.0.1:4173/)).

## Further reading

- [Architecture](design.md) · [Adding a built-in Python game](extending.md)
- [How Studio calculates the Bushnell index](bushnell_metrics_calculation.md)
- [Game design archive](games/README.md) · [Research log](research_log.md) · [Research plan](../selfplay-research-plan.md)
- [Why AlphaZero first (vs. MuZero)](muzero_considerations.md) · [GCP remote training](gcp_remote_training.md)
