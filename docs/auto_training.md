# Auto Curriculum Training

Use `maintain-auto` to train a registered game and monitor progress in a
background thread. Use `train-auto` to run the trainer on its own. For a
game described in Markdown, use [Studio](studio.md).

## Choose the training and search devices

Both research commands default to Apple MPS. Append the options for your
device to the commands below, including when you resume a run.

| Hardware | Options |
| --- | --- |
| Apple silicon | `--training-device mps --search-device mps` |
| NVIDIA CUDA or AMD ROCm | `--training-device cuda:0 --search-device cuda:0` |
| CPU | `--training-device cpu --search-device cpu` |

Use the [GPU setup guide](studio.md#choose-the-pytorch-build) to select a
compatible PyTorch build. Replace `0` with the desired GPU index. With
`maintain-auto`, `--evaluation-device cpu` runs the separate monitor on CPU.

## What It Does

```sh
selfplay maintain-auto connect4
```

The runner follows these steps.

1. probe the game to estimate its scale
2. choose the starting tier from the probe result
3. build a stage ladder from that tier up to the configured max tier
4. run training in fixed wall-clock chunks
5. check the curriculum controller after each chunk
6. promote to the next tier when the current tier has plateaued
7. stop automatically when the final tier has plateaued

The default max tier is `XLarge`.

## Common Commands

Train and monitor the game with the default settings.

```bash
selfplay maintain-auto connect4
```

Stop after a four-hour budget.

```bash
selfplay maintain-auto connect4 --max-wall-clock-minutes 240
```

Limit the largest model to Large.

```bash
selfplay maintain-auto connect4 --max-tier Large
```

Resume the latest interrupted run.

```bash
selfplay maintain-auto --resume-run runs/connect4_auto_latest
```

Continue training after the final tier reaches a plateau.

```bash
selfplay maintain-auto connect4 --run-forever-at-max-tier
```

Create the plan and inspect it before training.

```bash
selfplay maintain-auto connect4 --plan-only
```

## Default Curriculum Policy

The controller tests progress by playing the current model against earlier
versions of itself. It chooses the two opponents by looking back a fixed
number of replay windows for the current tier.

| Setting | Default |
| --- | --- |
| Time per chunk | 60 minutes |
| Short lag | 2 replay windows |
| Long lag | 4 replay windows |
| Plateau | Expected score of 0.60 or less against both opponents |
| Consecutive confirmations | 3 |
| Minimum time before promotion checks | 20 minutes |
| Minimum time on the final tier | 240 minutes |
| Final tier | Stop on a confirmed plateau |

## Evaluation During Training

The checkpoint matches decide when to promote. Games with a reference bot
can also track performance against it. These optional measurements do not
affect promotion, so games without bots use the same controller.

`maintain-auto` starts an evaluation thread in the training process.
By default it checks completed chunks, respects each monitor's interval,
skips checkpoints where no monitor is due, and uses eight games per suite.
Change the number of games with `--monitor-games`. Use `--force-full-monitors`
or `--include-current-chunk` for more frequent checks if you can spare
the compute time.

## Run Layout

An auto-curriculum run is stored as one parent run with per-stage child runs underneath it.

```text
runs/<game>-auto-curriculum_<timestamp>/
  run.json
  configs/<tier>/chunk_001.toml
  stages/<tier>/chunk_001/
  checkpoints/<tier>/chunk_001/
```

Useful fields in the parent `run.json`:

- `stage_tiers`: the planned ladder from the probe start tier to the max tier
- `current_stage_index` and `current_stage_tier`: current position in the ladder
- `stages[*].chunks[*]`: child chunk runs recorded in order
- `decisions`: curriculum-controller decisions after each chunk
- `latest_checkpoint`: most recent resumable checkpoint
- `stop_reason`: why the run ended

The runner also maintains a latest symlink:

- `runs/<game>_auto_latest`

## Resume Behavior

Resuming an auto run restores the curriculum state, not just the model weights.

That includes:

- current tier and stage index
- prior stage history
- chunk history
- consecutive plateau confirmations
- latest checkpoint locations

If the previous process finished a chunk but exited before the parent manifest was updated, the
resume path will recover that chunk from the child run directory before continuing.

## Viewing progress

The [classic dashboard](http://127.0.0.1:8000/classic) lists child runs
separately. For these research commands, use the parent `run.json` to
follow the whole curriculum. Runs started in [Studio](studio.md) have a
single training timeline with model changes marked on the loss curve.
