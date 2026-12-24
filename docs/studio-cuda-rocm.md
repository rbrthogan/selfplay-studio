# Measure GPU performance on NVIDIA or AMD

## Search overlap

This optional experiment evaluates a frozen Four in a Row or custom Studio policy. It leaves the app, training, precision and graph capture settings unchanged. There are no physical CUDA or ROCm results yet.

The ordinary eager path already stages a pinned upload, submits a whole batch and copies both network heads to the CPU together. The candidate runs a little CPU search after PyTorch submits the heads and before that readback. Only independent trees in the existing queue advance. The first dependency on a submitted request pauses gathering. If the batch will clear the cache, this step skips overlap. The original blocking readback remains in place before buffers can be reused.

## Reproduce

Use the [Studio installation guide](studio.md#choose-the-pytorch-build) and an activated Python environment with the correct PyTorch build. Run from a checkout on an idle GPU. Keep a custom CUDA or ROCm environment intact by using its Python directly. Both runtimes use PyTorch device IDs such as `cuda:0`. Use a trusted local `checkpoints/final.pt`. The benchmark reads embedded JavaScript rules for custom games.

First check the selected accelerator, then run a small two-arm correctness trial. Replace the checkpoint path in both commands below.

```sh
selfplay devices --device cuda:0
python tools/benchmark_cuda_overlap.py --checkpoint path/to/final.pt --gpu 0 --games 96 --simulations 48 > audit.json
```

Check the output for the expected GPU, runtime, native tree availability, actual width histogram, worker layout and nonzero candidate callbacks. Source-tree native extensions may differ from an installed wheel. Unavailable pinned host buffers stop the test. The tool respects `SELFPLAY_OVERLAP=0`. Turn off forced synchronous launches for timing.

For a timing comparison use the checkpoint simulation count. The following command runs a fresh audit at that count, then four balanced pairs. Allow time for ten full evaluations in fresh processes. Pair and game progress go to standard error. Use the project's long-job monitor when appropriate.

```sh
python tools/benchmark_cuda_overlap.py --checkpoint path/to/final.pt --gpu 0 --games 96 --timed > timing.json
```

Run the same protocol separately on a trained custom game and on Four in a Row. A second size, for example 132 games, probes a different queue load. Both use seed 7 starting at game zero. The larger set includes the first 96 games. For an independent check choose another trusted checkpoint or design. Keep the same environment and native builds within a comparison.

## Interpret the report

- Pair zero hashes all ordered network requests and returned predictions and rejects non-finite heads. Every pair must match complete game bytes, board frames, legal moves, visits, Q and root values, actions, outcomes, counters, histogram and scores. The measured pairs omit the network-byte hashes. The tool retains result digests and removes temporary game records.
- `active=false` means the candidate had no opportunity to gather. The report withholds speed ratios. A callback records a scheduling attempt. Device profiling would be needed to establish the amount of concurrent hardware activity.
- `report.seconds` measures checkpoint loading through the synchronized evaluation and report writes. Preparation of the shared checkpoint, process startup and the final comparisons are excluded. `report.watch_seconds` covers the Studio game generator, including replay writes, serialization and aggregation between yields. It excludes loading and final summary writes.
- Compare the four eager-over-candidate ratios for each clock. A median of at least 1.05 and at least three wins clear that clock. Use `report.seconds.cleared` as the primary result. Report failures and inactive workloads alongside favorable results. This trial cannot demonstrate training speed or strength changes.

The [separate CUDA graph trial](studio-performance.md#optional-cuda-graph-experiment) tests repeated full-width graph replay on NVIDIA with Four in a Row. Keep the experiments separate when interpreting timing.

## Replay uploads during training

This experiment works from a source checkout without a checkpoint or a
ChatGPT account. It generates legal Four in a Row games and measures the
learner separately from search. The `async` baseline uses the current
uploader. The `cuda_pinned` variant packs the same batches into page-locked
host memory. It retains each batch until the GPU has finished with the
entire window. The benchmark limits this storage to 32 MiB.

Use the same environment as above. Choose the device by its PyTorch index
and start with a short check. The profile inserts extra synchronization
outside the timed steps.

```sh
python tools/benchmark_learner.py --device cuda:0 --tier Small --variants async cuda_pinned --warmup 1 --steps 2 --pairs 2 --profile --output smoke.json
python tools/benchmark_learner.py --device cuda:0 --tier Small Medium Large --variants async cuda_pinned --warmup 4 --steps 32 --pairs 6 --seed 7 --output learner-7.json
```

The second command runs 1,296 updates across 36 newly initialized models.
The arms trade places after each pair. A change to a sampled budget, random
state, loss, optimizer state or model tensor stops the trial, even on a
repeated baseline. Check that the run completed for all requested tiers.

Read each tier separately. The `cuda_pinned` summary reports the median
paired ratio for steady steps and another ratio `including_warmup` that
includes the initial allocation and optimizer setup. A steady result
clears the first screen with at least six pairs, five wins per six and
a median of at least 1.05. Confirm promising results with seed 41, shorter
windows and a full training run before changing Studio. Neither this trial
nor its CPU fixtures establish an end-to-end speedup.
