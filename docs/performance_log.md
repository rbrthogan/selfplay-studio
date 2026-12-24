# Performance Log

This log tracks measured throughput changes against the original baseline for the current
optimization pass.

## Benchmark Shape

Command:

```bash
PYTHONPATH=src python3 tools/benchmark_pipeline.py
```

Benchmark settings used for the logged comparisons below:

- `self_play.games_per_iteration = 2`
- `evaluation.games_per_iteration = 2`
- `mcts.simulations = 32`
- `self_play.max_moves_per_game = 80`
- `training.steps_per_epoch = 16`
- `training.epochs_per_iteration = 1`
- `training.batch_size = 64`
- `model.channels = 64`
- `model.residual_blocks = 4`
- `model.value_hidden_size = 64`
- `self_play.keep_game_records = true`
- `self_play.record_root_visits = true`

## 2026-03-16

### Baseline

Before any changes, with replay records enabled and self-play/evaluation inheriting the MPS device:

| Stage | Seconds | Throughput | Speedup vs baseline |
| --- | ---: | ---: | ---: |
| Self-play | 17.435 | 7.74 examples/s | 1.00x |
| Training | 1.407 | 727.62 sampled examples/s | 1.00x |
| Evaluation | 25.596 | n/a | 1.00x |
| Total | 44.438 | n/a | 1.00x |

### Pass 1

Changes kept:

- route self-play and evaluation to CPU by default when training is on MPS
- avoid full action-space policy remapping on every MCTS leaf
- cache/legal-action optimize checkers move generation
- stop building replay artifacts unless configured to do so

Result with replay records enabled:

| Stage | Seconds | Throughput | Speedup vs baseline |
| --- | ---: | ---: | ---: |
| Self-play | 2.681 | 50.35 examples/s | 6.50x |
| Training | 0.938 | 1091.71 sampled examples/s | 1.50x |
| Evaluation | 4.594 | n/a | 5.57x |
| Total | 8.213 | n/a | 5.41x |

### Pass 2

Changes kept:

- trace and freeze CPU inference models used for self-play and evaluation

Intermediate result with replay records enabled:

| Stage | Seconds | Throughput | Speedup vs baseline |
| --- | ---: | ---: | ---: |
| Self-play | 1.546 | 87.33 examples/s | 11.28x |
| Training | 0.859 | 1192.52 sampled examples/s | 1.64x |
| Evaluation | 2.595 | n/a | 9.86x |
| Total | 5.000 | n/a | 8.89x |

### Pass 3

Changes kept:

- reuse already-prepared inference models when evaluation needs the same incumbent weights seen in
  self-play
- cache the bootstrap inference model for repeated evaluation use

Result from `output/benchmark_pipeline_20260316.json`:

| Stage | Seconds | Throughput | Speedup vs baseline |
| --- | ---: | ---: | ---: |
| Self-play | 1.711 | 78.91 examples/s | 10.19x |
| Training | 0.899 | 1139.29 sampled examples/s | 1.57x |
| Evaluation | 1.896 | n/a | 13.50x |
| Total | 4.505 | n/a | 9.86x |

### Experimental Branches Not Kept

- Subtree reuse between self-play moves was tested and then removed.
- It did not produce a clean wall-clock win and it pushed short benchmark games toward the move cap,
  which is not acceptable without deeper validation.

### Replay Sampling Follow-Up

Changes kept:

- add `self_play.game_record_budget` and `evaluation.game_record_budget`
- rank replay candidates and only write the highest-interest subset
- keep replay payloads compact by disabling root visit distributions when desired

Quick A/B/C check on the post-fix pipeline with CPU self-play/evaluation and compact replay payloads:

| Mode | Replay files written | Median total seconds | Relative vs no replay |
| --- | ---: | ---: | ---: |
| Replay off | 0 | 8.408 | 1.00x |
| Sampled (`budget = 2` per category) | 6 | 8.079 | 1.04x |
| Save all compact replays | 24 | 8.539 | 0.98x |

Notes:

- the sampled mode wrote `2` self-play games, `2` vs-random games, and `2` vs-previous games
- this benchmark is noisy enough that the sampled mode should be interpreted as "no measurable
  regression" rather than a real speedup
- saving every compact replay was still close to replay-off, but sampled capture is the safer default
  for long runs
