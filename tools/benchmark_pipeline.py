from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

from selfplay.config.schema import ExperimentConfig
from selfplay.training.pipeline import AlphaZeroPipeline
from selfplay.utils.device import synchronize_torch_device


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    config = ExperimentConfig()
    config.training.mode = "synchronous"
    config.experiment_name = "benchmark"
    config.logging.root_dir = str(Path("runs") / "benchmark")
    config.logging.checkpoint_dir = "checkpoints"
    config.logging.tensorboard = False
    config.training.device = args.training_device
    config.self_play.device = args.self_play_device
    config.evaluation.device = args.evaluation_device
    config.model.channels = args.channels
    config.model.residual_blocks = args.blocks
    config.model.value_hidden_size = args.value_hidden_size
    config.self_play.games_per_iteration = args.self_play_games
    config.self_play.workers = args.workers
    config.self_play.max_moves_per_game = args.max_moves
    config.self_play.replay_buffer_size = args.replay_buffer_size
    config.self_play.keep_game_records = args.keep_game_records
    config.self_play.record_root_visits = args.record_root_visits
    config.mcts.simulations = args.simulations
    config.training.epochs_per_iteration = args.epochs_per_iteration
    config.training.steps_per_epoch = args.steps_per_epoch
    config.training.batch_size = args.batch_size
    config.evaluation.enabled = args.run_evaluation
    config.evaluation.games_per_iteration = args.evaluation_games
    config.evaluation.compare_with_random = args.compare_with_random
    config.evaluation.compare_with_previous = args.compare_with_previous
    config.evaluation.compare_with_bootstrap = args.compare_with_bootstrap
    config.evaluation.max_moves_per_game = args.max_moves
    return config


def run_benchmark(config: ExperimentConfig) -> dict[str, object]:
    pipeline = AlphaZeroPipeline(config)

    started = time.perf_counter()
    examples, self_play_metrics = pipeline._run_self_play(1)
    synchronize_torch_device(pipeline.self_play_device)
    self_play_seconds = time.perf_counter() - started
    pipeline.replay_buffer.extend(examples)

    started = time.perf_counter()
    training_metrics = pipeline._train_iteration()
    synchronize_torch_device(pipeline.device)
    training_seconds = time.perf_counter() - started

    evaluation_seconds = 0.0
    evaluation_metrics: dict[str, float] = {}
    if config.evaluation.enabled:
        reference_model = copy.deepcopy(pipeline.model).to(pipeline.device)
        started = time.perf_counter()
        evaluation_metrics = pipeline._run_evaluation(1, reference_model, None)
        synchronize_torch_device(pipeline.evaluation_device)
        evaluation_seconds = time.perf_counter() - started

    total_seconds = self_play_seconds + training_seconds + evaluation_seconds
    return {
        "config": {
            "training_device": str(pipeline.device),
            "self_play_device": str(pipeline.self_play_device),
            "evaluation_device": str(pipeline.evaluation_device),
            "experiment": asdict(config),
        },
        "self_play": {
            "seconds": self_play_seconds,
            "examples_per_second": (
                len(examples) / self_play_seconds if self_play_seconds > 0 else 0.0
            ),
            "examples": len(examples),
            "metrics": self_play_metrics,
        },
        "training": {
            "seconds": training_seconds,
            "sampled_examples_per_second": (
                float(training_metrics.get("sampled_examples", 0.0)) / training_seconds
                if training_seconds > 0
                else 0.0
            ),
            "metrics": training_metrics,
        },
        "evaluation": {
            "enabled": config.evaluation.enabled,
            "seconds": evaluation_seconds,
            "metrics": evaluation_metrics,
        },
        "total_seconds": total_seconds,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark self-play/training/evaluation throughput."
    )
    parser.add_argument("--training-device", default="auto")
    parser.add_argument("--self-play-device", default="auto")
    parser.add_argument("--evaluation-device", default="auto")
    parser.add_argument("--self-play-games", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--evaluation-games", type=int, default=2)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--max-moves", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps-per-epoch", type=int, default=16)
    parser.add_argument("--epochs-per-iteration", type=int, default=1)
    parser.add_argument("--replay-buffer-size", type=int, default=4096)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--value-hidden-size", type=int, default=64)
    parser.add_argument("--keep-game-records", action="store_true")
    parser.add_argument("--record-root-visits", action="store_true")
    parser.add_argument("--no-evaluation", dest="run_evaluation", action="store_false")
    parser.add_argument(
        "--no-compare-with-random",
        dest="compare_with_random",
        action="store_false",
    )
    parser.add_argument(
        "--no-compare-with-previous",
        dest="compare_with_previous",
        action="store_false",
    )
    parser.add_argument("--compare-with-bootstrap", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.set_defaults(
        run_evaluation=True,
        compare_with_random=True,
        compare_with_previous=True,
        compare_with_bootstrap=False,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_benchmark(build_config(args))
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
