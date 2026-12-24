"""Run one experiment, from rules validation through the final Bushnell report."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import platform
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import numpy as np
import torch
from filelock import FileLock

from selfplay.bushnell.generation import BushnellGameSettings, bushnell_steps
from selfplay.bushnell.metrics import DECISIVE_THRESHOLD, aggregate_metrics
from selfplay.bushnell.opening import standard_opening
from selfplay.config import ExperimentConfig, ModelConfig
from selfplay.models import TorchPolicyValueEvaluator
from selfplay.search.batch import InferenceBatch, play_stream
from selfplay.studio.cadence import count_choices, estimated_games
from selfplay.studio.design import (
    CAPS,
    SEED,
    checked_game,
    implement,
    training_rules,
    validation_report,
)
from selfplay.studio.devices import (
    accelerator_runtime,
    diagnose,
    failure_message,
    probe,
    search_capacity,
)
from selfplay.studio.evaluations import append_record, point
from selfplay.studio.jobs import PROFILES, finish, load, save
from selfplay.studio.predictions import SAMPLE, ValueCheckPauseError, check_cache
from selfplay.studio.replay import frame, record_frame
from selfplay.studio.reporting import coordinates
from selfplay.studio.review import NeedsRulingError
from selfplay.studio.rules import DesignedGame
from selfplay.training.checkpoints import save_checkpoint
from selfplay.training.pipeline import AlphaZeroPipeline


def evaluation_layout(game, count, max_moves, simulations):
    """Separate logical search concurrency, tensor batch size and output buffering.

    Many evaluation games share a root or a cached prefix. Keep enough games in
    flight to fill the device after deduplication. Estimate separate allowances
    for Python search nodes and full replay records, including wide action sets.
    """
    games, trees = search_capacity(game, max_moves, simulations)
    capacity = min(count, games)
    active = min(capacity, 512, trees)
    return min(32, active), active, min(capacity, active * 3)


def config_for(game, path, status, budget):
    cfg = ExperimentConfig(
        game=game.name, experiment_name=status["title"], seed=status.get("seed", SEED)
    )
    if game.name == "designed":
        cfg.rules_js = training_rules(path, status)
    cfg.model = ModelConfig(
        channels=budget.channels, residual_blocks=budget.blocks, value_hidden_size=64
    )
    cfg.logging.root_dir = str(path)
    cfg.logging.checkpoint_dir = str(path / "checkpoints")
    cfg.logging.tensorboard = False
    cfg.logging.flush_every = 1
    cfg.training.device = status["device"]
    cfg.self_play.device = cfg.evaluation.device = status["search_device"]
    cfg.self_play.games_per_iteration = budget.batch
    cfg.self_play.workers = 1
    cfg.self_play.search_input_mode = status.get("engine", {}).get("mode", "standard")
    cfg.self_play.keep_game_records = False
    cfg.self_play.max_moves_per_game = status["max_moves"]
    cfg.self_play.sample_move_cutoff = cfg.mcts.temperature_drop_move = status["opening"]
    cfg.mcts.simulations = budget.simulations
    cfg.training.mode = "synchronous"
    cfg.training.iterations = budget.rounds
    cfg.training.batch_size = 64
    cfg.training.epochs_per_iteration = 1
    cfg.training.steps_per_epoch = budget.steps
    cfg.evaluation.enabled = False  # The Studio runs Bushnell after the final update.
    cfg.evaluation.reference_bot = "none"
    cfg.evaluation.games_per_iteration = budget.evaluation_games
    cfg.evaluation.random_opening_moves = status["opening"]
    cfg.evaluation.max_moves_per_game = status["max_moves"]
    bytes_per_example = 4 * (2 * game.action_size + math.prod(game.observation_shape)) + 1024
    cfg.self_play.replay_buffer_size = min(
        32000, max(status["max_moves"], 256 * 1024**2 // bytes_per_example)
    )
    return cfg


class Run:
    lag_window = None

    def __init__(self, path):
        self.path = path
        self.data = load(path / "status.json")
        self.last_frame = 0.0
        self.stats = dict(searches=0, reused=0, calls=0, positions=0, unique=0)
        self.timing = dict(self_play=0.0, training=0.0, evaluation=0.0)
        if self.data.get("resumed"):
            self.timing.update(self.data["timing"])
        if self.data["curriculum"]:
            # The actors play concurrently with the learner. Report total
            # curriculum wall time and learner time, never an invented zero.
            self.timing["self_play"] = None

    def update(self, **fields):
        if (self.path / "stop").exists():
            raise KeyboardInterrupt
        if fields.get("detail") and fields["detail"] != self.data["detail"]:
            print(fields["detail"], file=sys.stderr, flush=True)
        self.data.update(fields)
        self.data["updated"] = time.time()
        save(self.path / "status.json", self.data)

    def watch(self, game, jobs, inference, number, *, active=None, capacity=None, on_finish=None):
        active = active or inference.width
        stage = self.data["stage"]
        samples = self.data.setdefault("samples", [])
        previous = {field: getattr(inference, field) for field in self.stats}
        recordings = {}
        last_check = 0.0

        def record(index, move, result):
            nonlocal last_check
            now = time.monotonic()
            if now - last_check > 0.2:
                if (self.path / "stop").exists():
                    raise KeyboardInterrupt
                last_check = now
            if index % active:
                return
            # A long sample can still be in progress when the next one starts.
            # Save both by ordinal. Only the newer sample takes live focus.
            first = index not in recordings
            if first:
                recordings[index] = (len(samples) + 1, [])
                samples.append({"game": number + index, "stage": stage})
            sample, frames = recordings[index]
            done = record_frame(frames, game, move, result, self.data["max_moves"])
            if done or first or (sample == len(samples) and now - self.last_frame > 0.3):
                payload = dict(frames=frames, game=number + index, stage=stage, done=done)
                save(self.path / f"replay-{sample}.json", payload)
                self.last_frame = now
                if first:
                    self.update(sample=sample, sample_game=number + index)
                if done:
                    recordings.pop(index)
                    if "board" in frames[-1] and sample == len(samples):
                        self.data["thumbnail"] = frames[-1]["board"]
                        if "board_layout" in frames[-1]:
                            self.data["board_layout"] = frames[-1]["board_layout"]

        yield from play_stream(
            jobs,
            inference,
            width=active,
            capacity=capacity or active,
            overlap_evaluation=(
                stage == "Evaluation"
                and os.environ.get("SELFPLAY_MPS_EVAL_OVERLAP") == "1"
                and os.environ.get("SELFPLAY_OVERLAP") != "0"
                and os.environ.get("SELFPLAY_NO_METAL") != "1"
                and type(game) is DesignedGame
                and type(inference) is InferenceBatch
                and inference.device.type == "mps"
                and active > inference.width
            ),
            on_move=record,
            on_finish=on_finish,
        )
        for field in self.stats:
            self.stats[field] += getattr(inference, field) - previous[field]

    def snapshot(self, pipeline, width):
        # Search only sees an independent snapshot with batch normalization
        # folded into the convolutions. Keep the learner's mutable weights separate.
        device = pipeline.self_play_device
        model = pipeline.model.frozen_snapshot(device)
        evaluator = TorchPolicyValueEvaluator(pipeline.game, model, device)
        return evaluator, InferenceBatch(model, device, width=width)

    def prepare_engine(self, game, cap):
        from selfplay.search.inputs import configure_inputs
        from selfplay.studio.engine import calibrate

        # A resume uses the original policy, including pre-calibration archives.
        if not self.data.get("resumed") and "engine" not in self.data:
            self.update(detail="Timing the rules locally")
            report = calibrate(
                game,
                cap,
                PROFILES["preview"].simulations,
                cancelled=(self.path / "stop").exists,
                device=self.data["search_device"],
            )
            self.update(engine=report)
        configure_inputs(game, self.data.get("engine", {}).get("mode", "standard"))

    def run(self):
        torch.set_num_threads(1)
        if self.data.get("retest_of"):
            from selfplay.studio.retest import evaluate

            return evaluate(self)
        targets = self.data["device"], self.data["search_device"]
        self.update(
            pid=os.getpid(),
            detail="Checking local compute",
            accelerator_runtime=accelerator_runtime(*targets),
        )
        if (
            self.data["method"] == "chatgpt"
            and not self.data.get("resumed")
            and "train_started" not in self.data
            and any(device != "cpu" for device in targets)
        ):
            # A working matrix multiply cannot verify the convolution kernels.
            # Exercise the actual board network before consuming plan usage.
            diagnose(*targets)
        else:
            for device in dict.fromkeys(targets):
                probe(device)
        if "train_started" in self.data:
            game, cap, opening, notes, lengths = checked_game(self.path, self.data)
        else:
            game, cap, opening, notes, lengths = implement(self.path, self.update)
        budget = PROFILES[self.data["profile"]]
        self.prepare_engine(game, cap)
        validated = dict(
            game=game.name,
            notes=notes,
            max_moves=cap,
            opening=opening,
            validation_lengths=lengths,
            timing=self.timing,
            inference=self.stats,
        )
        if getattr(game, "validation", None):
            validated["validation"] = validation_report(game, PROFILES["preview"].simulations)
        if self.data.get("pause_after_build") and "train_started" not in self.data:
            # This approval is spent. The next worker can only use local rules.
            for key in ("connection", "approval_generation", "pid"):
                self.data.pop(key, None)
            self.update(
                status="ready",
                stage="Playtest",
                detail="Try the rules, then start training when ready.",
                **validated,
            )
            return
        self.update(stage="Training", detail="Starting self-play", **validated)
        if budget.curriculum:
            from selfplay.studio.curriculum import train

            pipeline = train(self, game)
            try:
                if self.lag_window:
                    self.lag_window.seal()
                self.evaluate(game, pipeline)
            except BaseException:
                # Preserve the evaluation error even if closing the logger fails.
                with contextlib.suppress(Exception):
                    pipeline.logger.close()
                raise
            pipeline.logger.close()
            if self.lag_window:
                # Housekeeping must never turn published results into a failed run.
                with contextlib.suppress(Exception):
                    self.lag_window.release()
            return
        cfg = config_for(game, self.path, self.data, budget)
        save(self.path / "config.json", asdict(cfg))
        pipeline = AlphaZeroPipeline(cfg, game=game, defer_trainer=True)
        started = time.monotonic()
        try:
            from selfplay.search.metal import PreviewLease

            lease = PreviewLease.start(self.data["profile"], pipeline)
            replay = pipeline._self_play_replay_config()
            forecast = self.data.get("engine", {}).get("check_plan")
            preview_choices = []
            for iteration in range(1, budget.rounds + 1):
                self.update(detail=f"Training round {iteration} of {budget.rounds}")
                tick = time.monotonic()
                evaluator, inference = self.snapshot(pipeline, budget.batch)
                if lease is not None:
                    inference._preview_lease = lease
                jobs = [
                    pipeline.self_play_steps(
                        iteration,
                        i,
                        evaluator,
                        replay,
                        pipeline._self_play_seed(iteration, i),
                        game,
                    )
                    for i in range(budget.batch)
                ]
                results = self.watch(game, jobs, inference, (iteration - 1) * budget.batch + 1)
                for result in results:
                    if forecast:
                        preview_choices.append(count_choices(result.examples))
                    pipeline.replay_buffer.extend(result.examples)
                # No pending searches or GPU work. Every round has a new cache.
                if lease is not None and iteration < budget.rounds:
                    lease = lease.retire(inference._metal)
                self.timing["self_play"] += time.monotonic() - tick
                # Preview saves only a final model. The resumable curriculum
                # above uses the regular optimizer and checkpoint format.
                if iteration == 1:
                    from selfplay.studio.preview import PreviewAdamW

                    pipeline.torch_trainer = pipeline._make_trainer(optimizer_factory=PreviewAdamW)
                tick = time.monotonic()
                metrics = pipeline._train_iteration()
                self.timing["training"] += time.monotonic() - tick
                pipeline.logger.log_metrics("training", iteration, metrics)
                self.data["losses"].append(metrics["total_loss"])
                self.update(
                    games=iteration * budget.batch,
                    training_steps=iteration * budget.steps,
                    elapsed_training=time.monotonic() - started,
                )
            if forecast and preview_choices:
                # The probe sizes future buffers. Use the games already played to
                # estimate how quickly real choices will fill them.
                forecast["preview_games"] = len(preview_choices)
                for row in forecast["tiers"].values():
                    row["preview_estimate"] = estimated_games(row, preview_choices)
            checkpoint = self.path / "checkpoints" / "final.pt"
            save_checkpoint(
                checkpoint,
                pipeline.model,
                cfg,
                budget.rounds,
                metadata={
                    "design_sha256": self.data["digest"],
                    "rules_sha256": self.data.get("rules_sha256"),
                },
            )
            self.evaluate(game, pipeline)
        finally:
            pipeline.logger.close()

    def evaluation_batch(self, game, pipeline, *, record_frames, adaptive=None):
        """Use the same search settings, seeds and opening policy at every tier."""
        count, sims = self.data["evaluation_games"], self.data["evaluation_simulations"]
        settings = BushnellGameSettings(
            self.data["opening"],
            self.data["max_moves"],
            self.data.get("seed", SEED),
            adaptive=adaptive,
        )
        search = replace(pipeline.config.mcts, simulations=sims)
        width, active, capacity = evaluation_layout(game, count, settings.max_moves, sims)
        evaluator, inference = self.snapshot(pipeline, width)
        inference.preserve_sample = record_frames
        jobs = (
            bushnell_steps(
                game=game,
                evaluator=evaluator,
                mcts_config=search,
                settings=settings,
                game_index=i,
                frame_encoder=frame if record_frames else None,
            )
            for i in range(count)
        )
        return settings, jobs, inference, active, capacity

    def compare_tiers(self, game, pipeline):
        if (
            self.data["profile"] != "curriculum"
            or self.data.get("retest_of")
            or not self.data.get("scales")
        ):
            return []

        def progress(tier, completed):
            count = self.data["evaluation_games"]
            self.update(
                stage="Evaluation",
                mastery_progress=dict(tier=tier, completed=completed),
                detail=f"Mastery curve · {tier} · {completed} of {count} games",
            )

        from selfplay.studio.mastery import earlier_tiers

        started = time.monotonic()
        try:
            return earlier_tiers(self, game, pipeline.config, progress)
        except Exception:
            # Missing or incompatible historical checkpoints must never cost
            # the user their final evaluation. Leave diagnostics in worker.log.
            traceback.print_exc()
            self.data["mastery_unavailable"] = True
            return []
        finally:
            self.data.pop("mastery_progress", None)
            self.timing["mastery"] = time.monotonic() - started

    def evaluate(self, game, pipeline, *, fixed_opening: int | None = None):
        # Resolve once, after training and before measuring any checkpoint.
        # A retest inherits its parent's actual count unless explicitly changed.
        validation_lengths = self.data.get("validation_lengths", [])
        limit = self.data.setdefault("opening_limit", self.data["opening"])
        standard = standard_opening(limit, validation_lengths)
        # Fixed-checkpoint benchmarks compare identical move sampling across engines.
        # Those jobs have no training phase or game validation history.
        if fixed_opening is not None:
            if type(fixed_opening) is not int or not 0 <= fixed_opening <= limit:
                raise ValueError("Fixed opening must be within the opening limit.")
            self.data["opening"] = fixed_opening
        elif not self.data.get("retest_of"):
            self.data["opening"] = standard
        earlier = self.compare_tiers(game, pipeline)
        count, sims = self.data["evaluation_games"], self.data["evaluation_simulations"]
        self.update(stage="Evaluation", detail=f"Evaluating 0 of {count} games")
        started = time.monotonic()
        settings, jobs, inference, active, capacity = self.evaluation_batch(
            game, pipeline, record_frames=True
        )
        self.data["evaluation_layout"] = dict(
            width=inference.width, active=active, capacity=capacity
        )
        lines = Counter()
        lengths = []
        truncated = 0
        points = []
        digest = hashlib.sha256()
        offset = 0

        def capture(row, volume, tension, effective):
            points.append(point(row, offset, volume, tension, effective))

        last_update = 0.0
        completed = 0

        predictions = None

        def progress(index, result):
            nonlocal completed, last_update, predictions
            completed += 1
            if predictions is None and len(inference.cache) >= SAMPLE:
                predictions = check_cache(inference.cache)
            now = time.monotonic()
            if completed == count or now - last_update >= 1:
                last_update = now
                self.update(evaluated=completed, detail=f"Evaluated {completed} of {count} games")

        def records(handle):
            nonlocal truncated, offset
            for row in self.watch(
                game, jobs, inference, 1, active=active, capacity=capacity, on_finish=progress
            ):
                offset = append_record(row, handle, digest)
                lines[tuple(t["action"] for t in row["turns"])] += 1
                lengths.append(row["turn_count"])
                truncated += int(row["truncated"])
                yield row

        with (self.path / "games.jsonl").open("wb") as handle:
            summary = aggregate_metrics(records(handle), on_game=capture)
            index = {"games": points, "bytes": handle.tell(), "sha256": digest.hexdigest()}
        save(self.path / "evaluations.json", index)
        self.timing["evaluation"] = time.monotonic() - started
        summary.update(
            game=game.name,
            id=self.path.name,
            title=self.data["title"],
            profile=self.data["profile"],
            games=count,
            mcts_simulations=sims,
            max_moves=settings.max_moves,
            opening_moves=settings.opening_moves,
            standard_opening_moves=standard,
            opening_limit=limit,
            opening_median_moves=median(validation_lengths) if validation_lengths else None,
            seed=settings.seed,
            decisive_threshold=DECISIVE_THRESHOLD,
            average_game_length=float(np.mean(lengths)),
            truncated=truncated,
            training_games=self.data["games"],
            training_simulations=self.data["simulations"],
            training_steps=self.data["training_steps"],
            design_sha256=self.data["digest"],
            rules_sha256=self.data.get("rules_sha256"),
            notes=self.data["notes"],
            distinct_lines=len(lines),
            most_common_count=max(lines.values()),
            decisive_from_start=sum(p["effective_turns"] == 0 for p in points),
            method=self.data["method"],
            model=self.data.get("model"),
            training_device=str(pipeline.device),
            search_device=str(pipeline.self_play_device),
            accelerator_runtime=self.data.get("accelerator_runtime"),
            evaluation_backend=inference.backend,
            python_version=platform.python_version(),
            numpy_version=np.__version__,
            torch_version=str(torch.__version__),
            seconds=self.timing,
            inference=self.stats,
            evaluation_layout=self.data["evaluation_layout"],
            inference_scope="evaluation" if self.data["curriculum"] else "training_and_evaluation",
            custom_budget=self.data.get("custom_budget", False),
        )
        if "engine" in self.data:
            summary["engine"] = self.data["engine"]
        if self.data.get("check_plan"):
            summary.update(
                check_plan=self.data["check_plan"], check_schedule=self.data["check_schedule"]
            )
        if self.data.get("retest_of"):
            summary.update(
                retest_of=self.data["retest_of"],
                training_seed=self.data["training_seed"],
                tier=self.data["tier"],
                scales=self.data["scales"],
                inference_scope="evaluation",
            )
        if self.data["curriculum"]:
            summary.update(
                {
                    key: self.data[key]
                    for key in (
                        "tier",
                        "tiers",
                        "scales",
                        "stages",
                        "checks",
                        "recipe",
                        "actor_widths",
                        "actor_processes",
                        "stop_reason",
                        "probe",
                    )
                }
            )
        # Reuse cached raw predictions before any legal move masking. No extra inference.
        if predictions := predictions or check_cache(inference.cache_for_check()):
            summary["prediction_check"] = predictions
        summary.update(coordinates(self.path, summary))
        if earlier:
            from selfplay.studio.mastery import curve_point

            last = curve_point(summary, self.data["tier"], self.data["training_steps"])
            self.data["mastery"] = [*earlier, last]
        # A padded training limit can exceed the game's actual rule bound.
        bound = min(self.data["max_moves"], CAPS.get(game.name, self.data["max_moves"]))
        if bound <= 16:
            from selfplay.evaluation.model_policy import final_policy_check

            summary["optimality"] = final_policy_check(game, pipeline.model, bound)
        save(self.path / "summary.json", summary)
        self.update(
            stage="Results",
            status="completed",
            ended=time.time(),
            metrics=summary,
            detail=f"{count} evaluation games · {sims} simulations per move",
        )


def execute(path):
    with FileLock(str(path / "worker.lock"), timeout=0):
        if load(path / "status.json")["status"] != "running":
            return 1
        try:
            Run(path).run()
        except NeedsRulingError as exc:
            # Release the GPU slot while the author decides. No checkpoint exists yet.
            state = load(path / "status.json")
            state.update(
                status="needs_input",
                stage="Rules review",
                review=exc.review,
                ended=time.time(),
                detail=str(exc),
            )
            save(path / "status.json", state)
            return 2
        except ValueCheckPauseError as exc:
            finish(path, "stopped", str(exc))
            return 130
        except KeyboardInterrupt:
            finish(path, "stopped", "Stopped by user")
            return 130
        except Exception as exc:
            traceback.print_exc()
            finish(path, "failed", failure_message(exc))
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(execute(Path(sys.argv[1])))
