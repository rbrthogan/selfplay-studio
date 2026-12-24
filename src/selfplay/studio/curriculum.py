"""Studio adapters for the project's continuous, tier-normalized curriculum."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.tiers import TIER_SPECS, tier_normalized_checkpoint_lags
from selfplay.models import load_model_state_dict
from selfplay.studio import cadence
from selfplay.studio.design import SEED, training_rules
from selfplay.studio.devices import search_capacity
from selfplay.studio.jobs import merge_live, save
from selfplay.studio.lag_window import LagWindow
from selfplay.studio.loss import record_loss, start_scale
from selfplay.studio.packed_adamw import PackedAdamW, use_packed_adamw
from selfplay.studio.predictions import MIN_CHECK, ValueCheckPauseError, check_cache, public_check
from selfplay.studio.replay import ActorReplay
from selfplay.training.buffer import ReplayReserve
from selfplay.training.checkpoints import (
    load_checkpoint_payload,
    save_checkpoint,
    update_latest_alias,
)
from selfplay.training.curriculum import (
    AutoCurriculumRunner,
    AutoCurriculumSettings,
    read_jsonl,
    resolve_checkpoint_iteration,
    run_elapsed_minutes,
)
from selfplay.training.pipeline import AlphaZeroPipeline
from selfplay.training.value_guard import ValueHeadGuard


def recipe(run) -> AutoCurriculumSettings:
    data = run.data
    settings = AutoCurriculumSettings(
        game=data["game"],
        seed=data.get("seed", SEED),
        training_device=data["device"],
        search_device=data["search_device"],
        max_wall_clock_minutes=data["max_minutes"],
        run_root=str(run.path / "curriculum"),
        experiment_name="studio",
        max_tier=data["max_tier"] or "XLarge",
    )
    if data["profile"] == "extended":
        # tools/run_curriculum_benchmark.py, tier_normalized_lag arm.
        settings.max_tier = data["max_tier"] or "XXLarge"
        settings.max_start_tier = settings.max_tier
        settings.probe_rollouts = 32
        settings.chunk_minutes = 10.0
        settings.lag_games = 32
        settings.lag_workers = 4
        settings.plateau_confirmations_required = 2
    else:
        # New full runs use self-play volume at every size, including the final one.
        settings.minimum_dwell_minutes = settings.final_stage_dwell_minutes = 0.0
        # Give each expanded network one full streak's worth of observations.
        settings.post_transfer_warmup_checks = settings.plateau_confirmations_required
    return settings


GAME_CHECKS = "games_and_decisions"


def volume_targets(tier, capacity):
    """Four nominal replay windows in games and in positions, respectively."""
    games, decisions = cadence.buffer_targets(tier, capacity)
    return 4 * games, 4 * decisions


def new_window(start, tier, capacity, schedule, *, stage=None):
    # Both earlier schedules are pinned on resume.
    if schedule == cadence.ROLLING_CHECKS:
        stage = stage or {}
        buffers = cadence.next_interval(stage.get("decisions", []))
        g, d = cadence.buffer_targets(tier, capacity)
        games, decisions = buffers * g, buffers * d
    elif schedule == GAME_CHECKS:
        games, decisions = volume_targets(tier, capacity)
    else:
        return dict(start=start, positions=0, target=4 * capacity)
    window = dict(
        start=start,
        positions=0,
        games=0,
        decisions=0,
        progress=0.0,
        game_target=games,
        decision_target=decisions,
        decision_cap=cadence.decision_cap(games, decisions),
    )
    if schedule == cadence.ROLLING_CHECKS:
        window.update(
            buffers=buffers,
            saved_buffers=0,
            seconds=0.0,
            anchors=[*stage.get("prior_buffers", ()), cadence.anchor(start, window)],
        )
    return window


def decision_metrics(results, cap):
    """Only real choices add decision credit. Cap each game before summing the batch."""
    decisions = sum(cadence.count_choices(result["examples"], cap) for result in results)
    return {"credited_decisions_since_last_step": decisions}


def advance_window(window, iteration, timing):
    """Count newly collected examples once, regardless of learner reuse or replay eviction."""
    window["positions"] += int(timing["examples_added_since_last_step"])
    if "game_target" in window:
        window["games"] += int(timing["games_completed_since_last_step"])
        window["decisions"] += int(timing["credited_decisions_since_last_step"])
        # Equal weight to games and choices. Round only for display. A very
        # short game still contributes its outcome, a long one has bounded weight.
        games, choices = window["game_target"], window["decision_target"]
        window["progress"] = (window["games"] * choices + window["decisions"] * games) / (
            2 * games * choices
        )
        if "anchors" in window:
            cadence.advance_anchors(window, iteration, timing)
            return check_due(window)
        halfway = window["progress"] >= 0.5
    else:
        halfway = window["positions"] >= window["target"] // 2
    if "middle" not in window and halfway and timing["reference_snapshot_saved"]:
        window.update(middle=iteration, middle_positions=window["positions"])
        if "game_target" in window:
            window.update(middle_games=window["games"], middle_decisions=window["decisions"])
    return check_due(window)


def check_due(window):
    if "anchors" in window:
        return cadence.ready(window)
    if "middle" not in window or window["positions"] <= window["middle_positions"]:
        return False
    if "game_target" in window:
        return window["progress"] >= 1
    return window["positions"] >= window["target"]


def actor_widths(game, max_moves, settings, tiers):
    """Bound the total number of concurrent games across self-play actors.

    The learner, per-game simulation counts and lag schedule are independent
    of this choice. Keep the chosen widths with the run when resuming.
    """
    widths = {}
    for tier in tiers:
        spec = TIER_SPECS[tier]
        requested = settings.self_play_workers
        if settings.search_device.startswith(("mps", "cuda")):
            # Bigger networks cost more per position. Limit the time old
            # snapshots stay in flight, especially after scaling up.
            requested = {"Nano": 64, "Micro": 64, "Small": 64, "Medium": 64, "Large": 32}.get(
                tier, requested
            )
        pending, trees = search_capacity(game, max_moves, spec.simulations, training=True)
        capacity = min(pending, trees)
        # When long games limit a small Apple GPU group, rounding down can
        # waste an entire slot out of five. Keep both memory bounds intact.
        if settings.search_device == "mps" and pending < 8 and pending <= trees:
            widths[tier] = min(requested, capacity)
        else:
            widths[tier] = min(requested, 1 << (capacity.bit_length() - 1))
    return widths


def _search_options(data, game, settings, widths):
    """Record experimental choices once for new Studio runs. Respect memory caps."""
    if (
        data["profile"] != "extended"
        or settings.search_device != "mps"
        or settings.training_device != "mps"
        or os.environ.get("SELFPLAY_NO_METAL") == "1"
    ):
        return {}
    options = {}
    if (
        data["game"] == "connect4"
        and widths.get("Small") == 64
        and os.environ.get("SELFPLAY_PROGRESSIVE_SEARCH") == "1"
    ):
        options["progressive"] = True
    if widths.get("Large") == 32:
        if (
            os.environ.get("SELFPLAY_MPS_ACTOR_WINDOW") == "64"
            and os.environ.get("SELFPLAY_OVERLAP") != "0"
            and data["game"] == "designed"
            and tuple(game.observation_shape) == (6, 3, 12)
            and game.action_size == 36
            and min(search_capacity(game, data["max_moves"], 384, training=True)) >= 64
        ):
            options["window"] = 64
        elif os.environ.get("SELFPLAY_MPS_LARGE_BATCH") == "24" and (
            tuple(game.observation_shape),
            game.action_size,
        ) in {((5, 6, 7), 7), ((6, 3, 12), 36)}:
            options["adaptive"] = True
    return options


def actor_processes(device, widths):
    """Split small Apple GPU batches across isolated search processes."""
    return {
        tier: 2 if device == "mps" and tier in {"Small", "Medium"} and width >= 64 else 1
        for tier, width in widths.items()
    }


def tuned_actors(game, data, widths, processes):
    """Only apply measured splits to eligible new runs, within today's memory caps."""
    from selfplay.studio.engine import split_widths

    options = data.get("engine", {}).get("parallel", {}).get("widths")
    if data.get("resumed") or data["search_device"] != "mps" or not options:
        return
    for tier, width in split_widths(game, data["max_moves"]).items():
        if options.get(tier) == width and widths.get(tier) == 32:
            widths[tier] = width
            processes[tier] = 2


# Allow a transient loss of variation to recover. A fourth consecutive flat
# sample warrants review, even when both lag scores meet the plateau threshold.
FLAT_CHECK_LIMIT = 4
_REPLAY_READINGS = (
    "replay_examples",
    "replay_games",
    "min_games_per_batch",
    "mean_games_per_batch",
)


def flat_value_check(decision):
    candidate = (decision.get("short_match") or {}).get("checkpoint_a") or {}
    check = public_check(candidate.get("prediction_check"))
    return bool(
        check
        and check["source"] == "search"
        and check["positions"] >= MIN_CHECK
        and (check["values"] == 1 or "value_span" in check)
    )


def check_summary(decision: dict) -> dict:
    summary = {
        k: decision.get(k)
        for k in (
            "tier",
            "reason",
            "stage_elapsed_minutes",
            "promote",
            "stop",
            "consecutive_plateau_checks",
        )
    }
    if "buffers" in decision:
        for key in ("buffers", "buffer_seconds", "controller_seconds"):
            summary[key] = decision[key]
    for label in ("short", "long"):
        match = decision.get(f"{label}_match")
        if match:
            if label == "short":
                check = public_check(match["checkpoint_a"].get("prediction_check"))
                if check and check["source"] == "search":
                    summary["prediction_check"] = check
            summary[label] = match["expected_score"]
            metrics = match.get("metrics") or {}
            record = [metrics.get("lag_check_" + k) for k in ("wins", "draws", "losses")]
            if all(value is not None for value in record):
                summary[label + "_record"] = [int(value) for value in record]
            for unit in ("positions", "games", "decisions"):
                key = f"{label}_{unit}"
                if key in decision:
                    summary[key] = decision[key]
            summary[label + "_iteration"] = match["checkpoint_b"]["iteration"]
            summary["iteration"] = match["checkpoint_a"]["iteration"]
            summary[label + "_lag"] = summary["iteration"] - summary[label + "_iteration"]
    return summary


def _trim_tail(folder: Path, pattern: str, keep: int):
    paths = sorted(folder.glob(pattern), key=lambda path: resolve_checkpoint_iteration(path) or 0)
    for path in paths[: max(0, len(paths) - keep)]:
        path.unlink(missing_ok=True)


class StudioRunner(AutoCurriculumRunner):
    """Use the shared curriculum, with additional checks on Studio candidates."""

    studio: Any = None
    chunk_started: float = 0.0
    window: dict | None = None
    archive_final_tier_references = False
    candidate_check = staticmethod(check_cache)

    def build_chunk_config(self, **kwargs):
        config = super().build_chunk_config(**kwargs)
        data = self.studio.data
        if self.manifest.get("position_checks") and self.current_stage()["chunks"]:
            # The continuous learner's iteration limit is absolute within a tier.
            config.training.iterations += self.current_stage()["chunks"][-1]["latest_iteration"]
        if data["profile"] == "extended":
            # The March 30 benchmark predates the increase to 16 replay passes.
            config.training.max_replay_passes_per_game = 8.0
            # Preserve the exact lag opponents even when the last iteration is
            # off the periodic monitoring stride. The final tier never promotes.
            if kwargs["tier"] != self.manifest["stage_tiers"][-1]:
                config.evaluation.compare_with_checkpoint_lag_interval = 1
            elif not self.archive_final_tier_references:
                # No lag matches run on this tier. Actor updates and resume
                # checkpoints use their own intervals.
                config.evaluation.compare_with_checkpoint_lag_interval = 0
        if data["game"] == "designed":
            config.rules_js = training_rules(self.studio.path, data)
            config.self_play.max_moves_per_game = data["max_moves"]
            config.evaluation.max_moves_per_game = data["max_moves"]
        config.self_play.workers = data.get("actor_widths", {}).get(
            kwargs["tier"], config.self_play.workers
        )
        processes = data.get("actor_processes", {}).get(kwargs["tier"], 1)
        config.self_play.inference_batch_size = config.self_play.workers // processes
        config.self_play.search_input_mode = data.get("engine", {}).get("mode", "standard")
        config.self_play.keep_game_records = False
        config.self_play.record_root_visits = False
        config.evaluation.keep_game_records = False
        config.evaluation.record_root_visits = False
        return config

    def lag_seed(self, stage_index):
        if self.studio.data["profile"] == "extended":
            return self.settings().seed + len(self.current_stage()["chunks"]) + 100 * stage_index
        return super().lag_seed(stage_index)

    def finalize_chunk_payload(self, **kwargs):
        payload = super().finalize_chunk_payload(**kwargs)
        path = payload.get("latest_checkpoint")
        if path and (self.studio is None or payload["child_status"] != "completed"):
            # A force-stop may interrupt either side of the atomic latest.pt
            # replacement. Only its optimizer and replay can resume training.
            if not Path(path).resolve().is_relative_to(self.run_dir):
                raise ValueError("Resume checkpoint outside the curriculum folder.")
            checkpoint = load_checkpoint_payload(path)
            state = (checkpoint.get("metadata") or {}).get("continuous") or {}
            payload["recovery"] = {
                "reported_iteration": payload["latest_iteration"],
                "next_game_id": state.get("next_game_id"),
            }
            payload["latest_iteration"] = int(checkpoint["iteration"])
            payload["latest_evaluated_iteration"] = int(state.get("latest_evaluated_iteration", 0))
            # A stopped learner can roll back past a weight-only snapshot.
            stage = kwargs["stage"]
            if stage.get("value_repair", {}).get("iteration", 0) > payload["latest_iteration"]:
                stage.pop("value_repair")
            if "mastery_marks" in stage:
                stage["mastery_marks"] = [
                    mark
                    for mark in stage["mastery_marks"]
                    if mark["iteration"] <= payload["latest_iteration"]
                ]
        if self.studio is None and path:
            # A killed worker can't finalize its own chunk. Recovery happens
            # before Studio attaches. Only charge the time to the last durable
            # checkpoint, even if the machine was off for days.
            started = datetime.fromisoformat(payload["started_at"])
            saved = Path(payload["latest_checkpoint"]).stat().st_mtime
            end = max(started.timestamp(), min(saved, time.time()))
            payload.update(
                wall_seconds=end - started.timestamp(),
                completed_at=datetime.fromtimestamp(end, tz=started.tzinfo).isoformat(),
            )
        return payload

    def restore_recovered_progress(self, run):
        """Reconcile the cumulative Studio axis with the actual resume weights."""
        if int(self.manifest["current_stage_index"]) >= len(self.manifest["stages"]):
            return
        chunks = self.current_stage()["chunks"]
        if not chunks or "recovery" not in chunks[-1]:
            return
        chunk = chunks[-1]
        data = run.data
        saved = chunk["latest_iteration"]
        displayed = data.get("iteration", 0)
        data["elapsed_training"] = 60 * run_elapsed_minutes(self.manifest)
        next_id = chunk["recovery"].get("next_game_id")
        if next_id is not None:
            data["games"] = int(next_id) - 1
        if saved == displayed:
            return

        low, high = sorted((saved, displayed))
        sign = 1 if saved > displayed else -1
        updates = {}
        # The training row is flushed before the alias changes. Timing is
        # written afterwards, so the final timing row may still be missing.
        for row in read_jsonl(Path(chunk["run_dir"]) / "metrics.jsonl"):
            step, metrics = row["step"], row["metrics"]
            if row["stream"] == "training":
                updates[step] = metrics
            elif row["stream"] == "timing" and low < step <= high:
                for key in ("training", "learner_idle"):
                    elapsed = run.timing.get(key, 0) + sign * metrics[key + "_seconds"]
                    run.timing[key] = max(0, elapsed)

        if any(step not in updates for step in range(low + 1, high + 1)):
            raise ValueError("Missing training records for the interrupted checkpoint.")
        data["training_steps"] += sign * sum(
            int(updates[step]["training_steps"]) for step in range(low + 1, high + 1)
        )
        data["iteration"] = saved
        for key in _REPLAY_READINGS:
            data.pop(key, None)
        # The sparse chart may have dropped the point at the recovered step.
        steps = data.get("loss_steps", [])
        ceiling = data["training_steps"] - int(saved in updates)
        keep = sum(step <= ceiling for step in steps)
        data["loss_steps"] = steps[:keep]
        data["losses"] = data["losses"][:keep]
        if saved in updates:
            record_loss(data, updates[saved]["total_loss"])

    def write_manifest(self):
        super().write_manifest()
        if self.studio is None or (self.studio.path / "stop").exists():
            return
        state = self.manifest.get("controller_state") or {}
        match = None
        detail = {}
        if state:
            match = {
                k: state.get(k) for k in ("phase", "device", "progress", "reference_iteration")
            }
            label = "Short" if state["phase"] == "short_lag_match" else "Long"
            detail["detail"] = f"{label} lag check against iteration {state['reference_iteration']}"
        merge_live(self.studio.path, self.studio.data)
        self.studio.update(
            controller=match,
            value_repairs=[
                stage["value_repair"]
                for stage in self.manifest["stages"]
                if "value_repair" in stage
            ],
            checks=[check_summary(d) for d in self.manifest["decisions"]],
            stages=[
                {
                    "tier": stage["tier"],
                    "status": stage["status"],
                    "chunks": len(stage["chunks"]),
                    "wall_seconds": stage["wall_seconds"],
                    "confirmations": stage["consecutive_plateau_checks"],
                }
                for stage in self.manifest["stages"]
            ],
            **detail,
        )

    def make_pipeline(self, config):
        start = time.perf_counter()
        stage = self.current_stage()
        run = self.studio
        chunk = self.manifest["current_chunk"]
        if self.manifest.get("position_checks"):
            # Only completed decisions start a new window. Time caps and a graceful
            # stop can split a single window over several chunks.
            start_iteration = stage["chunks"][-1]["latest_iteration"] if stage["chunks"] else 0
            self.window = deepcopy(
                stage.get("window")
                or new_window(
                    start_iteration,
                    stage["tier"],
                    config.self_play.replay_buffer_size,
                    self.manifest.get("check_schedule"),
                    stage=stage,
                )
            )
            # Preserve the chunk's start state for recovery of an interrupted worker.
            chunk["window"] = deepcopy(self.window)
            self.write_manifest()
        save(run.path / "config.json", asdict(config))
        if run.data.get("tier") != stage["tier"]:
            for key in _REPLAY_READINGS:
                run.data.pop(key, None)
        start_scale(run.data, stage["tier"], config.model.channels, config.model.residual_blocks)
        run.update(
            detail=f"{stage['tier']} · training chunk {chunk['chunk_index']}",
            tier=stage["tier"],
            chunk=chunk["chunk_index"],
            tier_index=self.manifest["current_stage_index"],
            iteration=self.manifest["latest_iteration"] if not chunk["transfer_checkpoint"] else 0,
            lags=None if self.window else tier_normalized_checkpoint_lags(stage["tier"]),
            check_window=self.window,
            chunk_elapsed_seconds=0.0,
            transferred=bool(chunk["transfer_checkpoint"]),
            channels=config.model.channels,
            blocks=config.model.residual_blocks,
            steps=config.training.steps_per_epoch,
            simulations=config.mcts.simulations,
            evaluation_simulations=config.mcts.simulations,
            elapsed_training=60.0 * run_elapsed_minutes(self.manifest),
        )
        pipeline = super().make_pipeline(config)
        if config.training.backend == "torch" and use_packed_adamw(
            pipeline.model, pipeline.device, run.data["profile"], stage["tier"]
        ):
            pipeline.torch_trainer = pipeline._make_trainer(optimizer_factory=PackedAdamW)
        if self.manifest.get("value_guard") and config.training.backend == "torch":
            pipeline.smooth_transfer_depth = True
            version = self.manifest["value_guard"]
            pipeline.torch_trainer.value_guard = ValueHeadGuard(version=version)
            if version >= 3:
                spec = TIER_SPECS[stage["tier"]]
                pipeline.replay_reserve = ReplayReserve.for_iteration(
                    config, spec.replay_window_iterations
                )
        pipeline.share_actor_references = run.data["profile"] == "extended"
        options = run.data.get("actor_search_options", {})
        if stage["tier"] == "Large":
            pipeline.actor_search_options = {
                k: options[k] for k in ("window", "adaptive") if k in options
            }
        elif (
            options.get("progressive")
            and stage["tier"] == "Small"
            and self.manifest["current_stage_index"] == 0
            and chunk["chunk_index"] == 1
            and not run.data.get("resumed")
            and config.mcts.simulations == 160
        ):
            pipeline.actor_search_options = {
                "early_start": time.monotonic() - (time.perf_counter() - start)
            }
        pipeline.actor_observer = ActorReplay(
            run.path,
            list(run.data.get("samples", [])),
            chunk["chunk_index"],
            config.self_play.max_moves_per_game,
            stage["tier"],
        )
        # Include setup and actor launch in the budget for each chunk.
        pipeline.chunk_start_counter = start
        pipeline.stop_requested = (run.path / "stop").exists
        pipeline.on_collection_end = self.on_collection_end
        self.chunk_started = time.monotonic() - (time.perf_counter() - start)
        if self.window and "decision_cap" in self.window:
            cap = self.window["decision_cap"]
            pipeline.collection_metrics = lambda results: decision_metrics(results, cap)
        pipeline.on_iteration = self.on_iteration
        return pipeline

    def on_collection_end(self, games, idle_seconds):
        """Keep partial collections in the totals without inventing a learner update."""
        run = self.studio
        run.data["games"] += games
        run.timing["learner_idle"] = run.timing.get("learner_idle", 0.0) + idle_seconds
        if (run.path / "stop").exists():
            save(run.path / "status.json", run.data)

    def on_iteration(self, iteration, training, timing):
        run = self.studio
        if timing.get("reference_snapshot_saved") and getattr(run, "lag_window", None):
            run.lag_window.record(iteration)
        data = run.data
        data["games"] += int(timing["games_completed_since_last_step"])
        data["training_steps"] += int(timing["training_steps_executed"])
        run.timing["training"] += timing["training_seconds"]
        run.timing["learner_idle"] = (
            run.timing.get("learner_idle", 0.0) + timing["learner_idle_seconds"]
        )
        due = self.window is not None and advance_window(self.window, iteration, timing)
        inactive = (
            training.get("value_projection_peak") == 0 or training.get("value_hidden_peak") == 0
        )
        if inactive and training["sampled_examples"] >= 64:
            # Record the first fully inactive iteration. The loss is applied
            # continuously, even before this point. No weights are overwritten.
            stage = self.current_stage()
            if "value_repair" not in stage or stage["consecutive_plateau_checks"]:
                stage.setdefault(
                    "value_repair",
                    dict(
                        tier=data["tier"],
                        iteration=iteration,
                        guard_loss=training["value_guard_loss"],
                    ),
                )
                stage["consecutive_plateau_checks"] = 0
                self.write_manifest()
        record_loss(data, training["total_loss"])
        if timing.get("reference_snapshot_saved") and self.manifest.get("mastery_interval"):
            self.retain_mastery(iteration)
        if iteration % 8 == 0:
            self.trim_scratch(iteration)
        merge_live(run.path, data)
        data.update(
            iteration=iteration,
            chunk_elapsed_seconds=time.monotonic() - self.chunk_started,
            check_window=self.window,
            elapsed_training=60 * run_elapsed_minutes(self.manifest)
            + time.monotonic()
            - self.chunk_started,
            replay_examples=int(timing["replay_example_count"]),
            replay_games=int(timing["replay_game_count"]),
            min_games_per_batch=training.get("min_games_per_batch"),
            mean_games_per_batch=training.get("mean_games_per_batch"),
        )
        if (run.path / "stop").exists():
            save(run.path / "status.json", data)
            return True
        run.update()
        return due

    def retain_mastery(self, iteration):
        """Pin a reference at the first saved update after each doubling of self-play."""
        games = self.studio.data["games"]
        interval = self.manifest["mastery_interval"]
        if games < interval:
            return
        target = interval << ((games // interval).bit_length() - 1)
        if any(
            s.get("mastery_marks") and s["mastery_marks"][-1]["target"] >= target
            for s in self.manifest["stages"]
        ):
            return
        stage = self.current_stage()
        chunk = self.manifest["current_chunk"]
        tier = stage["tier"].lower()
        name = f"studio-{tier}-c{chunk['chunk_index']:03d}_iter_{iteration:03d}.pt"
        source = Path(chunk["run_dir"]) / "checkpoints" / name
        dest = self.run_dir / "mastery" / tier / f"{iteration}.pt"
        try:
            if source.resolve(strict=True) != source or dest.resolve() != dest:
                return
            update_latest_alias(source, dest)
        except OSError:
            # Optional observations must not interrupt training or lag checks.
            return
        stage.setdefault("mastery_marks", []).append(
            dict(
                target=target,
                iteration=iteration,
                training_games=games,
                training_steps=self.studio.data["training_steps"],
            )
        )

    def trim_scratch(self, iteration: int):
        """Bound Studio's transient snapshots, retaining both lag horizons."""
        chunk = self.manifest["current_chunk"]
        stage = self.current_stage()
        directory = Path(chunk["run_dir"])
        _trim_tail(directory / "actor_checkpoints", "*.pt", 2)
        _trim_tail(directory / "checkpoints", "*_resume_iter_*.pt", 1)
        long_lag = tier_normalized_checkpoint_lags(stage["tier"])[-1]
        cutoff = iteration - long_lag
        # Always keep the closest snapshot at or before the furthest comparison.
        candidates = []
        durable = None
        for path in (directory / "checkpoints").glob("*_iter_*.pt"):
            index = resolve_checkpoint_iteration(path)
            if "_resume_iter_" in path.name:
                # Full curricula also check for a plateau on the final tier.
                if self.studio.data["profile"] == "curriculum" or (
                    self.studio.data["profile"] == "extended"
                    and stage["tier"] != self.manifest["stage_tiers"][-1]
                ):
                    durable = index
            elif index is not None and index <= cutoff:
                candidates.append((index, path))
        if durable is not None:
            target = durable - long_lag
            floor = target
            if self.studio.data["profile"] == "curriculum":
                # Match checkpoint_at_or_before even if sparse history skips the boundary.
                floor = max((i for i, _ in candidates if i <= target), default=target)
        keep = cadence.saved_iterations(self.window) if self.window else set()
        for index, path in sorted(candidates)[:-1]:
            # On interruption the learner rolls back to the last resume save.
            # A short next chunk can need any opponent in that older window.
            if index in keep:
                continue
            if durable is not None and floor <= index <= durable:
                continue
            path.unlink(missing_ok=True)
        if shutil.disk_usage(directory).free < 512 * 1024**2:
            raise OSError("Less than 512 MiB of space remains. Free space and resume the run.")

    def _update_stage_history(self, stage, run_dir):
        chunk = self.manifest.get("current_chunk") or {}
        if chunk.get("window"):
            self._retain_window(stage, run_dir, chunk)
            return
        super()._update_stage_history(stage, run_dir)
        # Only private, temporary Studio files are reclaimed. The latest global
        # alias is a hard link (or a copy), independent of the resume filenames.
        _trim_tail(run_dir / "actor_checkpoints", "*.pt", 0)
        _trim_tail(run_dir / "checkpoints", "*_resume_iter_*.pt", 0)
        # Weight-only snapshots past a recovered optimizer belong to the
        # abandoned trajectory. Never use them as lag opponents after resume.
        last_chunk = stage["chunks"][-1]
        latest = int(last_chunk["latest_iteration"])
        history = []
        for record in stage["checkpoint_history"]:
            path = Path(record["path"])
            if "recovery" in last_chunk and record["iteration"] > latest:
                # A crash can strand a full window of large temporary weights.
                # Reclaim only this chunk's scratch references.
                if path.parent == run_dir / "checkpoints" and "_iter_" in path.name:
                    self._remove_scratch(path)
            elif path.is_file():
                history.append(record)
        cutoff = latest - tier_normalized_checkpoint_lags(stage["tier"])[-1]
        old = [h for h in history if h["iteration"] <= cutoff]
        for item in old[:-1]:
            self._remove_scratch(Path(item["path"]))
        if len(stage["chunks"]) > 1:
            self._remove_scratch(run_dir / "bootstrap.pt")
        stage["checkpoint_history"] = [h for h in history if Path(h["path"]).is_file()]

    def _retain_window(self, stage, run_dir, chunk):
        """Retain the rolling opponents, including across a save or crash."""
        window = self.window
        if window is None or "recovery" in stage["chunks"][-1]:
            window = deepcopy(chunk["window"])
            saved = stage["chunks"][-1]["latest_iteration"]
            for row in read_jsonl(run_dir / "metrics.jsonl"):
                if row["stream"] == "timing" and row["step"] <= saved:
                    advance_window(window, row["step"], row["metrics"])
        stage["window"] = deepcopy(window)
        _trim_tail(run_dir / "actor_checkpoints", "*.pt", 0)
        _trim_tail(run_dir / "checkpoints", "*_resume_iter_*.pt", 0)
        keep = cadence.saved_iterations(window)
        history = {}
        for record in stage["checkpoint_history"]:
            if record["iteration"] in keep:
                history[record["iteration"]] = record
            else:
                self._remove_scratch(Path(record["path"]))
        bootstrap = run_dir / "bootstrap.pt"
        if window["start"] in history:
            self._remove_scratch(bootstrap)
        elif bootstrap.is_file() and chunk["window"]["positions"] == 0:
            history[window["start"]] = dict(
                iteration=window["start"], path=str(bootstrap), kind="bootstrap"
            )
        for path in (run_dir / "checkpoints").glob("*_iter_*.pt"):
            index = resolve_checkpoint_iteration(path)
            if index in keep and index not in history:
                history[index] = dict(iteration=index, path=str(path), kind="reference")
            else:
                self._remove_scratch(path)
        stage["checkpoint_history"] = list(history.values())

    def comparison_lags(self, stage, decision):
        if not self.manifest.get("position_checks"):
            return super().comparison_lags(stage, decision)
        window = stage["window"]
        latest = stage["chunks"][-1]["latest_iteration"]
        decision["controller"] = self.manifest.get("check_schedule", "replay_positions")
        if "anchors" in window:
            return cadence.comparison(window, latest, decision)
        for unit in ("positions", "games", "decisions"):
            if unit in window:
                decision[f"short_{unit}"] = window[unit] - window["middle_" + unit]
                decision[f"long_{unit}"] = window[unit]
        return latest - window["middle"], latest - window["start"]

    def _remove_scratch(self, path: Path):
        if path.resolve().is_relative_to(self.run_dir) and not path.is_symlink():
            path.unlink(missing_ok=True)

    def run_chunk(self, **kwargs):
        payload = super().run_chunk(**kwargs)
        stage = self.current_stage()
        if len(stage["chunks"]) > 1 and payload.get("latest_checkpoint"):
            prior = stage["chunks"][-2]
            if prior.get("latest_checkpoint") and Path(payload["latest_checkpoint"]).is_file():
                self._remove_scratch(Path(prior["latest_checkpoint"]))
                prior["latest_checkpoint"] = None
        self.write_manifest()
        return payload

    def decide_stage_action(self, *, stage_index):
        if (self.studio.path / "stop").exists():
            raise KeyboardInterrupt
        limit = self.settings().max_wall_clock_minutes
        if limit is not None and run_elapsed_minutes(self.manifest) >= limit:
            return {}
        if (
            self.studio.data["profile"] == "extended"
            and stage_index == len(self.manifest["stages"]) - 1
        ):
            return {}
        stage = self.current_stage()
        if self.manifest.get("position_checks"):
            window = stage["window"]
            if not check_due(window):
                return {}
            references = {
                r["iteration"] for r in stage["checkpoint_history"] if Path(r["path"]).is_file()
            }
            if references != cadence.saved_iterations(window):
                raise ValueError("The position check is missing a saved reference checkpoint.")
        return super().decide_stage_action(stage_index=stage_index)

    def enable_value_guard(self):
        if self.manifest.get("value_guard") in (2, 3):
            return
        self.manifest["value_guard"] = 3
        # Older runs may have counted a flat candidate toward promotion.
        # Preserve the recorded matches, but start a clean streak in that case.
        for stage in self.manifest["stages"]:
            streak = stage.get("consecutive_plateau_checks", 0)
            if not streak or stage["status"] != "running":
                continue
            if any(flat_value_check(d) for d in stage["decisions"][-streak:]):
                stage["consecutive_plateau_checks"] = 0

    def _apply_comparison(self, stage, decision, *, is_final_stage):
        # Poor match results can also mean the model got weaker. Do not count
        # a flat candidate toward promotion or a successful final plateau.
        if self.manifest.get("value_guard") and flat_value_check(decision):
            consecutive = 1
            for prior in reversed(stage["decisions"]):
                if prior.get("reason") != "flat_values":
                    break
                consecutive += 1
            stage["consecutive_plateau_checks"] = 0
            decision.update(
                reason="flat_values",
                consecutive_plateau_checks=0,
                flat_value_checks=consecutive,
                pause=consecutive >= FLAT_CHECK_LIMIT,
                promote=False,
                stop=False,
            )
            return
        super()._apply_comparison(stage, decision, is_final_stage=is_final_stage)

    def record_decision(self, stage, decision):
        # Commit the result and reset together. A stop during a match retains
        # the previous window, a stop after a result cannot count it twice.
        if self.manifest.get("position_checks") and "long_match" in decision:
            window = stage.pop("window")
            if "anchors" in window:
                stage["prior_buffers"] = cadence.carry(window)
            self.window = None
        super().record_decision(stage, decision)

    def mark_stage_completed(self, *, stage_index):
        self.manifest["stages"][stage_index]["training_games"] = self.studio.data["games"]
        super().mark_stage_completed(stage_index=stage_index)
        stage = self.manifest["stages"][stage_index]
        for item in stage["checkpoint_history"]:
            self._remove_scratch(Path(item["path"]))
        stage["checkpoint_history"] = []
        self.write_manifest()


def train(run, game):
    """Return a weights-only pipeline for Bushnell, with no second training pass."""
    data = run.data
    if data.get("resumed"):
        folder = run.path / "curriculum" / data["curriculum_id"]
        runner = StudioRunner.resume(folder)
        runner.restore_recovered_progress(run)
    else:
        run.update(detail="Probing game length and branching")
        runner_class = getattr(run, "runner_class", StudioRunner)
        fresh = runner_class is StudioRunner and LagWindow.eligible(run)
        runner = runner_class.create(recipe(run), game_instance=game, link_latest=False)
        if data["profile"] == "curriculum":
            probe = runner.manifest["probe"]
            counts = getattr(runner, "probe_decisions", ())
            runner.manifest.update(position_checks=True, check_schedule=cadence.ROLLING_CHECKS)
            if counts:
                runner.manifest["check_plan"] = cadence.plan(
                    runner.manifest["stage_tiers"], probe["avg_game_length"], counts
                )
                first = runner.manifest["stage_tiers"][0]
                runner.manifest["mastery_interval"] = runner.manifest["check_plan"]["tiers"][first][
                    "estimated_games"
                ]
        if fresh and not runner.archive_final_tier_references:
            run.lag_window = LagWindow(run.path, runner.manifest)
        if data["profile"] == "extended" and not data["max_tier"]:
            runner.manifest["stages"] = runner.manifest["stages"][:3]
            runner.manifest["stage_tiers"] = runner.manifest["stage_tiers"][:3]
            runner.manifest["recipe"]["max_tier"] = runner.manifest["stage_tiers"][-1]
    if data["profile"] == "curriculum":
        runner.enable_value_guard()
    settings = runner.settings()
    tiers = runner.manifest["stage_tiers"]
    if data.get("resumed"):
        widths = data.get("actor_widths") or dict.fromkeys(tiers, settings.self_play_workers)
        processes = data.get("actor_processes") or dict.fromkeys(tiers, 1)
        options = data.get("actor_search_options", {})
    else:
        widths = actor_widths(game, data["max_moves"], settings, tiers)
        options = _search_options(data, game, settings, widths)
        if "window" in options:
            widths["Large"] = options["window"]
        processes = actor_processes(settings.search_device, widths)
        tuned_actors(game, data, widths, processes)
    run.update(
        # On resume, the saved recipe determines the training and evaluation seed.
        seed=settings.seed,
        value_guard=runner.manifest.get("value_guard"),
        stop_reason=runner.manifest.get("stop_reason"),
        actor_widths=widths,
        actor_processes=processes,
        actor_search_options=options,
        position_checks=bool(runner.manifest.get("position_checks")),
        check_schedule=runner.manifest.get("check_schedule"),
        check_plan=runner.manifest.get("check_plan"),
        curriculum_id=runner.run_dir.name,
        network_shape=[*game.observation_shape, game.action_size],
        probe=runner.manifest["probe"],
        tiers=runner.manifest["stage_tiers"],
        # The private manifest keeps the paths needed to resume. Reports travel with the design.
        recipe={k: v for k, v in asdict(settings).items() if k != "run_root"},
    )
    runner.studio = run
    runner.write_manifest()
    with contextlib.redirect_stdout(sys.stderr):
        result = runner.run()
    if result.get("stop_reason") == "flat_values":
        run.update(stop_reason="flat_values")
        raise ValueCheckPauseError(
            f"{data['tier']} paused after {FLAT_CHECK_LIMIT} consecutive checks with "
            "constant or nearly constant position values. The checkpoint is saved. "
            "Review the model before resuming."
        )
    if not result.get("checkpoint"):
        raise ValueError("The curriculum stopped before creating its first checkpoint.")
    training_seconds = run_elapsed_minutes(runner.manifest) * 60
    run.timing["curriculum"] = training_seconds
    run.update(stop_reason=result["stop_reason"], elapsed_training=training_seconds)
    if not data["training_steps"]:
        raise ValueError(
            "The budget ended before the first training update. Choose a longer time limit."
        )
    payload = load_checkpoint_payload(result["checkpoint"])
    cfg = load_experiment_config_from_mapping(payload["config"])
    # The checkpoint or design sets the upper limit. Run.evaluate applies
    # the same length-based cap to all stages after training has finished.
    run.update(
        max_moves=cfg.self_play.max_moves_per_game,
        opening=data["opening"] if cfg.rules_js else cfg.mcts.temperature_drop_move,
    )
    cfg.logging.root_dir = str(run.path)
    cfg.logging.checkpoint_dir = str(run.path / "checkpoints")
    save(run.path / "config.json", asdict(cfg))
    pipeline = AlphaZeroPipeline(cfg, game=game)
    load_model_state_dict(pipeline.model, payload["model_state_dict"])
    save_checkpoint(
        run.path / "checkpoints" / "final.pt",
        pipeline.model,
        cfg,
        iteration=payload["iteration"],
        metadata={
            "design_sha256": data["digest"],
            "rules_sha256": data.get("rules_sha256"),
            "tier": data["tier"],
            "stop_reason": result["stop_reason"],
        },
    )
    return pipeline
