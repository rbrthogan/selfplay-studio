#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from selfplay.config import load_experiment_config_from_mapping
from selfplay.training.checkpoints import load_checkpoint, load_checkpoint_payload
from selfplay.training.pipeline import AlphaZeroPipeline

_ITERATION_PATTERN = re.compile(r"(?:^|_)iter_(\d+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run retrospective reference-bot evaluation for completed curriculum benchmark arms."
        ),
    )
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=Path("runs/benchmarks/connect4_curriculum_benchmark_latest/summary.json"),
        help="Path to a curriculum benchmark summary.json file.",
    )
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Arm key to evaluate. Repeat to select multiple arms. Defaults to all completed arms.",
    )
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=None,
        help=(
            "Wall-clock interval for retrospective checkpoints. "
            "Defaults to the benchmark summary setting."
        ),
    )
    parser.add_argument(
        "--eval-games",
        type=int,
        default=None,
        help="Games per retrospective checkpoint. Defaults to the benchmark summary setting.",
    )
    parser.add_argument(
        "--final-eval-games",
        type=int,
        default=None,
        help="Games for the final checkpoint. Defaults to the benchmark summary setting.",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=None,
        help="CPU workers for retrospective bot eval. Defaults to the benchmark lag worker count.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base RNG seed for retrospective bot eval. Defaults to the benchmark seed.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Evaluate arms even if the benchmark summary does not mark them completed.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output summary path. Defaults to <benchmark_root>/retrospective_bot_eval/summary.json"
        ),
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def resolve_path(path_str: str, *, bench_root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    candidates = [
        (bench_root / path).resolve(),
        (Path.cwd() / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def resolve_checkpoint_iteration(path: Path) -> int | None:
    if path.name == "bootstrap.pt":
        return 0
    match = _ITERATION_PATTERN.search(path.stem)
    if not match:
        return None
    return int(match.group(1))


def reference_score(metrics: dict[str, Any], prefix: str = "vs_bot") -> float:
    win_rate = float(metrics.get(f"{prefix}_win_rate", 0.0))
    draw_rate = float(metrics.get(f"{prefix}_draw_rate", 0.0))
    return win_rate + (0.5 * draw_rate)


class ReferenceBotEvaluator:
    def __init__(
        self,
        eval_root: Path,
        *,
        eval_games: int,
        eval_workers: int,
        seed: int,
        fast_cpu: bool = False,
    ) -> None:
        self.fast_cpu = fast_cpu
        self.eval_root = eval_root
        self.eval_games = int(eval_games)
        self.eval_workers = int(eval_workers)
        self.seed = int(seed)
        self._pipeline: AlphaZeroPipeline | None = None
        self._pipeline_config_key: str | None = None

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.logger.close()
            self._pipeline = None
        self._pipeline_config_key = None

    def _config_key(self, config_mapping: dict[str, Any]) -> str:
        payload = json.dumps(config_mapping, sort_keys=True).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:12]

    def _ensure_pipeline(self, config_mapping: dict[str, Any]) -> None:
        config_key = self._config_key(config_mapping)
        if self._pipeline is not None and self._pipeline_config_key == config_key:
            return

        self.close()
        config = load_experiment_config_from_mapping(config_mapping)
        # Re-evaluating the same weights can use an independent opening stream.
        config.seed = self.seed
        config.training.device = "cpu"
        config.self_play.device = "cpu"
        config.self_play.workers = self.eval_workers
        config.evaluation.device = "cpu"
        config.evaluation.enabled = True
        config.evaluation.games_per_iteration = self.eval_games
        config.evaluation.reference_bot = "auto"
        config.evaluation.reference_bot_interval = 1
        config.evaluation.compare_with_random = False
        config.evaluation.compare_with_bootstrap = False
        config.evaluation.compare_with_checkpoint_lags = []
        config.self_play.keep_game_records = False
        config.self_play.record_root_visits = False
        config.self_play.game_record_budget = 0
        config.evaluation.keep_game_records = False
        config.evaluation.record_root_visits = False
        config.evaluation.game_record_budget = 0
        config.logging.tensorboard = False
        eval_dir = self.eval_root / config_key
        config.logging.root_dir = str(eval_dir / "run")
        config.logging.checkpoint_dir = str(eval_dir / "checkpoints")
        if self.fast_cpu and config.game == "connect4":
            from selfplay.evaluation.connect4_cpu import Connect4ScoringPipeline

            self._pipeline = Connect4ScoringPipeline(config)
        else:
            self._pipeline = AlphaZeroPipeline(config)
        self._pipeline.logger.close()
        self._pipeline_config_key = config_key

    def play_range(self, checkpoint_path: Path, first_game: int) -> list[dict[str, Any]]:
        """Play an independent range with the same model, seats and seeds as evaluate()."""
        payload = load_checkpoint_payload(checkpoint_path, map_location="cpu")
        self._ensure_pipeline(payload["config"])
        pipeline = self._pipeline
        if pipeline is None or pipeline.reference_bot is None:
            raise ValueError("This checkpoint has no reference opponent.")
        load_checkpoint(checkpoint_path, pipeline.model, map_location=pipeline.device)
        pipeline._active_evaluation_candidate_model = pipeline._prepare_inference_model(
            pipeline.model, pipeline.evaluation_device
        )
        try:
            rows, _ = pipeline._collect_match_results(
                int(payload.get("iteration", 0)),
                opponent_model=None,
                reference_bot=pipeline.reference_bot,
                games_per_iteration=self.eval_games,
                category_prefix="eval",
                opponent_key="bot",
                start_game_index=first_game,
            )
            return rows
        finally:
            del pipeline._active_evaluation_candidate_model

    def evaluate(self, checkpoint_path: Path) -> dict[str, Any]:
        payload = load_checkpoint_payload(checkpoint_path, map_location="cpu")
        iteration = int(payload.get("iteration", 0))
        self._ensure_pipeline(payload["config"])
        assert self._pipeline is not None
        load_checkpoint(checkpoint_path, self._pipeline.model, map_location=self._pipeline.device)
        started = time.perf_counter()
        metrics = self._pipeline._run_evaluation(iteration, None, force_all_monitors=True)
        return {
            "checkpoint_path": str(checkpoint_path),
            "iteration": iteration,
            "games": self.eval_games,
            "metrics": metrics,
            "reference_score": reference_score(metrics),
            "evaluation_seconds": time.perf_counter() - started,
        }


def default_eval_settings(summary: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    defaults = summary.get("retrospective_eval_defaults") or {}
    return {
        "interval_minutes": float(
            args.interval_minutes
            if args.interval_minutes is not None
            else defaults.get("interval_minutes", 10.0)
        ),
        "eval_games": int(
            args.eval_games if args.eval_games is not None else defaults.get("games", 32)
        ),
        "final_eval_games": int(
            args.final_eval_games
            if args.final_eval_games is not None
            else defaults.get("final_games", 128)
        ),
        "eval_workers": int(
            args.eval_workers if args.eval_workers is not None else summary.get("lag_workers", 4)
        ),
        "seed": int(args.seed if args.seed is not None else summary.get("seed", 7)),
    }


def load_existing_eval_cache(output_path: Path, seed: int) -> dict[tuple[str, int], dict[str, Any]]:
    if not output_path.exists():
        return {}
    payload = read_json(output_path)
    if payload.get("evaluation_kind") != "curriculum_retrospective_bot_eval":
        return {}
    # Older reports recorded the requested seed while using the checkpoint's
    # seed. Only a report with an explicit, effective evaluation seed is reusable.
    if payload.get("evaluation_seed") != seed:
        return {}
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in payload.get("arms", {}).values():
        for point in arm.get("points", []):
            checkpoint_path = str(point.get("checkpoint_path", ""))
            games = int(point.get("games", 0))
            if not checkpoint_path or games <= 0:
                continue
            cache[(checkpoint_path, games)] = {
                "checkpoint_path": checkpoint_path,
                "iteration": int(point.get("iteration", 0)),
                "games": games,
                "metrics": point["metrics"],
                "reference_score": float(point["reference_score"]),
                "evaluation_seconds": float(point.get("evaluation_seconds", 0.0)),
            }
    return cache


def chunk_checkpoint_records(
    chunk: dict[str, Any],
    *,
    stage_tier: str,
    bench_root: Path,
    arm_started_at: datetime,
    elapsed_offset_minutes: float,
) -> list[dict[str, Any]]:
    run_dir = resolve_path(str(chunk["run_dir"]), bench_root=bench_root)
    started_at = datetime.fromisoformat(str(chunk["started_at"]))
    wall_offset_minutes = max(0.0, (started_at - arm_started_at).total_seconds()) / 60.0
    metrics_rows = read_jsonl(run_dir / "metrics.jsonl")
    iteration_minutes: dict[int, float] = {0: 0.0}
    for row in metrics_rows:
        if row.get("stream") != "timing":
            continue
        step = int(row.get("step", 0))
        timestamp = datetime.fromisoformat(str(row["timestamp"]))
        iteration_minutes[step] = max(0.0, (timestamp - started_at).total_seconds()) / 60.0

    records: list[dict[str, Any]] = []
    bootstrap_path = run_dir / "bootstrap.pt"
    if bootstrap_path.exists():
        records.append(
            {
                "stage_tier": stage_tier,
                "chunk_index": int(chunk["chunk_index"]),
                "iteration": 0,
                "kind": "bootstrap",
                "checkpoint_path": str(bootstrap_path),
                "chunk_elapsed_minutes": 0.0,
                "train_elapsed_minutes": float(elapsed_offset_minutes),
                "wall_elapsed_minutes": float(wall_offset_minutes),
            }
        )

    for checkpoint_path in sorted((run_dir / "checkpoints").glob("*.pt")):
        iteration = resolve_checkpoint_iteration(checkpoint_path)
        if iteration is None:
            continue
        chunk_minutes = iteration_minutes.get(iteration)
        if chunk_minutes is None:
            continue
        records.append(
            {
                "stage_tier": stage_tier,
                "chunk_index": int(chunk["chunk_index"]),
                "iteration": int(iteration),
                "kind": "resume",
                "checkpoint_path": str(checkpoint_path),
                "chunk_elapsed_minutes": float(chunk_minutes),
                "train_elapsed_minutes": float(elapsed_offset_minutes) + float(chunk_minutes),
                "wall_elapsed_minutes": float(wall_offset_minutes) + float(chunk_minutes),
            }
        )
    return records


def arm_checkpoint_records(
    arm: dict[str, Any],
    bench_root: Path,
) -> tuple[list[dict[str, Any]], float, float]:
    all_chunks = [
        chunk
        for stage in arm.get("stages", [])
        for chunk in stage.get("chunks", [])
        if chunk.get("started_at") and chunk.get("completed_at")
    ]
    if not all_chunks:
        return [], 0.0, 0.0
    arm_started_at = min(datetime.fromisoformat(str(chunk["started_at"])) for chunk in all_chunks)
    arm_completed_at = max(
        datetime.fromisoformat(str(chunk["completed_at"])) for chunk in all_chunks
    )

    records: list[dict[str, Any]] = []
    elapsed_offset_minutes = 0.0
    for stage in arm.get("stages", []):
        stage_tier = str(stage.get("tier", "-"))
        for chunk in stage.get("chunks", []):
            records.extend(
                chunk_checkpoint_records(
                    chunk,
                    stage_tier=stage_tier,
                    bench_root=bench_root,
                    arm_started_at=arm_started_at,
                    elapsed_offset_minutes=elapsed_offset_minutes,
                )
            )
            elapsed_offset_minutes += float(chunk.get("wall_seconds", 0.0)) / 60.0
    records.sort(key=lambda item: (float(item["wall_elapsed_minutes"]), int(item["iteration"])))
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for record in records:
        key = (str(record["checkpoint_path"]), int(record["iteration"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    total_wall_minutes = max(0.0, (arm_completed_at - arm_started_at).total_seconds()) / 60.0
    return deduped, float(elapsed_offset_minutes), float(total_wall_minutes)


def evaluation_targets(
    *,
    total_minutes: float,
    interval_minutes: float,
    eval_games: int,
    final_eval_games: int,
) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = [
        {
            "kind": "start",
            "target_wall_minutes": 0.0,
            "games": int(eval_games),
        }
    ]
    if interval_minutes > 0.0:
        cursor = float(interval_minutes)
        while cursor < (float(total_minutes) - 1e-9):
            targets.append(
                {
                    "kind": "interval",
                    "target_wall_minutes": float(cursor),
                    "games": int(eval_games),
                }
            )
            cursor += float(interval_minutes)
    targets.append(
        {
            "kind": "final",
            "target_wall_minutes": float(total_minutes),
            "games": int(final_eval_games),
        }
    )
    return targets


def checkpoint_at_or_before(
    records: list[dict[str, Any]],
    target_wall_minutes: float,
) -> dict[str, Any]:
    eligible = [
        record
        for record in records
        if float(record["wall_elapsed_minutes"]) <= float(target_wall_minutes) + 1e-9
    ]
    if eligible:
        return max(
            eligible,
            key=lambda item: (
                float(item["wall_elapsed_minutes"]),
                int(item["iteration"]),
            ),
        )
    return min(
        records,
        key=lambda item: (
            float(item["wall_elapsed_minutes"]),
            int(item["iteration"]),
        ),
    )


def normalized_auc(points: list[dict[str, Any]], total_minutes: float) -> float:
    if total_minutes <= 0.0 or not points:
        return 0.0
    curve: dict[float, dict[str, Any]] = {}
    for point in points:
        curve[float(point["target_wall_minutes"])] = point
    ordered = [curve[key] for key in sorted(curve)]
    if len(ordered) == 1:
        return float(ordered[0]["reference_score"])
    area = 0.0
    for left, right in pairwise(ordered):
        x0 = float(left["target_wall_minutes"])
        x1 = float(right["target_wall_minutes"])
        y0 = float(left["reference_score"])
        y1 = float(right["reference_score"])
        area += 0.5 * (y0 + y1) * max(0.0, x1 - x0)
    return area / float(total_minutes)


def main() -> None:
    args = parse_args()
    summary_path = args.summary.resolve()
    benchmark_summary = read_json(summary_path)
    bench_root = summary_path.parent.resolve()
    settings = default_eval_settings(benchmark_summary, args)

    output_path = (
        args.output.resolve()
        if args.output is not None
        else (bench_root / "retrospective_bot_eval" / "summary.json").resolve()
    )
    requested_arms = set(args.arm)

    output: dict[str, Any] = {
        "created_at": now_iso(),
        "evaluation_kind": "curriculum_retrospective_bot_eval",
        "benchmark_root": str(bench_root),
        "benchmark_summary_path": str(summary_path),
        "game": benchmark_summary.get("game"),
        "benchmark_duration_minutes": float(benchmark_summary.get("duration_minutes", 0.0)),
        "interval_minutes": settings["interval_minutes"],
        "eval_games": settings["eval_games"],
        "final_eval_games": settings["final_eval_games"],
        "eval_workers": settings["eval_workers"],
        "seed": settings["seed"],
        "evaluation_seed": settings["seed"],
        "allow_incomplete": bool(args.allow_incomplete),
        "arms": {},
    }

    evaluators: dict[int, ReferenceBotEvaluator] = {}
    eval_cache = load_existing_eval_cache(output_path, settings["seed"])
    try:
        for arm_key, arm in benchmark_summary.get("arms", {}).items():
            if requested_arms and arm_key not in requested_arms:
                continue
            if arm.get("status") != "completed" and not args.allow_incomplete:
                continue

            records, total_training_minutes, total_wall_minutes = arm_checkpoint_records(
                arm, bench_root
            )
            if not records:
                continue

            horizon_minutes = float(benchmark_summary.get("duration_minutes", total_wall_minutes))
            targets = evaluation_targets(
                total_minutes=horizon_minutes,
                interval_minutes=float(settings["interval_minutes"]),
                eval_games=int(settings["eval_games"]),
                final_eval_games=int(settings["final_eval_games"]),
            )
            points: list[dict[str, Any]] = []
            for target in targets:
                record = checkpoint_at_or_before(records, float(target["target_wall_minutes"]))
                games = int(target["games"])
                cache_key = (str(record["checkpoint_path"]), games)
                if cache_key not in eval_cache:
                    if games not in evaluators:
                        evaluators[games] = ReferenceBotEvaluator(
                            output_path.parent / ".scratch" / f"g{games}",
                            eval_games=games,
                            eval_workers=int(settings["eval_workers"]),
                            seed=int(settings["seed"]),
                        )
                    eval_cache[cache_key] = evaluators[games].evaluate(
                        Path(str(record["checkpoint_path"]))
                    )
                payload = eval_cache[cache_key]
                points.append(
                    {
                        "kind": str(target["kind"]),
                        "target_wall_minutes": float(target["target_wall_minutes"]),
                        "checkpoint_train_minutes": float(record["train_elapsed_minutes"]),
                        "checkpoint_wall_minutes": float(record["wall_elapsed_minutes"]),
                        "chunk_elapsed_minutes": float(record["chunk_elapsed_minutes"]),
                        "stage_tier": str(record["stage_tier"]),
                        "chunk_index": int(record["chunk_index"]),
                        "iteration": int(record["iteration"]),
                        "checkpoint_path": str(record["checkpoint_path"]),
                        "games": int(games),
                        "metrics": payload["metrics"],
                        "reference_score": float(payload["reference_score"]),
                        "evaluation_seconds": float(payload["evaluation_seconds"]),
                    }
                )

            output["arms"][arm_key] = {
                "key": arm_key,
                "label": arm.get("label", arm_key),
                "status": arm.get("status"),
                "completed_at": arm.get("completed_at"),
                "total_training_minutes": float(total_training_minutes),
                "total_wall_minutes": float(total_wall_minutes),
                "auc_horizon_minutes": float(horizon_minutes),
                "normalized_auc": normalized_auc(points, horizon_minutes),
                "points": points,
            }
            write_json(output_path, output)
    finally:
        for evaluator in evaluators.values():
            evaluator.close()

    write_json(output_path, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
