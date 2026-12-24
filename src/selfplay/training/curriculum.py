from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from selfplay.config.tiers import (
    DEFAULT_NO_BOT_CURRICULUM_CONTROLLER,
    TIER_ORDER,
    build_tier_config,
    parse_tier,
    save_tier_config,
    tier_normalized_checkpoint_lags,
)
from selfplay.evaluation import ArenaSettings, load_checkpoint_bundle, run_checkpoint_match
from selfplay.games import create_game
from selfplay.probe import GameProbe
from selfplay.training import create_pipeline
from selfplay.training.checkpoints import load_checkpoint_payload
from selfplay.utils.publish import replace_shared

if TYPE_CHECKING:
    from rich.console import Console

_ITERATION_PATTERN = re.compile(r"(?:^|_)iter_(\d+)", re.IGNORECASE)
_REMOTE_RUNS_PREFIX = "/opt/selfplay/runs/"


@dataclass(slots=True)
class AutoCurriculumSettings:
    game: str
    max_tier: str = "XLarge"
    max_start_tier: str = "Medium"
    max_wall_clock_minutes: float | None = None
    chunk_minutes: float = 60.0
    iterations_per_chunk: int = 100_000
    seed: int = 7
    training_device: str = "mps"
    search_device: str = "mps"
    self_play_workers: int = 16
    lag_games: int = 16
    lag_workers: int = 16
    probe_rollouts: int = 256
    probe_max_moves: int = 200
    minimum_dwell_minutes: float = 20.0
    final_stage_dwell_minutes: float = 240.0
    plateau_expected_score_threshold: float = 0.60
    plateau_confirmations_required: int = 3
    monitor_games: int = 8
    run_forever_at_max_tier: bool = False
    run_root: str = "runs"
    experiment_name: str | None = None
    plan_only: bool = False
    post_transfer_warmup_checks: int = 0


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    replace_shared(temp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A force-kill can interrupt the final write. Never suppress
                # corruption in a record whose newline made it to disk.
                if line.endswith("\n"):
                    raise
    return rows


def _remap_remote_run_path(local_run_dir: Path, value: str) -> str:
    if not isinstance(value, str) or not value.startswith(_REMOTE_RUNS_PREFIX):
        return value
    remote_path = Path(value)
    if remote_path.exists():
        return value
    relative_parts = remote_path.parts[5:]
    if not relative_parts:
        return str(local_run_dir)
    return str(local_run_dir.joinpath(*relative_parts))


def _localize_remote_payload_paths(local_run_dir: Path, payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            key: _localize_remote_payload_paths(local_run_dir, value)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_localize_remote_payload_paths(local_run_dir, value) for value in payload]
    if isinstance(payload, str):
        return _remap_remote_run_path(local_run_dir, payload)
    return payload


def update_latest_link(run_root: Path, run_dir: Path, game: str) -> None:
    latest = run_root / f"{game}_auto_latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(run_dir.resolve())


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "curriculum"


def resolve_start_tier(recommended_tier: str, max_start_tier: str, max_tier: str) -> str:
    recommended_index = TIER_ORDER.index(parse_tier(recommended_tier))
    start_cap_index = TIER_ORDER.index(parse_tier(max_start_tier))
    max_index = TIER_ORDER.index(parse_tier(max_tier))
    start_index = min(recommended_index, start_cap_index, max_index)
    return TIER_ORDER[start_index]


def stage_tiers(start_tier: str, max_tier: str) -> list[str]:
    start_index = TIER_ORDER.index(parse_tier(start_tier))
    max_index = TIER_ORDER.index(parse_tier(max_tier))
    return list(TIER_ORDER[start_index : max_index + 1])


def empty_stage_manifest(tier: str) -> dict[str, Any]:
    return {
        "tier": parse_tier(tier),
        "status": "pending",
        "started_at": None,
        "completed_at": None,
        "wall_seconds": 0.0,
        "final_checkpoint": None,
        "final_iteration": 0,
        "final_evaluated_iteration": 0,
        "consecutive_plateau_checks": 0,
        "chunks": [],
        "checkpoint_history": [],
        "decisions": [],
    }


def resolve_checkpoint_iteration(path: Path) -> int | None:
    if path.name == "bootstrap.pt":
        payload = load_checkpoint_payload(path, map_location="cpu")
        return int(payload.get("iteration", 0))
    match = _ITERATION_PATTERN.search(path.stem)
    if not match:
        return None
    return int(match.group(1))


def read_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "run.json"
    if not manifest_path.exists():
        return {}
    return read_json(manifest_path)


def chunk_run_summary(run_dir: Path) -> dict[str, Any]:
    rows = read_jsonl(run_dir / "metrics.jsonl")

    def latest_row(stream: str) -> dict[str, Any] | None:
        filtered = [row for row in rows if row.get("stream") == stream]
        return filtered[-1] if filtered else None

    def stream_average(stream: str, key: str) -> float | None:
        values = [
            float(row["metrics"][key])
            for row in rows
            if row.get("stream") == stream and key in (row.get("metrics") or {})
        ]
        if not values:
            return None
        return float(sum(values) / len(values))

    return {
        "latest_self_play": None
        if latest_row("self_play") is None
        else latest_row("self_play")["metrics"],
        "latest_training": None
        if latest_row("training") is None
        else latest_row("training")["metrics"],
        "latest_evaluation": None
        if latest_row("evaluation") is None
        else latest_row("evaluation")["metrics"],
        "avg_policy_entropy": stream_average("self_play", "avg_policy_entropy"),
        "avg_truncated_rate": stream_average("self_play", "truncated_rate"),
        "avg_decisive_rate": stream_average("self_play", "decisive_rate"),
    }


def scan_new_stage_checkpoints(run_dir: Path, *, include_bootstrap: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if include_bootstrap:
        bootstrap = run_dir / "bootstrap.pt"
        if bootstrap.exists():
            iteration = resolve_checkpoint_iteration(bootstrap)
            if iteration is not None:
                records.append(
                    {"iteration": iteration, "path": str(bootstrap), "kind": "bootstrap"}
                )
    for path in sorted((run_dir / "checkpoints").glob("*.pt")):
        iteration = resolve_checkpoint_iteration(path)
        if iteration is None:
            continue
        records.append({"iteration": iteration, "path": str(path), "kind": "reference"})
    records.sort(key=lambda item: (int(item["iteration"]), str(item["path"])))
    return records


def checkpoint_at_or_before(
    history: list[dict[str, Any]], target_iteration: int
) -> dict[str, Any] | None:
    eligible = [record for record in history if int(record["iteration"]) <= int(target_iteration)]
    if not eligible:
        return None
    return max(eligible, key=lambda item: int(item["iteration"]))


def expected_score(metrics: dict[str, Any], prefix: str) -> float:
    win_rate = float(metrics.get(f"{prefix}_win_rate", 0.0))
    draw_rate = float(metrics.get(f"{prefix}_draw_rate", 0.0))
    return win_rate + (0.5 * draw_rate)


def arena_expected_score(
    checkpoint_a: Path,
    checkpoint_b: Path,
    *,
    games: int,
    workers: int,
    seed: int,
    device: str = "cpu",
    progress_callback: Any | None = None,
    candidate_check: Callable[[dict], dict | None] | None = None,
) -> dict[str, Any]:
    payload = run_checkpoint_match(
        load_checkpoint_bundle(checkpoint_a, device),
        load_checkpoint_bundle(checkpoint_b, device),
        ArenaSettings(
            games=games,
            workers=workers,
            seed=seed,
            device=device,
        ),
        prefix="lag_check",
        candidate_check=candidate_check,
        progress_callback=progress_callback,
    )
    payload["expected_score"] = expected_score(payload["metrics"], prefix="lag_check")
    return payload


def run_elapsed_minutes(manifest: dict[str, Any]) -> float:
    training_seconds = sum(
        float(chunk.get("wall_seconds", 0.0))
        for stage in manifest.get("stages", [])
        for chunk in stage.get("chunks", [])
    )
    controller_seconds = sum(
        float(decision.get("controller_seconds", 0.0)) for decision in manifest.get("decisions", [])
    )
    return (training_seconds + controller_seconds) / 60.0


class AutoCurriculumRunner:
    probe_decisions: tuple[int, ...] = ()
    candidate_check: Callable[[dict], dict | None] | None = None

    def __init__(
        self, run_dir: Path, manifest: dict[str, Any], *, console: Console | None = None
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.manifest_path = self.run_dir / "run.json"
        self.manifest = manifest
        self.console = console

    @classmethod
    def create(
        cls,
        settings: AutoCurriculumSettings,
        *,
        console: Console | None = None,
        game_instance: Any = None,
        link_latest: bool = True,
    ) -> AutoCurriculumRunner:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = (
            settings.experiment_name or ""
        ).strip() or f"{settings.game}-auto-curriculum"
        run_root = Path(settings.run_root)
        run_dir = run_root / f"{_slugify(experiment_name)}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        if link_latest:
            update_latest_link(run_root, run_dir, settings.game)

        probe = GameProbe(
            game_instance if game_instance is not None else create_game(settings.game),
            rollouts=int(settings.probe_rollouts),
            max_moves=int(settings.probe_max_moves),
            seed=int(settings.seed),
        ).run()
        start_tier = resolve_start_tier(
            probe.recommended_tier,
            settings.max_start_tier,
            settings.max_tier,
        )
        tiers = stage_tiers(start_tier, settings.max_tier)
        manifest = {
            "run_id": run_dir.name,
            "experiment_name": experiment_name,
            "game": settings.game,
            "agent_family": "alphazero_curriculum",
            "status": "planned" if settings.plan_only else "running",
            "created_at": now_iso(),
            "completed_at": None,
            "run_dir": str(run_dir),
            "latest_checkpoint": None,
            "latest_global_checkpoint": None,
            "latest_iteration": 0,
            "latest_evaluated_iteration": 0,
            "current_stage_index": 0,
            "current_stage_tier": tiers[0] if tiers else None,
            "current_chunk": None,
            "controller_state": None,
            "stop_reason": None,
            "probe": {
                "avg_branching_factor": probe.avg_branching_factor,
                "avg_game_length": probe.avg_game_length,
                "log10_state_space": probe.log10_state_space,
                "recommended_tier": probe.recommended_tier,
                "start_tier": start_tier,
                "recommended_dirichlet_alpha": probe.recommended_dirichlet_alpha,
            },
            "recipe": {
                **asdict(settings),
                "max_tier": parse_tier(settings.max_tier),
                "max_start_tier": parse_tier(settings.max_start_tier),
                "controller": DEFAULT_NO_BOT_CURRICULUM_CONTROLLER,
            },
            "stage_tiers": tiers,
            "decisions": [],
            "stages": [empty_stage_manifest(tier) for tier in tiers],
        }
        runner = cls(run_dir, manifest, console=console)
        runner.probe_decisions = probe.decision_counts
        runner.write_manifest()
        return runner

    @classmethod
    def resume(cls, path: str | Path, *, console: Console | None = None) -> AutoCurriculumRunner:
        resume_path = Path(path).resolve()
        run_dir = resume_path.parent if resume_path.is_file() else resume_path
        manifest_path = run_dir / "run.json"
        manifest = read_json(manifest_path)
        runner = cls(run_dir, manifest, console=console)
        runner.localize_remote_paths()
        runner.recover_current_chunk()
        if runner.manifest.get("status") == "completed":
            return runner
        runner.manifest["recipe"]["plan_only"] = False
        runner.manifest["status"] = "running"
        runner.manifest["completed_at"] = None
        runner.manifest["stop_reason"] = None
        runner.manifest["controller_state"] = None
        runner.write_manifest()
        return runner

    def announce(self, message: str) -> None:
        if self.console is not None:
            self.console.print(message)

    def write_manifest(self) -> None:
        write_json(self.manifest_path, self.manifest)

    def settings(self) -> AutoCurriculumSettings:
        recipe = dict(self.manifest["recipe"])
        allowed = {field.name for field in fields(AutoCurriculumSettings)}
        filtered = {key: value for key, value in recipe.items() if key in allowed}
        return AutoCurriculumSettings(**filtered)

    def localize_remote_paths(self) -> None:
        manifest_paths = [self.manifest_path]
        stages_root = self.run_dir / "stages"
        if stages_root.exists():
            manifest_paths.extend(sorted(stages_root.rglob("run.json")))
        for manifest_path in manifest_paths:
            payload = read_json(manifest_path)
            localized = _localize_remote_payload_paths(self.run_dir, payload)
            if localized != payload:
                write_json(manifest_path, localized)
            if manifest_path == self.manifest_path:
                self.manifest = localized

    def apply_recipe_overrides(self, **overrides: Any) -> None:
        recipe = self.manifest.setdefault("recipe", {})
        changed = False
        for key, value in overrides.items():
            if value is None or recipe.get(key) == value:
                continue
            recipe[key] = value
            changed = True
        changed = self.ensure_stage_plan_reaches_max_tier() or changed
        if changed:
            self.write_manifest()

    def ensure_stage_plan_reaches_max_tier(self) -> bool:
        stages = self.manifest.setdefault("stages", [])
        if not stages:
            return False

        configured_tiers = [parse_tier(str(stage["tier"])) for stage in stages]
        desired_tiers = stage_tiers(configured_tiers[0], self.manifest["recipe"]["max_tier"])
        if configured_tiers == desired_tiers:
            return False
        if configured_tiers != desired_tiers[: len(configured_tiers)]:
            raise ValueError(
                "Cannot reconcile curriculum stages with max_tier: "
                f"configured={configured_tiers}, desired={desired_tiers}"
            )

        for tier in desired_tiers[len(configured_tiers) :]:
            stages.append(empty_stage_manifest(tier))
        self.manifest["stage_tiers"] = desired_tiers
        return True

    def controller_device(self) -> str:
        recipe = self.manifest.get("recipe", {})
        device = (
            recipe.get("lag_check_device")
            or recipe.get("search_device")
            or recipe.get("training_device")
            or "cpu"
        )
        return str(device)

    def set_controller_state(
        self,
        *,
        stage_index: int,
        tier: str,
        phase: str,
        device: str,
        current_checkpoint: Path | None = None,
        reference_checkpoint: Path | None = None,
        reference_iteration: int | None = None,
    ) -> None:
        self.manifest["controller_state"] = {
            "stage_index": int(stage_index),
            "tier": tier,
            "phase": phase,
            "device": device,
            "current_checkpoint": None if current_checkpoint is None else str(current_checkpoint),
            "reference_checkpoint": None
            if reference_checkpoint is None
            else str(reference_checkpoint),
            "reference_iteration": None
            if reference_iteration is None
            else int(reference_iteration),
            "updated_at": now_iso(),
        }
        self.write_manifest()

    def update_controller_progress(self, progress: dict[str, Any]) -> None:
        state = self.manifest.get("controller_state")
        if not isinstance(state, dict):
            return
        state["progress"] = {
            "completed_games": int(float(progress.get("completed_games", 0.0))),
            "total_games": int(float(progress.get("total_games", 0.0))),
            "avg_length": float(progress.get("avg_length", 0.0)),
            "truncated_games": int(float(progress.get("truncated_games", 0.0))),
            "truncated_rate": float(progress.get("truncated_rate", 0.0)),
            "decisive_rate": float(progress.get("decisive_rate", 0.0)),
            "elapsed_seconds": float(progress.get("elapsed_seconds", 0.0)),
        }
        state["updated_at"] = now_iso()
        self.write_manifest()

    def clear_controller_state(self) -> None:
        self.manifest["controller_state"] = None

    def current_stage(self) -> dict[str, Any]:
        return self.manifest["stages"][int(self.manifest["current_stage_index"])]

    def previous_stage_checkpoint(self, stage_index: int) -> Path | None:
        if stage_index <= 0:
            return None
        checkpoint = self.manifest["stages"][stage_index - 1].get("final_checkpoint")
        if not checkpoint:
            return None
        path = Path(_remap_remote_run_path(self.run_dir, str(checkpoint)))
        return path if path.exists() else None

    def current_stage_checkpoint(self, stage_index: int) -> Path | None:
        stage = self.manifest["stages"][stage_index]
        if stage.get("chunks"):
            checkpoint = stage["chunks"][-1].get("latest_checkpoint")
            if checkpoint:
                path = Path(_remap_remote_run_path(self.run_dir, str(checkpoint)))
                if path.exists():
                    return path
        return None

    def recover_current_chunk(self) -> None:
        current = self.manifest.get("current_chunk")
        if not current:
            return
        stage_index = int(current.get("stage_index", self.manifest.get("current_stage_index", 0)))
        stage = self.manifest["stages"][stage_index]
        run_dir = Path(_remap_remote_run_path(self.run_dir, str(current["run_dir"])))
        if any(str(chunk.get("run_dir")) == str(run_dir) for chunk in stage.get("chunks", [])):
            self.manifest["current_chunk"] = None
            self.write_manifest()
            return
        if not (run_dir / "run.json").exists():
            return
        chunk_payload = self.finalize_chunk_payload(
            stage=stage,
            chunk_index=int(current["chunk_index"]),
            tier=str(current["tier"]),
            run_dir=run_dir,
            checkpoint_dir=Path(
                _remap_remote_run_path(self.run_dir, str(current["checkpoint_dir"]))
            ),
            config_path=Path(_remap_remote_run_path(self.run_dir, str(current["config_path"]))),
            chunk_minutes=float(current["planned_minutes"]),
            started_at=str(current["started_at"]),
            initial_checkpoint=(
                Path(_remap_remote_run_path(self.run_dir, str(current["initial_checkpoint"])))
                if current.get("initial_checkpoint")
                else None
            ),
            transfer_checkpoint=(
                Path(_remap_remote_run_path(self.run_dir, str(current["transfer_checkpoint"])))
                if current.get("transfer_checkpoint")
                else None
            ),
        )
        if all(str(chunk.get("run_dir")) != str(run_dir) for chunk in stage.get("chunks", [])):
            stage["chunks"].append(chunk_payload)
            stage["wall_seconds"] = float(stage.get("wall_seconds", 0.0)) + float(
                chunk_payload["wall_seconds"]
            )
            self._update_stage_history(stage, run_dir)
            self._update_latest_from_chunk(chunk_payload)
        self.manifest["current_chunk"] = None
        self.write_manifest()

    def build_chunk_config(
        self,
        *,
        tier: str,
        probe: dict[str, Any],
        experiment_name: str,
        run_dir: Path,
        checkpoint_dir: Path,
        chunk_minutes: float,
    ) -> Any:
        probe_payload = type("ProbePayload", (), probe)
        config = build_tier_config(
            self.manifest["game"],
            tier,
            probe_payload,
            iterations=int(self.manifest["recipe"]["iterations_per_chunk"]),
            device=str(self.manifest["recipe"]["search_device"]),
            run_root=str(run_dir.parent.parent.parent),
            checkpoint_root=str(checkpoint_dir.parent.parent.parent),
            seed=int(self.manifest["recipe"]["seed"]),
        )
        config.experiment_name = experiment_name
        config.logging.root_dir = str(run_dir)
        config.logging.checkpoint_dir = str(checkpoint_dir)
        config.logging.tensorboard = False
        config.logging.flush_every = 1
        config.training.mode = "continuous"
        config.training.device = str(self.manifest["recipe"]["training_device"])
        config.training.wall_clock_limit_minutes = float(chunk_minutes)
        config.training.replay_warmup_examples = int(config.training.batch_size)
        config.self_play.device = str(self.manifest["recipe"]["search_device"])
        config.self_play.workers = max(
            1,
            int(self.manifest["recipe"].get("self_play_workers", config.self_play.workers)),
        )
        config.evaluation.device = str(self.manifest["recipe"]["search_device"])
        config.evaluation.games_per_iteration = min(
            int(config.evaluation.games_per_iteration),
            max(1, int(self.manifest["recipe"].get("monitor_games", 8))),
        )
        config.evaluation.managed_externally = True
        return config

    def finalize_chunk_payload(
        self,
        *,
        stage: dict[str, Any],
        chunk_index: int,
        tier: str,
        run_dir: Path,
        checkpoint_dir: Path,
        config_path: Path,
        chunk_minutes: float,
        started_at: str,
        initial_checkpoint: Path | None,
        transfer_checkpoint: Path | None,
    ) -> dict[str, Any]:
        completed_at = now_iso()
        manifest = read_manifest(run_dir)
        checkpoint_path = manifest.get("latest_global_checkpoint")
        if not checkpoint_path:
            candidate = checkpoint_dir / "latest.pt"
            if candidate.exists():
                checkpoint_path = str(candidate)
        if checkpoint_path:
            checkpoint_path = _remap_remote_run_path(self.run_dir, str(checkpoint_path))
        metrics_summary = chunk_run_summary(run_dir)
        started_dt = datetime.fromisoformat(started_at)
        completed_dt = datetime.fromisoformat(completed_at)
        return {
            "chunk_index": int(chunk_index),
            "tier": tier,
            "planned_minutes": float(chunk_minutes),
            "started_at": started_at,
            "completed_at": completed_at,
            "wall_seconds": max(0.0, (completed_dt - started_dt).total_seconds()),
            "run_dir": str(run_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "config_path": str(config_path),
            "initial_checkpoint": None if initial_checkpoint is None else str(initial_checkpoint),
            "transfer_checkpoint": None
            if transfer_checkpoint is None
            else str(transfer_checkpoint),
            "manifest": manifest,
            "child_status": manifest.get("status"),
            "child_stop_reason": manifest.get("stop_reason"),
            "latest_checkpoint": checkpoint_path,
            "latest_iteration": int(manifest.get("latest_iteration", 0)),
            "latest_evaluated_iteration": int(manifest.get("latest_evaluated_iteration", 0)),
            "self_play_summary": {
                "avg_policy_entropy": metrics_summary["avg_policy_entropy"],
                "avg_truncated_rate": metrics_summary["avg_truncated_rate"],
                "avg_decisive_rate": metrics_summary["avg_decisive_rate"],
            },
            "latest_self_play": metrics_summary["latest_self_play"],
            "latest_training": metrics_summary["latest_training"],
            "latest_evaluation": metrics_summary["latest_evaluation"],
        }

    def _update_stage_history(self, stage: dict[str, Any], run_dir: Path) -> None:
        include_bootstrap = len(stage["checkpoint_history"]) == 0
        stage["checkpoint_history"].extend(
            scan_new_stage_checkpoints(run_dir, include_bootstrap=include_bootstrap)
        )
        stage["checkpoint_history"].sort(
            key=lambda item: (int(item["iteration"]), str(item["path"]))
        )

    def _update_latest_from_chunk(self, chunk_payload: dict[str, Any]) -> None:
        self.manifest["latest_checkpoint"] = chunk_payload.get("latest_checkpoint")
        self.manifest["latest_global_checkpoint"] = chunk_payload.get("latest_checkpoint")
        self.manifest["latest_iteration"] = int(chunk_payload.get("latest_iteration", 0))
        self.manifest["latest_evaluated_iteration"] = int(
            chunk_payload.get("latest_evaluated_iteration", 0)
        )

    def make_pipeline(self, config: Any) -> Any:
        return create_pipeline(config)

    def run_chunk(
        self,
        *,
        stage_index: int,
        chunk_minutes: float,
    ) -> dict[str, Any]:
        stage = self.manifest["stages"][stage_index]
        tier = str(stage["tier"])
        chunk_index = len(stage["chunks"]) + 1
        stage_slug = tier.lower()
        run_dir = self.run_dir / "stages" / stage_slug / f"chunk_{chunk_index:03d}"
        checkpoint_dir = self.run_dir / "checkpoints" / stage_slug / f"chunk_{chunk_index:03d}"
        config_dir = self.run_dir / "configs" / stage_slug
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"chunk_{chunk_index:03d}.toml"
        initial_checkpoint = self.current_stage_checkpoint(stage_index)
        transfer_checkpoint = (
            None if initial_checkpoint is not None else self.previous_stage_checkpoint(stage_index)
        )
        experiment_name = f"{self.manifest['experiment_name']}-{stage_slug}-c{chunk_index:03d}"
        config = self.build_chunk_config(
            tier=tier,
            probe=self.manifest["probe"],
            experiment_name=experiment_name,
            run_dir=run_dir,
            checkpoint_dir=checkpoint_dir,
            chunk_minutes=chunk_minutes,
        )
        save_tier_config(config, config_path)

        if stage["status"] == "pending":
            stage["status"] = "running"
            stage["started_at"] = now_iso()
        self.manifest["status"] = "running"
        self.manifest["current_stage_index"] = int(stage_index)
        self.manifest["current_stage_tier"] = tier
        self.manifest["current_chunk"] = {
            "stage_index": int(stage_index),
            "tier": tier,
            "chunk_index": int(chunk_index),
            "planned_minutes": float(chunk_minutes),
            "run_dir": str(run_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "config_path": str(config_path),
            "initial_checkpoint": None if initial_checkpoint is None else str(initial_checkpoint),
            "transfer_checkpoint": None
            if transfer_checkpoint is None
            else str(transfer_checkpoint),
            "started_at": now_iso(),
        }
        self.write_manifest()
        self.announce(
            f"[bold]Stage {stage_index + 1}/{len(self.manifest['stages'])}[/bold] "
            f"{tier} chunk {chunk_index} ({chunk_minutes:.1f}m)"
        )

        pipeline = self.make_pipeline(config)
        try:
            pipeline.run(
                initial_checkpoint=initial_checkpoint,
                transfer_checkpoint=transfer_checkpoint,
            )
        except BaseException:
            chunk_payload = self.finalize_chunk_payload(
                stage=stage,
                chunk_index=chunk_index,
                tier=tier,
                run_dir=run_dir,
                checkpoint_dir=checkpoint_dir,
                config_path=config_path,
                chunk_minutes=chunk_minutes,
                started_at=str(self.manifest["current_chunk"]["started_at"]),
                initial_checkpoint=initial_checkpoint,
                transfer_checkpoint=transfer_checkpoint,
            )
            if all(str(chunk.get("run_dir")) != str(run_dir) for chunk in stage["chunks"]):
                stage["chunks"].append(chunk_payload)
                stage["wall_seconds"] = float(stage.get("wall_seconds", 0.0)) + float(
                    chunk_payload["wall_seconds"]
                )
                self._update_stage_history(stage, run_dir)
                self._update_latest_from_chunk(chunk_payload)
            self.manifest["current_chunk"] = None
            self.write_manifest()
            raise

        chunk_payload = self.finalize_chunk_payload(
            stage=stage,
            chunk_index=chunk_index,
            tier=tier,
            run_dir=run_dir,
            checkpoint_dir=checkpoint_dir,
            config_path=config_path,
            chunk_minutes=chunk_minutes,
            started_at=str(self.manifest["current_chunk"]["started_at"]),
            initial_checkpoint=initial_checkpoint,
            transfer_checkpoint=transfer_checkpoint,
        )
        stage["chunks"].append(chunk_payload)
        stage["wall_seconds"] = float(stage.get("wall_seconds", 0.0)) + float(
            chunk_payload["wall_seconds"]
        )
        self._update_stage_history(stage, run_dir)
        self._update_latest_from_chunk(chunk_payload)
        self.manifest["current_chunk"] = None
        self.write_manifest()
        return chunk_payload

    def lag_seed(self, stage_index: int) -> int:
        return (
            int(self.manifest["recipe"]["seed"])
            + stage_index * 1000
            + len(self.manifest["stages"][stage_index]["decisions"]) * 10
        )

    def comparison_lags(self, stage: dict[str, Any], decision: dict[str, Any]) -> tuple[int, int]:
        """Return the two reference distances for this candidate in learner iterations."""
        return tier_normalized_checkpoint_lags(str(stage["tier"]))

    def decide_stage_action(self, *, stage_index: int) -> dict[str, Any]:
        stage = self.manifest["stages"][stage_index]
        tier = str(stage["tier"])
        is_final_stage = stage_index == (len(self.manifest["stages"]) - 1)
        current_checkpoint = self.current_stage_checkpoint(stage_index)
        stage_elapsed = float(stage.get("wall_seconds", 0.0)) / 60.0
        dwell_minutes = (
            float(self.manifest["recipe"]["final_stage_dwell_minutes"])
            if is_final_stage
            else float(self.manifest["recipe"]["minimum_dwell_minutes"])
        )
        decision: dict[str, Any] = {
            "checked_at": now_iso(),
            "controller": DEFAULT_NO_BOT_CURRICULUM_CONTROLLER,
            "tier": tier,
            "stage_index": int(stage_index),
            "stage_elapsed_minutes": stage_elapsed,
            "minimum_dwell_minutes": dwell_minutes,
            "promote": False,
            "stop": False,
            "reason": "continue",
            "controller_seconds": 0.0,
        }
        started = time.perf_counter()
        if current_checkpoint is None:
            decision["reason"] = "missing_checkpoint"
        elif stage_elapsed < dwell_minutes:
            decision["reason"] = "minimum_dwell"
        else:
            short_lag, long_lag = self.comparison_lags(stage, decision)
            latest_iteration = int(stage["chunks"][-1].get("latest_iteration", 0))
            decision["short_lag_iterations"] = short_lag
            decision["long_lag_iterations"] = long_lag
            if latest_iteration < long_lag:
                decision["reason"] = "insufficient_iteration_history"
            else:
                short_ref = checkpoint_at_or_before(
                    stage.get("checkpoint_history", []), latest_iteration - short_lag
                )
                long_ref = checkpoint_at_or_before(
                    stage.get("checkpoint_history", []), latest_iteration - long_lag
                )
                if short_ref is None or long_ref is None:
                    decision["reason"] = "missing_iteration_lag_checkpoint"
                else:
                    controller_device = self.controller_device()
                    short_path = Path(_remap_remote_run_path(self.run_dir, str(short_ref["path"])))
                    long_path = Path(_remap_remote_run_path(self.run_dir, str(long_ref["path"])))
                    self.set_controller_state(
                        stage_index=stage_index,
                        tier=tier,
                        phase="short_lag_match",
                        device=controller_device,
                        current_checkpoint=current_checkpoint,
                        reference_checkpoint=short_path,
                        reference_iteration=int(short_ref["iteration"]),
                    )
                    self.announce(
                        f"[dim]Controller[/dim] {tier} short lag match "
                        f"(iter {latest_iteration} vs "
                        f"{int(short_ref['iteration'])}) on {controller_device}"
                    )
                    short_progress = self._lag_match_progress_callback(tier=tier, label="short")
                    short_match = arena_expected_score(
                        current_checkpoint,
                        short_path,
                        games=int(self.manifest["recipe"]["lag_games"]),
                        workers=int(self.manifest["recipe"]["lag_workers"]),
                        seed=self.lag_seed(stage_index),
                        device=controller_device,
                        progress_callback=short_progress,
                        candidate_check=self.candidate_check,
                    )
                    self.set_controller_state(
                        stage_index=stage_index,
                        tier=tier,
                        phase="long_lag_match",
                        device=controller_device,
                        current_checkpoint=current_checkpoint,
                        reference_checkpoint=long_path,
                        reference_iteration=int(long_ref["iteration"]),
                    )
                    self.announce(
                        f"[dim]Controller[/dim] {tier} long lag match "
                        f"(iter {latest_iteration} vs "
                        f"{int(long_ref['iteration'])}) on {controller_device}"
                    )
                    long_progress = self._lag_match_progress_callback(tier=tier, label="long")
                    long_match = arena_expected_score(
                        current_checkpoint,
                        long_path,
                        games=int(self.manifest["recipe"]["lag_games"]),
                        workers=int(self.manifest["recipe"]["lag_workers"]),
                        seed=self.lag_seed(stage_index) + 1,
                        device=controller_device,
                        progress_callback=long_progress,
                    )
                    decision.update(short_match=short_match, long_match=long_match)
                    self._apply_comparison(stage, decision, is_final_stage=is_final_stage)
        self.clear_controller_state()
        decision["controller_seconds"] = time.perf_counter() - started
        self.record_decision(stage, decision)
        return decision

    def _apply_comparison(
        self, stage: dict[str, Any], decision: dict[str, Any], *, is_final_stage: bool
    ) -> None:
        recipe = self.manifest["recipe"]
        warmup = int(recipe.get("post_transfer_warmup_checks", 0))
        # Count only finished pairs on this size. Chunks can end early and a
        # resume can split one comparison interval across several chunks.
        if decision["stage_index"] > 0 and warmup > 0:
            completed = sum(
                1
                for prior in stage["decisions"]
                if prior.get("short_match") and prior.get("long_match")
            )
            if completed < warmup:
                stage["consecutive_plateau_checks"] = 0
                decision.update(reason="transfer_warmup", consecutive_plateau_checks=0)
                return

        threshold = float(recipe["plateau_expected_score_threshold"])
        plateau = all(
            float(decision[key]["expected_score"]) <= threshold
            for key in ("short_match", "long_match")
        )
        streak = int(stage.get("consecutive_plateau_checks", 0)) + 1 if plateau else 0
        stage["consecutive_plateau_checks"] = streak
        decision.update(
            reason="lag_plateau" if plateau else "lag_improving",
            consecutive_plateau_checks=streak,
        )
        if not plateau or streak < int(recipe["plateau_confirmations_required"]):
            return
        if not is_final_stage:
            decision.update(promote=True, reason="plateau_confirmed")
        elif recipe["run_forever_at_max_tier"]:
            decision["reason"] = "plateau_confirmed_run_forever"
        else:
            decision.update(stop=True, reason="final_plateau_confirmed")

    def record_decision(self, stage: dict[str, Any], decision: dict[str, Any]) -> None:
        stage["decisions"].append(decision)
        self.manifest["decisions"].append(decision)
        self.write_manifest()

    def _lag_match_progress_callback(self, *, tier: str, label: str) -> Any:
        def progress_callback(progress: dict[str, Any]) -> None:
            self.update_controller_progress(progress)
            completed = int(float(progress.get("completed_games", 0.0)))
            total = int(float(progress.get("total_games", 0.0)))
            last_length = int(float(progress.get("last_game_moves", 0.0)))
            last_truncated = int(float(progress.get("last_game_truncated", 0.0)))
            avg_length = float(progress.get("avg_length", 0.0))
            truncated = int(float(progress.get("truncated_games", 0.0)))
            elapsed = float(progress.get("elapsed_seconds", 0.0))
            self.announce(
                f"[dim]Controller[/dim] {tier} {label} lag progress "
                f"{completed}/{total} last_len={last_length} last_trunc={last_truncated} "
                f"avg_len={avg_length:.1f} "
                f"trunc={truncated} elapsed={elapsed:.1f}s"
            )

        return progress_callback

    def mark_stage_completed(self, *, stage_index: int) -> None:
        stage = self.manifest["stages"][stage_index]
        stage["status"] = "completed"
        stage["completed_at"] = now_iso()
        stage["final_checkpoint"] = (
            stage["chunks"][-1].get("latest_checkpoint") if stage.get("chunks") else None
        )
        stage["final_iteration"] = (
            int(stage["chunks"][-1].get("latest_iteration", 0)) if stage.get("chunks") else 0
        )
        stage["final_evaluated_iteration"] = (
            int(stage["chunks"][-1].get("latest_evaluated_iteration", 0))
            if stage.get("chunks")
            else 0
        )
        self.write_manifest()

    def finish(self, *, status: str, stop_reason: str) -> dict[str, Any]:
        self.manifest["status"] = status
        self.manifest["completed_at"] = now_iso()
        self.manifest["stop_reason"] = stop_reason
        self.manifest["current_chunk"] = None
        self.write_manifest()
        return {
            "run_dir": str(self.run_dir),
            "checkpoint": self.manifest.get("latest_checkpoint"),
            "status": status,
            "stop_reason": stop_reason,
            "latest_iteration": int(self.manifest.get("latest_iteration", 0)),
        }

    def run(self) -> dict[str, Any]:
        settings = self.settings()
        if settings.plan_only:
            return {
                "run_dir": str(self.run_dir),
                "status": str(self.manifest["status"]),
            }

        if self.manifest.get("status") == "completed":
            return {
                "run_dir": str(self.run_dir),
                "checkpoint": self.manifest.get("latest_checkpoint"),
                "status": "completed",
                "stop_reason": self.manifest.get("stop_reason"),
                "latest_iteration": int(self.manifest.get("latest_iteration", 0)),
            }

        try:
            while True:
                total_elapsed = run_elapsed_minutes(self.manifest)
                if settings.max_wall_clock_minutes is not None and total_elapsed >= float(
                    settings.max_wall_clock_minutes
                ):
                    return self.finish(status="completed", stop_reason="max_wall_clock_limit")

                stage_index = int(self.manifest["current_stage_index"])
                if stage_index >= len(self.manifest["stages"]):
                    return self.finish(status="completed", stop_reason="max_tier_completed")

                remaining_total = (
                    math.inf
                    if settings.max_wall_clock_minutes is None
                    else max(0.0, float(settings.max_wall_clock_minutes) - total_elapsed)
                )
                if remaining_total <= 0.0:
                    return self.finish(status="completed", stop_reason="max_wall_clock_limit")
                chunk_minutes = min(float(settings.chunk_minutes), float(remaining_total))
                self.run_chunk(stage_index=stage_index, chunk_minutes=chunk_minutes)
                decision = self.decide_stage_action(stage_index=stage_index)
                if decision.get("pause"):
                    return self.finish(status="interrupted", stop_reason=decision["reason"])
                if bool(decision.get("promote", False)):
                    self.mark_stage_completed(stage_index=stage_index)
                    self.manifest["current_stage_index"] = stage_index + 1
                    self.manifest["current_stage_tier"] = (
                        self.manifest["stages"][stage_index + 1]["tier"]
                        if (stage_index + 1) < len(self.manifest["stages"])
                        else None
                    )
                    self.write_manifest()
                    continue
                if bool(decision.get("stop", False)):
                    self.mark_stage_completed(stage_index=stage_index)
                    return self.finish(status="completed", stop_reason="final_plateau_confirmed")
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.manifest["status"] = status
            self.manifest["completed_at"] = now_iso()
            self.manifest["stop_reason"] = status
            self.manifest["error"] = str(exc)
            self.write_manifest()
            raise
