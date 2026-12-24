"""Lifecycle and durable, atomically updated state for one local experiment at a time."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock, Timeout

from selfplay.config.tiers import parse_tier
from selfplay.studio.chatgpt import SIGN_IN, ChatGPT
from selfplay.studio.design import AGENT_LIMIT, SEED, checked_design, inspect_design
from selfplay.studio.devices import select_device
from selfplay.studio.loss import restore_scales
from selfplay.studio.predictions import attach_check
from selfplay.studio.reporting import comparable, display_run, reference_values
from selfplay.utils.publish import replace_shared

MAX_SEED = 2**31 - 1


@dataclass(frozen=True)
class Budget:
    rounds: int = 0
    batch: int = 0
    simulations: int = 0
    steps: int = 0
    evaluation_games: int = 500
    evaluation_simulations: int = 0
    channels: int = 0
    blocks: int = 0
    curriculum: bool = True
    minutes: float | None = None


PROFILES = {
    "preview": Budget(10, 12, 12, 8, 32, 24, 24, 1, curriculum=False),
    "extended": Budget(minutes=120.0),
    "curriculum": Budget(),
}
RUN_ID = re.compile("[a-f0-9]{32}")


def save(path: Path, payload: dict):
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_bytes(json.dumps(payload, allow_nan=False, ensure_ascii=False).encode())
    replace_shared(temp, path)


def load(path: Path):
    return json.loads(path.read_bytes())


def _attempt(data):
    return data.get("resumed", data.get("train_started", data["created"]))


def _finite(text):
    # Python's JSON parser accepts NaN and overflows large exponents to infinity.
    # Neither can be sent in a JSON response alongside other valid runs.
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Invalid run measurement.")
    return number


def read_status(path: Path) -> dict | None:
    """Reject incomplete archives before listing, resuming or reusing their work."""
    try:
        raw = (path / "status.json").read_bytes()
        data = json.loads(raw, parse_float=_finite, parse_constant=_finite)
        if not isinstance(data, dict) or data.get("id") != path.name:
            return None
        metrics = data.get("metrics")
        if metrics is not None and (
            not isinstance(metrics, dict) or not isinstance(metrics.get("reference") or {}, dict)
        ):
            return None
        states = ("running", "completed", "stopped", "failed", "needs_input", "ready")
        if (
            data.get("status") not in states
            or not isinstance(data.get("title"), str)
            or not isinstance(data.get("losses"), list)
            or not math.isfinite(data["created"])
            or not math.isfinite(_attempt(data))
        ):
            return None
    except (OSError, KeyError, ValueError, TypeError, RecursionError, OverflowError):
        return None
    return data


def _unreadable(path: Path) -> dict:
    # Preserve the damaged archive and expose its intact downloads. A held
    # worker lock still reserves the training slot, regardless of the JSON.
    lock = path / "worker.lock"
    active = lock.is_symlink() or lock.exists()
    if active and not lock.is_symlink():
        try:
            with FileLock(str(lock), timeout=0):
                active = False
        except (Timeout, OSError):
            pass
    try:
        stamp = (path / "status.json").stat().st_mtime
    except OSError:
        stamp = 0
    return dict(
        id=path.name,
        title=f"Unreadable run · {path.name[:8]}",
        created=stamp,
        ended=stamp,
        status="running" if active else "failed",
        stage="Status unavailable",
        detail=f"Could not read .studio/{path.name}/status.json in the runs folder.",
        unreadable=True,
        stopping=False,
        can_resume=False,
        sample=0,
        losses=[],
    )


def run_folders(root: Path):
    for status in (root / ".studio").glob("*/status.json"):
        if (
            RUN_ID.fullmatch(status.parent.name)
            and not status.parent.is_symlink()
            and not status.is_symlink()
            and status.is_file()
        ):
            yield status.parent


class BusyError(ValueError):
    pass


def _training_plan(
    profile: str,
    max_minutes: float | None = None,
    max_tier: str | None = None,
    evaluation_games: int | None = None,
) -> dict:
    """Resolve the complete budget together so switching plans leaves no stale limits."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile. Choose from {', '.join(PROFILES)}.")
    budget = PROFILES[profile]
    if not budget.curriculum and (max_minutes is not None or max_tier is not None):
        raise ValueError("Time and tier limits require a curriculum profile.")
    if max_minutes is not None and (not math.isfinite(max_minutes) or max_minutes <= 0):
        raise ValueError("Training minutes must be positive and finite.")
    if max_tier is not None:
        max_tier = parse_tier(max_tier)
    if evaluation_games is not None and not 1 <= evaluation_games <= 10_000:
        raise ValueError("Choose 1 to 10,000 evaluation games.")
    return dict(
        profile=profile,
        rounds=budget.rounds,
        curriculum=budget.curriculum,
        max_minutes=max_minutes or budget.minutes,
        max_tier=max_tier,
        custom_budget=bool(
            max_tier
            or (max_minutes and max_minutes != budget.minutes)
            or (evaluation_games and evaluation_games != budget.evaluation_games)
        ),
        training_games=budget.rounds * budget.batch or None,
        evaluation_games=evaluation_games or budget.evaluation_games,
        steps=budget.steps,
        simulations=budget.simulations,
        evaluation_simulations=budget.evaluation_simulations,
    )


def create(
    root: Path,
    text: str,
    profile: str,
    reference: Path | None = None,
    *,
    device: str = "auto",
    search_device: str = "same",
    use_chatgpt: bool = False,
    build_mode: str = "direct",
    expected_connection: str | None = None,
    account: ChatGPT | None = None,
    max_minutes: float | None = None,
    max_tier: str | None = None,
    evaluation_games: int | None = None,
    seed: int = SEED,
    warm_next: bool | None = None,
    compare_with: str | None = None,
    pause_after_build: bool = False,
    playtest_moves: list[int] | None = None,
) -> Path:
    from selfplay.studio.review import require_consistent

    root = root.resolve()
    plan = _training_plan(profile, max_minutes, max_tier, evaluation_games)
    if build_mode not in ("direct", "agent"):
        raise ValueError("Choose direct or agent for the engine build.")
    if build_mode == "agent" and use_chatgpt is not True:
        raise ValueError(
            "Agent builds require permission. Confirm ChatGPT plan use for this build."
        )
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Choose an integer seed from 0 to {MAX_SEED}.")
    design = inspect_design(text, root)
    if type(pause_after_build) is not bool or (
        pause_after_build and (design.method != "chatgpt" or use_chatgpt is not True)
    ):
        raise ValueError("A build pause requires a new design and explicit ChatGPT permission.")
    if playtest_moves is not None and (
        not pause_after_build
        or not isinstance(playtest_moves, list)
        or len(playtest_moves) > 512
        or any(type(n) is not int or not 0 <= n <= MAX_SEED for n in playtest_moves)
    ):
        raise ValueError("Playtest moves require a paused build and up to 512 action IDs.")
    if design.method == "chatgpt":
        require_consistent(text)
    training = select_device(device)
    search = training if search_device == "same" else select_device(search_device)
    connection = None
    approval_generation = None
    if design.method == "chatgpt":
        if not use_chatgpt:
            raise ValueError(
                "New rules need your permission to use ChatGPT. "
                "Use --use-chatgpt or supply a selfplay-js block."
            )
        grant = (account or ChatGPT()).status()
        connection = grant["active"]
        approval_generation = grant.get("approval_generation")
        if not connection:
            raise ValueError(SIGN_IN)
        if expected_connection is not None and connection != expected_connection:
            raise ValueError(
                "The ChatGPT account changed. Check the selected account before trying again."
            )
    baseline = reference_values(reference)
    store = root / ".studio"
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    with FileLock(str(store / "launch.lock"), timeout=5):
        if any(describe(p)["status"] == "running" for p in run_folders(root)):
            raise BusyError("A local run is active. Stop it or wait for it to finish.")
        if compare_with is not None:
            # A preferred comparison is a local view setting. Start fresh even
            # if the other run has weights, custom rules or a different scale.
            previous = next(
                (read_status(p) for p in run_folders(root) if p.name == compare_with), None
            )
            if not previous or not comparable(previous):
                raise ValueError("Choose a completed run to compare or remove the comparison.")
        path = store / uuid.uuid4().hex
        path.mkdir(mode=0o700)
        (path / "design.md").write_bytes(text.encode())
        if design.source is not None:
            (path / "rules.js").write_bytes(design.source.encode())
        if baseline:
            save(path / "reference.json", baseline)
        save(
            path / "status.json",
            dict(
                id=path.name,
                title=design.title,
                **({"compare_with": compare_with} if compare_with else {}),
                **(
                    dict(pause_after_build=True, playtest_moves=playtest_moves or [])
                    if pause_after_build
                    else {}
                ),
                created=time.time(),
                warm_next=warm_next,
                seed=seed,
                status="running",
                stage="Implementation",
                detail="Starting worker",
                digest=design.digest,
                method=design.method,
                builtin=design.builtin,
                connection=connection,
                **(
                    dict(
                        approval_generation=approval_generation,
                        build_mode=build_mode,
                        build_limit=AGENT_LIMIT if build_mode == "agent" else 2,
                    )
                    if connection
                    else {}
                ),
                device=training,
                search_device=search,
                requested_device=device,
                requested_search_device=search_device,
                losses=[],
                sample=0,
                games=0,
                evaluated=0,
                training_steps=0,
                **plan,
            ),
        )
    return path


def finish(path: Path, status: str, detail: str, *, attempt: float | None = None):
    data = read_status(path)
    if data is None or (attempt is not None and _attempt(data) != attempt):
        return
    if data["status"] == "running":
        data.update(status=status, detail=detail, ended=time.time())
        save(path / "status.json", data)


def merge_live(path: Path, data: dict):
    live = path / "live.json"
    if data.get("curriculum") and live.is_file():
        latest = load(live)
        if latest["sample"] >= data["sample"]:
            data.update(latest)


def _can_resume(path: Path, data: dict) -> bool:
    if data["status"] not in {"stopped", "failed"} or not data.get("curriculum_id"):
        return False
    try:
        root = (path / "curriculum").resolve()
        folder = (root / data["curriculum_id"]).resolve()
        if folder.parent != root:
            return False
        manifest = load(folder / "run.json")
        if manifest.get("status") == "completed" and not data.get("training_steps"):
            return False
        current = manifest.get("current_chunk") or {}
        checkpoint = manifest.get("latest_global_checkpoint")
        if current.get("run_dir"):
            child = Path(current["run_dir"]) / "run.json"
            if child.is_file() and child.resolve().is_relative_to(folder):
                checkpoint = load(child).get("latest_global_checkpoint") or (
                    Path(current["checkpoint_dir"]) / "latest.pt"
                )
        if not checkpoint:
            return False
        saved = Path(checkpoint).resolve()
        return saved.is_relative_to(folder) and saved.is_file() and saved.stat().st_size > 0
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return False


def scoring_progress(path: Path) -> dict | None:
    """Track an independent CPU comparison without occupying the training slot."""
    report = path / "strength.json"
    if not report.is_file() or report.is_symlink():
        return None
    data = load(report)
    if data.get("normalized_auc") is not None:
        return None
    active = False
    lock = path / "strength" / "score.lock"
    if lock.is_file() and not lock.is_symlink() and not lock.parent.is_symlink():
        try:
            with FileLock(str(lock), timeout=0):
                pass
        except Timeout:
            active = True
    return {"active": active, "checked": data["checked"], "total": len(data["points"])}


def ready_design(path: Path, data: dict):
    if (
        data.get("status") != "ready"
        or "train_started" in data
        or "resumed" in data
        or data.get("curriculum_id")
        or data.get("training_steps")
        or (path / "worker.lock").is_symlink()
        or (path / "stop").exists()
    ):
        raise ValueError("Only a checked build awaiting its first training can start.")
    return checked_design(path, data)


def describe(path: Path):
    data = read_status(path)
    if data is None:
        return _unreadable(path)
    # The worker holds this OS lock from before announcing its PID through
    # publication of the final result. Avoid trusting PIDs after a restart.
    if data["status"] == "running" and (data.get("pid") or time.time() - _attempt(data) > 120):
        try:
            with FileLock(str(path / "worker.lock"), timeout=0):
                result = "stopped" if (path / "stop").exists() else "failed"
                finish(
                    path,
                    result,
                    "Stopped by user"
                    if result == "stopped"
                    else "Worker exited before finishing. Check worker.log.",
                    attempt=_attempt(data),
                )
                data = read_status(path)
                if data is None:
                    return _unreadable(path)
        except Timeout:
            pass
    data.pop("connection", None)
    data.pop("approval_generation", None)
    merge_live(path, data)
    restore_scales(path, data)
    data["stopping"] = data["status"] == "running" and (path / "stop").exists()
    data["can_resume"] = _can_resume(path, data)
    if data["status"] == "ready":
        try:
            ready_design(path, data)
            data["can_train"] = True
        except ValueError as exc:
            data.update(can_train=False, detail=str(exc))
    if data["status"] == "completed":
        if score := scoring_progress(path):
            data["scoring"] = score
        if data.get("metrics"):
            attach_check(path, data["metrics"])
            return display_run(data)
    return data


def prepare_resume(root: Path, path: Path):
    with FileLock(str(root / ".studio" / "launch.lock"), timeout=5):
        if any(describe(p)["status"] == "running" for p in run_folders(root)):
            raise BusyError("A local run is active. Stop it or wait for it to finish.")
        if not describe(path)["can_resume"]:
            raise ValueError("This run has no interrupted curriculum to resume.")
        with FileLock(str(path / "worker.lock"), timeout=5):
            data = load(path / "status.json")
            merge_live(path, data)
            restore_scales(path, data)
            for key in ("pid", "ended", "metrics"):
                data.pop(key, None)
            (path / "stop").unlink(missing_ok=True)
            data.update(
                status="running",
                stage="Validation",
                # Even two attempts in the same system clock tick must differ.
                resumed=max(time.time(), math.nextafter(_attempt(data), math.inf)),
                evaluated=0,
                detail="Resuming local curriculum",
            )
            save(path / "status.json", data)


class Jobs:
    def __init__(self, root: Path, account: ChatGPT | None = None):
        self.root = root.resolve()
        self.account = account or ChatGPT()
        self.lock = threading.Lock()
        self.workers: dict[str, subprocess.Popen] = {}
        self._standby = None
        self._closed = False

    def folder(self, job: str):
        path = self.root / ".studio" / job
        if (
            not RUN_ID.fullmatch(job)
            or path.is_symlink()
            or not (path / "status.json").is_file()
            or (path / "status.json").is_symlink()
        ):
            raise FileNotFoundError(job)
        return path

    def list(self):
        rows = [describe(path) for path in run_folders(self.root)]
        return sorted(rows, key=lambda row: (bool(row.get("unreadable")), -row["created"]))

    def check_devices(self, device: str, search_device: str) -> dict:
        """Exercise the worker's environment without keeping GPU memory in Studio."""
        training = select_device(device)
        search = training if search_device == "same" else select_device(search_device)
        folder = self.root / ".studio"
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(str(folder / "launch.lock"), timeout=0):
            if any(row["status"] == "running" for row in self.list()):
                raise BusyError("A local run is active. Try again after training finishes.")
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "selfplay.studio.devices", training, search],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
                report = json.loads(result.stdout)
            except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                raise ValueError(
                    "The device check failed. Check the PyTorch build and driver."
                ) from exc
            if result.returncode:
                raise ValueError(report.get("error", "Could not verify the selected devices."))
            return report

    def launch(self, text: str, profile: str, **options):
        with self.lock:
            path = create(self.root, text, profile, account=self.account, **options)
            return self._start(path)

    def retest(self, job: str, **options):
        from selfplay.studio.retest import create as re_evaluate

        with self.lock:
            path = re_evaluate(self.root, job, **options)
            return self._start(path)

    def resume(self, job: str):
        with self.lock:
            path = self.folder(job)
            prepare_resume(self.root, path)
            return self._start(path)

    def train(self, job: str, *, profile: str | None = None, max_minutes: float | None = None):
        """Claim a prepared build exactly once, including across Studio processes."""
        with self.lock:
            path = self.folder(job)
            with FileLock(str(path.parent / "launch.lock"), timeout=5):
                if any(describe(p)["status"] == "running" for p in run_folders(self.root)):
                    raise BusyError("A local run is active. Wait for it to finish.")
                if (path / "worker.lock").is_symlink():
                    raise ValueError("The checked build's worker lock is unavailable.")
                with FileLock(str(path / "worker.lock"), timeout=5):
                    data = read_status(self.folder(job)) or {}
                    ready_design(path, data)
                    # Preserve the resolved devices. An absent GPU leaves this build ready.
                    for target in (data.get("device"), data.get("search_device")):
                        if not isinstance(target, str) or select_device(target) != target:
                            raise ValueError("The checked build's device is unavailable.")
                    if profile is not None:
                        data.update(_training_plan(profile, max_minutes))
                    elif max_minutes is not None:
                        raise ValueError("Choose a training plan before setting a time limit.")
                    # A new attempt protects against stale stops and worker exit callbacks.
                    # 'resumed' is reserved for an actual curriculum checkpoint.
                    started = max(time.time(), math.nextafter(_attempt(data), math.inf))
                    data.update(
                        status="running",
                        stage="Validation",
                        detail="Checking saved rules before training",
                        train_started=started,
                        updated=started,
                    )
                    save(path / "status.json", data)
            return self._start(path)

    def close(self):
        with self.lock:
            self._closed = True
            if self._standby:
                self._standby.take()

    def _spawn(self, path: Path, state: dict):
        if self._standby:
            from selfplay.studio.standby import eligible

            idle, self._standby = self._standby, None
            if child := idle.take(path.name if eligible(state) else None):
                return child
        with (path / "worker.log").open("a") as log:
            return subprocess.Popen(
                [sys.executable, "-u", "-m", "selfplay.studio.worker", str(path)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def _start(self, path: Path):
        state = load(path / "status.json")
        attempt = _attempt(state)
        try:
            worker = self._spawn(path, state)
        except OSError as exc:
            finish(path, "failed", "Could not start worker.")
            raise ValueError("Could not start worker.") from exc
        self.workers[path.name] = worker
        threading.Thread(target=self._wait, args=(path, worker, attempt), daemon=True).start()
        return describe(path)

    def _wait(self, path, worker, attempt):
        worker.wait()
        with self.lock:
            if self.workers.get(path.name) is not worker:
                return
            self.workers.pop(path.name, None)
            # A different server or CLI may already have resumed this run.
            # Check its attempt under the same lock used to publish a resume.
            try:
                with FileLock(str(path / "worker.lock"), timeout=0):
                    if (path / "stop").exists():
                        finish(path, "stopped", "Stopped by user", attempt=attempt)
                    else:
                        finish(
                            path,
                            "failed",
                            "Worker exited unexpectedly. Check worker.log."
                            if (path / "worker.log").is_file()
                            else "Worker exited before it opened its log. Try a fresh run.",
                            attempt=attempt,
                        )
            except Timeout:
                return
            if self._closed or self.workers or worker.returncode != 0:
                return
            from selfplay.studio.standby import Standby, eligible

            state = read_status(path)
            if (
                not state
                or _attempt(state) != attempt
                or state["status"] != "completed"
                or not eligible(state)
            ):
                return
            preference = state.get("warm_next")
            if preference is None:
                preference = os.getenv("SELFPLAY_WARM_PREVIEWS") == "1"
            if preference is not True:
                return
            try:
                self._standby = idle = Standby(path.parent)
            except (OSError, RuntimeError):
                return
        idle.prepare()

    def owns_worker(self, job: str) -> bool:
        worker = self.workers.get(job)
        return bool(worker and worker.poll() is None)

    def stop(self, job: str, *, attempt: float | None = None, force: bool = False):
        # Serialize the run identity check and the marker write against a resume
        # from another local server or the CLI.
        with self.lock, FileLock(str(self.root / ".studio" / "launch.lock"), timeout=5):
            path = self.folder(job)
            state = describe(path)
            if state["status"] != "running":
                return False
            if state.get("unreadable"):
                raise BusyError("The active worker's status is unreadable. Wait for it to finish.")
            if attempt is not None and attempt != _attempt(state):
                raise BusyError("This run has since resumed. Review it before stopping.")
            if force and (not state["stopping"] or not self.owns_worker(job)):
                raise BusyError("Only the original Studio worker can force a pending stop.")
            # Two ordinary clicks (even in separate tabs) must never be treated
            # as permission to kill a worker while it saves a checkpoint.
            if state["stopping"] and not force:
                return True
            (path / "stop").touch()
            if not force and state.get("curriculum") and state.get("curriculum_id"):
                # The learner saves optimizer and replay state at the next safe point.
                return True
            worker = self.workers.get(job)
            # Never signal a PID loaded from disk. A reattached worker checks the stop file.
            if worker and worker.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(worker.pid, signal.SIGTERM)
                    else:
                        worker.terminate()
                except ProcessLookupError:
                    pass
            return True
