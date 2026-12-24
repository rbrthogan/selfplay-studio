"""One optional, import-only process for the next local preview."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
from pathlib import Path


def eligible(state):
    return (
        state.get("profile") == "preview"
        and state.get("method") in ("builtin", "embedded", "cached")
        and not state.get("retest_of")
        and not state.get("resumed")
    )


class Standby:
    def __init__(self, store: Path):
        self.lock = threading.Lock()
        self.ready = False
        self.child = subprocess.Popen(
            [sys.executable, "-u", "-m", "selfplay.studio.standby", str(store)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            bufsize=0,
        )
        self.greeting = self.child.stdout
        self.timer = threading.Timer(60, self.take)
        self.timer.daemon = True
        try:
            self.timer.start()
        except RuntimeError:
            self.take()
            self.greeting.close()
            raise

    def prepare(self):
        # The previous job's waiter can block here, outside the Jobs lock.
        with self.greeting as pipe, contextlib.suppress(OSError):
            self.ready = pipe.read(1) == b"+"
        if not self.ready:
            self.take()

    def take(self, job: str | None = None):
        # Expiry, shutdown and handoff compete for exactly one child.
        with self.lock:
            child, self.child = self.child, None
        if child is None:
            return None
        self.timer.cancel()
        with child.stdin as pipe:
            if job and self.ready and child.poll() is None:
                command = job.encode("ascii") + b"\n"
                with contextlib.suppress(OSError):
                    if pipe.write(command) == len(command):
                        return child
        if child.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                child.kill()
        child.wait()
        return None


def main(store: Path) -> int:
    from selfplay.studio.jobs import RUN_ID, read_status
    from selfplay.studio.worker import execute

    sys.stdout.buffer.write(b"+")
    sys.stdout.buffer.flush()
    command = sys.stdin.buffer.readline(34)
    if not command:
        return 0
    job = command[:-1].decode("ascii")
    if not command.endswith(b"\n") or not RUN_ID.fullmatch(job):
        return 1
    path = store / job
    if path.is_symlink() or (path / "status.json").is_symlink():
        return 1
    state = read_status(path)
    if not state or not eligible(state) or state["status"] != "running":
        return 1
    with (path / "worker.log").open("xb") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    return execute(path)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
