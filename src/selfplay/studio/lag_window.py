"""Release transient lag opponents saved by this Studio worker."""

from __future__ import annotations

import os
import re
import stat
from collections import deque
from contextlib import ExitStack, suppress

from selfplay.config.tiers import TIER_SPECS
from selfplay.studio.jobs import RUN_ID, load


def _identity(info):
    # Publishing and retiring the actor's hard link can change ctime and nlink.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class LagWindow:
    @staticmethod
    def eligible(run):
        data, path = run.data, run.path
        return (
            os.name == "posix"
            and data["profile"] == "extended"
            and data.get("status") == "running"
            and not any(data.get(k) for k in ("resumed", "retest_of", "curriculum_id"))
            and data.get("id") == path.name
            and RUN_ID.fullmatch(path.name)
            and path.parent.name == ".studio"
            and path.resolve() == path
            and not os.path.lexists(path / "curriculum")
        )

    def __init__(self, path, manifest):
        self.path = path
        self.manifest = manifest
        self.final = None
        # The longest lag is 96 iterations. Never retain an entire training history.
        self.saved = deque(maxlen=128)

    def record(self, iteration):
        """Called only on the learner's reference_snapshot_saved event."""
        chunk = self.manifest["current_chunk"]
        tier, index = chunk["tier"], chunk["chunk_index"]
        owner = self.manifest["run_id"]
        if (
            tier not in TIER_SPECS
            or tier == self.manifest["stage_tiers"][-1]
            or type(iteration) is not int
            or iteration <= 0
            or type(index) is not int
            or index <= 0
            or not re.fullmatch(r"studio_[0-9]{8}_[0-9]{6}", owner)
        ):
            return
        root = self.path / "curriculum" / owner / "stages" / tier.lower() / f"chunk_{index:03d}"
        if str(root) != chunk["run_dir"]:
            return
        name = f"studio-{tier.lower()}-c{index:03d}_iter_{iteration:03d}.pt"
        path = root / "checkpoints" / name
        with suppress(OSError):
            if path.resolve(strict=True) == path:
                self.saved.append((path, iteration, _identity(path.lstat())))

    def seal(self):
        with suppress(OSError):
            self.final = _identity((self.path / "checkpoints" / "final.pt").lstat())

    def release(self):
        manifest, root = self.manifest, self.path
        if (
            not self.saved
            or manifest["status"] != "completed"
            or manifest["stop_reason"] != "max_wall_clock_limit"
            or manifest["current_chunk"] is not None
            or os.path.lexists(root / "stop")
        ):
            return
        status, summary = root / "status.json", root / "summary.json"
        final = root / "checkpoints" / "final.pt"
        for path in (status, summary, final):
            if not path.is_file() or path.resolve(strict=True) != path or not path.stat().st_size:
                return
        if self.final != _identity(final.lstat()):
            return
        data = load(status)
        if (
            data["status"] != "completed"
            or data["stage"] != "Results"
            or data["id"] != root.name
            or data["curriculum_id"] != manifest["run_id"]
            or data["profile"] != "extended"
            or data.get("resumed")
            or data.get("retest_of")
            or data["metrics"] != load(summary)
            or data["metrics"]["id"] != root.name
            or data["metrics"]["stop_reason"] != "max_wall_clock_limit"
        ):
            return

        stage = manifest["stages"][manifest["current_stage_index"]]
        history = {
            (h["path"], h["iteration"])
            for h in stage["checkpoint_history"]
            if h["kind"] == "reference" and type(h["iteration"]) is int
        }
        chunks = stage["chunks"]
        limits = {
            c["run_dir"]: c["latest_iteration"]
            for c in chunks
            if c["child_status"] == "completed" and c["tier"] == stage["tier"]
        }
        # The newest local reference can itself be a child manifest's latest_checkpoint.
        protected = {
            value
            for record in (manifest, stage, *chunks, *(c["manifest"] for c in chunks))
            for key, value in record.items()
            if key.endswith("checkpoint") and value
        }
        for path, iteration, identity in self.saved:
            if (str(path), iteration) not in history or str(path) in protected:
                continue
            if iteration >= limits.get(str(path.parent.parent), 0):
                continue
            with suppress(OSError), ExitStack() as stack:
                # Pin every directory, including ancestors, without following symlinks.
                fd = None
                for part in path.parent.parts:
                    fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    stack.callback(os.close, fd)
                info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                if (
                    stat.S_ISREG(info.st_mode)
                    and info.st_nlink == 1
                    and info.st_uid == os.geteuid()
                    and _identity(info) == identity
                ):
                    os.unlink(path.name, dir_fd=fd)
