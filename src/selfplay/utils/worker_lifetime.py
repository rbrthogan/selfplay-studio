"""Tie spawned workers to their learner without polling or storing process IDs."""

import multiprocessing as mp
import os
import threading
from multiprocessing.managers import SyncManager


def watch_learner(*, on_exit=os._exit) -> None:
    """Release child GPU contexts and queues if the learner disappears."""
    parent = mp.parent_process()
    if parent is None:
        return

    def wait_for_parent() -> None:
        parent.join()  # Wait on the inherited process sentinel, never a saved PID.
        # A forced stop on Windows terminates only the learner. Its children
        # can block forever on full queues, even during normal Python cleanup.
        on_exit(1)

    threading.Thread(target=wait_for_parent, name="learner-lifetime", daemon=True).start()


def start_control_manager(ctx):
    manager = SyncManager(ctx=ctx)
    manager.start(initializer=watch_learner)
    return manager
