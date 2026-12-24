"""Publish a complete file even when a Windows reader briefly blocks replacement."""

import time
from pathlib import Path


def replace_shared(temp: Path, path: Path) -> None:
    # Preserve the last complete report while a reader closes its handle.
    for attempt in range(7):
        try:
            temp.replace(path)
            return
        except OSError as exc:
            if attempt == 6 or getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(0.005 * 2**attempt)
