"""Illustrative overlapping checkpoint sizes for the standard staged plans."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from selfplay.config.tiers import TIER_ORDER, tier_normalized_checkpoint_lags
from selfplay.studio.tiers import tier_specs

_MIB = 1024**2
# StudioRunner.on_iteration and trim_scratch. This endpoint never reserves disk.
_TRIM_EVERY = 8
_GUARD_MIB = 512


def _free_mib(root: Path) -> int | None:
    """Check the library's volume even before the first run creates its directory."""
    path = root / ".studio"
    for folder in (path, *path.parents):
        try:
            return max(0, shutil.disk_usage(folder).free // _MIB)
        except FileNotFoundError:
            continue
        except OSError:
            return None
    return None


def _copies(tier: str, *, benchmark: bool, final: bool) -> int:
    """Count FP32 kernel copies in one busy chunk, excluding hard-link aliases."""
    # Five overlapping full files can include a bootstrap, the previous latest,
    # two periodic saves and a final write. Model plus both AdamW moments.
    full = 5 * 3
    # Studio keeps two recent actor snapshots. Allow one new publication.
    actors = 3
    if benchmark and final:
        # Last benchmark tier has no periodic lag references.
        return full + actors
    lags = tier_normalized_checkpoint_lags(tier)
    long = lags[-1]
    if benchmark:
        # Prior chunk, current window and rollback window. Actors normally
        # link the same dense references. Charge up to one trim cycle extra.
        return full + 3 * (long + 1) + _TRIM_EVERY
    # AlphaZeroPipeline._lag_snapshot_interval uses the gcd of the configured
    # interval and both horizons. The prior chunk can still coexist with both
    # the live and rollback windows, even on the last full-curriculum tier.
    stride = math.gcd(10, *lags)
    return full + actors + 3 * (long // stride + 1) + math.ceil(_TRIM_EVERY / stride)


def storage_guide(root: Path) -> dict:
    """Largest single-tier checkpoint example for each possible cap.

    A probe can skip tiers. Core convolution weights omit board-dependent
    heads and replay data. Time limits, actor sharing and cleanup change peaks.
    """
    specs = tier_specs()
    estimates = {}
    for plan in ("extended", "curriculum"):
        cases = {}
        for i, cap in enumerate(TIER_ORDER):
            size, tier = max(
                (
                    specs[name]["search_copy_bytes"]
                    * _copies(name, benchmark=plan == "extended", final=name == cap),
                    name,
                )
                for name in TIER_ORDER[: i + 1]
            )
            cases[cap] = {"tier": tier, "bytes": size}
        estimates[plan] = cases
    return {"free_mib": _free_mib(root), "guard_mib": _GUARD_MIB, "estimates": estimates}
