"""Count distinct neural outputs before legal masking or tree search."""

from __future__ import annotations

import hashlib
import json
from itertools import islice
from pathlib import Path

SAMPLE = 512
MIN_CHECK = 64
VALUE_SPAN_LIMIT = 1e-6  # Absolute range of the unrounded value head, before search.


class ValueCheckPauseError(RuntimeError):
    """The curriculum saved a checkpoint for review before promotion."""


def check_cache(cache: dict) -> dict | None:
    """Observe existing CPU results. Do not query, modify or reorder the search."""
    import numpy as np

    if not cache:
        return None
    size = min(len(cache), SAMPLE)
    # A row can have up to 4,096 logits. Keep only a fixed-size digest per row.
    # Treat -0 and +0 as equal. Both are legal floating point outputs.
    policies, values = set(), set()
    for scores, value in islice(cache.values(), size):
        if not np.isfinite(scores).all() or not np.isfinite(value):
            raise ValueError("The sampled predictions included a non-finite result.")
        policies.add(hashlib.blake2b(scores + 0.0, digest_size=16).digest())
        values.add(float(value))
    result = dict(source="search", positions=size, policies=len(policies), values=len(values))
    if size >= MIN_CHECK and len(values) > 1:
        # Reuse the bounded set of host scalars. Keep the exact counts, even at float32 noise.
        span = max(values) - min(values)
        if 0 < span <= VALUE_SPAN_LIMIT:
            result["value_span"] = span
    return result


def public_check(check) -> dict | None:
    """Keep the original counts and only well-formed evidence of a small value range."""
    if not isinstance(check, dict) or check.get("source") not in ("search", "replay"):
        return None
    counts = {name: check.get(name) for name in ("positions", "policies", "values")}
    if any(type(n) is not int or n < 1 for n in counts.values()):
        return None
    n = counts["positions"]
    if n > SAMPLE or max(counts.values()) > n:
        return None
    result = dict(source=check["source"], **counts)
    span = check.get("value_span")
    if (
        n >= MIN_CHECK
        and counts["values"] > 1
        and type(span) is float
        and 0 < span <= VALUE_SPAN_LIMIT
    ):
        result["value_span"] = span
    return result


def score_warning(raw) -> str | None:
    """Describe only the sampled network outputs. Search decisions can still vary."""
    check = public_check(raw)
    if not check or check["positions"] < MIN_CHECK:
        return None
    n = check["positions"]
    if "value_span" in check:
        note = f"Provisional score. Position values were nearly constant across {n} positions."
        return note + (" Initial move scores were constant." if check["policies"] == 1 else "")
    outputs = {"policies": "initial move scores", "values": "position values"}
    fixed = " and ".join(name for key, name in outputs.items() if check[key] == 1)
    if not fixed:
        return None
    return f"Provisional score. The model gave identical {fixed} across {n} positions."


def fingerprint(metrics: dict) -> str:
    payload = json.dumps(metrics, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def attach_check(folder: Path, metrics: dict):
    """Optionally show an offline replay audit without rewriting a completed experiment."""
    if "prediction_check" in metrics:
        return
    path = folder / "prediction-check.json"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024:
            return
        saved = json.loads(path.read_bytes())
        if not isinstance(saved, dict) or saved.get("report_sha256") != fingerprint(metrics):
            return
        check = public_check(saved)
        if check and check["source"] == "replay":
            metrics["prediction_check"] = check
    except (OSError, ValueError, RecursionError, TypeError):
        return
