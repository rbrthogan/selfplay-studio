"""Assemble one read-only report with Studio's own offline viewer and assets."""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import json
import re
import threading
from functools import lru_cache
from pathlib import Path

from selfplay.studio.portable import comparison_summary, turn_histograms
from selfplay.studio.reporting import comparison

BUILD_SLOT = threading.BoundedSemaphore(1)
STATIC = Path(__file__).resolve().parents[1] / "dashboard" / "static"
MODULES = (
    "board",
    "canopy",
    "gobblet",
    "position",
    "pieces",
    "delight",
    "rings",
    "table",
    "three",
    "report",
    "pace",
    "checks",
    "openings",
    "compare",
    "pair-board",
    "rule-replay",
    "turns",
    "lines",
    "cutoffs",
    "visits",
    "tempo",
    "sound",
    "search",
    "highlights",
    "lesson",
    "growth",
    "gif",
    "print",
)
CSS = (
    "studio.css",
    "studio-canopy.css",
    "studio-gobblet.css",
    "studio-report.css",
    "studio-delight.css",
    "studio-search.css",
    "studio-rule-replay.css",
    "studio-highlights.css",
    "studio-lesson.css",
    "studio-growth.css",
)
FONTS = ("Archivo", "Onest", "Plex")
ASSETS = {
    **{f"fonts/{name.lower()}.woff2": "font/woff2" for name in FONTS},
    "studio-paper.svg": "image/svg+xml",
    "studio.svg": "image/svg+xml",
}


def _encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _script_hash(text: str) -> str:
    return "'sha256-" + _encode(hashlib.sha256(text.encode("utf-8")).digest()) + "'"


def _module(name: str) -> str:
    # A data URI has no base for relative paths. Reuse Studio's modules through
    # a closed import map with one copy of each dependency, including Three.js.
    src = (STATIC / f"studio-{name}.js").read_text(encoding="utf-8")
    if name == "three":
        return src
    return re.sub(r'"\./studio-([a-z-]+)\.js"', r'"studio/\1"', src)


def _asset(name: str) -> str:
    return f"data:{ASSETS[name]};base64," + _encode((STATIC / name).read_bytes())


def _fragment(source: str, start: str, end: str) -> str:
    left = source.index(start)
    right = source.index(end, left) + len(end)
    return source[left:right]


@lru_cache(maxsize=1)
def _shell() -> tuple[str, str]:
    """Cache only public assets. No user's run or title appears in these strings."""
    template = (STATIC / "studio.html").read_text(encoding="utf-8")
    icons = _fragment(template, '<svg aria-hidden="true" class="icons"', "</svg>")
    viewer = _fragment(template, '<main id="viewer"', "</aside>")
    viewer = re.sub(r'<a id="classic"[^>]+>.*?</a>', "", viewer)
    dialog = _fragment(template, '<dialog id="info"', "</dialog>")
    logo = _asset("studio.svg")
    imports = {
        f"studio/{name}": "data:text/javascript;base64," + _encode(_module(name).encode())
        for name in MODULES
    }
    modules = json.dumps({"imports": imports}, separators=(",", ":"))
    boot = _module("offline")
    style = "\n".join((STATIC / name).read_text(encoding="utf-8") for name in CSS)
    for name in ASSETS:
        style = style.replace("/static/" + name, _asset(name))
    if "/static/" in style or "src=" in viewer or "</script" in boot:
        raise ValueError("Check the offline viewer assets.")
    notices = ["Three-LICENSE.txt", *(f"fonts/{font}-LICENSE.txt" for font in FONTS)]
    licenses = "\n\n".join((STATIC / name).read_text(encoding="utf-8") for name in notices)
    policy = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; "
        "img-src data:; font-src data:; style-src 'unsafe-inline'; "
        f"script-src data: {_script_hash(modules)} {_script_hash(boot)}"
    )
    before = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<title>Selfplay Studio · Offline report</title><link rel="icon" href="{logo}">
<style>{style}
.masthead .reportMark {{
 font: var(--mono); text-transform:uppercase;
 letter-spacing:.04em; color:var(--muted); margin-left:auto;
}}
.runHead .fileActions {{ display:none }}
.system #guide {{ margin-left:auto; gap:7px }}
@media (max-width:390px) {{ .system #guide svg,.system #saveNumbers svg {{ display:none }} }}
.system #saveNumbers {{ gap:7px; padding-left:0 }}
@media (max-width:380px) {{ .masthead .reportMark {{font-size:10px}} }}
</style>
<script type="importmap">{modules}</script>
</head><body>
{icons}
<div id="loading" role="status">Opening the offline report…
<noscript>Enable JavaScript to view games and results.</noscript></div>
<div id="experiment" hidden>
<header class="masthead">
  <span class="brand"><img src="{logo}" width="34" alt=""><b>Selfplay</b><span>Studio</span></span>
  <span class="reportMark">Offline report</span>
</header>
<nav class="system" aria-label="Report">
  <button id="saveNumbers"><svg><use href="#i-export"/></svg>Save metrics</button>
  <button id="offlinePrint" aria-haspopup="dialog" aria-label="Print position" hidden>Print</button>
  <button id="guide" aria-haspopup="dialog"><svg><use href="#i-help"/></svg>How to explore</button>
</nav>
{viewer}
</div>
{dialog}
<template id="licenses">{html.escape(licenses)}</template>
<script id="report-data" type="application/octet-stream">"""
    after = f"""</script>
<script type="module">{boot}</script>
</body></html>
"""
    return before, after


def _shared_boards(replay):
    """Keep only the visible public fields from the two validated rules engines."""
    fields = ("source", "move", "number", "mapping", "recorded", "actions", "stop")
    result = {k: replay[k] for k in fields}
    visible = (
        "board",
        "stack_levels",
        "stacks",
        "piece_shapes",
        "piece_types",
        "selected_cell",
        "action_layout",
        "black_player",
        "stone_moves",
        "action_labels",
        "board_layout",
        "winning",
        "rotation",
        "limit",
        "different_choices",
        "action_id",
        "outcome",
        "legal",
        "player",
    )
    result["pairs"] = [
        [{k: side[k] for k in visible if k in side} for side in pair] for pair in replay["pairs"]
    ]
    return result


def report_file(
    run: dict,
    move: int | None = None,
    *,
    companion: dict | None = None,
    open_comparison: bool = False,
    companion_points: list | None = None,
    shared_weights: bool = False,
    shared_replay: dict | None = None,
) -> str:
    """The companion contributes summaries and, when requested, one visible shared line."""
    before, after = _shell()
    others = []
    if companion is not None:
        # A regular export contains exactly one game. A curated pair can include
        # summary measurements from another explicitly chosen public snapshot.
        if companion.get("id") != "offline" or "created" in companion:
            raise ValueError("Provide a public report snapshot for the comparison.")
        others.append(dict(companion, id="companion"))
    historical = comparison(run, others)
    historical["historical"].pop("source", None)
    if companion is not None:
        if run.get("mastery") and companion.get("mastery"):
            peer = comparison_summary(companion)
            if peer.get("mastery"):
                historical["curve"] = dict(peer, id="companion")
        if shared_weights and historical["local"]:
            historical["local"][0]["same_model"] = True
        first = turn_histograms(run.get("points"))
        second = turn_histograms(companion_points or companion.get("points"))
        if first and second:
            historical["lengths"] = {"offline": first, "companion": second}
    if shared_replay is not None:
        if not open_comparison or not companion:
            raise ValueError("A shared replay needs both runs.")
        historical["boards"] = _shared_boards(shared_replay)
    data = {"run": run, "comparison": historical, "move": move}
    if open_comparison:
        if len(historical["local"]) != 1:
            raise ValueError("Choose a finished run to compare.")
        data["open_comparison"] = True
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii")
    return before + _encode(gzip.compress(raw, compresslevel=4, mtime=0)) + after
