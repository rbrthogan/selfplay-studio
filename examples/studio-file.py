"""Send a playable Markdown file to Studio and print the Bushnell metrics."""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

base = "http://127.0.0.1:8873/api/studio"
local = build_opener(ProxyHandler({}))


def read(path, body=None):
    req = Request(base + path, data=body)
    if body is not None:
        req.add_header("X-Selfplay", "studio")
        req.add_header("Content-Type", "text/markdown")
    try:
        with local.open(req, timeout=90) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(exc.read().decode("utf-8")) from None
    except (TimeoutError, URLError) as exc:
        raise SystemExit(f"Could not reach {base}. Check that Studio is running. {exc}") from None


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("design", type=Path, nargs="?", default=Path("design.md"))
parser.add_argument("--port", type=int, help="Override the local Studio port")
args = parser.parse_args()
if args.port is not None:
    if not 1 <= args.port <= 65535:
        parser.error("Choose a local port from 1 to 65535.")
    base = f"http://127.0.0.1:{args.port}/api/studio"
design = args.design
if design.suffix.lower() not in {".md", ".markdown"}:
    parser.error("Choose a Markdown file.")
try:
    with design.open("rb") as source:
        payload = source.read(65537)
    if len(payload) > 65536:
        parser.error("Choose a Markdown file up to 64 KiB.")
except OSError as exc:
    parser.error(str(exc))
result = read("/markdown?device=gpu&search_device=same&profile=preview", payload)
job = "/" + result["id"]
print("Watch live", base.removesuffix("/api/studio") + "/#" + result["id"], file=sys.stderr)
while result["status"] == "running":
    time.sleep(1)
    result = read(job)
if result["status"] != "completed":
    raise SystemExit(json.dumps(result, indent=2))
result = read(job + "/metrics")
sample = result.get("prediction_check")
if isinstance(sample, dict) and sample.get("source") in ("search", "replay"):
    size = sample.get("positions")
    counts = sample.get("policies"), sample.get("values")
    if (
        type(size) is int
        and 64 <= size <= 512
        and all(type(n) is int and 1 <= n <= size for n in counts)
    ):
        outputs = ("initial move scores", "position values")
        fixed = " and ".join(name for n, name in zip(counts, outputs, strict=True) if n == 1)
        span = sample.get("value_span")
        if counts[1] > 1 and type(span) is float and 0 < span <= 1e-6:
            note = "Provisional score. "
            note += f"Position values were nearly constant across {size} positions."
            if counts[0] == 1:
                note += " Initial move scores were constant."
            print(note, file=sys.stderr)
        elif fixed:
            note = f"Provisional score. The model gave identical {fixed} across {size} positions."
            print(note, file=sys.stderr)
print(json.dumps(result, indent=2))
