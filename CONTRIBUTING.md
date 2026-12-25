# Contributing to Selfplay Studio

Thanks for helping improve Selfplay Studio! This guide covers local setup,
running tests, where things live in the codebase, and building native wheels or
release archives.

## Local development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then sync
the locked development environment (includes `pytest` and `ruff`) and launch
Studio from the repository root:

```sh
uv sync --locked --extra dev --python 3.12
uv run --no-sync selfplay studio --open
```

*(If your machine needs a specific CUDA/ROCm PyTorch build, follow the
[manual GPU install](docs/studio.md#install-on-a-computer-with-a-gpu) and run
`python -m pip install -e ".[dev]"` inside that environment instead.)*

## Running the test suite

Tests run locally on CPU with temporary run folders and a simulated sign-in
service—no GPU or OpenAI account is needed:

```sh
# Full Python test suite
uv run --no-sync python -m pytest -q

# Focused Studio check (Markdown rules, HTTP API, scoring, training)
uv run --no-sync python -m pytest -q tests/test_studio*.py tests/test_search_batch.py
```

### End-to-end browser tests

Requires Node 22+ alongside the dev environment above. The browser suite starts
an isolated local server, checks keyboard replays, resolves rules conflicts on a
small viewport, trains Lanterns on CPU (120 games, 32 evaluations), and verifies
the UI matches the saved API Bushnell index:

```sh
node --test tests/studio-*.test.mjs
cd apps/studio-renderer
npm ci
npx playwright install --only-shell chromium
uv run --no-sync npm test
```

## Codebase map

| What you want to change | Start here |
| --- | --- |
| Markdown parsing, review, account flow, jobs, HTTP API | [`src/selfplay/studio/`](src/selfplay/studio/) |
| Browser tabletop, replays, and training charts | [`src/selfplay/dashboard/static/`](src/selfplay/dashboard/static/) |
| Built-in Python game adapters | [Game interface](docs/extending.md) · [`src/selfplay/games/`](src/selfplay/games/) |
| MCTS search, replay buffer, training loop, and models | [`search/`](src/selfplay/search/) · [`training/`](src/selfplay/training/) · [`models/`](src/selfplay/models/) |
| Bushnell index math and normalization constants | [How scoring works](docs/bushnell_metrics_calculation.md) · [`human-games.json`](src/selfplay/studio/human-games.json) |

**Conventions:**
- **Example games:** Keep `examples/` and `src/selfplay/studio/examples/` byte-identical,
  and include a short test line covering a win, draw, or tricky rule.
- **UI changes:** Verify desktop and phone layouts, keyboard controls, and
  replaying from an empty library. (The [research CLI](docs/research.md) also
  serves the classic dashboard and standalone arcade.)
- **Keep private data out of patches:** Never commit account files, private
  game drafts, model checkpoints, cloud jobs, or raw training data. When filing
  a bug, share a minimal public design with local paths and credentials redacted.

## Previewing the project website (`docs/`)

The GitHub Pages site lives in [`docs/`](docs/) and shares Studio's logo and
fonts. Preview it locally at [http://127.0.0.1:8080/](http://127.0.0.1:8080/):

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs
```

When updating classic benchmarks in [`classic-games.json`](src/selfplay/studio/classic-games.json),
also update the score table in [`docs/index.html`](docs/index.html) and run:

```sh
uv run --no-sync pytest -q tests/test_public_site.py
```

## Rebuilding browser bundles

Studio's Python wheel ships prebuilt browser assets. Whenever you change
frontend dependencies or imports in `apps/studio-renderer/`, rebuild and commit
both the lockfile and bundled assets (keeping [third-party notices](docs/third-party.md)
in sync):

```sh
cd apps/studio-renderer
npm ci
npm run build
```

## Performance checks

Before running a long strength benchmark, run a fast fixed-work parity check:

```sh
uv run --no-sync python tools/benchmark_studio.py --games 16 --steps 16 --repeat 3 --require-parity
```

When reporting timings, include hardware, Python/PyTorch versions, training and
search devices, game, seed, simulation budget, game count, elapsed time, and
whether startup/generation were timed. Changes to search or training should also
check playing strength on the same budget (see the
[benchmark guide](docs/studio.md#reproducing-the-checks-from-a-checkout);
historical comparisons against `e689014` require the original Git history).

## Optional native search extensions

Source installs on CPython can compile a small C extension for tree search
([`_puct.c`](src/selfplay/search/_puct.c)) plus an optional fast Connect 4
reference scorer ([`_connect4.c`](src/selfplay/evaluation/_connect4.c)). Apple
silicon source builds can also compile the Metal policy extension
([`_metal.m`](src/selfplay/search/_metal.m)). Both have pure-Python fallbacks;
set `SELFPLAY_NO_NATIVE=1` to skip compiling. Verify with:

```sh
uv run --no-sync python -c "from selfplay.search import _puct; print(_puct.__file__)"
uv run --no-sync python -m pytest -q tests/test_puct.py tests/test_search_batch.py tests/test_reference_cpu.py
```

Rebuild from a clean tree before running parity checks after modifying any
extension.

### Use a native wheel without a compiler

<details>
<summary><strong>Download a prebuilt Windows or Linux native wheel from GitHub Actions</strong></summary>

Trigger **Test and package** manually in GitHub Actions on a trusted commit and
download the matching platform artifact (contains both the wheel and ready-to-use
ZIPs, including `with-uv` editions for machines without `uv`; Linux ARM64 uses
`ubuntu-24.04-arm`, and Linux wheels target Ubuntu 24.04 / glibc).

Extract the ZIP and run **Start Studio.cmd** (Windows) or
`sh "Start Studio.command"` (Linux), or open **Start here.html** and look for
**Native tree search available** under **Test devices**.

For a custom install from a wheel (example for version `0.2.0`), set `wheel` to
the downloaded filename:

| Platform | GitHub artifact | Wheel path |
| --- | --- | --- |
| Windows x64 (PowerShell) | `selfplay-cp312-win_amd64` | `$wheel = "./selfplay-0.2.0-cp312-cp312-win_amd64.whl"` |
| Linux x86-64 (Bash) | `selfplay-cp312-linux_x86_64` | `wheel=./selfplay-0.2.0-cp312-cp312-linux_x86_64.whl` |
| Linux ARM64 (Bash) | `selfplay-cp312-linux_aarch64` | `wheel=./selfplay-0.2.0-cp312-cp312-linux_aarch64.whl` |

Test GPU acceleration before launching (replace `auto` with a
[compatible backend](docs/studio.md#choose-the-pytorch-build) like `cu128` or
`rocm7.1` if needed; pass `--root /abs/path/to/runs` to reopen an existing
library):

```sh
uv tool run --no-config --python 3.12 --torch-backend auto --with "torch==2.10.0,numpy==2.4.3,quickjs-ng==0.18.0.2" --from "$wheel" selfplay devices --device gpu
uv tool run --no-config --python 3.12 --torch-backend auto --with "torch==2.10.0,numpy==2.4.3,quickjs-ng==0.18.0.2" --from "$wheel" selfplay studio --open
```

</details>

## Building a local release

<details>
<summary><strong>Build portable ZIPs, dual Apple Silicon bundles, and clean source exports</strong></summary>

### Portable launcher ZIP

From the repository root (outputs to `dist/`):

```sh
SELFPLAY_NO_NATIVE=1 uv build --wheel
uv run --no-sync python tools/bundle_studio_release.py dist/selfplay-0.2.0-py3-none-any.whl
```

Test the extracted launcher in a fresh folder with
[examples/lanterns-offline.md](examples/lanterns-offline.md) offline.

### Dual Apple Silicon + portable ZIP

On an Apple silicon Mac with the macOS SDK, build the portable wheel above, then
compile and bundle the arm64 wheel from the same source tree:

```sh
MACOSX_DEPLOYMENT_TARGET=13.0 CFLAGS="-g0 -mmacosx-version-min=13.0" uv build --wheel --python 3.12
python3 tools/bundle_studio_release.py dist/selfplay-0.2.0-py3-none-any.whl \
  --apple-wheel dist/selfplay-0.2.0-cp312-cp312-macosx_13_0_arm64.whl
```

On macOS 13+ arm64, the launcher auto-selects the native wheel (set
`SELFPLAY_NO_NATIVE=1` to force portable). Add
`--uv-wheel /path/to/uv-0.13.15-py3-none-macosx_11_0_arm64.whl` (or a matching
pinned Windows/Linux uv wheel) to also produce a `with-uv` ZIP—see the
[packaging details](docs/studio.md#install-on-a-computer-with-a-gpu).

### Clean source tree export

To generate a clean, history-free source directory and ZIP in `dist/github/`
from the current working tree (checks for accidental local paths or secrets;
never commits or pushes):

```sh
python tools/export_github.py --list   # preview included paths
python tools/export_github.py          # write folder + ZIP
```

</details>
