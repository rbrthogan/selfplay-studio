# Contributing to Selfplay Studio

## Development environment

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) from the project root.
The locked development environment includes pytest and Ruff.

```sh
uv sync --locked --extra dev --python 3.12
uv run --no-sync selfplay studio --open
```

Run the tests in a second terminal. The suite uses temporary runs, local CPU workers
and a simulated sign-in service. You can run it without an OpenAI account or a GPU.

```sh
uv run --no-sync python -m pytest -q
```

A focused check for Markdown implementation, the web API, scoring and training is

```sh
uv run --no-sync python -m pytest -q tests/test_studio*.py tests/test_search_batch.py
```

On systems that require a specific PyTorch build, follow the
[GPU installation instructions](docs/studio.md#install-on-a-computer-with-a-gpu)
and run `python -m pip install -e ".[dev]"` in that virtual environment.

To exercise the real browser and local API, install the development environment
above and use Node 22 or newer. From the project root, run

```sh
node --test tests/studio-*.test.mjs
cd apps/studio-renderer
npm ci
npx playwright install --only-shell chromium
uv run --no-sync npm test
```

The browser test launches an isolated server on a free loopback port and uses a
temporary library. It checks a keyboard replay, resolves two rules conflicts on a
small screen, closes a draft before inspection finishes and drops a complete
Markdown file. A real CPU worker trains Lanterns. The displayed Bushnell index must
match the saved API result after 120 self-play games and 32 evaluations.

## Where to make changes

| Change | Start here |
| --- | --- |
| Markdown, account consent, jobs or the HTTP API | [Studio](src/selfplay/studio/) |
| Board, replays or training charts | [Browser assets](src/selfplay/dashboard/static/) |
| Python game adapter | [Game interface](docs/extending.md) and [existing games](src/selfplay/games/) |
| Search, replay buffer or model scaling | [Search](src/selfplay/search/), [training](src/selfplay/training/) and [models](src/selfplay/models/) |
| Metric definitions or normalization | [Bushnell calculations](docs/bushnell_metrics_calculation.md) and [reference values](src/selfplay/studio/human-games.json) |

For a new Markdown example, keep `examples/` and `src/selfplay/studio/examples/`
in sync. Include a short sequence that exercises a win, draw or unusual rule.
For a UI change, check the desktop and phone layouts, the keyboard controls and
a replay from an empty library. The [research CLI](docs/research.md) also serves
the classic dashboard and a separate arcade.

## Previewing the project page

The project page lives in [docs](docs/) and uses the same fonts and logo
as Studio. To check the film and captions, run the command below and open
[the page](http://127.0.0.1:8080/).

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs
```

The comparison table shows the last measured point in each model size.
When updating [the measurements](src/selfplay/studio/classic-games.json),
also update the table in [index.html](docs/index.html). Run
`uv run --no-sync pytest -q tests/test_public_site.py` to check the scores
and media. Keep private designs, run archives and development notes outside
the published directory.

## Rebuilding browser assets

The wheel contains the browser runtime. When changing the rendering dependencies
or imports, use a current Node.js installation to rebuild the bundled files.

```sh
cd apps/studio-renderer
npm ci
npm run build
```

Commit the lockfile and resulting browser files together. Keep the
[third-party notices](docs/third-party.md) in sync.

## Performance checks

Run a short fixed-work comparison before a longer strength experiment.

```sh
uv run --no-sync python tools/benchmark_studio.py --games 16 --steps 16 --repeat 3 --require-parity
```

Report the hardware, Python and PyTorch versions, both training and search devices,
game, seed, search budget, number of games and elapsed time. State whether timing
includes interpreter startup or game generation. When changing search or training,
also compare playing strength on the same budget. The
[benchmark guide](docs/studio.md#reproducing-the-checks-from-a-checkout) explains
the distinction. The historical comparison and replay microbenchmark require the
original Git revision `e689014`. A source-only copy omits that history.

## Optional native search

On CPython, source installs can compile a small [tree search extension](src/selfplay/search/_puct.c)
with the system C compiler. It handles edge selection and value backup. Legal actions, network
inference and random choices stay in the same code as the portable build. A second optional
[Connect 4 scorer](src/selfplay/evaluation/_connect4.c) speeds up the reference opponent
when benchmarking with `--fast-reference`. Both have a Python fallback. Check with

```sh
uv run --no-sync python -c "from selfplay.search import _puct; print(_puct.__file__)"
uv run --no-sync python -m pytest -q tests/test_puct.py tests/test_search_batch.py tests/test_reference_cpu.py
```

Set `SELFPLAY_NO_NATIVE=1` before building to skip compilation. Apple silicon
source installs can also compile the [Metal policy](src/selfplay/search/_metal.m).
After a change to any extension, rebuild from a clean tree before checking parity.

### Use a native wheel without a compiler

In GitHub Actions, manually run **Test and package** on a trusted revision. Download
and extract the matching artifact from that run. It contains a platform-specific
Studio ZIP and the wheel it uses. Extract that ZIP too. On Windows, double-click
**Start Studio.cmd**. On Linux, run `sh "Start Studio.command"` from the extracted
folder. Open **Start here.html** to check your GPU. Look for **Native tree
search available** in **Test devices**.

The workflow checks each native launcher with `--help`. On Windows and Linux
it also checks that `--check-gpu` rejects a CPU-only PyTorch build.
The Linux ARM64 job needs an `ubuntu-24.04-arm` runner. Each platform gets
two editions. Choose the ZIP marked `with-uv` for a machine without uv.
Test GPU compatibility on your own hardware.
For a custom installation, open a terminal in the folder with the wheel and
set `wheel` to the actual filename. These examples use version 0.2.0.

| Platform | Artifact | Set the wheel path |
| --- | --- | --- |
| Windows x64, PowerShell | `selfplay-cp312-win_amd64` | `$wheel = "./selfplay-0.2.0-cp312-cp312-win_amd64.whl"` |
| Linux x86-64, Bash | `selfplay-cp312-linux_x86_64` | `wheel=./selfplay-0.2.0-cp312-cp312-linux_x86_64.whl` |
| Linux ARM64, Bash | `selfplay-cp312-linux_aarch64` | `wheel=./selfplay-0.2.0-cp312-cp312-linux_aarch64.whl` |

The Linux wheels target systems compatible with Ubuntu 24.04 and glibc. Use the
portable ZIP if your platform is incompatible. The job tests CPU search and scoring.
PyTorch supplies GPU training and inference separately. Run the GPU check below
before starting Studio. If needed, replace `auto` in both commands with a
[compatible backend](docs/studio.md#choose-the-pytorch-build) such as `cu128`
for NVIDIA or `rocm7.1` for AMD on Linux.

```sh
uv tool run --no-config --python 3.12 --torch-backend auto --with "torch==2.10.0,numpy==2.4.3,quickjs-ng==0.18.0.2" --from "$wheel" selfplay devices --device gpu
uv tool run --no-config --python 3.12 --torch-backend auto --with "torch==2.10.0,numpy==2.4.3,quickjs-ng==0.18.0.2" --from "$wheel" selfplay studio --open
```

Select **Require a GPU** in Run settings. To reopen an existing library, append
`--root` and the absolute path to your runs folder to the Studio command.

## Building a local release

From the repository root, run

```sh
SELFPLAY_NO_NATIVE=1 uv build --wheel
uv run --no-sync python tools/bundle_studio_release.py dist/selfplay-0.2.0-py3-none-any.whl
```

The wheel and launcher ZIP are written to `dist/`. Test the launcher in a fresh
directory and try [Lanterns](examples/lanterns-offline.md) without a connection.

To include both builds, use a clean Apple silicon checkout with the macOS SDK.
Build the portable wheel as above. Then, from the same source, run

```sh
MACOSX_DEPLOYMENT_TARGET=13.0 CFLAGS="-g0 -mmacosx-version-min=13.0" uv build --wheel --python 3.12
python3 tools/bundle_studio_release.py dist/selfplay-0.2.0-py3-none-any.whl \
  --apple-wheel dist/selfplay-0.2.0-cp312-cp312-macosx_13_0_arm64.whl
```

This replaces the launcher ZIP. On arm64 Macs running macOS 13 or later the
launcher uses the native wheel. Set `SELFPLAY_NO_NATIVE=1` to select the portable
wheel. Both support PyTorch GPU training. The included checksums detect accidental
file damage. Verify the origin of the ZIP before running it.

For a first launch without a separate uv installation, add
`--uv-wheel /path/to/uv-0.13.15-py3-none-macosx_11_0_arm64.whl` to the
macOS command above. The packager reads the pinned official wheel offline,
checks its hash and adds only uv, license files and a component inventory.
It creates a separate `with-uv` ZIP. You can also pair the portable wheel
with one of the pinned Windows or Linux uv wheels. The platform-specific
launcher still needs internet access to install the Python environment.
See the [packaging guide](docs/studio.md#install-on-a-computer-with-a-gpu).

To prepare a clean source tree for review, run

```sh
python tools/export_github.py
```

The exporter writes a folder and a matching ZIP in `dist/github/`. Their names
include a digest of the contents. It reads the current working tree, including
uncommitted code changes. It never pushes, stages, copies Git history or changes
your branch. Review `python tools/export_github.py --list` and the exported files
before sharing. The checks catch common mistakes but cannot identify every secret.

Keep account files, designs you cannot share, model checkpoints, local cloud jobs
and training data out of patches. When reporting a problem, include a minimal
public design and redact local paths, account identifiers and credentials.
