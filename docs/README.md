# Documentation

New to Selfplay Studio? Start with the [main README](../README.md) or watch the [76-second film](https://rbrthogan.github.io/selfplay-studio/) ([transcript](film.md)).

## Using Selfplay Studio

- **[Studio Guide](studio.md)** — The complete user manual:
  - [Install & GPU setup (Apple Silicon, CUDA, ROCm)](studio.md#install-on-a-computer-with-a-gpu)
  - [Walkthrough: from Markdown file to replay](studio.md#from-file-to-replay)
  - [Writing your own games, pieces, and ring boards](studio.md#design-formats-and-account-use)
  - [Which kinds of games fit](studio.md#which-games-fit)
  - [Comparing runs and classic games](studio.md#compare-games)
  - [Training plans and what they measure](studio.md#what-the-plans-measure)
  - [Local HTTP API & CLI automation](studio.md#http-api)
- **[Example Games](../examples/README.md)** — Ready-to-run offline games, built-in classics, and plain-English drafts.

## Metrics & Benchmarks

- **[How Studio Calculates the Bushnell Index](bushnell_metrics_calculation.md)** — Plain-English explanation plus exact formulas for decision volume, tension, effective game length, and Go 9×9 XL normalization.
- **[Measuring Studio (Benchmarks & Orrery Playtests)](studio-performance.md)** — Throughput benchmarks, playing-strength checks, Apple Silicon GPU notes, and the full Orrery vs. Orrery II experiments.
- **[NVIDIA CUDA & AMD ROCm Benchmarks](studio-cuda-rocm.md)** — Scripts and methodology for testing search overlap and pinned replay uploads on CUDA/ROCm GPUs.

## Architecture, Research & Game Archive

- **[Architecture](design.md)** — How Markdown rules, QuickJS, MCTS, PyTorch training, and the browser UI fit together.
- **[Research CLI & Arcade](research.md)** — Training from TOML configs, running `train-auto`, launching the classic dashboard, and playing saved models in the standalone arcade.
- **[Auto-Curriculum Training](auto_training.md)** — How staged growth (`Nano` → `XLarge`), plateau checks, and checkpoint resumption work.
- **[Adding a Built-in Python Game](extending.md)** — Implementing the `Game` interface when you want a native Python engine instead of Markdown/JS.
- **[Game Design Archive](games/README.md)** — Rules and notes for **Gyre** (and Variants 1–4 from *Creative invention with AI*) plus Brace, Ecliptic, Moraine, Shadow-Point, Vector 5, and Chess.
- **[GCP Remote Training](gcp_remote_training.md)** — Running job-shaped training sessions on temporary Google Cloud GPU VMs.

## Background Notes & Logs

- **[Research Log](research_log.md)** — Dated experiment observations, curriculum ablations, and lessons learned.
- **[Research Plan](../selfplay-research-plan.md)** — Forward-looking research roadmap.
- **[Original Bushnell Brief](bushnell.md)** — Historical design brief and addendum (for current formulas, use [bushnell_metrics_calculation.md](bushnell_metrics_calculation.md)).
- **[Performance Log](performance_log.md)** — Early pipeline optimization pass log.
- **[AlphaZero vs. MuZero](muzero_considerations.md)** — Why this codebase starts with AlphaZero.
- **[Third-Party Assets & Licenses](third-party.md)** — Bundled browser libraries, fonts, and notices.
- **[Contributing](../CONTRIBUTING.md)** — Local dev setup, tests, browser checks, native extensions, and building release ZIPs.

*(This folder also contains the static files for the [project website](https://rbrthogan.github.io/selfplay-studio/): `index.html`, `site.css`, `site.js`, the launch film, and bundled fonts.)*
