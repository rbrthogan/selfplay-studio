# Browser assets and dependencies

Studio serves its assets from [the installed package](../src/selfplay/dashboard/static/).
The browser does not need a CDN to load a replay.

The website and README use the cover image from Robert Hogan’s
[Creative invention with AI](https://selfsupervised.substack.com/p/creative-invention-with-ai) for the article preview.

| Asset | Purpose | Source and terms |
| --- | --- | --- |
| Three.js | WebGL primitives for the tabletop | [Three.js](https://github.com/mrdoob/three.js) · [MIT notice](../src/selfplay/dashboard/static/Three-LICENSE.txt) |
| ApexCharts 4.7.0 | Classic dashboard charts | [Version 4.7.0](https://github.com/apexcharts/apexcharts.js/tree/v4.7.0) · [MIT notice](../src/selfplay/dashboard/static/ApexCharts-LICENSE.txt) |
| Archivo | Display type | [SIL Open Font License](../src/selfplay/dashboard/static/fonts/Archivo-LICENSE.txt) |
| Onest | Interface text | [SIL Open Font License](../src/selfplay/dashboard/static/fonts/Onest-LICENSE.txt) |
| IBM Plex Mono | Numeric readouts | [SIL Open Font License](../src/selfplay/dashboard/static/fonts/Plex-LICENSE.txt) |
| ChatGPT sign-in mark | Identifies the optional account connection | [OpenAI sign-in assets](https://developers.openai.com/siwc/website) and [terms](https://openai.com/policies/sign-in-with-chatgpt-terms/) |

The [renderer build](../apps/studio-renderer/build.mjs) generates the Three.js bundle
and copies the pinned classic chart library and license notices. Its
[lockfile](../apps/studio-renderer/package-lock.json) records exact package versions.
The separate [arcade](../apps/playground-web/) has its own JavaScript dependencies.

The [Python package](../pyproject.toml) declares runtime and optional dependencies.
[uv.lock](../uv.lock) records the development environment. The local launcher
downloads Python dependencies on first use.
