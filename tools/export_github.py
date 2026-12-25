"""Create a reviewable source tree and ZIP without exporting the working Git history.

Run with --list to inspect the selection. Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import stat
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
# Selection deliberately does not depend on the index, checkout history or .gitignore.
# Only packaged examples are mirrored. Another Markdown file can be a private design.
EXAMPLES = (
    "cairns-offline",
    "canopy",
    "cinder-run-offline",
    "gobblet",
    "chess",
    "relay-offline",
    "four-in-a-row",
    "go9x9",
    "lanterns",
    "lanterns-offline",
    "orrery",
    "orrery-offline",
    "orrery-ii",
    "orrery-ii-offline",
    "rules-review",
)
INCLUDE = (
    ".gitattributes",
    ".gitignore",
    ".github/workflows/ci.yml",
    "README.md",
    "CONTRIBUTING.md",
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
    "uv.lock",
    "launch/Setup.html.in",
    "launch/Studio.command",
    "launch/Studio.cmd",
    "selfplay-research-plan.md",
    "apps/playground-api/README.md",
    "apps/playground-web/index.html",
    "apps/playground-web/package.json",
    "apps/playground-web/package-lock.json",
    "apps/playground-web/tsconfig.json",
    "apps/playground-web/vite.config.ts",
    "apps/playground-web/src/*.ts",
    "apps/playground-web/src/*.css",
    "apps/playground-web/src/*.svg",
    "apps/studio-renderer/package.json",
    "apps/studio-renderer/package-lock.json",
    "apps/studio-renderer/build.mjs",
    "apps/studio-renderer/studio.test.mjs",
    "apps/studio-renderer/renderer-base.js",
    "configs/**/*.toml",
    "docs/.nojekyll",
    "docs/index.html",
    "docs/site.css",
    "docs/site.js",
    "docs/studio.svg",
    "docs/film.md",
    "docs/film.en.vtt",
    "docs/poster.jpg",
    "docs/selfplay-studio.mp4",
    "docs/fonts/archivo.woff2",
    "docs/fonts/Archivo-LICENSE.txt",
    "docs/fonts/onest.woff2",
    "docs/fonts/Onest-LICENSE.txt",
    "docs/auto_training.md",
    "docs/bushnell.md",
    "docs/bushnell_metrics_calculation.md",
    "docs/design.md",
    "docs/extending.md",
    "docs/games/*.md",
    "docs/gcp_remote_training.md",
    "docs/images/creative-invention.jpg",
    "docs/images/studio-search.png",
    "docs/images/studio-change.png",
    "docs/images/studio-growth.png",
    "docs/muzero_considerations.md",
    "docs/performance_log.md",
    "docs/research.md",
    "docs/research_log.md",
    # Local handoffs contain private paths, run IDs and recovery notes.
    "docs/README.md",
    "docs/studio.md",
    "docs/studio-cuda-rocm.md",
    "docs/studio-performance.md",
    "docs/third-party.md",
    "examples/README.md",
    "examples/studio-file.py",
    *(f"examples/{name}.md" for name in EXAMPLES),
    "src/selfplay/**/*.py",
    "src/selfplay/search/_puct.c",
    "src/selfplay/search/_metal.m",
    "src/selfplay/evaluation/_connect4.c",
    "src/selfplay/dashboard/static/*.html",
    "src/selfplay/dashboard/static/*.css",
    "src/selfplay/dashboard/static/*.js",
    "src/selfplay/dashboard/static/*.svg",
    "src/selfplay/dashboard/static/*-LICENSE.txt",
    "src/selfplay/dashboard/static/fonts/*-LICENSE.txt",
    "src/selfplay/dashboard/static/fonts/*.woff2",
    "src/selfplay/dashboard/static/replay/*.js",
    "src/selfplay/dashboard/static/studio-example.json",
    "src/selfplay/studio/classic-games.json",
    "src/selfplay/studio/go9x9-preview.json",
    "src/selfplay/studio/human-games.json",
    "src/selfplay/studio/strength-baseline.json",
    *(f"src/selfplay/studio/examples/{name}.md" for name in EXAMPLES),
    "tests/test_*.py",
    "tests/studio-*.test.mjs",
    "tools/analyze_sweeps.py",
    "tools/backfill_games_index.py",
    "tools/benchmark_*.py",
    "tools/bundle_studio_*.py",
    "tools/evaluate_curriculum_benchmark_retrospective.py",
    "tools/export_github.py",
    "tools/climb_cinder_run.py",
    "tools/verify_policy.py",
    "tools/plot_bushnell_*.py",
    "tools/plot_curriculum_benchmark_bot_progress.py",
    "tools/plot_hour_benchmark_compare.py",
    "tools/plot_sweep_*.py",
    "tools/run_connect4_hour_benchmark.py",
    "tools/run_curriculum_benchmark.py",
    "tools/show_curriculum_benchmark_status.py",
)
PRIVATE = (
    re.compile(rb"/(?:Users|home)/[\w.-]+/|\\Users\\[\w.-]+\\"),
    re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    re.compile(rb"sk-[\w-]{30,}"),
    re.compile(rb"(?:ghp_|github_pat_)\w{30,}"),
)
OPTIONAL = ("LICENSE", "LICENSE.md", "LICENSE.txt")


def collect(root: Path) -> dict[str, bytes]:
    """Collect public files in a stable order and catch common accidental disclosures."""
    root = root.resolve()
    files = {}
    for pattern in (*INCLUDE, *OPTIONAL):
        matches = sorted(root.glob(pattern))
        if not matches:
            if pattern in OPTIONAL:
                continue
            raise ValueError(f"No source files match {pattern}")
        for path in matches:
            name = path.relative_to(root).as_posix()
            if "*" in pattern and any(part.startswith(".") for part in name.split("/")):
                continue
            if path.is_symlink() or path.resolve() != path or not path.is_file():
                raise ValueError(f"Expected a regular source file inside the project at {name}")
            content = path.read_bytes()
            if any(rule.search(content) for rule in PRIVATE):
                raise ValueError(f"Review possible local path or credential in {name}")
            files[name] = content
    for name in EXAMPLES:
        if files[f"examples/{name}.md"] != files[f"src/selfplay/studio/examples/{name}.md"]:
            raise ValueError(f"The two copies of {name}.md differ")
    return dict(sorted(files.items()))


def archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as bundle:
        for name in sorted(files):
            entry = ZipInfo(f"selfplay/{name}", date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".command") else 0o100644) << 16
            bundle.writestr(entry, files[name], compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def export(root: Path, destination: Path) -> tuple[Path, Path]:
    files = collect(root)
    content = archive(files)
    digest = hashlib.sha256(content).hexdigest()[:12]
    folder = destination / f"selfplay-{digest}"
    package = folder.with_suffix(".zip")
    if folder.exists() or folder.is_symlink():
        # Never merge into a copy someone might have edited or turned into a repo.
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Choose a fresh output directory with --out. Found {folder}")
        for path in folder.rglob("*"):
            if path.is_symlink() or (
                not path.is_dir() and path.relative_to(folder).as_posix() not in files
            ):
                raise ValueError(f"Unexpected file in {folder}. Choose a fresh --out directory.")
        for name, data in files.items():
            copy = folder / name
            if (
                not copy.is_file()
                or copy.read_bytes() != data
                or (
                    os.name == "posix"
                    and name.endswith(".command")
                    and not copy.stat().st_mode & stat.S_IXUSR
                )
            ):
                raise ValueError(f"Local changes to {copy}. Choose a fresh --out directory.")
    else:
        folder.mkdir(parents=True)
        for name, data in files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if name.endswith(".command"):
                target.chmod(0o755)
    if package.exists() or package.is_symlink():
        if package.is_symlink() or package.read_bytes() != content:
            raise ValueError(f"Modified archive at {package}. Choose a fresh --out directory.")
    else:
        package.write_bytes(content)
    return folder, package


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "dist" / "github")
    cli.add_argument("--list", action="store_true", help="Print selected paths without writing.")
    args = cli.parse_args()
    if args.list:
        print("\n".join(collect(ROOT)))
    else:
        tree, filename = export(ROOT, args.out)
        print(f"Review the source in {tree}")
        print(f"Matching archive {filename}")
