"""Package the built wheel and a small set of public files for local use."""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
import hashlib
import re
from email.parser import BytesParser
from pathlib import Path
from runpy import run_path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FOLDER = "Selfplay Studio"
PUBLIC = run_path(str(ROOT / "tools/export_github.py"))
UV = run_path(str(ROOT / "tools/bundle_studio_uv.py"))
EXAMPLES = PUBLIC["EXAMPLES"]
APPLE_TAG = "cp312-cp312-macosx_13_0_arm64"
DESKTOP_BUILDS = {
    "linux_x86_64": ("command", "Linux x86-64 compatible with Ubuntu 24.04", ".abi3.so"),
    "linux_aarch64": ("command", "Linux ARM64 compatible with Ubuntu 24.04", ".abi3.so"),
    "win_amd64": ("cmd", "Windows x64", ".pyd"),
}
NATIVE = {
    "selfplay/search/_puct.abi3.so",
    "selfplay/search/_metal.abi3.so",
    "selfplay/evaluation/_connect4.abi3.so",
}


def check_metadata(wheel: ZipFile, name: str, tag: str) -> None:
    """Check that the launcher has a valid entry point and every wheel member is intact."""
    prefix = f"{name}.dist-info/"
    paths = set(wheel.namelist())
    required = {prefix + part for part in ("METADATA", "WHEEL", "entry_points.txt", "RECORD")}
    if not required <= paths:
        raise ValueError(f"Missing wheel metadata: {sorted(required - paths)}")
    dist = BytesParser().parsebytes(wheel.read(prefix + "METADATA"), headersonly=True)
    if (
        dist["Name"] != "selfplay"
        or dist["Version"] != name.removeprefix("selfplay-")
        or not dist["Metadata-Version"]
    ):
        raise ValueError("Wheel metadata must identify the same Selfplay version as the filename.")
    headers = wheel.read(prefix + "WHEEL").decode().splitlines()
    pure = "true" if tag == "py3-none-any" else "false"
    if f"Tag: {tag}" not in headers or f"Root-Is-Purelib: {pure}" not in headers:
        raise ValueError("The wheel does not match the target platform.")
    scripts = configparser.ConfigParser(interpolation=None)
    scripts.optionxform = str
    try:
        scripts.read_string(wheel.read(prefix + "entry_points.txt").decode())
    except configparser.Error as exc:
        raise ValueError("Malformed wheel entry points.") from exc
    if scripts.get("console_scripts", "selfplay", fallback="") != "selfplay.cli.main:app":
        raise ValueError("Expected the selfplay console entry point.")
    record = prefix + "RECORD"
    for row in csv.reader(wheel.read(record).decode().splitlines()):
        if len(row) != 3 or row[0] not in paths:
            raise ValueError("Unexpected or duplicate entry in wheel RECORD.")
        path, digest, size = row
        paths.remove(path)
        if path == record:
            if digest or size:
                raise ValueError("Wheel RECORD must leave its own hash and size empty.")
            continue
        data = wheel.read(path)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        if digest != "sha256=" + encoded or size != str(len(data)):
            raise ValueError(f"Stale wheel RECORD for {path}.")
    if paths:
        raise ValueError(f"Incomplete wheel RECORD: {sorted(paths)}")


def check_wheel_files(wheel: ZipFile, target: str | None = None) -> None:
    """Check all runtime files against the public sources, even for a standalone build."""
    sources = {
        path.removeprefix("src/"): data
        for path, data in PUBLIC["collect"](ROOT).items()
        if path.startswith("src/selfplay/")
    }
    tag = f"cp312-cp312-{target}" if target else "py3-none-any"
    name = Path(wheel.filename).name.removesuffix(f"-{tag}.whl")
    extensions = set()
    if target:
        suffix = DESKTOP_BUILDS[target][2]
        extensions = {
            "selfplay/search/_puct" + suffix,
            "selfplay/evaluation/_connect4" + suffix,
        }
    metadata = {
        f"{name}.dist-info/{part}"
        for part in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")
    }
    for item in wheel.infolist():
        path = item.filename
        if path in extensions and item.file_size:
            extensions.remove(path)
            continue
        if path in metadata:
            metadata.remove(path)
            continue
        if path not in sources:
            raise ValueError(f"Unexpected wheel file {path}. Rebuild from a clean source export.")
        expected = sources.pop(path)
        if item.file_size != len(expected) or wheel.read(item) != expected:
            raise ValueError(f"Stale wheel file {path}. Rebuild from a clean source export.")
    for path in sources:
        # A portable wheel does not require the extension sources to run.
        if not path.endswith((".c", ".m")):
            raise ValueError(f"Missing wheel file {path}. Rebuild from a clean source export.")
    if extensions:
        raise ValueError("Both native search modules must be present.")
    check_metadata(wheel, name, tag)


def check_apple_build(wheel: Path, apple: Path) -> None:
    """Refuse stale code, mislabeled wheels or silently skipped optional builds."""
    name = wheel.name.removesuffix("-py3-none-any.whl")
    if apple.name != f"{name}-{APPLE_TAG}.whl":
        raise ValueError(f"Expected {name}-{APPLE_TAG}.whl")
    with ZipFile(wheel) as pure, ZipFile(apple) as native:
        shared = set(pure.namelist())
        members = native.namelist()
        if shared & NATIVE or set(members) != shared | NATIVE or len(members) != len(set(members)):
            raise ValueError("Build all three native extensions from the same source tree.")
        metadata = f"{name}.dist-info/WHEEL"
        check_metadata(native, name, APPLE_TAG)
        if any(not native.getinfo(path).file_size for path in NATIVE):
            raise ValueError("Empty Apple native extension.")
        for path in shared - {metadata, f"{name}.dist-info/RECORD"}:
            if pure.read(path) != native.read(path):
                raise ValueError(f"Release wheels differ at {path}")


def apple_selector(pure: str, apple: str, files: dict[str, bytes]) -> str:
    """Select a bundled local file, never a package by its public registry name."""
    return f"""wheel="./{pure}"
python=3.12
if [ "$(/usr/bin/uname -sm 2>/dev/null || true)" = "Darwin arm64" ]; then
    python=cpython-3.12-macos-aarch64-none
    digest={hashlib.sha256(files[pure]).hexdigest()}
    version=$(/usr/bin/sw_vers -productVersion)
    if [ "${{SELFPLAY_NO_NATIVE:-}}" != 1 ] && [ "${{version%%.*}}" -ge 13 ]; then
        echo "Using the Apple silicon build." >&2
        wheel="./{apple}"
        digest={hashlib.sha256(files[apple]).hexdigest()}
    fi
    if ! printf '%s  %s\\n' "$digest" "$wheel" | /usr/bin/shasum -a 256 -c >/dev/null; then
        echo "Studio integrity check failed. Extract a fresh copy of the ZIP." >&2
        exit 1
    fi
fi
"""


def launcher(extension: str, wheel: str, selector: str = "") -> bytes:
    """Adapt source paths while keeping a shared launcher for each platform."""
    path = ROOT / "launch" / f"Studio.{extension}"
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular launcher at {path}")
    text = path.read_text(encoding="utf-8")
    windows = extension == "cmd"
    # A launcher opened inside an archive may be the only extracted file.
    selection = selector or f'wheel="./{wheel}"\n'
    paths = (
        {
            'cd /d "%~dp0.." || exit /b 1': f"""cd /d "%~dp0" || exit /b 1
if not exist ".\\{wheel}" (
  echo Extract the entire ZIP with Extract All, then open Start Studio.cmd in that folder. 1>&2
  if "%~1"=="" pause
  exit /b 1
)""",
            r'".\runs"': r'"%USERPROFILE%\Selfplay Studio\runs"',
            '--from "."': f'--from ".\\{wheel}"',
        }
        if windows
        else {
            "\ncd ..\n": f"""
{selection}if [ ! -f "$wheel" ]; then
    echo "Extract the entire ZIP, then open Start Studio.command in that folder." >&2
    exit 1
fi
""",
            '"./runs"': '"$HOME/Selfplay Studio/runs"',
            '--from "."': '--from "$wheel"',
        }
    )
    if selector and not windows:
        paths["--python 3.12"] = '--python "$python"'
    for source, portable in paths.items():
        if text.count(source) != 1:
            raise ValueError(f"Unexpected launcher layout in {path}")
        text = text.replace(source, portable)
    return (text.replace("\n", "\r\n") if windows else text).encode()


def setup_guide(target: str | None, *, bundled: bool = False) -> bytes:
    """A local, script-free guide. Only list launchers present in this ZIP."""
    text = (ROOT / "launch/Setup.html.in").read_text(encoding="utf-8")
    if bundled:
        text = UV["section"](
            text,
            "<!-- uv:start -->",
            "<!-- uv:end -->",
            "<p>This ZIP includes uv. It sets up Python and PyTorch for you. "
            "This example needs no account or Codex install.</p>\n",
        )
    if target:
        # Both Linux variants use the same command, with different backend guidance.
        os_key = "linux_x86_64" if target == "linux_aarch64" else target
        text = re.sub(
            r'\n +<tr data-os="([^"]+)".*?</tr>',
            lambda row: row[0] if row[1] == os_key else "",
            text,
        )
        text = re.sub(
            r'\n +<p data-check="([^"]+)".*?</p>',
            lambda row: row[0] if target in row[1].split() else "",
            text,
            flags=re.DOTALL,
        )
        if f'<tr data-os="{os_key}"' not in text or " --check-gpu</code>" not in text:
            raise ValueError(f"No setup instructions for {target}.")
        if target.startswith("linux"):
            text = text.replace(f'data-os="{os_key}"', f'data-os="{target}"')
            text = text.replace("Linux terminal", f"{UV['PINS'][target].label} terminal")
        text = text.replace("Mac or Linux", UV["PINS"][target].label)
    # Local file origins can block sibling fonts. Embed the Studio face and its license.
    fonts = ROOT / "src/selfplay/dashboard/static/fonts"
    license_text = (fonts / "Onest-LICENSE.txt").read_text(encoding="utf-8")
    data = base64.b64encode((fonts / "onest.woff2").read_bytes()).decode()
    style = f"""/* {license_text} */
@font-face {{
  font-family: Onest; font-weight: 100 900; src: url(data:font/woff2;base64,{data})
}}"""
    return text.replace("/* Onest */", style).encode()


def portable_guide(name: str) -> bytes:
    guide = (ROOT / "docs" / name).read_text(encoding="utf-8")
    guide = (
        guide.replace("../examples/", "examples/")
        .replace("../src/selfplay/studio/rules.py", "rules.py")
        .replace("](studio.md#", "](Studio.md#")
        .replace("](studio.md)", "](Studio.md)")
    )
    # Retain useful labels where the source tree is not included in the ZIP.
    return re.sub(
        r"\[([^\]]+)\]\((?:research_log\.md|\.\./(?:src|tools)/)[^)]*\)", r"\1", guide
    ).encode()


PLATFORMS = """On a Mac with Apple silicon, open **Start Studio.command**. On Windows x64,
   open **Start Studio.cmd**. On Linux (x86-64 or ARM64 with glibc 2.28+),
   run `sh "Start Studio.command"` in the extracted folder."""


INTRO = f"""# Selfplay Studio

## First run

1. Extract the whole ZIP. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
   and restart your terminal. Studio asks uv to detect your GPU. To choose a CUDA or
   ROCm build before the first download, see [GPU setup](Studio.md#choose-the-pytorch-build).
2. {PLATFORMS}
3. The first launch needs the internet to install Python 3.12 and dependencies, including
   PyTorch, into an isolated environment. The launcher pins the same PyTorch, NumPy and
   QuickJS versions as the Python 3.12 checkout. This may take several minutes. Leave the
   terminal open. Your browser should open [Studio](http://127.0.0.1:8873/).
4. Open Run settings from the device name. Choose **Require a GPU** and
   **Same as training**, then **Test devices** and **Apply settings**.
   The browser remembers these device choices. To check a GPU from a terminal, add
   `--check-gpu` to the [launcher command](Studio.md#choose-the-pytorch-build).
5. Drop **examples/lanterns-offline.md** on the table. Watch the preview and open
   **Results**. Each point is a game you can replay. Use **Visits** to inspect the search.
6. Choose **Train longer** on a completed preview to select a duration. When you
   confirm, Studio trains a fresh model and keeps the preview for comparison.

Runs live in the **Selfplay Studio/runs** folder in your home directory. Stop training
in Studio before closing the terminal. Press Ctrl+C in the terminal to stop the server.
To reconnect, start Studio again. Your working directory and account stay on this computer.

Drop a written design and review any rule questions. Apply your answers to the draft.
Choose **Connect to ChatGPT** and sign in with an eligible plan. Studio includes the
engine builder. You do not need Codex or a separate coding app. **Build and playtest**
approves up to five requests by default, including the design, code, test positions and
local results sent to OpenAI. Plan limits or credits apply. Studio checks the rules
and waits for you to try the game and choose how long to train on this computer.

To use your own agent, choose **New design → Copy prompt**. Paste it into your coding
agent, then bring the reply back with **Paste code → Add to draft**. You can start
with a blank draft or include written rules.
Built-in games and embedded rules run locally without sign-in.
Only open designs you trust. Read [Studio.md](Studio.md) for the API, GPU setup, account
details, game limits, training schedules and accuracy checks.

## Send a file from the terminal

With Studio open on port 8873 and your GPU ready, run this from the extracted folder.
The [client](examples/studio-file.py) prints a watch link and writes the result to
`metrics.json`. For another port, pass the same `--port` option to the launcher and the client.

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```
"""


def package(
    wheel: Path,
    destination: Path,
    apple_wheel: Path | None = None,
    *,
    target: str | None = None,
    uv_wheel: Path | None = None,
) -> Path:
    if target and (target not in DESKTOP_BUILDS or apple_wheel):
        raise ValueError("Select one platform for a native launcher.")
    tag = f"cp312-cp312-{target}" if target else "py3-none-any"
    if not re.fullmatch(rf"selfplay-\d+\.\d+\.\d+-{tag}\.whl", wheel.name):
        raise ValueError(f"Supply the local selfplay release wheel for {tag}.")
    files = {
        "Start here.md": INTRO.encode(),
        "Start Studio.command": launcher("command", wheel.name),
        "Start Studio.cmd": launcher("cmd", wheel.name),
        "Studio.md": re.sub(
            rb"(?m)^python -m pip install \./selfplay-[\d.]+-py3-none-any\.whl$",
            f"python -m pip install ./{wheel.name}".encode(),
            portable_guide("studio.md"),
        ),
        "images/studio-growth.png": (ROOT / "docs/images/studio-growth.png").read_bytes(),
        "studio-performance.md": portable_guide("studio-performance.md"),
        "studio-cuda-rocm.md": portable_guide("studio-cuda-rocm.md"),
        "auto_training.md": portable_guide("auto_training.md"),
        "bushnell.md": portable_guide("bushnell.md"),
        "bushnell_metrics_calculation.md": portable_guide("bushnell_metrics_calculation.md"),
        "examples/studio-file.py": (ROOT / "examples/studio-file.py").read_bytes(),
        wheel.name: wheel.read_bytes(),
    }
    if target:
        extension, platform, _ = DESKTOP_BUILDS[target]
        unused = "command" if extension == "cmd" else "cmd"
        del files[f"Start Studio.{unused}"]
        invoke = (
            'run `sh "Start Studio.command"`'
            if extension == "command"
            else "open **Start Studio.cmd**"
        )
        guide = (
            f"For {platform}, {invoke} in the extracted folder. "
            "This build includes native tree search. For other systems, use the portable ZIP."
        )
        files["Start here.md"] = INTRO.replace(PLATFORMS, guide).encode()
    if apple_wheel:
        check_apple_build(wheel, apple_wheel)
        files[apple_wheel.name] = apple_wheel.read_bytes()
        selector = apple_selector(wheel.name, apple_wheel.name, files)
        files["Start Studio.command"] = launcher("command", wheel.name, selector)
        files["Start here.md"] += (
            b"\nOn Apple silicon with macOS 13 or later the launcher selects a native build. "
            b"It checks the wheel against its bundled SHA-256 digest. To use the portable "
            b'build instead, run `SELFPLAY_NO_NATIVE=1 sh "Start Studio.command"`. '
            b"Both support local GPU training through PyTorch.\n"
        )
    with ZipFile(wheel) as source:
        check_wheel_files(source, target)
        files["rules.py"] = source.read("selfplay/studio/rules.py")
        for name in EXAMPLES:
            files[f"examples/{name}.md"] = source.read(f"selfplay/studio/examples/{name}.md")
    suffix = f"-{target}" if target else ""
    platform = target
    if uv_wheel is not None:
        platform = UV["include"](files, uv_wheel, target, apple_wheel is not None)
        suffix = f"-{platform}-{'native' if target or apple_wheel else 'portable'}-with-uv"
    files["Start here.html"] = setup_guide(platform, bundled=uv_wheel is not None)
    files["SHA256SUMS.txt"] = "".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}\n" for name, content in files.items()
    ).encode()
    destination.mkdir(parents=True, exist_ok=True)
    stem = wheel.name.removesuffix(f"-{tag}.whl")
    release = destination / f"{stem}{suffix}-studio.zip"
    with ZipFile(release, "w") as archive:
        for name, content in files.items():
            entry = ZipInfo(f"{FOLDER}/{name}")
            entry.create_system = 3
            executable = name.endswith(".command") or name in {"runtime/uv", "runtime/uv.exe"}
            entry.external_attr = (0o100755 if executable else 0o100644) << 16
            archive.writestr(entry, content, compress_type=ZIP_DEFLATED)
    return release


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("--apple-wheel", type=Path, help=f"Include the optional {APPLE_TAG} build.")
    cli.add_argument("--target", choices=DESKTOP_BUILDS, help="Bundle a single native wheel.")
    cli.add_argument(
        "--uv-wheel",
        type=Path,
        help=f"Include a verified PyPI uv {UV['VERSION']} wheel's launcher.",
    )
    cli.add_argument("--out", type=Path, default=ROOT / "dist")
    options = cli.parse_args()
    print(
        package(
            options.wheel,
            options.out,
            options.apple_wheel,
            target=options.target,
            uv_wheel=options.uv_wheel,
        )
    )
