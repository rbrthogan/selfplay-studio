"""Add an optional, platform-specific uv executable to an otherwise ordinary Studio ZIP.

Packaging is offline. Supply an original PyPI wheel. Never install it, invoke its contents,
or fall back to another copy of uv. Review all four pins together when updating the version.
"""

from __future__ import annotations

import hashlib
import io
import json
from email.parser import BytesParser
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

VERSION = "0.13.15"


class Platform(NamedTuple):
    label: str
    system: str
    tag: str
    sha256: str

    @property
    def filename(self):
        return f"uv-{VERSION}-py3-none-{self.tag}.whl"


# https://pypi.org/pypi/uv/0.13.15/json
PINS = {
    "macos_arm64": Platform(
        "Mac with Apple silicon",
        "Darwin arm64",
        "macosx_11_0_arm64",
        "ad07db18d9b73584fdd080232756121175c8444f09a1c2198c5652f5ff28a796",
    ),
    "win_amd64": Platform(
        "Windows x64",
        "Windows AMD64",
        "win_amd64",
        "6183584b554ee33119f58fde4fb7b30bbabc31515a8b4f6bcc7933dc9810c97b",
    ),
    "linux_x86_64": Platform(
        "Linux x86-64",
        "Linux x86_64",
        "manylinux2014_x86_64.manylinux_2_17_x86_64",
        "58264a947daa2a6da71cd7d63542c0cb3369e70aec905fa13d936d7c67c93b28",
    ),
    "linux_aarch64": Platform(
        "Linux ARM64",
        "Linux aarch64",
        "manylinux_2_28_aarch64",
        "7f8d136d62775710dbcf4b00b784ffbee59151d6f6a68e5dc832505290fb4086",
    ),
}


def verified_files(path: Path, pin: Platform, binary: str) -> dict[str, bytes]:
    if path.name != pin.filename or path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local uv wheel named {pin.filename}.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin.sha256:
        raise ValueError("The uv wheel failed its pinned SHA-256 check.")
    prefix = f"uv-{VERSION}.dist-info/"
    with ZipFile(io.BytesIO(data)) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate uv wheel entry.")
        meta = BytesParser().parsebytes(archive.read(prefix + "METADATA"), headersonly=True)
        headers = BytesParser().parsebytes(archive.read(prefix + "WHEEL"), headersonly=True)
        tags = headers.get_all("Tag", [])
        licenses = {"LICENSE-MIT", "LICENSE-APACHE"}
        if (
            meta["Name"] != "uv"
            or meta["Version"] != VERSION
            or meta["License-Expression"] != "MIT OR Apache-2.0"
            or set(meta.get_all("License-File", [])) != licenses
            or headers["Root-Is-Purelib"] != "false"
            or (
                tags != [f"py3-none-{pin.tag}"]
                and set(tags) != {f"py3-none-{tag}" for tag in pin.tag.split(".")}
            )
        ):
            raise ValueError("Unexpected uv release, platform or licensing metadata.")
        # Read only fixed, named contents. No installer, uvx or arbitrary wheel paths.
        contents = {
            binary: archive.read(f"uv-{VERSION}.data/scripts/{binary}"),
            "LICENSE-MIT": archive.read(prefix + "licenses/LICENSE-MIT"),
            "LICENSE-APACHE": archive.read(prefix + "licenses/LICENSE-APACHE"),
            "uv.cyclonedx.json": archive.read(prefix + "sboms/uv.cyclonedx.json"),
        }
        if (
            not all(contents.values())
            or json.loads(contents["uv.cyclonedx.json"]).get("bomFormat") != "CycloneDX"
        ):
            raise ValueError("Missing executable, license or component information in uv wheel.")
    contents["Source.txt"] = (
        f"uv {VERSION} from https://pypi.org/project/uv/{VERSION}/#files\n"
        f"{pin.filename}\nSHA-256 {pin.sha256}\n"
        "Unmodified uv executable. See LICENSE-MIT, LICENSE-APACHE and uv.cyclonedx.json.\n"
    ).encode()
    return {f"runtime/{name}": value for name, value in contents.items()}


def section(text: str, start: str, stop: str, replacement: str) -> str:
    """Catch obsolete replacement markers in the release templates."""
    if text.count(start) != 1 or text.count(stop) != 1 or text.index(start) >= text.index(stop):
        raise ValueError(f"Unexpected launcher or setup layout near {start!r}.")
    return text[: text.index(start)] + replacement + text[text.index(stop) :]


def portable_launcher(contents: bytes, pin: Platform, digest: str) -> bytes:
    text = contents.decode().replace("\r\n", "\n")
    if pin.tag == "win_amd64":
        text = section(text, "for %%U in ", 'cd /d "%~dp0"', "")
        check = rf"""set "UV_EXE=.\runtime\uv.exe"
set "UV_SHA256={digest}"
if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /I not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
  echo This ZIP requires Windows x64. Choose the Studio release for your computer. 1>&2
  if "%~1"=="" pause
  exit /b 1
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile ^
  -NonInteractive -Command ^
  "if ((Get-FileHash -LiteralPath $env:UV_EXE).Hash -ne $env:UV_SHA256) {{ exit 1 }}" || (
  echo Could not verify uv. Extract the entire ZIP from a trusted copy. 1>&2
  if "%~1"=="" pause
  exit /b 1
)
"""
        text = section(text, "if not defined UV_EXE (", "if not defined UV_TORCH_BACKEND", check)
        return text.replace("\n", "\r\n").encode()

    text = section(text, "# Finder can ", 'case "$0" in ', "")
    verifier = "/usr/bin/shasum -a 256" if pin.system.startswith("Darwin") else "/usr/bin/sha256sum"
    check = f'''uv_bin=./runtime/uv
if [ "$(/usr/bin/uname -sm)" != "{pin.system}" ]; then
    echo "This ZIP needs {pin.label}. Choose the Studio release for your computer." >&2
    exit 1
fi
digest={digest}
if [ -f "$uv_bin" ] && [ ! -x "$uv_bin" ]; then
    echo "Use unzip to preserve permissions for runtime/uv, or use the standard ZIP." >&2
    exit 1
fi
if [ ! -f "$uv_bin" ] || ! printf '%s  %s\\n' "$digest" "$uv_bin" | {verifier} -c >/dev/null; then
    echo "Could not verify uv. Extract the entire ZIP from a trusted copy." >&2
    exit 1
fi
'''
    return section(text, 'if [ -z "$uv_bin" ]', 'echo "Preparing Selfplay Studio.', check).encode()


def include(files: dict[str, bytes], path: Path, target: str | None, apple: bool) -> str:
    platform = next((name for name, pin in PINS.items() if pin.filename == path.name), "")
    if not platform or (target and target != platform) or (apple and platform != "macos_arm64"):
        raise ValueError(f"Choose the official uv {VERSION} wheel matching this Studio platform.")
    pin = PINS[platform]
    win = platform == "win_amd64"
    binary = "uv.exe" if win else "uv"
    files.update(verified_files(path, pin, binary))
    digest = hashlib.sha256(files[f"runtime/{binary}"]).hexdigest()
    files.pop("Start Studio.command" if win else "Start Studio.cmd", None)
    launcher = "Start Studio.cmd" if win else "Start Studio.command"
    files[launcher] = portable_launcher(files[launcher], pin, digest)

    action = (
        'run `sh "Start Studio.command"`'
        if platform.startswith("linux")
        else f"open **{launcher}**"
    )
    folder = r".\runtime\uv.exe" if win else "./runtime/uv"
    intro = f"""1. Extract the whole ZIP. This edition for **{pin.label}** includes uv {VERSION}
   in `runtime`. You can start without installing uv, Python or Codex separately.
   To select a CUDA or ROCm build in advance, see [GPU setup](Studio.md#choose-the-pytorch-build).
2. In the extracted folder, {action}. Keep the `runtime` folder in place.
"""
    files["Start here.md"] = section(
        files["Start here.md"].decode(),
        "1. Extract the whole ZIP.",
        "3. The first launch",
        intro,
    ).encode()
    # The bundled executable is local to this ZIP. Keep source checkout examples intact.
    for name in ("Start here.md", "Studio.md"):
        files[name] = (
            files[name]
            .replace(b"uv run --no-project", f"{folder} run --no-project".encode())
            .replace(b"uv venv --seed", f"{folder} venv --seed".encode())
        )
    return platform
