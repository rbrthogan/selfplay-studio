from __future__ import annotations

import base64
import hashlib
import importlib.util
import os
import posixpath
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest
import toml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("export_github", ROOT / "tools/export_github.py")
assert SPEC is not None and SPEC.loader is not None
github = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(github)


def test_distribution_and_runtime_versions_match():
    from selfplay import __version__

    assert __version__ == toml.load(ROOT / "pyproject.toml")["project"]["version"]


def test_source_launcher_refreshes_packaged_files_and_native_build_options():
    keys = toml.load(ROOT / "pyproject.toml")["tool"]["uv"]["cache-keys"]
    watched = {
        path.relative_to(ROOT).as_posix()
        for key in keys
        if "file" in key
        for path in ROOT.glob(key["file"])
    }
    packaged = {name for name in github.collect(ROOT) if name.startswith("src/selfplay/")}
    assert packaged | {"pyproject.toml", "setup.py", "MANIFEST.in", "README.md"} <= watched
    assert {"SELFPLAY_NO_NATIVE", "SELFPLAY_NO_METAL"} <= {key.get("env") for key in keys}


def test_source_archive_is_reproducible_and_matches_review_folder(tmp_path):
    tree, archive = github.export(ROOT, tmp_path)
    files = github.collect(ROOT)
    assert "src/selfplay/dashboard/static/ApexCharts-LICENSE.txt" in files
    assert "src/selfplay/dashboard/static/studio-example.json" in files
    assert "src/selfplay/studio/classic-games.json" in files
    assert "apps/studio-renderer/build.mjs" in files
    assert ".github/workflows/ci.yml" in files
    assert "uv.lock" in files
    assert "setup.py" in files and "src/selfplay/search/_puct.c" in files
    assert "src/selfplay/evaluation/_connect4.c" in files
    assert "src/selfplay/search/_metal.m" in files and "MANIFEST.in" in files
    assert "src/selfplay/dashboard/static/studio-rules.js" in files
    assert "examples/rules-review.md" in files
    assert "src/selfplay/dashboard/static/studio-rings.js" in files
    assert "docs/images/studio-growth.png" in files
    assert "docs/images/studio-change.png" in files
    assert "docs/images/creative-invention.jpg" in files
    assert "src/selfplay/studio/selection.py" in files
    assert "tools/benchmark_learner.py" in files
    assert "tools/verify_policy.py" in files
    assert "tools/climb_cinder_run.py" in files
    assert "examples/cinder-run-offline.md" in files
    assert {"docs/.nojekyll", "docs/index.html", "docs/selfplay-studio.mp4"} <= files.keys()
    assert "src/selfplay/dashboard/static/studio-growth.js" in files
    assert "src/selfplay/dashboard/static/studio-growth.css" in files
    assert "src/selfplay/dashboard/static/studio-compare.js" in files
    assert "src/selfplay/dashboard/static/studio-rule-replay.js" in files
    assert "src/selfplay/dashboard/static/studio-pair-board.js" in files
    assert "tools/benchmark_cuda_overlap.py" in files
    assert "docs/studio-cuda-rocm.md" in files
    for name in ("orrery", "orrery-offline", "orrery-ii", "orrery-ii-offline"):
        assert files[f"examples/{name}.md"] == files[f"src/selfplay/studio/examples/{name}.md"]
    assert "launch/Studio.cmd" in files and "launch/Studio.command" in files
    assert "launch/Setup.html.in" in files
    assert "tools/export_github.py" in files
    assert "tools/bundle_studio_release.py" in files
    assert "tools/bundle_studio_uv.py" in files
    assert any(name.endswith(".test.mjs") for name in files)
    assert not any(name.endswith((".so", ".pyd")) for name in files)
    assert not any(
        name.startswith((".git/", ".claude/", ".selfplay-gcp/", "output/", "apps/output/", "runs/"))
        or "node_modules" in name
        for name in files
    )
    with ZipFile(archive) as source:
        assert source.namelist() == [f"selfplay/{name}" for name in files]
        assert source.getinfo("selfplay/launch/Studio.command").external_attr >> 16 == 0o100755
        if os.name == "posix":
            assert os.access(tree / "launch/Studio.command", os.X_OK)
        for name, data in files.items():
            assert source.read(f"selfplay/{name}") == (tree / name).read_bytes() == data
    assert github.export(ROOT, tmp_path) == (tree, archive)
    # A clean checkout, without any Git metadata, can build an identical archive.
    _, again = github.export(tree, tmp_path / "again")
    assert again.read_bytes() == archive.read_bytes()
    (tree / "README.md").write_text("Local notes", encoding="utf-8")
    with pytest.raises(ValueError, match="Local changes"):
        github.export(ROOT, tmp_path)
    assert (tree / "README.md").read_text(encoding="utf-8") == "Local notes"


@pytest.mark.skipif(os.name != "posix", reason="POSIX launcher permissions")
def test_source_export_preserves_local_launcher_permission_change(tmp_path):
    tree, archive = github.export(ROOT, tmp_path)
    launcher = tree / "launch/Studio.command"
    original = archive.read_bytes()
    launcher.chmod(0o644)
    with pytest.raises(ValueError, match=r"Local changes to .*Studio\.command"):
        github.export(ROOT, tmp_path)
    assert not os.access(launcher, os.X_OK)
    assert archive.read_bytes() == original


def test_source_export_excludes_personal_files_and_checks_included_code(tmp_path):
    tree, _ = github.export(ROOT, tmp_path)
    expected = github.collect(tree)
    for name in (
        ".env",
        ".selfplay-gcp/org/jobs/cloud.json",
        ".claude/worktrees/work",
        "runs/.studio/queued/status.json",
        "examples/personal.md",
        "docs/studio-handoff-2026-12-13.md",
        "docs/studio-private.md",
        "src/selfplay/dashboard/static/.local-comparisons/private.html",
        "docs/private.mp4",
        "tools/private.py",
        "src/selfplay/search/_puct.abi3.so",
        "src/selfplay/evaluation/_connect4.abi3.so",
        "apps/studio-renderer/node_modules/vendor/lib.js",
        "src/selfplay/studio/connections.json",
        "src/selfplay/studio/examples/private-draft.md",
        "src/selfplay/dashboard/static/local-board.json",
        "src/selfplay/dashboard/static/local-test.log",
        "src/selfplay/dashboard/static/.draft.js",
        "output/benchmarks/training.log",
    ):
        file = tree / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("Personal data", encoding="utf-8")
    assert github.collect(tree) == expected
    selection = toml.load(tree / "pyproject.toml")["tool"]["setuptools"]["package-data"]
    wheel_data = {
        file.relative_to(tree).as_posix()
        for package, patterns in selection.items()
        for pattern in patterns
        for file in (tree / "src" / package.replace(".", "/")).glob(pattern)
        if file.is_file() and not file.name.startswith(".")
    }
    assert wheel_data == {
        name
        for name in expected
        if name.startswith(("src/selfplay/studio/", "src/selfplay/dashboard/"))
        and not name.endswith(".py")
    }
    for private in ("/" + "Users/" + "owner/work", "sk-" + "x" * 36):
        (tree / "README.md").write_text(private, encoding="utf-8")
        with pytest.raises(ValueError, match=r"README\.md") as error:
            github.collect(tree)
        assert private not in str(error.value)


def test_public_links_have_destinations_in_source_copy():
    files = github.collect(ROOT)
    for name, content in files.items():
        if not name.endswith(".md"):
            continue
        for url in re.findall(r"\]\(([^)]+)\)", content.decode()):
            if url.startswith(("#", "https:", "http:")):
                continue
            path = posixpath.normpath(posixpath.join(posixpath.dirname(name), url.split("#")[0]))
            assert path in files or any(f.startswith(path + "/") for f in files), (name, url)


def fixture_wheel(archive, tag="py3-none-any", *, edit=None):
    """Complete these small wheel fixtures with independently calculated RECORD entries."""
    info = "selfplay-0.2.0.dist-info/"
    pure = "true" if tag == "py3-none-any" else "false"
    data = {
        "METADATA": b"Metadata-Version: 2.4\nName: selfplay\nVersion: 0.2.0\n\n",
        "WHEEL": f"Wheel-Version: 1.0\nRoot-Is-Purelib: {pure}\nTag: {tag}\n".encode(),
        "entry_points.txt": b"[console_scripts]\nselfplay = selfplay.cli.main:app\n",
        "top_level.txt": b"selfplay\n",
    }
    for key, body in data.items():
        value = (edit or {}).get(key, body)
        if value is not None:
            archive.writestr(info + key, value)
    rows = []
    for path in archive.namelist():
        body = archive.read(path)
        sha = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b"=").decode()
        rows.append(f"{path},sha256={sha},{len(body)}")
    rows.append(info + "RECORD,,")
    blob = (edit or {}).get("RECORD", "\n".join(rows).encode())
    if blob is not None:
        archive.writestr(info + "RECORD", blob)


@pytest.fixture
def bundle(monkeypatch):
    spec = importlib.util.spec_from_file_location("bundle", ROOT / "tools/bundle_studio_release.py")
    assert spec and spec.loader
    bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundle)
    # Exercise the release checks with the same small source tree as the fixture wheels.
    public = {"src/selfplay/studio/rules.py": b""}
    public.update({f"src/selfplay/studio/examples/{name}.md": b"" for name in bundle.EXAMPLES})
    monkeypatch.setitem(bundle.PUBLIC, "collect", lambda _: public)
    return bundle


@pytest.mark.parametrize(
    ("path", "data", "error"),
    [
        ("selfplay/dashboard/static/studio-openings.js", None, "Missing"),
        ("selfplay/studio/openings.py", b"v1", "Stale"),
        ("local_notes.py", b"v2", "Unexpected"),
        ("selfplay-0.2.0.dist-info/notes.md", b"v2", "Unexpected"),
    ],
)
def test_release_requires_current_runtime(bundle, tmp_path, path, data, error):
    public = bundle.PUBLIC["collect"](ROOT)
    public["src/selfplay/studio/openings.py"] = b"v2"
    public["src/selfplay/dashboard/static/studio-openings.js"] = b"v2"
    wheel = tmp_path / "selfplay-0.2.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for name, body in public.items():
            if name != f"src/{path}":
                archive.writestr(name.removeprefix("src/"), body)
        if data is not None:
            archive.writestr(path, data)
    with ZipFile(wheel) as source, pytest.raises(ValueError, match=f"{error} wheel file"):
        bundle.check_wheel_files(source)


def check_gpu_guide(page, target=None):
    """A local browser can display raw Markdown without resolving heading anchors."""
    assert re.search(r"<details>\s*<summary>GPU setup", page)
    assert "Studio.md#choose-the-pytorch-build" not in page
    assert ('sh "Start Studio.command" --check-gpu' in page) == (target != "win_amd64")
    assert (r'&amp; ".\Start Studio.cmd" --check-gpu' in page) == (target in (None, "win_amd64"))
    assert ("$env:UV_TORCH_BACKEND" in page) == (target in (None, "win_amd64"))
    assert ("export UV_TORCH_BACKEND" in page) == (target in (None, "linux_x86_64"))
    assert ("Apple GPU" in page) == (target in (None, "macos_arm64"))
    assert ("Studio-GPU-cu128" in page) == (target in (None, "win_amd64", "linux_x86_64"))


def test_portable_launchers_and_guides_match_source(bundle, tmp_path):
    wheel = tmp_path / "selfplay-0.2.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("selfplay/studio/rules.py", "")
        for name in bundle.EXAMPLES:
            archive.writestr(f"selfplay/studio/examples/{name}.md", "")
        fixture_wheel(archive)
    with ZipFile(bundle.package(wheel, tmp_path)) as archive:
        page = archive.read("Selfplay Studio/Start here.html").decode()
        intro = archive.read("Selfplay Studio/Start here.md").decode()
        assert "examples/orrery-offline.md" in intro
        assert "default-src 'none'" in page and "<script" not in page
        assert "font/woff2;base64" in page and "SIL OPEN FONT LICENSE" in page
        assert page.count("<tr data-os=") == 3
        check_gpu_guide(page)
        for name in ("orrery-offline.md", "orrery-ii-offline.md"):
            assert name in page and f"Selfplay Studio/examples/{name}" in archive.namelist()
        for url in re.findall(r'href="([^"]+)"', page):
            if not url.startswith(("#", "https:", "http:")):
                assert f"Selfplay Studio/{url.split('#')[0]}" in archive.namelist()
        for ext in ("command", "cmd"):
            source = (ROOT / "launch" / f"Studio.{ext}").read_text()
            name = f"Selfplay Studio/Start Studio.{ext}"
            portable = archive.read(name).decode()
            for text in (source, portable):
                assert "UV_TORCH_BACKEND" in text and "--torch-backend" in text
                assert "--python 3.12" in text
                assert re.findall(r'--with "([^"]+)"', text) == [
                    "torch==2.10.0",
                    "numpy==2.4.3",
                    "quickjs-ng==0.18.0.2",
                ]
            assert '--from "."' in source and "Selfplay Studio" not in source.split("--root")[-1]
            assert wheel.name in portable and "Selfplay Studio" in portable.split("--root")[-1]
        for filename in archive.namelist():
            if not filename.endswith(".md"):
                continue
            guide = archive.read(filename).decode()
            assert "research_log.md" not in guide
            for url in re.findall(r"\]\(([^)]+)\)", guide):
                if not url.startswith(("#", "https:", "http:")):
                    assert f"Selfplay Studio/{url.split('#')[0]}" in archive.namelist()
    with ZipFile(wheel, "a") as stale:
        stale.writestr("selfplay/studio/examples/private-draft.md", "private")
    with pytest.raises(ValueError, match="Unexpected wheel file"):
        bundle.package(wheel, tmp_path)


@pytest.mark.parametrize(
    ("target", "suffix", "command", "platform"),
    [
        ("linux_x86_64", ".abi3.so", "command", "Linux x86-64"),
        ("linux_aarch64", ".abi3.so", "command", "Linux ARM64"),
        ("win_amd64", ".pyd", "cmd", "Windows x64"),
    ],
)
def test_native_standalone_launcher(
    bundle, tmp_path, monkeypatch, target, suffix, command, platform
):
    tag = f"cp312-cp312-{target}"
    wheel = tmp_path / f"selfplay-0.2.0-{tag}.whl"
    parts = {
        path.removeprefix("src/"): data for path, data in bundle.PUBLIC["collect"](ROOT).items()
    }
    expected_tag = tag
    parts["selfplay/evaluation/_connect4" + suffix] = b"fixture"

    def package():
        with ZipFile(wheel, "w") as archive:
            for name, body in parts.items():
                archive.writestr(name, body)
            fixture_wheel(archive, expected_tag)
        return bundle.package(wheel, tmp_path, target=target)

    with pytest.raises(ValueError, match="native search"):
        package()
    parts["selfplay/search/_puct" + suffix] = b"fixture"
    result = package()
    assert result.name == f"selfplay-0.2.0-{target}-studio.zip"
    with ZipFile(result) as archive:
        assert archive.testzip() is None
        launchers = [f for f in archive.namelist() if "/Start Studio." in f]
        assert launchers == [f"Selfplay Studio/Start Studio.{command}"]
        text = archive.read(launchers[0]).decode()
        assert wheel.name in text and "--torch-backend" in text
        if command == "command":
            assert f'wheel="./{wheel.name}"' in text and '--from "$wheel"' in text
        else:
            assert f'--from ".\\{wheel.name}"' in text
        assert platform in archive.read("Selfplay Studio/Start here.md").decode()
        guide = archive.read("Selfplay Studio/Studio.md").decode()
        assert f"python -m pip install ./{wheel.name}\n" in guide
        assert "python -m pip install ./selfplay-0.2.0-py3-none-any.whl" not in guide
        page = archive.read("Selfplay Studio/Start here.html").decode()
        assert re.findall(r'<tr data-os="([^"]+)"', page) == [target]
        assert f"Start Studio.{command}" in page
        check_gpu_guide(page, target)
        assert archive.read(f"Selfplay Studio/{wheel.name}") == wheel.read_bytes()
    runtime = fake_uv(bundle, tmp_path, monkeypatch, target)
    both = bundle.package(wheel, tmp_path, target=target, uv_wheel=runtime)
    assert both.name == f"selfplay-0.2.0-{target}-native-with-uv-studio.zip"
    with ZipFile(both) as archive:
        assert archive.read(f"Selfplay Studio/{wheel.name}") == wheel.read_bytes()
        page = archive.read("Selfplay Studio/Start here.html").decode()
        assert "includes uv" in page and 'data-os="' + target + '"' in page
        check_gpu_guide(page, target)
    expected_tag = "py3-none-any"
    with pytest.raises(ValueError, match="target platform"):
        package()


@pytest.mark.skipif(os.name != "posix", reason="POSIX launcher")
@pytest.mark.parametrize("edition", ["source", "zip", "bundled"])
def test_launcher_manual_gpu_build(bundle, tmp_path, edition):
    root = tmp_path / "Games & puzzles"
    home = tmp_path / "Test home"
    home.mkdir()
    root.mkdir()
    uv = home / ".local/bin/uv"
    stub = b'#!/bin/sh\nprintf "%s\\n" "$@"\n'
    if edition == "source":
        entry = root / "launch/Studio.command"
        entry.parent.mkdir()
        script = (ROOT / "launch/Studio.command").read_bytes()
    else:
        entry = root / "Start Studio.command"
        tag = "py3-none-any" if edition == "zip" else "cp312-cp312-linux_x86_64"
        wheel = f"selfplay-0.2.0-{tag}.whl"
        (root / wheel).touch()
        script = bundle.launcher("command", wheel)
        if edition == "bundled":
            uv = root / "runtime/uv"
            pin = bundle.UV["PINS"]["linux_x86_64"]
            script = bundle.UV["portable_launcher"](script, pin, hashlib.sha256(stub).hexdigest())
            if not Path("/usr/bin/sha256sum").is_file():
                script = script.replace(b"/usr/bin/sha256sum", b"/usr/bin/shasum -a 256")
    uv.parent.mkdir(parents=True)
    uv.write_bytes(stub)
    uv.chmod(0o755)
    entry.write_bytes(script.replace(b"/usr/bin/uname -sm", b"echo Linux x86_64"))

    def invoke(*args, backend=""):
        env = {"HOME": str(home), "PATH": "", "UV_OFFLINE": "1"}
        if backend:
            env["UV_TORCH_BACKEND"] = backend
        return subprocess.run(
            ["/bin/sh", entry, *args],
            cwd=home,
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
        )

    def selected(result):
        result.check_returncode()
        args = result.stdout.splitlines()
        return args[args.index("--torch-backend") + 1]

    (home / "Studio-GPU-cu130").mkdir()
    (root / "Studio-GPU-cu126; : > unexpected").mkdir()
    (root / "Studio-GPU-cu130").write_text("exit 1")
    assert selected(invoke("--check-gpu", backend="cu128")) == "cu128"
    assert selected(invoke()) == "auto"  # No automatic opt-in or reads from the working directory.
    (root / "Studio-GPU-cu130").unlink()
    for build in ("cu126", "cu128", "cu130", "rocm7.1"):
        marker = root / f"Studio-GPU-{build}"
        marker.mkdir()
        saved = invoke("--check-gpu")
        assert selected(saved) == build and saved.stdout.endswith("--check-gpu\n")
        assert marker.name in saved.stderr and marker.name not in saved.stdout
        assert selected(invoke()) == build
        marker.rmdir()
    (root / "Studio-GPU-cu126").mkdir()
    (root / "Studio-GPU-cu128").mkdir()
    conflict = invoke()
    assert conflict.returncode and not conflict.stdout and "Multiple Studio-GPU" in conflict.stderr
    assert selected(invoke(backend="auto")) == "auto"
    assert selected(invoke(backend="cpu")) == "cpu"
    assert not (root / "unexpected").exists()
    if edition == "source":
        (root / "Studio-GPU-cu126").rmdir()
        entry.write_bytes(script.replace(b"/usr/bin/uname -sm", b"echo Darwin arm64"))
        wrong_platform = invoke()
        assert wrong_platform.returncode and "requires Linux" in wrong_platform.stderr
        assert selected(invoke(backend="auto")) == "auto"


@pytest.mark.skipif(os.name != "posix", reason="POSIX launcher")
def test_launcher_resolves_checkout_and_forwards_arguments(tmp_path):
    home = tmp_path / "a checkout"
    launcher = home / "launch" / "Studio.command"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes((ROOT / "launch/Studio.command").read_bytes())
    launcher.chmod(0o755)
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\npwd\nprintf "%s\\n" "$@"\n')
    uv.chmod(0o755)
    for backend in ("", "cu128", "rocm7.1"):
        output = subprocess.check_output(
            [launcher, "--port", "8888"],
            cwd=tmp_path,
            env={"PATH": str(tmp_path), "UV_TORCH_BACKEND": backend},
            text=True,
        ).splitlines()
        assert Path(output[0]).resolve() == home.resolve()
        assert output[output.index("--torch-backend") + 1] == (backend or "auto")
        assert output[-5:] == ["--root", "./runs", "--open", "--port", "8888"]

    # A GUI launcher may still have the PATH from before uv was installed.
    user_uv = home / ".local/bin/uv"
    user_uv.parent.mkdir(parents=True)
    uv.rename(user_uv)
    check = subprocess.run(
        [launcher, "--check-gpu"],
        cwd=tmp_path,
        env={"PATH": str(tmp_path), "HOME": str(home), "UV_TORCH_BACKEND": "cu128"},
        text=True,
        check=True,
        capture_output=True,
    )
    assert check.stdout.splitlines()[-1] == "--check-gpu"
    assert "Preparing Selfplay Studio" in check.stderr and "Preparing" not in check.stdout


@pytest.mark.skipif(os.name != "posix", reason="POSIX launcher")
@pytest.mark.parametrize(
    "tag", ["py3-none-any", "cp312-cp312-linux_x86_64", "cp312-cp312-linux_aarch64"]
)
def test_extracted_launcher_handles_partial_zip_and_finder_path(bundle, tmp_path, tag):
    folder = tmp_path / "Games & puzzles" / "Selfplay Studio"
    home = tmp_path / "Renée 2"
    folder.mkdir(parents=True)
    home.mkdir()
    wheel = f"selfplay-0.2.0-{tag}.whl"
    launcher = folder / "Start Studio.command"
    source = bundle.launcher("command", wheel).decode()
    # Hide the real Homebrew so this test cannot trigger a download.
    assert "/opt/homebrew/bin/uv" in source and "/usr/local/bin/uv" in source
    source = source.replace("/opt/homebrew/bin/uv", '"$HOME/brew/bin/uv"')
    source = source.replace("/usr/local/bin/uv", '"$HOME/local/bin/uv"')
    launcher.write_text(source)
    launcher.chmod(0o755)

    def invoke():
        return subprocess.run(
            [launcher, "--check-gpu"],
            cwd=tmp_path,
            env={"PATH": str(tmp_path), "HOME": str(home), "UV_OFFLINE": "1"},
            capture_output=True,
            text=True,
        )

    incomplete = invoke()
    assert incomplete.returncode and not incomplete.stdout
    assert "Extract the entire ZIP" in incomplete.stderr and "Install uv" not in incomplete.stderr
    (folder / wheel).touch()
    missing = invoke()
    assert missing.returncode and not missing.stdout
    assert "https://docs.astral.sh/uv/" in missing.stderr

    for uv in (home / "brew/bin/uv", home / ".local/bin/uv", tmp_path / "uv"):
        uv.parent.mkdir(parents=True, exist_ok=True)
        uv.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n')
        uv.chmod(0o755)
        ready = invoke()
        ready.check_returncode()
        args = ready.stdout.splitlines()
        assert args[0] == str(uv)
        assert args[args.index("--python") + 1] == "3.12"
        assert args[args.index("--from") + 1] == "./" + wheel
        assert args[-4:] == [
            "--root",
            str(home / "Selfplay Studio/runs"),
            "--open",
            "--check-gpu",
        ]


def test_explorer_launcher_checks_extraction_before_setup(bundle, tmp_path):
    wheel = "selfplay-0.2.0-py3-none-any.whl"
    source = bundle.launcher("cmd", wheel).decode()
    guard = f'if not exist ".\\{wheel}"'
    assert source.index(guard) < source.index("Install uv") < source.index("tool run")
    assert r"%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe" in source
    pin = bundle.UV["PINS"]["win_amd64"]
    bundled = bundle.UV["portable_launcher"](source.encode(), pin, "0" * 64).decode()
    assert "--open %* || (" in source and "--open %* || (" in bundled
    assert source[source.index("if not defined UV_TORCH_BACKEND") :] in bundled
    assert ' exit 1 }" || (' in bundled
    if os.name != "nt":
        return
    folder = tmp_path / "Selfplay Studio"
    folder.mkdir()
    # Print the final command instead of running uv.
    script = folder / "Start Studio.cmd"
    script.write_bytes(source.replace('"%UV_EXE%" tool run', 'echo "%UV_EXE%" tool run').encode())
    uv = folder / "Microsoft/WinGet/Links/uv.exe"

    def invoke(backend=""):
        env = dict(os.environ, PATH="", USERPROFILE=str(folder), LOCALAPPDATA=str(folder))
        env.pop("UV_TORCH_BACKEND", None)
        if backend:
            env["UV_TORCH_BACKEND"] = backend
        return subprocess.run(
            [os.environ["COMSPEC"], "/d", "/c", "call", script.name, "--check-gpu"],
            cwd=folder,
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
        )

    incomplete = invoke()
    assert incomplete.returncode and "Extract All" in incomplete.stderr
    (folder / wheel).touch()
    missing = invoke()
    assert missing.returncode and "Install uv" in missing.stderr
    uv.parent.mkdir(parents=True)
    uv.touch()
    ready = invoke()
    ready.check_returncode()
    assert str(uv) in ready.stdout and wheel in ready.stdout and "--check-gpu" in ready.stdout
    assert '--torch-backend "auto"' in ready.stdout
    marker = folder / "Studio-GPU-cu128"
    marker.mkdir()
    assert '--torch-backend "cu128"' in invoke().stdout
    second = folder / "Studio-GPU-cu130"
    second.mkdir()
    conflict = invoke()
    assert conflict.returncode and "tool run" not in conflict.stdout
    assert '--torch-backend "cpu"' in invoke("cpu").stdout
    second.rmdir()
    marker.rmdir()
    assert '--torch-backend "auto"' in invoke().stdout

    # Stand in for a verifier that fails with a negative process status.
    start = bundled.index(r'"%SystemRoot%\System32\WindowsPowerShell')
    stop = bundled.index(' exit 1 }"', start) + len(' exit 1 }"')
    broken = bundled[:start] + '"%COMSPEC%" /d /c exit -1' + bundled[stop:]
    script.write_bytes(broken.replace('"%UV_EXE%" tool run', "echo RAN_UV").encode())
    result = invoke()
    assert result.returncode and "Could not verify uv" in result.stderr
    assert "RAN_UV" not in result.stdout


@pytest.mark.skipif(not Path("/usr/bin/shasum").exists(), reason="needs a POSIX SHA-256 tool")
def test_dual_wheel_launcher_selects_compatible_build_and_detects_damage(bundle, tmp_path):
    pure = tmp_path / "selfplay-0.2.0-py3-none-any.whl"
    apple = tmp_path / f"selfplay-0.2.0-{bundle.APPLE_TAG}.whl"
    with ZipFile(pure, "w") as a, ZipFile(apple, "w") as b:
        for output in (a, b):
            output.writestr("selfplay/studio/rules.py", "")
            for name in bundle.EXAMPLES:
                output.writestr(f"selfplay/studio/examples/{name}.md", "")
        for name in bundle.NATIVE:
            b.writestr(name, "stub")
        fixture_wheel(a)
        fixture_wheel(b, bundle.APPLE_TAG)
    with ZipFile(bundle.package(pure, tmp_path, apple)) as archive:
        archive.extractall(tmp_path)
    folder = tmp_path / bundle.FOLDER
    template = (folder / "Start Studio.command").read_text()
    assert apple.name not in (folder / "Start Studio.cmd").read_text()
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    uv.chmod(0o755)

    def simulate(platform, version, opt_out=""):
        script = template.replace("/usr/bin/uname -sm", f"echo {platform}")
        script = script.replace("/usr/bin/sw_vers -productVersion", f"echo {version}")
        return subprocess.run(
            ["/bin/sh", "-c", script, "Start Studio.command"],
            cwd=folder,
            env={"PATH": str(tmp_path), "HOME": str(tmp_path), "SELFPLAY_NO_NATIVE": opt_out},
            text=True,
            capture_output=True,
        )

    for os_name, version, disabled, expected in [
        ("Darwin arm64", "13.0", "", apple),
        ("Darwin arm64", "26.5", "1", pure),
        ("Darwin arm64", "12.5", "", pure),
        ("Darwin x86_64", "13.5", "", pure),
        ("Linux aarch64", "13.5", "", pure),
    ]:
        result = simulate(os_name, version, disabled)
        result.check_returncode()
        assert "--from\n./" + expected.name + "\n" in result.stdout
    (folder / apple.name).write_bytes(b"damaged")
    result = simulate("Darwin arm64", "26.5")
    assert result.returncode and "integrity check failed" in result.stderr
    with ZipFile(apple, "a") as changed:
        changed.writestr("different.py", "")
    with pytest.raises(ValueError, match="same source"):
        bundle.package(pure, tmp_path, apple)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"WHEEL": None}, "Missing wheel metadata"),
        (
            {"METADATA": b"Metadata-Version: 2.4\nName: selfplay\nVersion: 0.1.0\n"},
            "same Selfplay version",
        ),
        ({"entry_points.txt": b"[console_scripts]\nselfplay=missing:app\n"}, "console entry point"),
        ({"RECORD": None}, "Missing wheel metadata"),
        ({"RECORD": b"selfplay-0.2.0.dist-info/RECORD,,"}, "Incomplete wheel RECORD"),
        ({"RECORD": b"selfplay/studio/rules.py,sha256=incorrect,0"}, "Stale wheel RECORD"),
        ({"WHEEL": b"Tag: py3-none-any\nRoot-Is-Purelib: false\n"}, "target platform"),
    ],
)
def test_bad_portable_metadata_rejected(tmp_path, bundle, edit, message):
    wheel = tmp_path / "selfplay-0.2.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for path, body in bundle.PUBLIC["collect"](ROOT).items():
            archive.writestr(path.removeprefix("src/"), body)
        fixture_wheel(archive, edit=edit)
    with pytest.raises(ValueError, match=message):
        bundle.package(wheel, tmp_path)


def fake_uv(bundle, root, monkeypatch, platform, *, edit=None):
    """Pin a local shell stub instead of unpacking or executing upstream tools in CI."""
    pins = bundle.UV["PINS"]
    pin = pins[platform]
    path = root / pin.filename
    version = bundle.UV["VERSION"]
    meta = f"uv-{version}.dist-info/"
    binary = "uv.exe" if platform == "win_amd64" else "uv"
    tags = "".join(f"Tag: py3-none-{t}\n" for t in pin.tag.split("."))
    files = {
        f"uv-{version}.data/scripts/{binary}": '#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n',
        f"uv-{version}.data/scripts/uvx": "omitted",
        meta + "METADATA": (
            f"Name: uv\nVersion: {version}\nLicense-Expression: MIT OR Apache-2.0\n"
            "License-File: LICENSE-MIT\nLicense-File: LICENSE-APACHE\n"
        ),
        meta + "WHEEL": "Root-Is-Purelib: false\n" + tags,
        meta + "licenses/LICENSE-MIT": "MIT text",
        meta + "licenses/LICENSE-APACHE": "Apache text",
        meta + "sboms/uv.cyclonedx.json": '{"bomFormat":"CycloneDX"}',
    }
    if edit:
        key, value = edit
        files[meta + key] = value
    with ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(pins, platform, pin._replace(sha256=digest))
    return path


@pytest.mark.parametrize("platform", ["macos_arm64", "win_amd64", "linux_x86_64", "linux_aarch64"])
def test_bundled_uv_is_pinned_and_portable(bundle, tmp_path, monkeypatch, platform):
    uv = fake_uv(bundle, tmp_path, monkeypatch, platform)
    pin = bundle.UV["PINS"][platform]
    wheel = tmp_path / "selfplay-0.2.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for name, body in bundle.PUBLIC["collect"](ROOT).items():
            archive.writestr(name.removeprefix("src/"), body)
        fixture_wheel(archive)
    out = bundle.package(wheel, tmp_path, uv_wheel=uv)
    assert out.name == f"selfplay-0.2.0-{platform}-portable-with-uv-studio.zip"
    data = out.read_bytes()
    assert data == bundle.package(wheel, tmp_path, uv_wheel=uv).read_bytes()
    extracted = tmp_path / "Games & puzzles" / "Renée 2"
    win = platform == "win_amd64"
    binary = "runtime/uv.exe" if win else "runtime/uv"
    name = "Start Studio.cmd" if win else "Start Studio.command"
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        members = archive.namelist()
        assert len(set(members)) == len(members)
        assert [p for p in members if "/Start Studio." in p] == [f"{bundle.FOLDER}/{name}"]
        assert not any(p.endswith("/uvx") or p.endswith("/" + uv.name) for p in members)
        assert archive.getinfo(f"{bundle.FOLDER}/{binary}").external_attr >> 16 == 0o100755
        archive.extractall(extracted)
    folder = extracted / bundle.FOLDER
    assert (folder / "runtime/LICENSE-MIT").read_text() == "MIT text"
    assert (folder / "runtime/LICENSE-APACHE").read_text() == "Apache text"
    assert pin.sha256 in (folder / "runtime/Source.txt").read_text()
    assert "CycloneDX" in (folder / "runtime/uv.cyclonedx.json").read_text()
    intro = (folder / "Start here.md").read_text(encoding="utf-8")
    assert pin.label in intro and "Install [uv]" not in intro and name in intro
    guide = (folder / "Studio.md").read_text(encoding="utf-8")
    runner = r".\runtime\uv.exe" if win else "./runtime/uv"
    for doc in (intro, guide):
        assert f"{runner} run --no-project --python 3.12 examples/studio-file.py" in doc
    assert f"{runner} venv --seed --python 3.12" in guide
    assert "uv tool run --no-config" in guide  # Checkout instructions still use installed uv.
    card = (folder / "Start here.html").read_text(encoding="utf-8")
    assert "includes uv" in card and "Install uv" not in card and card.count("data-os=") == 1
    check_gpu_guide(card, platform)
    entry = folder / name
    script = entry.read_text()
    digest = hashlib.sha256((folder / binary).read_bytes()).hexdigest()
    assert digest in script and digest in (folder / "SHA256SUMS.txt").read_text()
    assert "command -v uv" not in script and "$PATH" not in script
    assert "--torch-backend" in script and "--python 3.12" in script
    if win:
        assert r'set "UV_EXE=.\runtime\uv.exe"' in script and "Get-FileHash" in script
        assert "AMD64" in script and "Set-ExecutionPolicy" not in script
        return
    assert pin.system in script and "uv_bin=./runtime/uv" in script
    if os.name != "posix":
        return
    # Exercise all target branches, including Linux on a Mac. Keep the real integrity check.
    if not Path("/usr/bin/sha256sum").is_file():
        script = script.replace("/usr/bin/sha256sum", "/usr/bin/shasum -a 256")
    elif not Path("/usr/bin/shasum").is_file():
        script = script.replace("/usr/bin/shasum -a 256", "/usr/bin/sha256sum")
    entry.write_text(script.replace("/usr/bin/uname -sm", f"echo {pin.system}"))
    cmd = ["/bin/sh", str(entry), "--check-gpu"]
    env = {"HOME": str(tmp_path), "PATH": "", "UV_OFFLINE": "1"}
    (folder / binary).chmod(0o644)
    result = subprocess.run(cmd, cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode and not result.stdout and "preserve permissions" in result.stderr
    (folder / binary).chmod(0o755)
    lines = subprocess.check_output(cmd, cwd=tmp_path, env=env, text=True).splitlines()
    assert (folder / lines[0]).resolve() == (folder / binary).resolve() and lines[
        -1
    ] == "--check-gpu"
    assert lines[lines.index("--from") + 1] == "./" + wheel.name
    (folder / binary).write_text("#!/bin/sh\necho changed\n")
    failure = subprocess.run(cmd, cwd=tmp_path, env=env, text=True, capture_output=True)
    assert failure.returncode and not failure.stdout and "Could not verify uv" in failure.stderr


def test_reject_incorrect_uv_wheel(bundle, tmp_path, monkeypatch):
    include = bundle.UV["include"]
    pin = "macos_arm64"
    uv = fake_uv(bundle, tmp_path, monkeypatch, pin)
    with pytest.raises(ValueError, match="matching"):
        include({}, uv, "win_amd64", False)
    with pytest.raises(ValueError, match="matching"):
        include({}, tmp_path / "uv.whl", None, False)
    uv.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        include({}, uv, None, False)
    for edit in [
        ("METADATA", "Name: impostor"),
        ("WHEEL", "Root-Is-Purelib: true\nTag: py3-none-any\n"),
        ("licenses/LICENSE-MIT", ""),
        ("sboms/uv.cyclonedx.json", "{}"),
    ]:
        fake_uv(bundle, tmp_path, monkeypatch, pin, edit=edit)
        with pytest.raises(ValueError, match=r"metadata|license"):
            include({}, uv, None, False)
