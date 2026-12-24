#!/bin/sh
set -eu
# Finder can inherit a PATH from before uv or Homebrew was installed.
uv_bin=
for candidate in "$(command -v uv || true)" "${HOME:+$HOME/.local/bin/uv}" \
    /opt/homebrew/bin/uv /usr/local/bin/uv; do
    case "$candidate" in /*) ;; *) continue ;; esac
    if [ -f "$candidate" ] && [ -x "$candidate" ]; then
        uv_bin=$candidate
        break
    fi
done
case "$0" in */*) CDPATH= cd -- "${0%/*}" ;; esac
cd ..
if [ -z "$uv_bin" ]; then
    echo "Install uv once, then reopen this launcher. No separate Python or Codex install is needed." >&2
    echo "https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi
echo "Preparing Selfplay Studio. Keep this window open. The first download includes PyTorch and can take several minutes." >&2
if [ -z "${UV_TORCH_BACKEND:-}" ]; then
    # Test literal directory names only. Never read or source a settings file.
    for build in cu126 cu128 cu130 rocm7.1; do
        [ -d "./Studio-GPU-$build" ] || continue
        if [ -n "${UV_TORCH_BACKEND:-}" ]; then
            echo "Multiple Studio-GPU folders found. Keep just one or set UV_TORCH_BACKEND." >&2
            exit 1
        fi
        UV_TORCH_BACKEND=$build
    done
    if [ -n "${UV_TORCH_BACKEND:-}" ]; then
        if [ "$(/usr/bin/uname -sm 2>/dev/null || true)" != "Linux x86_64" ]; then
            echo "Studio-GPU-$UV_TORCH_BACKEND requires Linux x86-64. Remove the marker or set UV_TORCH_BACKEND." >&2
            exit 1
        fi
        echo "Using Studio-GPU-$UV_TORCH_BACKEND. Remove the empty folder to restore automatic detection." >&2
    fi
fi
exec "$uv_bin" tool run --no-config --python 3.12 --torch-backend "${UV_TORCH_BACKEND:-auto}" \
    --with "torch==2.10.0" --with "numpy==2.4.3" --with "quickjs-ng==0.18.0.2" \
    --from "." selfplay studio --root "./runs" --open "$@"
