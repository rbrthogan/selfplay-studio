@echo off
setlocal EnableExtensions DisableDelayedExpansion
for %%U in (uv.exe) do set "UV_EXE=%%~$PATH:U"
if not defined UV_EXE if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE if defined LOCALAPPDATA if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe" set "UV_EXE=%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe"
cd /d "%~dp0.." || exit /b 1
if not defined UV_EXE (
  echo Install uv once, then reopen this launcher. No separate Python or Codex install is needed. 1>&2
  echo https://docs.astral.sh/uv/getting-started/installation/ 1>&2
  if "%~1"=="" pause
  exit /b 1
)
if not defined UV_TORCH_BACKEND (
  if exist ".\Studio-GPU-rocm7.1\" (
    echo Studio-GPU-rocm7.1 requires Linux x86-64. Remove the marker or set UV_TORCH_BACKEND. 1>&2
    if "%~1"=="" pause
    exit /b 1
  )
  for %%B in (cu126 cu128 cu130) do if exist ".\Studio-GPU-%%B\" (
    if defined UV_TORCH_BACKEND (
      echo Multiple Studio-GPU folders found. Keep just one or set UV_TORCH_BACKEND. 1>&2
      if "%~1"=="" pause
      exit /b 1
    )
    set "UV_TORCH_BACKEND=%%B"
    echo Using Studio-GPU-%%B. 1>&2
  )
  if defined UV_TORCH_BACKEND (
    echo Remove the empty folder to restore automatic detection. 1>&2
  ) else set "UV_TORCH_BACKEND=auto"
)
echo Preparing Selfplay Studio. Keep this window open. The first download includes PyTorch and can take several minutes. 1>&2
"%UV_EXE%" tool run --no-config --python 3.12 --torch-backend "%UV_TORCH_BACKEND%" ^
  --with "torch==2.10.0" --with "numpy==2.4.3" --with "quickjs-ng==0.18.0.2" ^
  --from "." selfplay studio --root ".\runs" --open %* || (
  if "%~1"=="" pause
  exit /b 1
)
