#!/usr/bin/env bash
# Unified Bash setup script for both Windows (Git Bash / MSYS2) and Linux.
# Usage: bash scripts/setup.sh [t4|lite] [auto|cuda|cpu]
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE="${1:-lite}"
BACKEND="${2:-auto}"
OS="$(uname -s)"

case "$OS" in
  MINGW*|MSYS*|CYGWIN*) IS_WINDOWS=1 ;;
  *) IS_WINDOWS=0 ;;
esac

if [ "$IS_WINDOWS" -eq 1 ]; then
  # Create and populate Windows virtual environment
  if [ ! -d .venv ]; then
    if command -v py >/dev/null 2>&1; then
      py -3.12 -m venv .venv
    else
      python -m venv .venv
    fi
  fi
  VENV_PY=".venv/Scripts/python.exe"
  VENV_PIP=".venv/Scripts/pip.exe"
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PIP" install -r requirements.txt

  # Download llama-server Windows binaries locally into src/runtime/bin/llama/
  USE_CPU=0
  if [ "$BACKEND" = "cpu" ]; then
    USE_CPU=1
  elif [ "$BACKEND" = "auto" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    USE_CPU=1
  fi

  mkdir -p src/runtime/bin/llama
  if [ ! -f src/runtime/bin/llama/llama-server.exe ]; then
    echo "Downloading latest llama-server release into src/runtime/bin/llama/ ..."
    "$VENV_PY" - "$USE_CPU" << 'EOF'
import json, re, sys, tempfile, urllib.request, zipfile
from pathlib import Path

use_cpu = sys.argv[1] == "1"
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
    headers={"User-Agent": "offline-ocr-setup"},
)
with urllib.request.urlopen(req) as r:
    releases = json.loads(r.read().decode())

selected = []
for rel in releases:
    assets = rel.get("assets", [])
    if use_cpu:
        matches = [a for a in assets if re.match(r"^llama-.*-bin-win-cpu-x64\.zip$", a["name"])]
        if matches:
            selected = matches[:1]
            break
    else:
        bin_asset = next((a for a in assets if re.match(r"^llama-.*-bin-win-cuda-12\..*-x64\.zip$", a["name"])), None)
        if not bin_asset:
            bin_asset = next((a for a in assets if re.match(r"^llama-.*-bin-win-cuda-.*-x64\.zip$", a["name"])), None)
        if bin_asset:
            selected = [bin_asset]
            m = re.search(r"cuda-(\d+\.\d+)", bin_asset["name"])
            if m:
                cudart = next((a for a in assets if re.match(rf"^cudart-llama-bin-win-cuda-{re.escape(m.group(1))}-x64\.zip$", a["name"])), None)
                if cudart:
                    selected.append(cudart)
            break

if not selected:
    raise SystemExit("Could not find matching llama.cpp release archive; extract manually into src/runtime/bin/llama/.")

target = Path("src/runtime/bin/llama")
with tempfile.TemporaryDirectory() as tmp:
    for asset in selected:
        zip_path = Path(tmp) / asset["name"]
        print(f"Downloading {asset['name']} ...")
        urllib.request.urlretrieve(asset["browser_download_url"], zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)
EOF
  fi

  if [ ! -f .env ]; then
    cp .env.example .env
    if [ "$USE_CPU" -eq 1 ]; then
      sed -i 's/^GPU_LAYERS=.*/GPU_LAYERS=0/' .env
    fi
  fi

  "$VENV_PY" download_models.py --profile "$PROFILE"
  echo "Ready! Run: .venv/Scripts/python main.py"
else
  # Linux path
  bash scripts/setup_linux.sh "$PROFILE" "$BACKEND"
fi
