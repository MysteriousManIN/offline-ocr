#!/usr/bin/env bash
# Unified Bash start script for both Windows (Git Bash / MSYS2) and Linux.
# Usage: bash scripts/start.sh
set -euo pipefail
cd "$(dirname "$0")/.."

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) VENV_PY=".venv/Scripts/python.exe" ;;
  *) VENV_PY=".venv/bin/python" ;;
esac

if [ ! -x "$VENV_PY" ]; then
  echo "Virtual environment not found at $VENV_PY. Run 'bash scripts/setup.sh lite auto' first." >&2
  exit 1
fi

if [ ! -f .env ]; then
  cp .env.example .env
fi

exec "$VENV_PY" main.py "$@"
