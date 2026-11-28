#!/usr/bin/env bash
# One-step setup: create the Python environment, install hockey-vision, and open the labeler.
#   ./setup.sh            set up (first time) and open the labeler
#   ./setup.sh --no-open  set up only
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer is required. On a Mac: brew install python" >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Creating .venv with $("$PY" --version)…"
  "$PY" -m venv .venv
fi
# Reinstall only when the package definition changed since the last setup.
STAMP=.venv/.hv-installed
if [ ! -f "$STAMP" ] || [ pyproject.toml -nt "$STAMP" ]; then
  echo "Installing dependencies (first time takes a few minutes)…"
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -e ".[dev,notebook]"
  touch "$STAMP"
fi
mkdir -p data

echo
echo "Ready. Put game videos in data/, then label with:"
echo "  ./setup.sh         (or: source .venv/bin/activate && hv-label)"
if [ "${1:-}" != "--no-open" ]; then
  exec .venv/bin/hv-label
fi
