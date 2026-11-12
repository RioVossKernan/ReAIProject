#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
venv=${REAI_VENV:-$HOME/.venvs/reai-dreamer}
python_bin=${REAI_PYTHON:-python3.11}
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11"'
if [[ -e "$venv" ]]; then
  echo "Environment already exists: $venv. Choose a fresh REAI_VENV to install." >&2
  exit 1
fi
"$python_bin" -m venv "$venv"
source "$venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$repo/oscar/requirements.txt" "$repo/World_Model/crafter-main"
python -m pip check
python -m pip freeze > "$venv/requirements-resolved.txt"
python "$repo/oscar/preflight.py"
echo "Environment ready: $venv"
