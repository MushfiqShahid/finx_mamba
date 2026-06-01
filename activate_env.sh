#!/usr/bin/env bash
# Activate the project-local environment created by setup_env.sh.
#   Usage:  source activate_env.sh
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYENV_ROOT="${PROJECT_DIR}/.pyenv"
export PATH="${PYENV_ROOT}/bin:${PATH}"
if [ -f "${PROJECT_DIR}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  . "${PROJECT_DIR}/.venv/bin/activate"
  export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
  echo "Activated MS-DGSTMamba-XAI venv  (python: $(which python))"
else
  echo "ERROR: .venv not found. Run ./setup_env.sh first." >&2
fi
