#!/usr/bin/env bash
# ============================================================================
# MS-DGSTMamba-XAI — self-contained environment setup (NO Docker)
#
# Installs a PROJECT-LOCAL Python 3.12.10 via pyenv (into ./.pyenv) and a
# PROJECT-LOCAL virtualenv (./.venv). Everything lives inside this folder, so
# deleting the folder removes the entire environment with zero system impact.
#
# Usage:
#   ./setup_env.sh            # CUDA 12.4 PyTorch (default — RTX 30xx/40xx)
#   ./setup_env.sh cu121      # CUDA 12.1 PyTorch (older driver)
#   ./setup_env.sh cu118      # CUDA 11.8 PyTorch (legacy)
#   ./setup_env.sh cpu        # CPU-only (no GPU)
#
# Prerequisites on the host (for compiling CPython via pyenv):
#   git, curl, a C toolchain and the usual build headers, e.g. on Ubuntu:
#     sudo apt-get install -y make build-essential libssl-dev zlib1g-dev \
#       libbz2-dev libreadline-dev libsqlite3-dev libffi-dev liblzma-dev \
#       libncursesw5-dev tk-dev xz-utils
# ============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_VERSION="3.12.10"
export PYENV_ROOT="${PROJECT_DIR}/.pyenv"           # keep pyenv inside the project
VENV_DIR="${PROJECT_DIR}/.venv"
TORCH_CHANNEL="${1:-cu124}"                           # cpu | cu118 | cu121 | cu124 ...
# ^^^ Defaulting to cu124 for CUDA 12.x (RTX 30xx/40xx series).
# If your driver is older, override: ./setup_env.sh cu121

if [[ "${PROJECT_DIR}" =~ [[:space:]] ]]; then
  echo "ERROR: Project path contains spaces, which breaks Python build/linking."
  echo "Use a path without spaces or create a symlink to the repository, then rerun setup_env.sh."
  exit 1
fi

is_cuda_channel() {
  [[ "${TORCH_CHANNEL}" =~ ^cu[0-9]+$ ]]
}

if ! is_cuda_channel && [ "${TORCH_CHANNEL}" != "cpu" ]; then
  echo "ERROR: invalid PyTorch channel '${TORCH_CHANNEL}'. Use 'cpu' or one of cu118/cu121/cu124."
  exit 1
fi

echo "==> Project        : ${PROJECT_DIR}"
echo "==> Python target  : ${PY_VERSION}"
echo "==> PyTorch channel: ${TORCH_CHANNEL}"

# --- 1. Project-local pyenv ---------------------------------------------------
if [ ! -x "${PYENV_ROOT}/bin/pyenv" ]; then
  echo "==> Cloning pyenv into ${PYENV_ROOT} ..."
  git clone --depth 1 https://github.com/pyenv/pyenv.git "${PYENV_ROOT}"
fi
export PATH="${PYENV_ROOT}/bin:${PATH}"
eval "$(pyenv init --path)" || true

# --- 2. Install the target Python (compiled locally, lives in ./.pyenv) -------
if [ ! -d "${PYENV_ROOT}/versions/${PY_VERSION}" ]; then
  echo "==> Installing CPython ${PY_VERSION} (this compiles from source) ..."
  pyenv install -s "${PY_VERSION}"
fi
PYBIN="${PYENV_ROOT}/versions/${PY_VERSION}/bin/python"
echo "==> Using interpreter: ${PYBIN}"
"${PYBIN}" --version

# --- 3. Project-local virtualenv ---------------------------------------------
if [ ! -d "${VENV_DIR}" ]; then
  echo "==> Creating virtualenv at ${VENV_DIR} ..."
  "${PYBIN}" -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
. "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools

# --- 4. PyTorch (platform-specific wheel) ------------------------------------
if is_cuda_channel && ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: CUDA channel '${TORCH_CHANNEL}' selected but no NVIDIA GPU driver was detected via nvidia-smi."
  echo "If you want GPU support, install NVIDIA drivers and ensure nvidia-smi is available."
fi

echo "==> Installing PyTorch (${TORCH_CHANNEL}) ..."
python -m pip install "torch>=2.3" --index-url "https://download.pytorch.org/whl/${TORCH_CHANNEL}"

# --- 5. Remaining dependencies -----------------------------------------------
echo "==> Installing project requirements ..."
python -m pip install -r "${PROJECT_DIR}/requirements.txt"

# --- 6. Smoke check -----------------------------------------------------------
python - <<'PY'
import torch, numpy, pandas, sklearn, matplotlib, shap, captum, lightgbm, xgboost, statsmodels
print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
print("Environment OK.")
PY

echo ""
echo "============================================================"
echo " Setup complete. To use the environment in a new shell:"
echo "     source activate_env.sh"
echo " Then run the full pipeline:"
echo "     python main.py --mode paper            # full run (GPU)"
echo "     python main.py --mode paper --fast     # quick smoke run (GPU)"
echo "     python main.py --mode paper --device cpu  # force CPU"
echo "============================================================"
