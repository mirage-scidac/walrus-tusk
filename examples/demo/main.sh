#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG_PATH="${SCRIPT_DIR}/config.yaml"
CONDA_ENV_NAME="walrus-tusk"

cd "${REPO_ROOT}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-${SCRIPT_DIR}/outputs/.matplotlib}"
mkdir -p "${MPLCONFIGDIR}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found on PATH. Install conda or initialize it for this shell." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV_NAME}"

if [ ! -d "${SCRIPT_DIR}/data/heat_diffusion_demo" ]; then
  python "${SCRIPT_DIR}/make_demo_data.py"
fi

walrus-tusk finetune \
  --config "${CONFIG_PATH}" \
  "$@"
