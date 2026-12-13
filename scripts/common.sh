#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
environment_file=${SHAREDSANDBOX_ENV_FILE:-$PROJECT_ROOT/.env.local}
if [[ -f "$environment_file" ]]; then
  set -a
  source "$environment_file"
  set +a
fi
export PROJECT_ROOT
if [[ -n "${ALLOCATION:-}" ]]; then
  export SLURM_JOB_ID="$ALLOCATION"
fi
export PYTHON_BIN=${PYTHON_BIN:-python}
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/vendor/aira-dojo/src:$PROJECT_ROOT/vendor/mle-bench"
export LOGGING_DIR="$PROJECT_ROOT/runtime/dojo"
export MLE_BENCH_DATA_DIR="$PROJECT_ROOT/assets/mlebench"
export SUPERIMAGE_DIR="$PROJECT_ROOT/assets"
export MODEL_NAME=${MODEL_NAME:-qwen3.8-27b}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export MODEL_ID=${MODEL_ID:-cyankiwi/Qwen3.8-27B-AWQ-BF16-INT4}
export MODEL_REVISION=${MODEL_REVISION-dc430725f831dd90d9271738b877879a46a82239}
export MODEL_PORT=${MODEL_PORT:-18080}
export POOL_PORT=${POOL_PORT:-18443}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
cd "$PROJECT_ROOT"

fresh_slurm_job() (
  for variable in ${!SLURM_@} ${!SLURMD_@} ${!SRUN_@}; do
    [[ "$variable" == SLURM_CONF || "$variable" == SLURM_CONF_SERVER ]] && continue
    unset "$variable"
  done
  unset ALLOCATION
  exec "$@"
)
