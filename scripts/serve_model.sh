#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?Set ALLOCATION to a running Slurm job ID}"
: "${ASSET_BIND_ROOT:?Set ASSET_BIND_ROOT to include linked assets and cache}"
: "${HF_HOME:?Set HF_HOME in .env.local}"
mkdir -p runtime/model "$HF_HOME"
if [[ ! -f runtime/model/token ]]; then
  (umask 077; openssl rand -hex 32 > runtime/model/token)
fi
if [[ "${IN_CURRENT_SLURM_STEP:-0}" == 1 ]]; then
  exec "$PYTHON_BIN" -m sharedsandbox.within_step --gpu "${MODEL_DEVICE:?}" --cpus "${MODEL_CPU_IDS:?}" bash deploy/model_step.sh
fi
exec /usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive \
  --ntasks=1 --cpus-per-task="${MODEL_CPUS:-6}" --gres=gpu:1 --job-name=sharedsandbox-model \
  bash deploy/model_step.sh
