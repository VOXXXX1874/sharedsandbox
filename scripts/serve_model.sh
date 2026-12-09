#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?Set ALLOCATION to a running Slurm job ID}"
: "${ASSET_BIND_ROOT:?Set ASSET_BIND_ROOT to include linked assets and cache}"
: "${HF_HOME:?Set HF_HOME in .env.local}"
export MODEL_RUNTIME_DIR=${MODEL_RUNTIME_DIR:-$PROJECT_ROOT/runtime/model}
mkdir -p "$MODEL_RUNTIME_DIR" "$HF_HOME"
case "${MODEL_LANES:-shared}" in
  shared) entry=deploy/model_step.sh ;;
  split) entry=deploy/model_lanes.sh ;;
  *) echo 'MODEL_LANES must be shared or split' >&2; exit 1 ;;
esac
if [[ "${IN_CURRENT_SLURM_STEP:-0}" == 1 ]]; then
  exec "$PYTHON_BIN" -m sharedsandbox.within_step --gpu "${MODEL_DEVICE:?}" --cpus "${MODEL_CPU_IDS:?}" bash "$entry"
fi
exec /usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive \
  --ntasks=1 --cpus-per-task="${MODEL_CPUS:-6}" --gres=gpu:1 --job-name=sharedsandbox-model \
  bash "$entry"
