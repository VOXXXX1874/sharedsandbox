#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?Set ALLOCATION to a running Slurm job ID}"
mode=${1:?usage: serve_pool.sh MODE LABEL}
label=${2:?usage: serve_pool.sh MODE LABEL}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid label' >&2; exit 1; }
directory="$PROJECT_ROOT/runtime/$label"
mkdir "$directory"
bash scripts/create_certificate.sh "$directory/tls" "${POOL_HOSTNAME:-localhost}"
if [[ "${IN_CURRENT_SLURM_STEP:-0}" == 1 ]]; then
  exec "$PYTHON_BIN" -m sharedsandbox.within_step --gpu "${POOL_DEVICE:?}" --cpus "${POOL_CPU_IDS:?}" "$PYTHON_BIN" "$PROJECT_ROOT/deploy/start_pool.py" "$directory" "$mode"
fi
exec /usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive \
  --ntasks=1 --cpus-per-task="${POOL_CPUS:-5}" --gres=gpu:"${POOL_GPUS:-1}" --job-name="sharedsandbox-$mode" \
  "$PYTHON_BIN" "$PROJECT_ROOT/deploy/start_pool.py" "$directory" "$mode"
