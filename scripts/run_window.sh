#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?Set ALLOCATION to a running Slurm job ID}"
label=${1:?usage: run_window.sh LABEL MANIFEST OUTPUT}
manifest=${2:?usage: run_window.sh LABEL MANIFEST OUTPUT}
output=${3:?usage: run_window.sh LABEL MANIFEST OUTPUT}
if [[ "${IN_CURRENT_SLURM_STEP:-0}" == 1 ]]; then
  exec "$PYTHON_BIN" -m sharedsandbox.experiments.window --directory "$PROJECT_ROOT/runtime/$label" \
    --manifest "$manifest" --output "$output" --data-directory "$PROJECT_ROOT/assets/mlebench" \
    --pool-url "https://localhost:$POOL_PORT"
fi
exec /usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive \
  --ntasks=1 --cpus-per-task=1 --gres=gpu:0 --job-name=sharedsandbox-replay \
  "$PYTHON_BIN" -m sharedsandbox.experiments.window --directory "$PROJECT_ROOT/runtime/$label" \
  --manifest "$manifest" --output "$output" --data-directory "$PROJECT_ROOT/assets/mlebench" \
  --pool-url "https://localhost:$POOL_PORT"
