#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?Set ALLOCATION to a running Slurm job ID}"
exec /usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive \
  --ntasks=1 --cpus-per-task=1 --gres=gpu:0 --job-name=sharedsandbox-probe \
  "$PYTHON_BIN" "$PROJECT_ROOT/deploy/probe_model.py"
