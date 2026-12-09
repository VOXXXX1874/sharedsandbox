#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?}" "${MODEL_RUNTIME_DIR:?Set to the fresh split runtime (or the active split pilot runtime)}"
label=${1:?usage: run_model_lanes_matrix.sh LABEL [existing-split-launcher-PID]}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]]
if [[ ${MODEL_MATRIX_RESUME:-0} == 1 ]]; then
  mkdir -p "runtime/$label" "artifacts/$label"
else
  mkdir "runtime/$label" "artifacts/$label"
fi
export SHAREDSANDBOX_ENV_FILE=/dev/null MODEL_CPUS=6
model_pid=${2:-}
stop_model() {
  if [[ -n "$model_pid" ]]; then
    if [[ -f "$MODEL_RUNTIME_DIR/step.json" || -f "$MODEL_RUNTIME_DIR/scheduler/step.json" ]]; then
      local step
      step=$("$PYTHON_BIN" - "$MODEL_RUNTIME_DIR" "$ALLOCATION" <<'PY'
import json
from pathlib import Path
import sys

for path in (Path(sys.argv[1]) / "step.json", Path(sys.argv[1]) / "scheduler/step.json"):
    if path.exists():
        record = json.loads(path.read_text())
        if str(record["job_id"]) == sys.argv[2] and str(record["step_id"]).isdigit():
            print(f"{record['job_id']}.{record['step_id']}")
            break
PY
      )
      if [[ -n "$step" ]]; then
        scancel "$step" || true
        for ((second=0; second<180; second++)); do
          if ! squeue --steps --noheader -j "$ALLOCATION" -o '%i' | grep -Fx "$step" >/dev/null; then
            break
          fi
          sleep 1
        done
        if squeue --steps --noheader -j "$ALLOCATION" -o '%i' | grep -Fx "$step" >/dev/null; then
          echo "Model Slurm step still active: $step" >&2
          return 1
        fi
      fi
    else
      kill "$model_pid" 2>/dev/null || true
    fi
    wait "$model_pid" 2>/dev/null || true
    model_pid=
  fi
}
trap stop_model EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

run_group() {
  export MODEL_LANES=$1
  local workload window
  local -a pending=()
  for workload in mixed random same; do
    window="$label-$workload-$MODEL_LANES"
    if [[ " ${MODEL_MATRIX_WINDOWS:-mixed-split random-split same-split mixed-shared random-shared same-shared} " != *" $workload-$MODEL_LANES "* ]]; then
      continue
    fi
    if [[ ${MODEL_MATRIX_RESUME:-0} == 1 && -s artifacts/$window/analysis.json && ! -e artifacts/$window/invalid.json ]]; then
      continue
    fi
    pending+=("$workload")
  done
  ((${#pending[@]})) || return 0
  if [[ -z "$model_pid" ]]; then
    mkdir "$MODEL_RUNTIME_DIR"
    bash scripts/serve_model.sh >"$MODEL_RUNTIME_DIR/launcher.log" 2>&1 &
    model_pid=$!
  fi
  kill -0 "$model_pid"
  MODEL_PROBE_TIMEOUT_SECONDS=1800 bash scripts/probe_model.sh
  if [[ "$MODEL_LANES" == split ]]; then
    MODEL_PORT=${SCHEDULER_MODEL_PORT:-18081} MODEL_RUNTIME_DIR="$MODEL_RUNTIME_DIR/scheduler" bash scripts/probe_model.sh
  fi
  for workload in "${pending[@]}"; do
    window="$label-$workload-$MODEL_LANES"
    printf '%s START %s\n' "$(date -Is)" "$window"
    kill -0 "$model_pid"
    bash scripts/run_model_lanes_window.sh "$window" "$workload" agent
    printf '%s COMPLETE %s\n' "$(date -Is)" "$window"
  done
  stop_model
}

run_group split
export MODEL_RUNTIME_DIR=${MODEL_MATRIX_SHARED_RUNTIME_DIR:-$PROJECT_ROOT/runtime/$label-model-shared}
run_group shared
windows=()
for mode in split shared; do
  for workload in mixed random same; do
    window="artifacts/$label-$workload-$mode"
    [[ -s "$window/analysis.json" && ! -e "$window/invalid.json" ]] || exit 0
    windows+=("$window")
  done
done
"$PYTHON_BIN" -m sharedsandbox.experiments.analyze_search "${windows[@]}" \
  --output "artifacts/$label/analysis.json"
"$PYTHON_BIN" -m sharedsandbox.experiments.compare_model_lanes "artifacts/$label/analysis.json" \
  --output "artifacts/$label/paired.json"
