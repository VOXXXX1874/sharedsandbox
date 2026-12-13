#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/common.sh"
generation_port=$MODEL_PORT
backend_port=${FINAL_BACKEND_PORT:-18084}
model_pid=
proxy_pid=
cleanup() {
  for process in "$model_pid" "$proxy_pid"; do
    [[ -z "$process" ]] || kill "$process" 2>/dev/null || true
  done
  wait || true
}
trap cleanup EXIT
trap 'exit 143' TERM
MODEL_HOST=127.0.0.1 MODEL_PORT=$backend_port bash deploy/final_natural_model.sh &
model_pid=$!
"$PYTHON_BIN" -m sharedsandbox.model_lanes_proxy --backend-port "$backend_port" \
  --generation-port "$generation_port" --scheduler-port "${SCHEDULER_MODEL_PORT:-18083}" &
proxy_pid=$!
wait -n "$model_pid" "$proxy_pid"
exit 1
