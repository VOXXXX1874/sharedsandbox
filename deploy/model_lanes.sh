#!/usr/bin/env bash
set -euo pipefail

directory=${MODEL_RUNTIME_DIR:?}
scheduler_port=${SCHEDULER_MODEL_PORT:-18081}
generation_port=$MODEL_PORT
if [[ "$scheduler_port" == "$generation_port" ]]; then
  echo 'Generation and scheduler ports must differ' >&2
  exit 1
fi
pids=()
cleanup() {
  if ((${#pids[@]})); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

wait_ready() {
  local port=$1 pid=$2 lane=$3 deadline=$((SECONDS + 900))
  while ((SECONDS < deadline)) && kill -0 "$pid" 2>/dev/null; do
    if curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      return
    fi
    sleep 5
  done
  echo "$lane model failed to become ready; see $directory/$lane.log" >&2
  return 1
}

"$PYTHON_BIN" - "$scheduler_port" "$generation_port" <<'PY'
import socket
import sys

for port in sys.argv[1:]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", int(port)))
PY

export SHAREDSANDBOX_ENV_FILE=/dev/null MODEL_HOST=127.0.0.1
MODEL_PORT=$scheduler_port MODEL_RUNTIME_DIR="$directory/scheduler" \
  VLLM_GPU_MEMORY_UTILIZATION=${SCHEDULER_VLLM_GPU_MEMORY_UTILIZATION:-0.35} \
  VLLM_MAX_MODEL_LEN=${SCHEDULER_VLLM_MAX_MODEL_LEN:-81920} VLLM_MAX_NUM_SEQS=1 \
  bash deploy/model_step.sh >"$directory/scheduler.log" 2>&1 &
pids+=("$!")
wait_ready "$scheduler_port" "${pids[0]}" scheduler

VLLM_GPU_MEMORY_UTILIZATION=${GENERATION_VLLM_GPU_MEMORY_UTILIZATION:-0.58} \
  VLLM_MAX_NUM_SEQS=${GENERATION_VLLM_MAX_NUM_SEQS:-7} \
  bash deploy/model_step.sh >"$directory/generation.log" 2>&1 &
pids+=("$!")
wait_ready "$generation_port" "${pids[1]}" generation
wait -n "${pids[@]}" || true
echo 'A model lane exited unexpectedly' >&2
exit 1
