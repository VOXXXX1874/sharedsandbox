#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?}"
label=${1:?usage: run_final_natural_baseline.sh LABEL [colocated|agent [BASELINE_LABEL]]}
mode=${2:-colocated}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]]
[[ "$mode" == colocated || "$mode" == agent ]]
[[ ! -e "artifacts/$label" && ! -e "runtime/$label" ]]
export SHAREDSANDBOX_ENV_FILE=/dev/null
export MODEL_RUNTIME_DIR="$PROJECT_ROOT/runtime/$label-model"
export MODEL_PORT=${FINAL_MODEL_PORT:-18082} MODEL_HOST=0.0.0.0
export MODEL_URL="http://gpu35:$MODEL_PORT/v1" MODEL_TOKEN_FILE="$MODEL_RUNTIME_DIR/token"
export POOL_GPUS=2 POOL_CPUS=11 POOL_CPUS_PER_EXECUTION=1 POOL_MAX_CAPACITY=8 POOL_COLOCATED_CAPACITY=8
export SEARCH_HARDWARE='one shared NVIDIA RTX 4090 with 24 GiB VRAM and one CPU thread; each candidate uses only one GPU from a two-GPU pool'
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY=localhost,127.0.0.1,gpu35 no_proxy=localhost,127.0.0.1,gpu35
if [[ "$mode" == agent ]]; then
  baseline=${3:?agent mode requires a completed baseline label}
  [[ "$baseline" =~ ^[a-zA-Z0-9_-]+$ ]]
  baseline_dir="artifacts/$baseline"
  [[ -s "$baseline_dir/summary.json" && ! -e "$baseline_dir/invalid.json" && ! -e "$baseline_dir/unsafe_health.json" ]]
  jq -e 'length > 0 and all(.[]; .result.cleanup_verified == true)' "$baseline_dir/executions.json" >/dev/null
  matched_wall=$(jq -er '.wall_seconds | numbers' "$baseline_dir/plan.json")
  matched_budget=$(jq -er '.budget | numbers' "$baseline_dir/plan.json")
  [[ "$matched_wall" =~ ^[0-9]+$ && "$matched_budget" =~ ^[0-9]+$ ]]
  ((matched_budget > 0 && matched_budget < matched_wall && matched_wall <= 10800))
  export SCHEDULER_MODEL_PORT=${SCHEDULER_MODEL_PORT:-18083}
  scheduler_transport=${FINAL_SCHEDULER_TRANSPORT:-direct}
  [[ "$scheduler_transport" == direct || "$scheduler_transport" == slurm ]]
  scheduler_host=${FINAL_SCHEDULER_NODE:-gpu35}
  if [[ "$scheduler_transport" == slurm ]]; then scheduler_host=127.0.0.1; fi
  export SCHEDULER_MODEL_URL="http://$scheduler_host:$SCHEDULER_MODEL_PORT/v1"
  unset SCHEDULER_MODEL_JOB_ID SCHEDULER_MODEL_RELAY_DIRECTORY
  export SCHEDULER_MODEL_TOKEN_FILE="$MODEL_TOKEN_FILE"
  [[ "$SCHEDULER_MODEL_URL" != "$MODEL_URL" ]]
  export MODEL_LANES=split POOL_AGENT_PROMPT_VARIANT=${FINAL_AGENT_VARIANT:-compact_aggressive}
  export POOL_WORKLOAD_PROFILE_FILE=${POOL_WORKLOAD_PROFILE_FILE:-$PROJECT_ROOT/artifacts/final-natural-history-20261212/profiles-curves.json}
  [[ -s "$POOL_WORKLOAD_PROFILE_FILE" ]]
else
  export MODEL_LANES=shared
fi
step=(env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive --ntasks=1 --cpus-per-task=1 --gres=gpu:0)
"${step[@]}" bash -o pipefail -c 'singularity version; singularity exec --help | grep -F -- --no-mount >/dev/null' || {
  echo 'Execution node requires Singularity with --no-mount support; no model job was started.' >&2
  exit 1
}
while true; do
  if ! existing_model_jobs=$(squeue -h -u "$USER" -q csci5540 -o '%i'); then
    sleep 60
    continue
  fi
  [[ -n "$existing_model_jobs" ]] || break
  sleep 300
done
mkdir "$MODEL_RUNTIME_DIR"
model_launcher=deploy/final_natural_model.sh
if [[ "$mode" == agent ]]; then model_launcher=deploy/final_natural_lanes.sh; fi
fresh_slurm_job \
  srun --ntasks=1 -c 32 --account gpu --qos csci5540 -p csci5540 --gres=gpu:2 -w gpu35 --time=03:00:00 \
  --job-name="$label-model" bash "$model_launcher" >"$MODEL_RUNTIME_DIR/vllm.log" 2>&1 &
model_pid=$!
pool_pid=
scheduler_pid=
relay_pid=
cleanup() {
  if [[ -n "$pool_pid" ]]; then kill "$pool_pid" 2>/dev/null || true; wait "$pool_pid" || true; fi
  if [[ -n "$relay_pid" ]]; then kill "$relay_pid" 2>/dev/null || true; wait "$relay_pid" || true; fi
  for cleanup_name in "$label-model" "$label-scheduler"; do
    while read -r cleanup_job actual_name; do
      if [[ "$cleanup_job" =~ ^[0-9]+$ && "$actual_name" == "$cleanup_name" ]]; then
        scancel "$cleanup_job" || true
      fi
    done < <(squeue -h -u "$USER" -n "$cleanup_name" -o '%i %j')
  done
  kill "$model_pid" 2>/dev/null || true
  if [[ -n "$scheduler_pid" ]]; then kill "$scheduler_pid" 2>/dev/null || true; wait "$scheduler_pid" || true; fi
  wait "$model_pid" || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
scheduler_is_ready() {
  [[ "$mode" == agent ]] || return 0
  local scheduler_record="$MODEL_RUNTIME_DIR/step.json"
  [[ -s "$SCHEDULER_MODEL_TOKEN_FILE" && -s "$scheduler_record" ]] || return 1
  if [[ "$scheduler_transport" == slurm ]]; then
    local scheduler_allocation
    scheduler_allocation=$(jq -er '.job_id' "$scheduler_record") || return 1
    [[ "$scheduler_allocation" =~ ^[0-9]+$ ]] || return 1
    "$PYTHON_BIN" -m sharedsandbox.model_transport --url "$SCHEDULER_MODEL_URL" \
      --token-file "$SCHEDULER_MODEL_TOKEN_FILE" --timeout 5 --health --job-id "$scheduler_allocation" \
      >/dev/null 2>&1 || return 1
    export SCHEDULER_MODEL_JOB_ID="$scheduler_allocation"
  else
    curl --noproxy '*' -fsS --max-time 3 "${SCHEDULER_MODEL_URL%/v1}/health" >/dev/null 2>&1 || return 1
  fi
}
ready=0
for ((attempt=0; attempt<180; attempt++)); do
  kill -0 "$model_pid"
  if [[ -n "$scheduler_pid" ]]; then kill -0 "$scheduler_pid"; fi
  if [[ -s "$MODEL_TOKEN_FILE" ]] && curl --noproxy '*' -fsS --max-time 3 "${MODEL_URL%/v1}/health" >/dev/null 2>&1; then
    if scheduler_is_ready; then
      ready=1
      break
    fi
  fi
  sleep 5
done
((ready))
if [[ "$mode" == agent && "$scheduler_transport" == slurm ]]; then
  export SCHEDULER_MODEL_RELAY_DIRECTORY="$PROJECT_ROOT/runtime/$label-scheduler/rpc"
  "$PYTHON_BIN" -m sharedsandbox.model_transport --url "$SCHEDULER_MODEL_URL" \
    --token-file "$SCHEDULER_MODEL_TOKEN_FILE" --job-id "$SCHEDULER_MODEL_JOB_ID" \
    --timeout "${POOL_AGENT_REQUEST_TIMEOUT_SECONDS:-120}" --serve-relay "$SCHEDULER_MODEL_RELAY_DIRECTORY" \
    >"$PROJECT_ROOT/runtime/$label-scheduler/relay.log" 2>&1 &
  relay_pid=$!
  for ((attempt=0; attempt<100; attempt++)); do
    [[ ! -s "$SCHEDULER_MODEL_RELAY_DIRECTORY/service.json" ]] || break
    kill -0 "$relay_pid"
    sleep .1
  done
  [[ -s "$SCHEDULER_MODEL_RELAY_DIRECTORY/service.json" ]]
fi
if [[ "$mode" == agent ]]; then
  "${step[@]}" "$PYTHON_BIN" deploy/probe_final_scheduler.py >"$MODEL_RUNTIME_DIR/scheduler-probe.json"
fi
"${step[@]}" bash -c 'curl --noproxy "*" -fsS --max-time 20 "$MODEL_URL/models" -H "Authorization: Bearer $(cat "$MODEL_TOKEN_FILE")"' >"$MODEL_RUNTIME_DIR/probe.json"
bash scripts/serve_pool.sh "$mode" "$label" >"runtime/$label-pool.log" 2>&1 &
pool_pid=$!
for ((attempt=0; attempt<240; attempt++)); do
  [[ ! -f "runtime/$label/step.json" ]] || break
  kill -0 "$pool_pid"
  sleep 1
done
[[ -f "runtime/$label/step.json" ]]
model_job=$(jq -r .job_id "$MODEL_RUNTIME_DIR/step.json")
model_end=$(squeue -h -j "$model_job" -o '%e')
remaining=$(( $(date -d "$model_end" +%s) - $(date +%s) - 180 ))
((remaining >= 9600))
wall=$((remaining < 10200 ? remaining : 10200))
budget=$((wall - 120))
if [[ "$mode" == agent ]]; then
  scheduler_step="$MODEL_RUNTIME_DIR/step.json"
  scheduler_job=$(jq -er '.job_id' "$scheduler_step")
  [[ "$scheduler_job" =~ ^[0-9]+$ ]]
  scheduler_end=$(squeue -h -j "$scheduler_job" -t RUNNING -o '%e')
  [[ -n "$scheduler_end" ]]
  scheduler_remaining=$(( $(date -d "$scheduler_end" +%s) - $(date +%s) - 180 ))
  if ((scheduler_remaining < matched_wall)); then
    echo "Scheduler allocation cannot cover the matched ${matched_wall}s search window." >&2
    exit 1
  fi
  if ((remaining < matched_wall)); then
    echo "Model allocation cannot cover the matched ${matched_wall}s search window." >&2
    exit 1
  fi
  wall=$matched_wall
  budget=$matched_budget
fi
tasks=()
for ((index=0; index<8; index++)); do tasks+=(aerial-cactus-identification jigsaw-toxic-comment-classification-challenge); done
"${step[@]}" --job-name="$label-client" "$PYTHON_BIN" -m sharedsandbox.experiments.search_window \
  --directory "runtime/$label" --output "artifacts/$label" --pool-url "https://localhost:$POOL_PORT" \
  --model-url "$MODEL_URL" --tasks "${tasks[@]}" --seed 142 --resource-profile natural \
  --timeout 300 --steps 64 --budget "$budget" --wall-seconds "$wall" >"runtime/$label-search.log" 2>&1
cp "$MODEL_RUNTIME_DIR/step.json" "artifacts/$label/model-step-generation.json"
if [[ "$mode" == agent ]]; then
  cp "$scheduler_step" "artifacts/$label/model-step-scheduler.json"
  cp "$MODEL_RUNTIME_DIR/scheduler-probe.json" "artifacts/$label/"
  jq -n --arg transport "$scheduler_transport" --arg host "${FINAL_SCHEDULER_NODE:-gpu35}" \
    --arg url "$SCHEDULER_MODEL_URL" --arg job "$scheduler_job" \
    --arg relay "${SCHEDULER_MODEL_RELAY_DIRECTORY:-}" \
    '{transport:$transport,host:$host,model_url:$url,job_id:$job,relay_directory:$relay}' >"artifacts/$label/scheduler-transport.json"
fi
"$PYTHON_BIN" -m sharedsandbox.experiments.analyze_search "artifacts/$label" --output "artifacts/$label/analysis.json"
