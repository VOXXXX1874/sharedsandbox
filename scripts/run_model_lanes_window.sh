#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?}" "${MODEL_RUNTIME_DIR:?}"
label=${1:?usage: run_model_lanes_window.sh LABEL mixed|random|same agent|colocated}
case ${2:?} in
  mixed) pattern=(aerial-cactus-identification jigsaw-toxic-comment-classification-challenge) ;;
  random) pattern=(spooky-author-identification leaf-classification aerial-cactus-identification leaf-classification) ;;
  same) pattern=(aerial-cactus-identification) ;;
  *) exit 2 ;;
esac
mode=${3:?}
fixed_capacity=${4:-8}
[[ "$mode" == agent || "$mode" == colocated ]]
[[ "$fixed_capacity" == 8 || ( "$mode" == colocated && "$fixed_capacity" == 4 ) ]]
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ && ! -e "runtime/$label" && ! -e "artifacts/$label" ]]
tasks=()
for ((index=0; index<16; index++)); do
  tasks+=("${pattern[index % ${#pattern[@]}]}")
done
export SHAREDSANDBOX_ENV_FILE=/dev/null POOL_CPUS=8 POOL_GPUS=1 POOL_CPUS_PER_EXECUTION=1
export POOL_MAX_CAPACITY=8 POOL_COLOCATED_CAPACITY="$fixed_capacity" POOL_AGENT_PROMPT_VARIANT=capacity_consistent
export POOL_AGENT_INTERVAL_SECONDS=3 POOL_AGENT_MAX_OUTPUT_TOKENS=1536 POOL_AGENT_REQUEST_TIMEOUT_SECONDS=120
export POOL_HOST_MEMORY_MIB=32768 POOL_HOST_AVAILABLE_MIB=4096 POOL_GPU_HEADROOM_MIB=8192
export MODEL_URL="http://127.0.0.1:$MODEL_PORT/v1" MODEL_TOKEN_FILE="$MODEL_RUNTIME_DIR/token"
srun_step=(/usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive --ntasks=1 --cpus-per-task=1 --gres=gpu:0)
bash scripts/serve_pool.sh "$mode" "$label" >"runtime/$label-pool.log" 2>&1 &
pool_pid=$!
cleanup() {
  kill "$pool_pid" 2>/dev/null || true
  wait "$pool_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for ((second=0; second<240; second++)); do
  [[ ! -f "runtime/$label/step.json" ]] || break
  kill -0 "$pool_pid"
  sleep 1
done
[[ -f "runtime/$label/step.json" ]]
snapshot() {
  "${srun_step[@]}" bash -c '
    set -eu
    curl --noproxy "*" --max-time 10 -fsS "http://127.0.0.1:$MODEL_PORT/metrics"
    if [[ "${MODEL_LANES:-shared}" == split ]]; then
      echo "# SCHEDULER ENDPOINT"
      curl --noproxy "*" --max-time 10 -fsS "http://127.0.0.1:${SCHEDULER_MODEL_PORT:-18081}/metrics"
    fi' >"runtime/$label-metrics-$1.prom"
}
snapshot before
"${srun_step[@]}" --time=03:10:00 --job-name="$label-client" "$PYTHON_BIN" \
  -m sharedsandbox.experiments.search_window --directory "runtime/$label" --output "artifacts/$label" \
  --pool-url "https://localhost:$POOL_PORT" --model-url "$MODEL_URL" --tasks "${tasks[@]}" \
  --seed 142 --resource-profile natural --timeout 300 --steps 64 --budget 10080 --wall-seconds 10800 \
  >"runtime/$label-search.log" 2>&1
snapshot after
cp "runtime/$label-metrics-before.prom" "runtime/$label-metrics-after.prom" "artifacts/$label/"
for lane in . scheduler; do
  record="$MODEL_RUNTIME_DIR/$lane/step.json"
  if [[ -f "$record" ]]; then
    cp "$record" "artifacts/$label/model-step-${lane//./generation}.json"
  fi
done
"$PYTHON_BIN" -m sharedsandbox.experiments.analyze_search "artifacts/$label" --output "artifacts/$label/analysis.json"
