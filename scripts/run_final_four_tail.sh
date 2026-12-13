#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
exec 9>runtime/final-four-tail.lock
flock -n 9
baseline=final-mixed-fixed8-38166
prefix=final-mixed-agent-38166
export POOL_AGENT_INTERVAL_SECONDS=1 POOL_AGENT_MAX_OUTPUT_TOKENS=3072 POOL_AGENT_REQUEST_TIMEOUT_SECONDS=120
export FINAL_SCHEDULER_NODE=gpu35 FINAL_SCHEDULER_TRANSPORT=direct FINAL_AGENT_VARIANT=compact_aggressive
verify() {
  local dir=artifacts/$1
  [[ ! -e $dir/invalid.json && ! -e $dir/unsafe_health.json ]]
  [[ $(find "$dir/searches" -path '*/checkpoint/journal.jsonl' | wc -l) == 16 ]]
  jq -e 'length == 16 and all(.[]; .returncode == 0 or .wall_stopped == true)' "$dir/searches.json" >/dev/null
  jq -e 'length > 0 and all(.[]; .result.cleanup_verified == true)' "$dir/executions.json" >/dev/null
  jq -es 'map(del(.directory,.output,.model_url,.pool_url)) | .[0] == .[1]' "artifacts/$baseline/plan.json" "$dir/plan.json" >/dev/null
  jq -ce '.windows[0] | {directory,valid_nodes,searches_with_solution,candidate_states,scheduler,agent_gpu_ooms}' "$dir/analysis.json"
}
run_window() {
  local label=$prefix-$1
  export POOL_AGENT_ACTION_WIRE=$2
  date -Is
  squeue -u "$USER"
  squeue -w gpu35,projgpu35
  [[ ! -e artifacts/$label && ! -e runtime/$label && ! -e runtime/$label-model ]]
  fresh_slurm_job salloc --account=gpu --qos=gpu --partition=gpu_24h --nodes=1 --ntasks=2 \
    --cpus-per-task=6 --gpus-per-node=2 --time=24:00:00 -w projgpu35 \
    bash -c 'export ALLOCATION="$SLURM_JOB_ID"; exec bash scripts/run_final_natural_baseline.sh "$@"' \
    final-four "$label" agent "$baseline" >"runtime/$label-launch.log" 2>&1
  verify "$label"
}
verify "$prefix-f1-fast"
eligible=(artifacts/"$prefix"-{f1-fast,f2-alias}/analysis.json)
if [[ ${1:-} == --resume-after-invalid-f3 ]]; then
  verify "$prefix-f2-alias"
  failed=artifacts/$prefix-f3-brief
  [[ -s $failed/invalid.json && ! -e $failed/unsafe_health.json ]]
  jq -e 'length > 0 and all(.[]; .result.cleanup_verified == true)' "$failed/executions.json" >/dev/null
else
  run_window f2-alias alias
  run_window f3-brief brief
  eligible+=(artifacts/"$prefix"-f3-brief/analysis.json)
fi
best=$(jq -sr 'map(.windows[0]) | map(select(.scheduler.model_failures == 0)) | max_by([.valid_nodes,.searches_with_solution,.candidate_states.succeeded]) | .directory' "${eligible[@]}")
case "$best" in
  *-f1-fast) mode=full ;;
  *-f2-alias) mode=alias ;;
  *-f3-brief) mode=brief ;;
  *) exit 1 ;;
esac
run_window f4-repeat "$mode"
date -Is
