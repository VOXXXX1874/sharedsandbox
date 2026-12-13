#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
baseline=${1:?usage: run_final_agent_when_resources.sh BASELINE_LABEL AGENT_LABEL WAIT_JOB}
agent=${2:?}
wait_job=${3:?}
[[ "$baseline" =~ ^[a-zA-Z0-9_-]+$ && "$agent" =~ ^[a-zA-Z0-9_-]+$ && "$wait_job" =~ ^[0-9]+$ ]]
[[ ! -e "artifacts/$agent" && ! -e "runtime/$agent" && ! -e "runtime/$agent-model" ]]
exec >>"runtime/$agent-resource-wait.log" 2>&1
exec 9>"runtime/$agent-deferred.lock"
flock -n 9
printf '%s Waiting for protected job %s to become terminal; no experiment GPUs retained.\n' "$(date -Is)" "$wait_job"
while true; do
  if ! queued=$(squeue -h -j "$wait_job" -o '%i|%T|%e'); then
    queued=
  fi
  if [[ -z "$queued" ]]; then
    if ! accounting=$(sacct -X -j "$wait_job" --noheader --parsable2 --format=JobID,State); then
      sleep 300
      continue
    fi
    state=$(printf '%s\n' "$accounting" | awk -F'|' -v job="$wait_job" '$1 == job {print $2}')
    case "$state" in
      COMPLETED|CANCELLED*|TIMEOUT|FAILED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE)
        break ;;
      *) sleep 300; continue ;;
    esac
  fi
  end=${queued##*|}
  delay=1800
  if [[ -n "$end" && "$end" != Unknown && "$end" != N/A ]]; then
    if end_seconds=$(date -d "$end" +%s); then
      remaining=$((end_seconds - $(date +%s) + 60))
      if ((remaining > 0 && remaining < delay)); then delay=$remaining; fi
    fi
  fi
  sleep "$delay"
done
printf '%s Protected job %s is terminal (%s); requesting a fresh matching execution allocation.\n' "$(date -Is)" "$wait_job" "$state"
export FINAL_SCHEDULER_NODE=${FINAL_SCHEDULER_NODE:-gpu28}
export FINAL_SCHEDULER_QOS=${FINAL_SCHEDULER_QOS:-gpu}
export FINAL_SCHEDULER_PARTITION=${FINAL_SCHEDULER_PARTITION:-gpu_24h}
fresh_slurm_job salloc --account=gpu --qos=gpu --partition=gpu_24h --nodes=1 --ntasks=2 \
  --cpus-per-task=6 --gpus-per-node=2 --time=24:00:00 -w projgpu35 \
  bash -c 'export ALLOCATION="$SLURM_JOB_ID"; exec bash scripts/run_final_natural_baseline.sh "$@"' \
  final-natural-allocation "$agent" agent "$baseline"
