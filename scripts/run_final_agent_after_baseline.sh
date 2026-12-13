#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${ALLOCATION:?}"
baseline=${1:?usage: run_final_agent_after_baseline.sh BASELINE_LABEL AGENT_LABEL}
agent=${2:?}
[[ "$baseline" =~ ^[a-zA-Z0-9_-]+$ && "$agent" =~ ^[a-zA-Z0-9_-]+$ ]]
directory="artifacts/$baseline"
exec 9>"runtime/$agent-handoff.lock"
flock -n 9
model_job=$(jq -er '.job_id' "runtime/$baseline-model/step.json")
[[ "$model_job" =~ ^[0-9]+$ ]]
for ((attempt=0; attempt<720; attempt++)); do
  [[ ! -e "$directory/invalid.json" && ! -e "$directory/unsafe_health.json" ]]
  [[ "$(squeue -h -j "$ALLOCATION" -o '%T')" == RUNNING ]]
  if [[ -z "$(squeue -h -j "$model_job" -o '%i')" ]]; then
    if [[ -s "$directory/analysis.json" ]]; then
      active_steps=$(squeue --steps -h -j "$ALLOCATION" -o '%i')
      if [[ -z "$(printf '%s\n' "$active_steps" | grep -ivE '(\.(extern|batch)$|^$)' || true)" ]]; then
        exec bash scripts/run_final_natural_baseline.sh "$agent" agent "$baseline"
      fi
    else
      echo 'Baseline model stopped without a completed analysis; not starting agent.' >&2
      exit 1
    fi
  fi
  sleep 20
done
echo 'Timed out waiting for the baseline handoff.' >&2
exit 1
