#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
label=${1:?usage: serve_final_scheduler.sh LABEL}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]]
export SHAREDSANDBOX_ENV_FILE=/dev/null
export MODEL_RUNTIME_DIR="$PROJECT_ROOT/runtime/$label-scheduler"
export MODEL_ID=cyankiwi/Qwen3.8-27B-AWQ-INT4
export MODEL_REVISION=e3a700906e6a73ba4290b1873dc2ba8198527ab5
export VLLM_OFFLINE=1
export MODEL_NAME=${SCHEDULER_MODEL_NAME:-qwen3.8-27b}
export MODEL_HOST=0.0.0.0 MODEL_PORT=${SCHEDULER_MODEL_PORT:-18083}
export VLLM_MAX_MODEL_LEN=32768 VLLM_GPU_MEMORY_UTILIZATION=0.97
export VLLM_KV_CACHE_DTYPE=fp8_e5m2 VLLM_MAX_NUM_SEQS=1 VLLM_REASONING_PARSER=qwen3
mkdir "$MODEL_RUNTIME_DIR"
fresh_slurm_job \
  srun --account=gpu --qos="${FINAL_SCHEDULER_QOS:-csci5540}" --partition="${FINAL_SCHEDULER_PARTITION:-csci5540}" --nodelist="${FINAL_SCHEDULER_NODE:-gpu35}" \
  --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=03:00:00 \
  --job-name="$label-scheduler" bash deploy/model_step.sh >"$MODEL_RUNTIME_DIR/vllm.log" 2>&1
