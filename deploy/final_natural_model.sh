#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/common.sh"
directory=${MODEL_RUNTIME_DIR:?}
mkdir -p "$directory/cache"
(umask 077; openssl rand -hex 32 > "$directory/token")
actual=$("$PYTHON_BIN" -c 'from sharedsandbox.slurm_gpu import step_gpu_uuids; devices = step_gpu_uuids(); assert len(devices) == 2, devices; print(",".join(devices))')
jq -n --arg job "$SLURM_JOB_ID" --arg node "$(hostname)" --arg gpus "$actual" \
  '{job_id:$job,hostname:$node,gpu_uuids:($gpus|split(","))}' > "$directory/step.json"
exec singularity exec --nv --cleanenv \
  --env VLLM_WORKER_MULTIPROC_METHOD=spawn --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env NCCL_P2P_DISABLE=1 --env NCCL_IB_DISABLE=1 --env VLLM_CACHE_ROOT="$directory/cache" \
  --env HF_HOME="$HF_HOME" --env CUDA_VISIBLE_DEVICES="$actual" \
  -B "$PROJECT_ROOT:$PROJECT_ROOT" -B "$ASSET_BIND_ROOT:$ASSET_BIND_ROOT" -B "$HF_HOME:$HF_HOME" \
  assets/vllm.sif vllm serve "$MODEL_ID" --revision "$MODEL_REVISION" --served-model-name "$MODEL_NAME" \
  --host "$MODEL_HOST" --port "$MODEL_PORT" --api-key "$(cat "$directory/token")" \
  --tensor-parallel-size 2 --disable-custom-all-reduce --max-model-len 65536 --gpu-memory-utilization 0.93 \
  --kv-cache-dtype fp8_e5m2 --enforce-eager --limit-mm-per-prompt '{"image":0,"video":0}' \
  --max-num-seqs 8 --reasoning-parser qwen3
