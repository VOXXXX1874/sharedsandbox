#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/common.sh"
actual=$("$PYTHON_BIN" -m sharedsandbox.slurm_gpu)
mkdir -p runtime/model/cache/{vllm,triton,torch}
"$PYTHON_BIN" -c 'import json,os,sys; from pathlib import Path; Path("runtime/model/step.json").write_text(json.dumps({"job_id":os.environ["SLURM_JOB_ID"],"step_id":os.environ["SLURM_STEP_ID"],"gpu_uuid":sys.argv[1]}))' "$actual"
model_arguments=()
container_environment=()
if [[ "${VLLM_CUDA_COMPAT:-0}" == 1 ]]; then
  container_environment+=(--env LD_LIBRARY_PATH=/usr/local/cuda/compat:/.singularity.d/libs)
fi
if [[ -n "$MODEL_REVISION" ]]; then
  model_arguments+=(--revision "$MODEL_REVISION")
fi
if [[ -n "${VLLM_REASONING_PARSER-qwen3}" ]]; then
  model_arguments+=(--reasoning-parser "${VLLM_REASONING_PARSER-qwen3}")
fi
exec singularity exec --nv --cleanenv \
  "${container_environment[@]}" \
  --env VLLM_WORKER_MULTIPROC_METHOD=spawn \
  --env VLLM_CACHE_ROOT="$PROJECT_ROOT/runtime/model/cache/vllm" \
  --env TRITON_HOME="$PROJECT_ROOT/runtime/model/cache/triton" \
  --env TORCH_HOME="$PROJECT_ROOT/runtime/model/cache/torch" \
  --env HF_HOME="$HF_HOME" --env CUDA_VISIBLE_DEVICES="$actual" \
  -B "$PROJECT_ROOT:$PROJECT_ROOT" -B "$ASSET_BIND_ROOT:$ASSET_BIND_ROOT" -B "$HF_HOME:$HF_HOME" \
  assets/vllm.sif vllm serve "$MODEL_ID" "${model_arguments[@]}" \
  --served-model-name "$MODEL_NAME" --host 0.0.0.0 --port "$MODEL_PORT" \
  --api-key "$(cat runtime/model/token)" --tensor-parallel-size 1 \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-131072}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.85}" \
  --kv-cache-dtype "${VLLM_KV_CACHE_DTYPE:-auto}" \
  --enforce-eager --limit-mm-per-prompt '{"image":0,"video":0}' \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-8}"
