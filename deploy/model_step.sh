#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/common.sh"
actual=$("$PYTHON_BIN" -m sharedsandbox.slurm_gpu)
directory=${MODEL_RUNTIME_DIR:-$PROJECT_ROOT/runtime/model}
mkdir -p "$directory"/cache/{vllm,triton,torch}
if [[ ! -f "$directory/token" ]]; then
  (umask 077; openssl rand -hex 32 > "$directory/token")
fi
"$PYTHON_BIN" - "$directory" "$actual" <<'PY'
import json
import os
from pathlib import Path
import sys

directory = Path(sys.argv[1])
temporary = directory / f".step-{os.getpid()}.json"
temporary.write_text(json.dumps({"job_id": os.environ["SLURM_JOB_ID"],
                                 "step_id": os.environ["SLURM_STEP_ID"], "gpu_uuid": sys.argv[2]}))
temporary.replace(directory / "step.json")
PY
model_arguments=()
container_environment=()
if [[ "${VLLM_CUDA_COMPAT:-0}" == 1 ]]; then
  container_environment+=(--env LD_LIBRARY_PATH=/usr/local/cuda/compat:/.singularity.d/libs)
fi
if [[ "${VLLM_OFFLINE:-0}" == 1 ]]; then
  container_environment+=(--env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1)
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
  --env VLLM_CACHE_ROOT="$directory/cache/vllm" \
  --env TRITON_HOME="$directory/cache/triton" \
  --env TORCH_HOME="$directory/cache/torch" \
  --env HF_HOME="$HF_HOME" --env CUDA_VISIBLE_DEVICES="$actual" \
  -B "$PROJECT_ROOT:$PROJECT_ROOT" -B "$ASSET_BIND_ROOT:$ASSET_BIND_ROOT" -B "$HF_HOME:$HF_HOME" \
  assets/vllm.sif vllm serve "$MODEL_ID" "${model_arguments[@]}" \
  --served-model-name "$MODEL_NAME" --host "${MODEL_HOST:-0.0.0.0}" --port "$MODEL_PORT" \
  --api-key "$(cat "$directory/token")" --tensor-parallel-size 1 \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-131072}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.85}" \
  --kv-cache-dtype "${VLLM_KV_CACHE_DTYPE:-auto}" \
  --enforce-eager --limit-mm-per-prompt '{"image":0,"video":0}' \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-8}"
