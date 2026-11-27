# PRO 6000：模型服务与手动实验配置

使用两张 96 GB RTX PRO 6000 Blackwell，一张推理、一张执行。先按
[实验生命周期](EXPERIMENT_LIFECYCLE.md) 准备数据并申请资源，再按以下步骤启动模型。
3090 使用独立的 [操作流程](RTX3090_DEMO.md)。

## 启动示例

以下是 **96 GB PRO 6000 的默认实验参数**，从仓库根目录执行；不是 3090 的推荐值：

```bash
VLLM_MAX_MODEL_LEN=131072 \
VLLM_GPU_MEMORY_UTILIZATION=0.85 \
VLLM_KV_CACHE_DTYPE=auto \
VLLM_MAX_NUM_SEQS=8 \
VLLM_REASONING_PARSER=qwen3 \
  bash scripts/serve_model.sh > runtime/model-service.log 2>&1 &
bash scripts/probe_model.sh
```

| 示例参数 | 作用 | 调整时检查 |
| --- | --- | --- |
| `VLLM_MAX_MODEL_LEN` | 模型上下文上限 | 调度提示与回复是否装得下；不能只以短探针为准 |
| `VLLM_GPU_MEMORY_UTILIZATION` | 模型卡的显存使用比例 | 是推理卡设置，不会限制另一张训练卡 |
| `VLLM_KV_CACHE_DTYPE` | KV cache 类型 | 必须与所用模型、镜像和硬件兼容 |
| `VLLM_MAX_NUM_SEQS` | 最大活跃序列数 | 与上下文、可用显存共同决定可运行配置 |
| `VLLM_REASONING_PARSER` | reasoning 解析方式 | 随模型核对，空字符串表示不传此参数 |
| `VLLM_CUDA_COMPAT` | 默认 0；设为 1 时优先使用镜像内 `/usr/local/cuda/compat` | 仅在实际 GPU 张量探针证明可用后启用，不全局覆盖驱动库 |

2026-11-24 在 `projgpu39` 上发现当前 v0.29.0 镜像是 PyTorch 2.13.0+cu130，
默认注入的宿主驱动只报告 CUDA 12.8，导致模型初始化失败。该节点已通过镜像内兼容库的 GPU 张量探针；
本轮使用 `VLLM_CUDA_COMPAT=1 bash scripts/serve_model.sh`。其他节点/镜像不可直接外推，
也不要修改训练镜像或系统驱动来修复模型服务。

更换模型时同步更新模型 ID、该模型自己的 revision 和服务别名；不要沿用旧模型的 commit。
`MODEL_REVISION=""` 会省略 revision 参数，但正式实验应固定所选模型的 revision。
不同模型可能还需要修改 `deploy/model_step.sh` 中的其他参数，不能保证只改上述变量就能兼容。

## 健康检查与服务生命周期

启动脚本申请独立 GPU step，按实际可见设备识别 UUID，并在 Singularity 内用 `HF_HOME` 加载模型。
API token 在 `runtime/model/token`，它不是 Hugging Face 凭证；Slurm 身份和 GPU 写入 `runtime/model/step.json`。
探针先等待健康端点，再验证算术、Python 语法和 JSON 输出，结果写入 `runtime/model/probes.json`。

启动失败看 `runtime/model-service.log`，不要继续启动 agent 池；探针通过也不表示真实的长调度提示
一定能装入上下文。模型服务不会因任务窗口结束而停止。换模型或参数时先取消旧 step，再启动新服务；
身份校验与清理方法见 [停止与清理](EXPERIMENT_LIFECYCLE.md#5-停止与清理)。

## 运行执行池与任务

模型探针通过后，回到 [启动资源池](EXPERIMENT_LIFECYCLE.md#3-单独启动资源池)，
选择固定容量或 agent，用新 label 手动启动；然后 [生成和运行任务](EXPERIMENT_LIFECYCLE.md#4-生成任务并运行)。
本页不预先固定实验矩阵。历史十二任务、144 epochs、容量和 CPU/RAM 预算，以及每个对照的操作条件，
见 [Blackwell 实验报告](../findings/FIXED_WORKLOAD_SCHEDULING.md#手动复现本报告)。

模型身份与路径配置在 `.env.local`；vLLM 参数仅在本次启动命令中设置。
配置覆盖规则、池参数表和结果比较统一见 [实验生命周期](EXPERIMENT_LIFECYCLE.md#配置来源与覆盖规则)。
