# 两张 RTX 3090：单卡 27B 服务与单卡执行池

本流程使用两张 24 GiB RTX 3090：第一张只运行 vLLM，第二张运行候选程序。
不是 tensor parallel=2，也不把推理卡显存算入执行池容量。2026-10-31 在课程分区实际验证了
单卡权重加载及算术、Python、JSON 三项 API 探针；调度比较结果单独记录在 findings。

## 1. 申请与检查资源

自行选择有权限且有空闲卡的 account、partition、QoS，申请至少两张卡；时间按实验规模申请，
不要复用文档里的历史 job ID。课程 allocation 可能仅有三小时。

```bash
salloc --account=<account> --partition=<partition> --qos=<qos> \
  --gres=gpu:2 --cpus-per-task=32 --time=03:00:00
export ALLOCATION="$SLURM_JOB_ID"
nvidia-smi
scontrol show job "$ALLOCATION"
```

正常情况下沿用 [分阶段流程](EXPERIMENT_LIFECYCLE.md)，给模型和池分别创建一个 GPU step。
如果已经通过 `srun --pty` 进入占用全部资源的交互式 step，老 Slurm 可能无法再创建子 step，
并且不支持 `--overlap`。此时可以在**当前 step** 内启动隔离的进程，不要结束承载当前 shell 的 step：

```bash
source scripts/common.sh
export SHAREDSANDBOX_ENV_FILE=/dev/null
export IN_CURRENT_SLURM_STEP=1
printf 'GPU entries: %s\n' "$CUDA_VISIBLE_DEVICES"
taskset -pc $$
```

先读取实际可见 GPU 和 CPU affinity，再选互不重叠的集合。下面仅示范本次节点的映射，
其他节点必须修改，不能把卡号、CPU 编号当作集群固定配置：

```bash
export MODEL_DEVICE=0 POOL_DEVICE=1
export MODEL_CPU_IDS=0-3,32-35
export POOL_CPU_IDS=4-15,36-47
```

`within_step.py` 校验卡号属于继承的 `CUDA_VISIBLE_DEVICES`、CPU 属于当前 affinity，
再限制进程可见设备和 affinity。池额外检查执行 GPU 不与模型 GPU 重叠。
这不是独立 Slurm step，不能用 `scancel <job>.<当前 step>` 停一个服务；应停止对应进程。
`SHAREDSANDBOX_ENV_FILE=/dev/null` 表示子进程沿用刚才加载并覆盖的环境，避免再次读取
`.env.local` 把单卡模型 ID 覆盖回默认的较大权重。

## 2. 启动单卡 27B 模型

前提：已有 `assets/vllm.sif`，HF_HOME 下有该 revision 权重。直接使用 HF cache；
仅缓存缺失时需要 `hf download "$MODEL_ID" --revision "$MODEL_REVISION"`。
**不能用默认 AWQ-BF16-INT4 权重，它无法装进单张 3090。**

```bash
export MODEL_ID=cyankiwi/Qwen3.8-27B-AWQ-INT4
export MODEL_REVISION=e3a700906e6a73ba4290b1873dc2ba8198527ab5
export VLLM_MAX_MODEL_LEN=32768
export VLLM_GPU_MEMORY_UTILIZATION=0.97
export VLLM_KV_CACHE_DTYPE=fp8_e5m2
export VLLM_MAX_NUM_SEQS=1
export VLLM_REASONING_PARSER=qwen3
bash scripts/serve_model.sh > runtime/model-3090.log 2>&1 &
MODEL_PID=$!
"$PYTHON_BIN" deploy/probe_model.py
```

保留 eager、关闭图片/视频输入。此处 32k 是调度 demo 的保守上下文，不是模型最大能力，
也不适用于长 thinking 的 Dojo 搜索。单个调度器没有必要开四个推理序列。
本次权重占约 18.37 GiB，KV cache 约 3.96 GiB；初始化包含首次 kernel 编译，需要数分钟。
容器使用 Singularity `--nv` 的驱动库注入，不强制覆盖 `LD_LIBRARY_PATH`，避免旧驱动兼容问题。
服务 token 只在 `runtime/model/token` 中创建，不要复制到报告。

## 3. 准备可检查的固定负载

下面生成两个 Jigsaw 和两个 Cactus。Jigsaw 保留完整数据、两折、18 次拟合；Cactus 减少到
每次 fit 48 epochs，仍做验证与全量重训，不截断数据。不同策略比较时必须使用相同源码和工作量。

```bash
"$PYTHON_BIN" -m sharedsandbox.experiments.workloads \
  --output runtime/demo-workload --order interleaved \
  --cpu-jobs 2 --gpu-jobs 2 --epochs 48
```

`--cpu-jobs 3 --gpu-jobs 1` 和 `--cpu-jobs 1 --gpu-jobs 3` 改变任务比例。
交错按已知任务类别轮流提交，剩余任务接到尾部；不在线推断 CPU/GPU-heavy。
这些是项目提供的两个程序的重复执行，不是真实 Dojo 搜索截取的四个不同 solution。

## 4. 启动池，再提交任务

```bash
export POOL_MAX_CAPACITY=4 POOL_COLOCATED_CAPACITY=2
export POOL_CPUS_PER_EXECUTION=2
export POOL_GPU_HEADROOM_MIB=4096
export POOL_AGENT_MAX_OUTPUT_TOKENS=768
export POOL_AGENT_REQUEST_TIMEOUT_SECONDS=180
export POOL_AGENT_PROMPT_VARIANT=capacity_consistent
bash scripts/serve_pool.sh agent demo-3090 > runtime/demo-pool.log 2>&1 &
POOL_PID=$!
bash scripts/run_window.sh demo-3090 runtime/demo-workload/manifest.json artifacts/demo-3090
```

模型异步读取源码、资源和运行状态，决定执行 ID 与每卡容量；确定性 guard 最后检查 CPU、容量、
显存和宿主内存。4 GiB 是执行 GPU 的安全余量，与模型卡的 0.97 显存比例无关。
这里最多四个并发租约，两个 CPU 核心/任务；CPU-only 程序也持有执行卡租约。
API 超时、模型拒绝/空动作和生成耗时都应计入端到端表现，不能从 makespan 中减掉。

需要比较简单交错并行时，用新 label 启动 `colocated` 模式；它按顺序准入，不调用模型。
分别设置固定容量 2、4，避免只与过低并发的基线比较。每次先等前一窗口完全结束并停止池，
然后重启独立池，保留模型服务；不要同时跑比较窗口。

```bash
kill "$POOL_PID"
wait "$POOL_PID" || true
```

本流程保留手动控制，不自动串联配对。各策略/任务比例、历史执行顺序和复现条件见
[3090 实验报告](../findings/RTX3090_SCHEDULING.md#手动复现本报告)，比较与证据判读见
[实验生命周期](EXPERIMENT_LIFECYCLE.md#结果比较)。

### 更换权重或候选时的检查

先独立验证镜像内 CUDA/PyTorch，再用每题一份、少 epochs、固定并发 1 冒烟；随后逐步增加并发。
上下文必须容纳真实调度提示和回复，短探针通过不能证明所有长请求都可用。
Cactus 把完整图片张量放在 GPU，batch size 为 256；减 epochs 不降低单任务显存峰值。
若仍 OOM，需要修改加载/batch 策略、重新生成负载，并在所有对照中使用相同代码。
结合采样调整 GPU headroom、CPU 和 RAM 预算，不要为通过检查盲目清零安全余量。

## 5. 停止服务

当前 step 进程模式下，窗口结束后停止池进程；确认无活跃候选后再停止模型。

```bash
kill "$MODEL_PID"
wait "$MODEL_PID" || true
```

若用默认独立 step 模式，按 [停止与清理](EXPERIMENT_LIFECYCLE.md#5-停止与清理) 校验并取消对应 step。
不要用历史 allocation 编号，也不要为了重启服务取消整个交互式 shell。
