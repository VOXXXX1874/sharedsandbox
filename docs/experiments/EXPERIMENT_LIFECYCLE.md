# 实验启动、配置与生命周期

本页按申请资源、模型服务、资源池、任务、评分和清理的顺序说明手动实验流程。所有命令从仓库根目录执行。
硬件参数分别见 [PRO 6000 操作示例](PRO6000_EXPERIMENT.md) 和 [RTX 3090 demo](RTX3090_DEMO.md)；
具体对照矩阵与复现条件保留在 [Blackwell 报告](../findings/FIXED_WORKLOAD_SCHEDULING.md) 和 [3090 报告](../findings/RTX3090_SCHEDULING.md)。
首次使用先完成 Python、镜像和数据准备，并执行 `bash scripts/test.sh`。

## 配置来源与覆盖规则



`scripts/common.sh` 会先读取 `.env.local`，再补默认值并计算源码路径。**文件中同名变量会覆盖
启动命令行继承的环境变量**。模型身份与路径编辑 `.env.local`；vLLM 调参不放入环境模板，
按对应硬件的操作文档在启动命令中设置。下面的池参数默认也不写入模板，
可按窗口用 `NAME=value bash scripts/serve_pool.sh ...` 传入。如果自己在 `.env.local` 中设置了同名项，
先移除或更新它，避免覆盖本次命令。最终生效的池/agent 设置以该 label 的 JSON 为准：

| 参数 | 默认 | 作用/生效阶段 |
| --- | --- | --- |
| `MODEL_ID` / `MODEL_REVISION` / `MODEL_NAME` | 见 `.env.example` | HF 模型、revision、服务别名；更换模型需一起核对 |
| `MODEL_CPUS` / `POOL_CPUS` | 6 / 5 | 各自 Slurm step 的 CPU 请求数 |
| `POOL_MAX_CAPACITY` / `POOL_COLOCATED_CAPACITY` | 10 / 6 | 容量上限 / 固定容量模式的目标并发 |
| `POOL_CPUS_PER_EXECUTION` | 1 | 每个候选租约占用多少个 affinity CPU ID |
| `POOL_AGENT_PROMPT_VARIANT` | baseline | `baseline` 或 `capacity_consistent` |
| `POOL_AGENT_INTERVAL_SECONDS` | 3 | 调度模型请求间隔 |
| `POOL_AGENT_MAX_OUTPUT_TOKENS` / `POOL_AGENT_REQUEST_TIMEOUT_SECONDS` | 1536 / 120 | 调度回复长度 / 请求超时 |
| `POOL_GPU_HEADROOM_MIB` | 8192 | agent guard 留出的训练卡显存余量 |
| `POOL_HOST_MEMORY_MIB` / `POOL_HOST_AVAILABLE_MIB` | 32768 / 4096 | agent 的宿主内存预算 / 最小可用 RAM |
| `MODEL_PORT` / `POOL_PORT` | 18080 / 18443 | 本节点模型 / HTTPS 池端口 |

`MODEL_REVISION=""` 表示不传 revision，由 HF 使用其默认分支；正式实验应改为所选模型的固定
revision，不能沿用另一个模型的 commit。模型的服务别名也要更新，避免产物中模型身份不清。
更改端口前先停止原服务，所有客户端需要重新读取相同配置。


`SHAREDSANDBOX_ENV_FILE` 可选择其他环境文件；先加载本地路径，再设为 `/dev/null`，可让后续子进程沿用手动覆盖后的环境。

当前 shell 入口默认仍是单节点、一张推理卡、一张执行卡。以后扩展多卡时，应分别调整模型并行、
Slurm 资源请求和池配置，独立验证各服务；本文不把未实现的多卡编排当作现成能力。

## 数据检查

链接目标必须存在，并且对计算节点和容器可见。软链接不会复制数据，`ASSET_BIND_ROOT`
应覆盖其实际目标。布局见 README，检查两个题目的 public/private；Cactus 还需要图片目录。

若已有 `mlebench.cli prepare` 的结果但 Cactus 只有 zip，只补解压，保留原压缩包：

```bash
source scripts/common.sh
public="$PROJECT_ROOT/assets/mlebench/aerial-cactus-identification/prepared/public"
"$PYTHON_BIN" -m zipfile -e "$public/train.zip" "$public/train"
"$PYTHON_BIN" -m zipfile -e "$public/test.zip" "$public/test"
```

不要对已解压、可用的数据重新执行下载。Dojo 准备入口和原 CLI 的区别是 public 后处理，
不改变底层的数据划分函数；执行池不使用 Dojo 额外生成的 `public.tar`。

## 1. 申请与检查 allocation

```bash
salloc --account=<account> --partition=<partition> --qos=<qos> \
  --nodes=1 --ntasks=1 --cpus-per-task=16 --gres=gpu:2 --time=04:00:00
export ALLOCATION="$SLURM_JOB_ID"
source scripts/common.sh
scontrol show job "$ALLOCATION"
```

account/partition/qos 按当时可用资源选择。当前站点单个作业最多 24 小时；具体分区可能更短。按报告中的负载量预估窗口耗时，
另留模型加载、评分和清理时间，不使用固定的两小时起跑门槛。CPU 总量应覆盖 `MODEL_CPUS + POOL_CPUS + 1`，最后一个给任务
客户端/评分；示例 16 是预留量，不是固定硬件要求。按站点规则申请足够的宿主 RAM。

不同终端需要分别 `export ALLOCATION=<当前作业ID>` 和 `source scripts/common.sh`。
脚本通过 `srun --jobid=... --exclusive` 在同一 allocation 中创建 step，GPU step 各申请一张卡，
并按 CUDA 实际可见设备记录 UUID。必须使用单节点：当前各服务用 localhost 通信，路径也必须共享。

手动执行 Python 模块、健康检查或整理结果时，先进入该计算节点的 CPU-only shell：

```bash
srun --jobid="$ALLOCATION" --exclusive --ntasks=1 --cpus-per-task=1 --gres=gpu:0 --pty bash
```

不要在这个 shell 占着最后一个 CPU 时同时启动另一个 CPU 客户端；用完 `exit` 退出。
README 中的启动脚本会自行创建 step，不要求套在这个 shell 里。

## 2. 单独启动和验证模型

按 [PRO 6000 操作示例](PRO6000_EXPERIMENT.md) 或 [RTX 3090 demo](RTX3090_DEMO.md) 选择模型、
revision、上下文和推理并发，独立通过探针后才启用 agent 池。vLLM 调参放在本次启动命令中，
不放入 `.env.example`。启动脚本只负责模型服务，不负责申请 allocation 或拉起实验。

模型服务与任务窗口独立，改参数后先停止旧模型 step。模型日志在 `runtime/model-service.log`，
服务身份在 `runtime/model/step.json`；不要在同一工作目录同时启动两个模型服务。

## 3. 单独启动资源池

先用固定容量一任务验证训练，再增加并发；每个新窗口使用新 label：

```bash
export LABEL=smoke-$(date +%Y%m%d-%H%M%S)
POOL_CPUS=5 POOL_MAX_CAPACITY=2 POOL_COLOCATED_CAPACITY=1 \
  bash scripts/serve_pool.sh colocated "$LABEL" > "runtime/$LABEL.log" 2>&1 &
```

`POOL_COLOCATED_CAPACITY` 是每张训练卡的固定并发容量；不是 GPU 数量。
`POOL_MAX_CAPACITY` 是容量上限，配置要求至少为 2，即使固定并发设为 1。
实际准入还受可用 CPU 槽和同 run 串行约束；池只使用 step 的 CPU affinity，不假设 SMT 倍数。

模型服务探针通过后，另一个窗口可使用 agent 模式：

```bash
export LABEL=agent-$(date +%Y%m%d-%H%M%S)
POOL_CPUS=5 POOL_MAX_CAPACITY=4 POOL_AGENT_PROMPT_VARIANT=capacity_consistent \
  bash scripts/serve_pool.sh agent "$LABEL" > "runtime/$LABEL.log" 2>&1 &
```

只启动其中一个池；先按下文停止旧池，再切换。agent 会读取资源与待执行代码，提出准入和目标
容量；确定性 guard 检查显存预留、宿主 RAM、CPU、预算和 run 串行，模型不能绕过租约。

池配置落在 `runtime/$LABEL/config.json`，agent 配置在 `agent-config.json`，服务身份在
`step.json`，TLS/token 在 `tls/`。这些文件是本次实际配置的记录，启动后编辑不会热更新；
应调整环境变量，再用新 label 启动。已有 label 会被拒绝，避免覆盖运行中的证书和账本。

可在计算节点 CPU shell 中检查就绪状态；不要把共享日志中的 token 复制到命令行：

```bash
"$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from sharedsandbox.client import PoolClient
directory = Path("runtime") / os.environ["LABEL"]
client = PoolClient(f"https://localhost:{os.environ['POOL_PORT']}",
                    (directory / "tls/token").read_text().strip(), directory / "tls/server.crt")
print(client.health())
PY
```

新终端需重新设置 `LABEL`。任务客户端也会自动等待池 ready，但池提前退出时应先检查
`runtime/$LABEL.log`，而不是重复创建同名池。

## 4. 生成任务并运行

负载生成是独立操作，只写代码和 manifest，不申请 GPU、不启动服务：

```bash
export EXPERIMENT="$PROJECT_ROOT/artifacts/$LABEL"
"$PYTHON_BIN" -m sharedsandbox.experiments.workloads \
  --output "$EXPERIMENT/workload" --jobs-per-task 1 --epochs 1 --order grouped
```

- `--jobs-per-task`：每题独立 run 数，默认 6；每题一份时共两个候选。
- `--cpu-jobs` / `--gpu-jobs`：分别覆盖 Jigsaw/Cactus 数量；不等长交错时剩余任务接到队尾。
- `--epochs`：ResNet 验证拟合和全量拟合各自的轮数，默认各 144；不影响 Jigsaw 训练量。
- `--order grouped|interleaved`：先 Jigsaw 后 Cactus，或交错到达；所有候选的计划到达时间为零。

先查看生成的 `manifest.json`、`cactus.py`、`jigsaw.py`，确认训练量和顺序，再提交：

```bash
bash scripts/run_window.sh "$LABEL" "$EXPERIMENT/workload/manifest.json" "$EXPERIMENT/results"
```

这个脚本只负责**任务客户端**：申请 CPU-only step，等待池 ready，依次调用 replay、可信评分、
统计模块；不会替你启动或停止模型/池。结果目录必须全新，客户端要求池初始空闲，不能混入
另一个实验的候选。生成的 manifest 中还可检查 `timeout_seconds`、`queue_timeout_seconds`、
seed、代码路径和需要归档的 artifacts；改动后应把文件保留在本次实验目录。

若需把提交、评分、统计也分开，在计算节点 CPU-only shell 中依次执行，代替 `run_window.sh`：

```bash
"$PYTHON_BIN" -m sharedsandbox.experiments.replay \
  --directory "runtime/$LABEL" --manifest "$EXPERIMENT/workload/manifest.json" \
  --output "$EXPERIMENT/results" --url "https://localhost:$POOL_PORT" --require-idle
"$PYTHON_BIN" -m sharedsandbox.experiments.grade_replay "$EXPERIMENT/results" \
  --data-directory "$PROJECT_ROOT/assets/mlebench"
"$PYTHON_BIN" -m sharedsandbox.experiments.summarize_window "$EXPERIMENT/results" \
  --output "$EXPERIMENT/results/measurements.json"
```

`summary.json` 记录执行数量和耗时，`grades.json` 记录可信评分，`measurements.json` 记录资源及调度
统计，`resource_samples.jsonl` 是原始资源采样。全部成功并不自动代表训练量可比，正式配对还要
检查源码、seed、epoch、模型和镜像；比较方法见下方“结果比较”；各报告指定应比较哪些窗口。

手动窗口没有自动超限停止的全窗口 watchdog。agent 的准入 guard 不等于操作系统内存硬限制，
固定容量池也不运行这个 agent guard。先低并发冒烟、观察 `resources.jsonl`，接近显存/RAM 预算时
停止提交并取消活跃任务，确认清理后再停止池；不能把容量数直接当成安全保证。

### 结果比较

各窗口用全新的 label 和输出目录，前一窗口清理完再启动下一个；模型服务可保留。
不要并行运行互相对照的窗口。实验矩阵、epochs、任务比例、容量和提示变体以 findings 报告为准。

```bash
"$PYTHON_BIN" -m sharedsandbox.experiments.compare_results \
  artifacts/<baseline>/results artifacts/<treatment>/results \
  --output artifacts/<comparison>.json
```

先检查 `matched_work_and_scores_verified`、`findings` 和逐候选分数差异，再解释速度；
该标记不代表分数完全相等或统计显著。加速比是 baseline 时间除以 treatment 时间，大于 1 才表示更快。
`policy.json`、`environment.json` 记录实际策略与执行环境，`submitted.json`、`manifest.json` 记录
身份、源码哈希和到达顺序；`grades.json` 是可信评分，`measurements.json` 是资源/并发/模型延迟统计，
`agent_decisions.jsonl` 是观测、动作与准入拒绝。保留这些证据，不只抄一个 GPU 利用率数字。
模型调用可能与训练重叠，不得从 makespan 中直接减掉累计调用耗时。

## 5. 停止与清理

任务结束后池与模型服务仍在运行。先确认归档与评分已完成，再按身份文件停止自己的 step：

```bash
"$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path
import subprocess
record = json.loads((Path("runtime") / os.environ["LABEL"] / "step.json").read_text())
assert record["job_id"] == os.environ["ALLOCATION"] and str(record["step_id"]).isdecimal()
assert record.get("owns_step", True), "当前交互式 step 内的池应停止进程，而不是取消整个 step"
subprocess.run(["scancel", f"{record['job_id']}.{record['step_id']}"], check=True)
PY
```

若模型通过默认的独立 `srun` step 启动，停止时对 `runtime/model/step.json` 使用相同的身份检查，
再取消对应 `<job>.<step>`。若使用 `IN_CURRENT_SLURM_STEP=1`（3090 demo 的方式），模型与池
共享当前交互式 step；模型身份文件不记录 `owns_step`，不能据此判断可以取消整个 step。
此时按 [3090 的进程清理步骤](RTX3090_DEMO.md#5-停止服务) 停止对应服务进程。
不要用 `pkill python` 或直接取消不明 job；`scancel "$ALLOCATION"` 会取消整个 allocation，包括
它的全部 step，只在确定不再需要时执行。不要在归档前删除 runtime，也不要复用旧 label。


## Dojo 搜索接入

复现使用固定代码；`sharedsandbox.experiments.dojo_search` 保留真实搜索入口。先用 `scripts/serve_pool.sh agent <label>` 启动池，在同 allocation 的 CPU step 中执行：

```bash
source scripts/common.sh
srun --jobid=<job-id> --exclusive --ntasks=1 --cpus-per-task=1 --gres=gpu:0 \
  "$PYTHON_BIN" -m sharedsandbox.experiments.dojo_search \
  --directory "$PROJECT_ROOT/runtime/<label>" --output "$PROJECT_ROOT/artifacts/search-one" \
  --task aerial-cactus-identification --budget 1800 --timeout 600 --steps 3
```

模型端口或池端口改变时显式传 `--model-url`、`--pool-url`。`PoolGreedy` 处理模型异步分析，`PoolInterpreter` 通过 HTTPS 申请 execution，`ArchivedMLEBenchTask` 对不可变归档评分。
