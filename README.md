# Sharedsandbox

面向 AIRA Dojo 的单节点共享 GPU 执行池。多个 run 把候选程序交给 HTTPS 服务，服务管理排队、GPU/CPU 租约、Singularity 执行和结果归档。同一 run 内串行，不同 run 可以共置；调度可选固定容量或模型决策。

## 目录与运行布局

```text
sharedsandbox/
|-- .env.local                 # 本机路径、模型与服务参数；从 .env.example 复制
|-- src/sharedsandbox/         # 执行池、调度、实验入口和测试
|-- vendor/
|   |-- aira-dojo/             # Dojo 基础框架
|   `-- mle-bench/             # 评测代码、题目定义和排行榜元数据
|-- deploy/                    # Slurm step 入口、镜像定义
|-- scripts/                   # 各阶段的启动入口
|-- docs/
|   |-- architecture/          # 执行池设计、Dojo/MLEBench 修改与接入
|   |-- experiments/           # 启动环节、模型示例、调参换卡、配对分析
|   `-- findings/              # 重要实验结果、分析与历史验收
|-- assets/                    # 链接到已有文件；不是另一份下载目录
|   |-- execution.sif -> /path/to/execution.sif
|   |-- vllm.sif -> /path/to/vllm.sif
|   `-- mlebench -> /path/to/mlebench/
|       |-- aerial-cactus-identification/prepared/
|       |   |-- public/        # train.csv、sample_submission.csv、train/、test/
|       |   `-- private/       # 可信评分使用的答案
|       `-- jigsaw-toxic-comment-classification-challenge/prepared/
|           |-- public/        # train.csv、test.csv、sample_submission.csv
|           `-- private/
|-- runtime/
|   |-- model/                 # API token、step.json、模型缓存及探针结果
|   `-- <label>/               # 执行池配置、TLS、Slurm 身份和服务账本
`-- artifacts/
    `-- <experiment>/          # 候选代码、manifest、结果、评分与统计
```

基础框架的来源和适配记录见各 vendor 目录的 `SOURCE.json`。

## 1. Python 环境

需要 Python 3.11+、Slurm 客户端、Singularity/Apptainer、OpenSSL 和 NVIDIA 驱动。训练依赖在执行镜像内，vLLM 在独立镜像内。

```bash
conda create -n sharedsandbox python=3.12
conda activate sharedsandbox
python -m pip install -e vendor/mle-bench -e vendor/aira-dojo -e .
mkdir -p assets runtime artifacts
cp .env.example .env.local
```

编辑 `.env.local` 的 `PYTHON_BIN`、`HF_HOME` 和 `ASSET_BIND_ROOT`；后者应覆盖数据和镜像软链接的实际目标。Hugging Face 缓存会单独挂载。环境模板不放 vLLM 调参项；模型启动参照 [模型服务示例](docs/experiments/PRO6000_EXPERIMENT.md#启动示例)，配置覆盖规则见 [配置与硬件](docs/experiments/EXPERIMENT_LIFECYCLE.md#配置来源与覆盖规则)。

## 2. 模型与镜像

默认模型为 `cyankiwi/Qwen3.8-27B-AWQ-BF16-INT4`，revision 为 `dc430725f831dd90d9271738b877879a46a82239`。vLLM 按 `MODEL_ID` 和 `MODEL_REVISION` 加载 `HF_HOME` 中的缓存，缺失文件才下载。计算节点无法联网时，先在联网节点使用同一缓存目录缓存该 revision。

### 执行镜像

**当前 HPC 无法完成执行镜像中软件环境的编译与安装。** 请在支持构建的 Linux 节点或 PC/macOS 上按 [非 Blackwell 指南](deploy/images/superimage/README.md) 或 [Blackwell 指南](deploy/images/superimage/blackwell/README.md) 构建，再传回 HPC。

没有构建机器时，可使用作者提供的执行镜像：[文件一](https://drive.google.com/file/d/1FhNe7fs0CTBQCYa0FAgpg75jU-oEe2DG/view?usp=drive_link)、[文件二](https://drive.google.com/file/d/1hr8PpaaTJusxZFmLVLtfzA8ydzYHe7wg/view?usp=drive_link)。按下载文件名确认版本及目标 GPU 架构，不要只凭链接顺序选择。已有合适镜像则直接复用，不需要重新下载：

```bash
ln -s /path/to/existing/execution.sif assets/execution.sif
```

### vLLM 镜像：两条路线任选其一

vLLM 已有完整 Docker image，转换成 SIF 不涉及执行镜像中的软件编译，可以在当前 HPC 进行：

```bash
mkdir -p build/vllm
singularity build build/vllm/vllm.sif docker://vllm/vllm-openai:v0.29.0
ln -s "$PWD/build/vllm/vllm.sif" assets/vllm.sif
```

也可以直接下载作者的 [vLLM SIF](https://drive.google.com/file/d/1hhqjRI1LWgyRrd-EXlm4qdCOv_5joAmE/view?usp=drive_link)，然后 `ln -s /path/to/vllm.sif assets/vllm.sif`。已有 SIF 时无需再次转换或下载；已有同名链接时先检查目标，不要覆盖运行中的镜像。转换的基础 image 与 `deploy/images/vllm.def` 一致。

## 3. MLEBench 数据

已有 prepared 数据时只建立链接，不必重新下载：

```bash
ln -s /path/to/existing/mlebench assets/mlebench
```

检查目录符合上方布局，尤其是 Cactus 的 `public/train/` 和 `public/test/`。没有数据时，先接受 Kaggle 比赛条款并配置个人 API 凭证，再准备到自己有足够空间的目录：

```bash
source scripts/common.sh
DATA_ROOT=/path/to/mlebench
"$PYTHON_BIN" -m dojo.tasks.mlebench.utils.prepare -c aerial-cactus-identification --data-dir "$DATA_ROOT"
"$PYTHON_BIN" -m dojo.tasks.mlebench.utils.prepare -c jigsaw-toxic-comment-classification-challenge --data-dir "$DATA_ROOT"
ln -s "$DATA_ROOT" assets/mlebench
```

`mlebench.cli prepare` 与 Dojo 包装脚本使用相同的数据划分和校验函数，但后者还会解压 public 压缩包并生成 `public.tar`。Cactus 候选需要解压后的图片目录；已有 CLI 准备结果时只需补解压，见 [数据检查](docs/experiments/EXPERIMENT_LIFECYCLE.md#数据检查)，不要重新下载。

## 4. 分阶段运行

先运行 `bash scripts/test.sh`。以下命令从仓库根目录执行。详细步骤见 [实验启动流程](docs/experiments/EXPERIMENT_LIFECYCLE.md)，服务与源码设计见 [架构目录](docs/architecture/SHAREDSANDBOX_DESIGN.md)。

### 4.1 申请 GPU

模型与执行池各用一张独占 GPU，因此申请**同节点至少两张 GPU**。请根据内网slurm使用文档修改以下命令来使用：

```bash
salloc --account=<account> --partition=<partition> --qos=<qos> \
  --nodes=1 --ntasks=1 --cpus-per-task=12 --gres=gpu:2
export ALLOCATION="$SLURM_JOB_ID"
source scripts/common.sh
```

### 4.2 启动 vLLM 服务

**下面的默认启动参数按 96 GB RTX PRO 6000 Blackwell 准备。** 课程的两张 3090 请使用
[单卡 27B + 单卡执行池 demo](docs/experiments/RTX3090_DEMO.md)，不要原样运行默认配置。
其他硬件参照 [模型服务示例与硬件边界](docs/experiments/PRO6000_EXPERIMENT.md) 配置并验证。

```bash
bash scripts/serve_model.sh > runtime/model-service.log 2>&1 &
bash scripts/probe_model.sh
```

服务在独立 GPU step 内运行。探针确认算术、Python 语法和 JSON 输出可用，再启动模型调度池。具体启动参数见 [模型启动示例](docs/experiments/PRO6000_EXPERIMENT.md#启动示例)，探针与服务生命周期见 [健康检查](docs/experiments/PRO6000_EXPERIMENT.md#健康检查与服务生命周期)。

### 4.3 启动资源池管理服务

先以固定容量、每卡一任务验证执行链；`LABEL` 每次取新名字：

```bash
export LABEL=smoke-$(date +%Y%m%d-%H%M%S)
POOL_MAX_CAPACITY=2 POOL_COLOCATED_CAPACITY=1 \
  bash scripts/serve_pool.sh colocated "$LABEL" > "runtime/$LABEL.log" 2>&1 &
```

执行池在另一 GPU step 内运行，HTTPS 服务负责排队和租约。切换为模型决策时使用 `serve_pool.sh agent "$LABEL"`；[资源池启动与健康检查](docs/experiments/EXPERIMENT_LIFECYCLE.md#3-单独启动资源池)、[可调参数](docs/experiments/EXPERIMENT_LIFECYCLE.md#配置来源与覆盖规则) 和 [调度安全边界](docs/architecture/SHAREDSANDBOX_DESIGN.md#调度与安全边界) 分别说明操作与设计。

### 4.4 生成负载并提交任务

先运行每题一份、ResNet 每阶段一轮的冒烟负载；这不是正式复现结果：

```bash
export EXPERIMENT="$PROJECT_ROOT/artifacts/$LABEL"
"$PYTHON_BIN" -m sharedsandbox.experiments.workloads \
  --output "$EXPERIMENT/workload" --jobs-per-task 1 --epochs 1 --order grouped
bash scripts/run_window.sh "$LABEL" "$EXPERIMENT/workload/manifest.json" "$EXPERIMENT/results"
```

任务客户端在 CPU-only step 中依次完成提交、等待、可信评分和统计。**任务结束不会自动停止手动启动的池或模型服务**；按 [停止与清理](docs/experiments/EXPERIMENT_LIFECYCLE.md#5-停止与清理) 取消对应 step，释放资源。换参数时建立新 label 和输出目录。

### 4.5 手动实验与结果

申请 GPU、模型服务、执行池、任务提交、评分和清理均由使用者分阶段控制，见
[实验生命周期](docs/experiments/EXPERIMENT_LIFECYCLE.md)。硬件操作分别见
[PRO 6000](docs/experiments/PRO6000_EXPERIMENT.md) 与 [RTX 3090](docs/experiments/RTX3090_DEMO.md)。
实验矩阵、复现参数和结果分析分别保留在 [Blackwell 报告](docs/findings/FIXED_WORKLOAD_SCHEDULING.md)
与 [3090 报告](docs/findings/RTX3090_SCHEDULING.md)，不再提供一键配对编排入口。

期末真实 Dojo 并发搜索已完成 20 窗口、80 个搜索、240 次候选执行；三类负载、固定 4 槽强基线、
互补组第二 seed 及时间—质量权衡见 [真实搜索报告](docs/findings/REAL_SEARCH_SCHEDULING.md)。
扩展的三小时互补组对照完成 48 个搜索、536 次候选执行，结果与质量异常见
[长窗口报告](docs/findings/LONG_COMPLEMENT_SEARCH.md)；仍未证明 agent 优于固定 4 槽强基线。
八槽上限的三类自然负载扩展完成六个三小时级窗口、96 个搜索，结果与删失、CPU 绑定差异见
[八槽自然负载报告](docs/findings/LONG_NATURAL_SEARCH.md)；agent 能超过四并发，但未表现出相对固定 8 槽的稳定优势。

**主要结论：饱和的纯 GPU 负载继续共置收益有限，混合负载有互补空间；已知类别的交错基线可接近或优于 agent，
明确容量语义能修正部分 agent 行为，但尚未证明 agent 相对强规则的稳定优势。**
