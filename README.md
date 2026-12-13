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

**[期末自然混合搜索报告](docs/findings/FINAL_NATURAL_SEARCH.md)：激进 agent 在两次同配置实验中都比固定八槽产生了更多有效搜索节点。**
在相同 GPU 预算和搜索时限下，固定八槽得到 37 个有效节点，`compact_aggressive` 首次测试得到 45 个（+21.6%），复验得到 40 个（+8.1%）。
复验与基线同样有 16 路搜索全部找到解、67 次候选执行成功。两次实验的平均候选并发都低于基线，提升体现在搜索产出，而非并发数或成功执行数。

**中间探索。** [Blackwell](docs/findings/FIXED_WORKLOAD_SCHEDULING.md) 和 [RTX 3090](docs/findings/RTX3090_SCHEDULING.md) 的固定负载实验显示，混合任务有共置互补的空间。
转向[真实搜索](docs/findings/REAL_SEARCH_SCHEDULING.md)和[长窗口对照](docs/findings/LONG_COMPLEMENT_SEARCH.md)后，旧 agent 未能稳定超过固定规则。
[八槽自然负载实验](docs/findings/LONG_NATURAL_SEARCH.md)进一步发现，旧 agent 与固定规则的峰值并发同为 8，自然混合下的平均并发却只有 4.43 对 5.92。
这一差距促使我们尝试更积极的批量准入，并用候选摘要降低调度开销。路线选择见[期末实验计划](docs/plan/FINAL_NATURAL_SEARCH.md)。

**手动复现。** 按[实验生命周期](docs/experiments/EXPERIMENT_LIFECYCLE.md)分阶段申请 GPU、启动模型服务与执行池、提交任务、评分并清理资源。
硬件操作见 [PRO 6000](docs/experiments/PRO6000_EXPERIMENT.md) 与 [RTX 3090](docs/experiments/RTX3090_DEMO.md)。

## 期末报告

在 [main.tex](docs/mlsys_proj_finalreport/main.tex) 修改标题、作者、摘要和章节顺序。正文按章节放在 `sections/`；新增章节时在主文件加入 `\input{sections/文件名}`（不含 `.tex`）。图片放在 `figures/`，单栏图用 `\includegraphics[width=\linewidth]{plot.pdf}`。文献写入 `references.bib`，正文用 `\cite{key}` 引用。

使用含 pdfLaTeX、BibTeX 和 latexmk 的完整 TeX Live 或 MacTeX，从仓库根目录执行：

```bash
mkdir -p runtime/report
cd docs/mlsys_proj_finalreport
latexmk -pdf -halt-on-error -outdir=../../runtime/report main.tex
```

预览仓库根目录下的 `runtime/report/main.pdf`。在上面的命令中加 `-pvc` 可在保存后自动重编译，按 Ctrl+C 停止。提交前检查日志中的未解析引用和排版溢出。

课程要求采用 ACM SIGPLAN 双栏格式：US Letter 纸，居中 7 × 9 英寸版心，栏距 8 mm，正文 10 pt、行距 12 pt。正文连同图表最多 8 页，参考文献另计。提交 PDF 前检查页码、引用链接和灰度打印下的图表可读性。
