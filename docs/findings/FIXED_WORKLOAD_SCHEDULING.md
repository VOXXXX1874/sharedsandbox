# 固定十二任务的共享执行池调度实验：容量、队列顺序与模型提示

**主要结论：饱和纯 GPU 负载继续共置收益有限，混合负载有互补空间；带已知类别先验的交错基线可接近或优于 agent，明确容量语义能修正部分行为，但尚未证明 agent 相对强规则的稳定优势。**

## 实验测什么，不测什么

这些实验研究：在训练代码和工作量固定时，执行池如何准入和共置任务，才能改善整批完成时间与资源利用。
它们不测 Dojo 能否搜索出更好的 solution，也不测更多搜索预算带来的成绩提升。

**这里的“12 个 solution”准确地说是 12 个候选执行任务，不是 12 份不同算法，也不是从真实 Dojo 搜索轨迹截取的 12 个候选。**
负载由本项目预置的两份程序构造：一份 Jigsaw 文本分类程序、一份 Cactus ResNet18 程序，每份重复六次。
`prepare_workload` 复制程序并生成 run ID、manifest；它不调用 LLM 生成代码，也不读取搜索日志。
因此应把它称为项目自行构造的固定调度负载，而不是“真实 Dojo 搜索回放”。

### 可核查的负载来源

- [负载生成器](../../src/sharedsandbox/experiments/workloads.py)：默认生成 `jigsaw-0` 至 `jigsaw-5`、`cactus-0` 至 `cactus-5`，都用 seed 42、独立工作目录，计划到达时间均为零。
- [Jigsaw 模板](../../src/sharedsandbox/experiments/candidates/jigsaw_cv.py)：word/character TF-IDF 加 LogisticRegression，六个标签、两折验证，再全量拟合；固定 `C=2`，不是搜索多个超参数的结果。
- [Cactus 模板](../../src/sharedsandbox/experiments/candidates/cactus_resnet.py)：ResNet18、`weights=None`，训练代码显式定义优化器和训练循环；验证与全量拟合各 144 epoch。
- [本次归档 manifest](../../artifacts/capacity-prompt-21258-r2/grouped/manifest.json) 只引用 `jigsaw.py`、`cactus.py` 两份代码；归档的 [Jigsaw](../../artifacts/capacity-prompt-21258-r2/grouped/jigsaw.py) 与 [Cactus](../../artifacts/capacity-prompt-21258-r2/grouped/cactus.py) 分别与上述仓库模板逐字节一致。

这种构造控制了候选质量和训练量，便于隔离调度变化。代价是候选多样性低、没有真实搜索的自适应到达和代码变化；
不能从这里直接推出端到端搜索的时间或成绩收益。真实 Dojo 搜索另有 `experiments/dojo_search.py` 入口，
不属于下面这组固定负载成绩的来源。

## 队列顺序与 agent 名称分别指什么

### 分组与交错：先改提交顺序，不是在线分类调度

令 `J0` 至 `J5` 代表六份 Jigsaw，`C0` 至 `C5` 代表六份 Cactus。
[workloads.py](../../src/sharedsandbox/experiments/workloads.py) 的 `prepare_workload` 先构造两个列表，
再按 `order` 写入 manifest：

```text
grouped（分组）:     J0 J1 J2 J3 J4 J5 C0 C1 C2 C3 C4 C5
interleaved（交错）: J0 C0 J1 C1 J2 C2 J3 C3 J4 C4 J5 C5
```

代码对应 `cpu + gpu` 和对 `zip(cpu, gpu)` 的展开；`cpu`、`gpu` 是实验生成器里的已知任务列表，
不是分类器的输出。[replay.py](../../src/sharedsandbox/experiments/replay.py) 按计划到达时间稳定排序，
同为零的时间保留 manifest 顺序，然后顺序调用提交 API。**“同时到达”指计划到达时间全为零，
不是十二次网络提交物理上同时发生，也不是先等待六份 Jigsaw 完成再提交 Cactus。**
实际完成顺序由运行过程决定，不保证与列表相同。

固定容量对照使用 `colocated` 模式。[Engine](../../src/sharedsandbox/engine.py) 不调用调度模型，
而是循环请求 [Ledger.admit](../../src/sharedsandbox/ledger.py)；后者按队列 `sequence` 扫描，
满足空余 CPU、GPU 容量、同 run 串行等条件就准入。因为这里十二份候选属于十二个独立 run，
分组队列在固定六并发下会优先填入前面的 Jigsaw；交错队列则有机会让两类任务更早混合运行。
“固定六并发”是容量上限目标，不保证每个时刻都恰好六个任务活跃。

**交错算法本身不需要读取源码、预测 GPU 利用率或在线判断 CPU-heavy/GPU-heavy。**
但本实验预先知道 Jigsaw 主要用 CPU、Cactus 用 GPU，按这两个已知类别构造交错队列，
因此它是**带任务类别先验的离线顺序基线**，不是对任意未知任务都能自动发现互补性的语义无关调度器。
不要求新增 `cpu_heavy`/`gpu_heavy` 字段，并不等于没有用到实验者的领域知识。
若换成未知候选，要么已有可用任务分组，要么另外做源码分析、历史 profiling 或在线估计；
后几种识别方式并未包含在这个交错实现里。

### 三个表格名称：两种提示策略，不是三个 agent

这里的 agent 都指**执行池的模型准入策略**，不是 Dojo 的候选生成/搜索 agent，也不是不同的模型权重。
历史表格中的三个名称应拆成“提交顺序 + 提示变体 + 所属实验窗口”理解：

| 历史表格名称 | 提交队列 | 提示策略 | 这个名称为什么单列 |
| --- | --- | --- | --- |
| 交错队列，原 agent | interleaved | baseline | 在交错顺序下观察原模型策略，耗时 2004.58 秒；不是提示配对的基线窗口 |
| 分组队列，原 agent（历史提示配对） | grouped | baseline | 提示配对的对照窗口，耗时 2424.74 秒；“历史提示配对”标明实验归属，不表示换了 agent |
| 分组队列，显式容量提示 agent（历史提示配对） | grouped | capacity_consistent | 与上一行配对，只改变输入观测与提示，耗时 1787.93 秒 |

前两行使用相同的原提示策略，但队列和运行窗口不同，不能将两者差异解释为提示改进效果。
这三个历史窗口的原始逐次记录在迁移前归档中；本仓库提供下述策略实现和后来独立项目完整重跑证据，
不能仅凭当前实现就声称所有历史窗口的每项参数、源码哈希完全相同。

### 原 agent：看代码与资源，自主选候选和容量

当前对应实现为 [model_policy.py](../../src/sharedsandbox/model_policy.py) 的 `SYSTEM_PROMPT`、
`policy_input("baseline", observation)` 与 `query_model`。`baseline` 原样传入基础观测，
并不额外显式计算每卡活跃数和剩余准入名额。基础观测由
[observations.py](../../src/sharedsandbox/observations.py) 的 `observe`、`execution_view` 生成，包含：

- 每卡当前容量、资源采样，宿主内存预算、空余 CPU 槽和剩余时间；
- 待执行候选的 ID、截断源码、排队信息和 metadata；
- 活跃任务的 GPU/CPU 租约、内存预留、日志/资源尾部，以及最近完成任务和上次决策反馈。

原提示已经要求：安全时共置 CPU/I/O-heavy 或小 GPU 任务，避免挤压活跃 GPU-heavy 训练，
不能预设所有负载都只适合双并发。因此“原 agent”并非不知道 CPU/GPU 互补，也不是严格 FIFO。
模型可根据代码、进度和资源观测推断任务性质，并选择队列后面的特定 execution；实验没有给它
一个经真实 profiling 验证的 `cpu_heavy`/`gpu_heavy` 真值标签。metadata 仍包含题目名等身份信息，
所以这也不是抹除所有任务语义的盲测。

模型返回 JSON：`capacities` 调整各卡目标容量，`admissions` 指定候选、GPU 和预估 GPU/宿主内存，
`wait_seconds` 决定何时再请求，`reason` 简述理由。`query_model` 使用 temperature 0、关闭 thinking、
约束 JSON schema；[Engine._schedule_agent](../../src/sharedsandbox/engine.py) 异步接收结果，
再由 [AdmissionGuard.apply](../../src/sharedsandbox/admission_guard.py) 检查并执行。
基础观测已有活跃任务列表，因此活跃数理论上可自行数出，但原提示没有把容量算术约束显式整理出来。

### 显式容量提示 agent：补可计算名额和容量语义

同一文件的 `policy_input("capacity_consistent", observation)` 保留原 `SYSTEM_PROMPT`，
追加 `CAPACITY_GUIDANCE`，并在每卡观测中增加：

```text
active_count = 当前占用这张卡租约的任务数
free_admission_slots = max(0, 当前 capacity - active_count)
active_count + 本次新增任务数 <= target_capacity <= max_capacity
```

这里的 `active_count` 包括持有 GPU 租约的 CPU-only 候选，不只是 GPU 真正在计算的任务。
比如当前 capacity=4、活跃数=4，虽然还有 CPU 槽，也不能直接新增两个任务；
模型必须在同一个动作里把目标容量提高到至少 6，并另行通过 CPU 和内存检查。
`capacities=[]` 代表维持现有限制，不会因为请求新增而自动扩容。

追加提示还要求：被容量拒绝后纠正目标或等待，不重复同一个不可能动作；CPU 工作尚未全部完成时，
也应考虑待执行 GPU 工作。它没有修改候选代码、让规则替模型指定准入 ID，或绕过确定性检查。
`AdmissionGuard.apply` 先应用容量变更，再逐项检查准入；两个提示变体共用这条执行链。
这是一组**观测表示 + 约束提示**的组合干预，不能把收益只归因于某一句自然语言。

提示配对的两个窗口均使用 grouped、agent 模式，仅提示变体分别为 baseline 和 capacity_consistent；
队列顺序对照则使用 colocated 模式，不调用模型。手动复现时逐项设置下方矩阵，不依赖自动编排。
[test_capacity_prompt.py](../../src/sharedsandbox/tests/test_capacity_prompt.py) 检查 baseline 输入不变、
改进变体增加名额且不修改原观测，以及降容量后空余名额不会为负。

## 各实验的动机、对照与收获

| 实验 | 要回答的问题 | 对照与干预 | 主要收获与限制 |
| --- | --- | --- | --- |
| 固定容量 2 与 6 | 单纯放宽并发能否提升吞吐？ | 保持候选和队列顺序不变，调整每卡目标并发 | 混合负载可因更多重叠而受益，但并发同时增加 RAM 占用，不能只按 GPU 利用率选容量 |
| 分组与交错队列 | 无模型的简单规则是否已能利用 CPU/GPU 互补？ | 固定容量不变，比较先六个 CPU 后六个 GPU与交错顺序 | 强规则基线很重要；顺序本身就能改变 GPU 启动时机，不能把所有加速归功于 LLM |
| 原 agent 与规则调度 | 模型是否能自主选择有用的准入顺序和容量？ | 在固定训练负载上使用模型动作，再做确定性资源检查 | API 调用成功不等于动作可执行，模型可能在容量满时反复要求新增任务 |
| 原提示与显式容量提示 | 给出活跃数、可准入名额及容量语义，能否减少矛盾动作？ | 同一分组队列、模型和执行链，只改观测及提示 | 提前混合 CPU/GPU 工作、消除容量矛盾；这是观测与提示的组合干预，不是单一措辞的独立消融 |
| 纯 GPU 重复负载 | GPU 已很忙时，增加共置是否仍有明显空间？ | 同一 ResNet 程序十二份副本，比较不同并发 | 资源互补少时收益有限，更多共置可能主要延长各副本，而非提高总吞吐 |
| 独立项目完整重跑 | 分离源码并修改部署后，是否仍保持工作量、评分和收益方向？ | 在独立项目中重新运行两个提示窗口，并核对归档证据 | 证明这次迁移后的固定负载实验链可工作；不是新增跨硬件、多种子的统计结论 |

## 历史实验：容量和简单规则先提供什么基线

以下保留此前记录的完整十二任务结果，ResNet 每次拟合 144 epoch。它们来自不同历史窗口，
不是下面独立项目重跑的同一对窗口，不能把表中任意两行都当成新的严格配对。
迁移前原始运行目录保留在旧归档中；本项目完整保留的本次证据列于后文。

| 设置 | 整批耗时（秒） |
| --- | ---: |
| 分组队列，固定 2 | 4032.07 |
| 交错队列，固定 2 | 3234.86 |
| 分组队列，固定 6 | 2429.79 |
| 交错队列，固定 6 | 1858.33 |
| 交错队列，原 agent | 2004.58 |
| 分组队列，原 agent（历史提示配对） | 2424.74 |
| 分组队列，显式容量提示 agent（历史提示配对） | 1787.93 |

- **顺序本身就是有效干预。** 固定六并发时改为交错顺序，历史耗时缩短 23.52%。CPU 文本任务与 GPU 图像任务尽早重叠，是模型必须超过的简单规则基线。
- **容量语义不清会浪费决策。** 历史提示配对中，原 agent 有 35 次容量矛盾重试；组合改进降至 0，首份 GPU 准入从 895.50 秒提前到 100.03 秒，整批加速 1.356 倍。
- **不能把弱基线上的提升当作超越强规则。** 历史改进 agent 仅比交错六并发快 3.94%，峰值 summed RSS 却从 19.67 增至 30.91 GiB，接近 32 GiB 预算；这种小幅额外收益仍需逆序和多种子验证。
- **纯 GPU 饱和时并发收益有限。** 十二份相同 ResNet 的历史试验中，双并发 GPU 利用率已约 92.7%，增加到六或十并发仅多约 3.6% 吞吐，主要拉长单份执行时间。

历史原 agent 混合窗口累计模型调用约 797 秒，但与“有排队、零活跃”重叠约 17 秒；
改进后该空转时间也约 17 秒。累计请求延迟不是全部串行开销，分析应落到准入时机与执行重叠。

## 独立项目完整提示配对：设置

本节完整纳入 [原始 REPORT.md](../../artifacts/capacity-prompt-21258-r2/REPORT.md) 的设置、结果、工作量检查、
生命周期和证据说明，并补充解释。原始归档报告保留不改，便于对照。

2026-10-25 在历史 allocation `21258`、节点 `projgpu39` 上运行，两张 RTX PRO 6000 Blackwell 分别承担模型服务和候选执行。
这个作业号仅作历史身份记录，已不能用于新实验。

- **推理模型**：`cyankiwi/Qwen3.8-27B-AWQ-BF16-INT4`，revision `dc430725f831dd90d9271738b877879a46a82239`；vLLM 0.29.0，关闭 thinking。
- **每窗口负载**：六份 Jigsaw CPU 文本训练、六份 Cactus ResNet18 GPU 训练；所有请求同时到达，先提交 Jigsaw，再提交 Cactus。
- **Jigsaw 单份训练量**：训练集 159571 行，两折验证与全量训练，共 18 次分类器拟合。
- **ResNet 单份训练量**：验证与全量两次拟合，每次 144 epoch，总计 14544 个训练 step。
- **重复条件**：每份任务 seed 42、独立工作目录；每题六次都重复同一代码，测调度和执行吞吐，而非六个不同解法。
- **历史资源配置**：执行池五个物理 CPU 核、十个逻辑 CPU 名额，候选各占一个名额；容量上限 10，RSS 预算 32 GiB。这是当时节点配置，不是所有 Slurm 站点的 CPU 拓扑保证。
- **对照顺序**：先原提示 `baseline`，再显式名额与容量约束提示 `capacity_consistent`。两窗口的模型配置、候选代码、训练量、到达、镜像、CPU/GPU 身份与执行源码哈希一致。

分组队列刻意让 CPU 任务位于前部：这给调度器提出了“是否及早准入后面的 GPU 工作”的问题。
显式提示同时说明活跃数、空余名额和目标容量应覆盖当前及新增任务，目的不是改变训练方案，
而是让模型的结构化动作与执行池容量语义一致。

## 独立项目完整提示配对：全部结果

| 指标 | 原提示 | 显式容量提示 |
| --- | ---: | ---: |
| 成功执行 / 有效评分 | 12 / 12 | 12 / 12 |
| 整批耗时（秒） | 2543.37 | 1786.70 |
| 吞吐（候选/小时） | 16.99 | 24.18 |
| 实际并发峰值 | 4 | 8 |
| 平均活跃租约 | 3.73 | 5.66 |
| 首份 GPU 任务准入（秒） | 904.73 | 100.04 |
| 容量已满但仍申请新增的决策次数 | 50 | 0 |
| GPU 时间加权平均利用率 | 57.63% | 80.87% |
| 分配 CPU 时间加权平均忙碌率 | 43.12% | 63.69% |
| 峰值进程 summed RSS（GiB） | 20.17 | 30.70 |
| 峰值显存（MiB） | 10625 | 7969 |
| 模型决策次数 / 调用失败 | 64 / 0 | 26 / 0 |
| 模型调用总时间（秒） | 1197.67 | 459.57 |
| 模型调用平均延迟（秒） | 18.71 | 17.68 |
| 有排队但零活跃（秒） | 18.05 | 17.71 |

### 收益来自更早重叠，而非只缩短模型请求

吞吐提高 **1.424 倍**，整批时间缩短 **29.75%**。首份 GPU 任务从第 904.73 秒提前到第 100.04 秒，
实际并发峰值从 4 增至 8，平均活跃租约从 3.73 增至 5.66；这些观测与 CPU/GPU 工作更早、更充分重叠的解释一致。
原提示所有 64 次模型调用都成功，但有 50 次容量矛盾动作，说明问题在动作语义而非网络调用可用性。

原提示约 1198 秒的累计模型调用时间中，只有约 17.74 秒落在“有排队但零活跃”区间；
改进提示对应约 17.38 秒。两组该区间总长度分别为 18.05 和 17.71 秒，变化很小。
因此不能把 1197.67 减去 459.57 秒就解释为节省的串行时间，也不能简单从 makespan 中扣除所有请求延迟。
本次主要收益是准入与资源重叠，而非同一请求变得明显更快：平均请求延迟只从 18.71 秒降到 17.68 秒。

### 工作量与评分：排除少训练换加速

两窗口逐候选工作量检查通过。Jigsaw 隐藏测试 AUC 均为 0.98018；Cactus 逐候选隐藏测试 AUC 最大绝对差为 0.00003。
共 24 份提交全部有效。这支持在本次负载下比较吞吐，不意味着调度策略提高了模型质量；
相同代码和 seed 的固定任务本来就不是候选质量搜索实验。

### 内存代价：更快不等于更省所有资源

峰值 summed RSS 从 20.17 增至 30.70 GiB，距 32 GiB 预算只剩约 1.30 GiB。并发改善资源重叠的同时显著增加宿主内存压力。
峰值 GPU 显存反而从 10625 降到 7969 MiB，不能据此推导所有负载都可安全提高并发：
CPU/RAM/GPU 的瓶颈不同，需结合任务组合和时间采样判断。
本次没有同时重跑交错固定六并发，因此不能拿这次 1786.70 秒与另一次历史规则窗口直接证明模型显著优于强规则。

## 生命周期、证据与复现

24 个 worker 均确认清理完成，池结束时没有未回收 execution。实验结束后停止本次执行池与模型服务；
历史 `runtime/gpu-cleanup.log` 记录两卡均为 0 MiB、无计算进程。当时保留了 allocation `21258`，
这只描述当时清理状态，不表示该 allocation 现在还存在。

主要证据均位于 `artifacts/capacity-prompt-21258-r2/`：

| 证据 | 核查内容 |
| --- | --- |
| [state.json](../../artifacts/capacity-prompt-21258-r2/state.json) | 两个窗口完成状态及历史 allocation |
| [comparison.json](../../artifacts/capacity-prompt-21258-r2/comparison.json) | 环境、候选身份、源码、seed、训练量和评分；`matched_work_and_scores_verified=true` |
| [attribution.json](../../artifacts/capacity-prompt-21258-r2/attribution.json)、[baseline-attribution.json](../../artifacts/capacity-prompt-21258-r2/baseline-attribution.json) | 容量重试、模型调用区间与任务重叠 |
| 两窗口各自的 `results/` | 完整执行、可信评分、工作量记录及硬件采样 |

基线采样覆盖 2542.49 秒，最大间隔 5.03 秒；改进窗口覆盖 1785.85 秒，最大间隔 7.50 秒。
利用率按真实采样间隔积分，不是简单对采样点取平均。它们仍然是采样统计，不能用来还原采样间隔内所有瞬时行为。

首次启动曾因基础框架在导入 Jupyter 配置时读取 `SUPERIMAGE_DIR` 而失败。修复为配置构造时读取，
并加入清理环境下独立进程回归测试后，才得到本页报告的完整重跑；失败证据保留在相邻的
`artifacts/capacity-prompt-21258/`。部署故障与调度策略对照应分开，不把首次失败计入任一提示窗口。

## 手动复现本报告

先按 [PRO 6000 操作示例](../experiments/PRO6000_EXPERIMENT.md) 申请新 allocation 并启动模型，
再按 [实验生命周期](../experiments/EXPERIMENT_LIFECYCLE.md) 分别启动池、提交、评分、清理。
下面是独立项目完整重跑的控制条件；历史交错/纯 GPU 试验不由这两窗口替代。

| 项目 | 两窗口共同设置 | 基线 | 容量提示 |
| --- | --- | --- | --- |
| 负载 | Jigsaw/Cactus 各 6 份，Cactus 每次 fit 144 epochs，seed 42 | grouped | grouped |
| 池 | agent，最大容量 10，5 个物理核/当时 10 个逻辑名额，各候选 1 名额 | baseline | capacity_consistent |
| 预算 | 宿主 RSS 32768 MiB、可用 RAM 4096 MiB、执行卡显存余量 8192 MiB | 相同 | 相同 |

每个窗口单独执行以下步骤，分别选择 `baseline`、`capacity_consistent`；用新 label 和输出目录。
实际 CPU affinity 应核对是否与报告配置一致，不能只靠 `POOL_CPUS=5` 假设 SMT 拓扑。

```bash
export LABEL=prompt-baseline-$(date +%Y%m%d-%H%M%S)
export EXPERIMENT="$PROJECT_ROOT/artifacts/$LABEL"
export POOL_CPUS=5 POOL_MAX_CAPACITY=10 POOL_CPUS_PER_EXECUTION=1
export POOL_HOST_MEMORY_MIB=32768 POOL_HOST_AVAILABLE_MIB=4096 POOL_GPU_HEADROOM_MIB=8192
export POOL_AGENT_PROMPT_VARIANT=baseline
bash scripts/serve_pool.sh agent "$LABEL" > "runtime/$LABEL.log" 2>&1 &
"$PYTHON_BIN" -m sharedsandbox.experiments.workloads \
  --output "$EXPERIMENT/workload" --jobs-per-task 6 --epochs 144 --order grouped
bash scripts/run_window.sh "$LABEL" "$EXPERIMENT/workload/manifest.json" "$EXPERIMENT/results"
```

停止并清理前一池后再启动另一个窗口，模型服务保留。按生命周期的结果比较命令检查 matched-work 和分数，
再用 `sharedsandbox.experiments.analyze_agent_ablation <baseline-results> <treatment-results> --output <analysis.json>`
分析容量拒绝和调用重叠。移除的一键驱动曾执行全窗口内存 watchdog；当前手动流程不自动执行它，
应监控采样并记录任何安全中止。不能把删除编排后的操作差异伪装成历史执行环境完全相同。

队列顺序对照用相同代码和训练量，固定 `colocated`，容量 6，分别生成 grouped/interleaved manifest；
历史纯 GPU 十二副本窗口需只保留 Cactus，并完整记录容量、代码和来源，不能用混合窗口代替。
迁移后的源码导入、适配与评分边界见 [Dojo/MLEBench 接入](../architecture/INTEGRATION.md)。

## 能得到的结论与下一步

1. 对这组自行构造的固定混合负载，容量语义清楚的观测与提示可以减少无效动作、提早 GPU 准入，并改善整批完成时间。
2. 强规则基线、宿主内存成本与调用重叠必须一起看；不能只展示相对于原提示的加速或 GPU 利用率。
3. 这是一对固定顺序、单 seed、单节点硬件的完整重跑，不是多次重复的置信区间，也不是 3090 等其他硬件上的验证。
4. 下一步应在同轮对照中加入交错固定容量，逆序运行并做多种子重复，再引入不同代码、显存需求与错峰到达。
5. 要回答真实搜索的收益，需另外从 Dojo 搜索轨迹构造有来源记录的回放，或直接测端到端搜索，并同时比较搜索预算、提交质量和时间；本页十二任务不能替代这项证据。
