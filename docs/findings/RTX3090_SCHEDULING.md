# RTX 3090：单卡 27B 调度服务与混合负载实验

**主要结论：饱和纯 GPU 负载继续共置收益有限，混合负载有互补空间；带已知类别先验的交错基线可接近或优于 agent，明确容量语义能修正部分行为，但尚未证明 agent 相对强规则的稳定优势。**

## 当前状态与证据

2026-10-31 在课程 allocation 的两张 24 GiB RTX 3090 上执行。一张运行模型服务，
另一张运行候选；不是两卡合并推理。策略对照已在 allocation 到期前主动停止；只把下表中
已完成且 matched-work 校验通过的窗口作为结果。

- [启动与配置流程](../experiments/RTX3090_DEMO.md)。
- [硬件与模型参数](../../artifacts/3090-23131-sweep/hardware.json)。
- [三项模型探针](../../artifacts/3090-23131-sweep/model-probes.json)：算术、Python、JSON 全部通过。
- [校准窗口](../../artifacts/3090-23131-calibration/calibration/results/measurements.json)。
- [策略矩阵实时状态](../../artifacts/3090-23131-sweep/state.json)。

## 已完成：负载校准

固定容量 2，交错提交一份完整 Jigsaw 和一份 Cactus；Cactus 每次 fit 12 epochs。
这是项目提供的两个程序，不是真实 Dojo 搜索采样的两个 solution。
两题都完成、输出 submission，并通过可信评分。

| 项目 | Jigsaw | Cactus |
| --- | --- | --- |
| 训练行数 | 159571 | 14175 |
| 实际训练量 | 两折 + 全量重训，共 18 次拟合 | 验证 + 全量重训，共 2 次拟合、1212 steps |
| 程序内计时 | 717.24 秒 | 157.45 秒 |
| kernel 执行计时 | 729.07 秒 | 183.91 秒 |
| 可信测试分数 | 0.98018 | 0.99996 |

窗口 makespan 为 **766.05 秒**，两任务均成功；执行卡采样峰值显存 2338 MiB。
程序内计时、kernel 计时、窗口 makespan 范围不同，不能混用。
该校准包含冷启动，并与模型首次加载/编译重叠，不作为调度策略对照窗口。
它表明 12 epochs 的 GPU 任务明显短于 CPU 任务，因此后续统一增加到 48 epochs，
保留完整数据与验证/重训工作量，而不是直接照搬 Blackwell 上的六份/题、144 epochs。

## 实验矩阵与控制条件

所有策略共享单卡执行硬件、每任务两个 CPU、最大容量 4、执行卡 4 GiB 安全余量。
模型使用 AWQ-INT4 的固定 revision、32k 上下文、fp8 KV、eager、单推理序列；
每次调度最多输出 768 tokens，API 超时 180 秒。推理时间不从窗口 makespan 中扣除。

1. 两份 Jigsaw + 两份 Cactus：固定交错并发 2、固定交错并发 4、固定分组并发 2、
   原 agent 分组、显式容量提示 agent 分组、显式容量提示 agent 交错。
2. 三份 Jigsaw + 一份 Cactus：固定交错并发 4 与显式容量提示 agent。
3. 一份 Jigsaw + 三份 Cactus：固定交错并发 4 与显式容量提示 agent。

固定并发 4 是必要对照：agent 若仅胜过并发 2，可能只是利用更多容量，
不能据此证明模型策略优于简单的足量并行。同为交错队列的对照进一步排除顺序差异。
比例变化用来观察 CPU 长尾与 GPU 竞争，不将一个比例的结果外推为普适结论。

首个 agent 窗口已实际产生两个有效决策：先以容量 2 准入两份 Jigsaw，约 29 秒后
增至容量 4 并准入两份 Cactus。最初两次 API 延迟分别为 26.08 和 28.62 秒，均无错误。
这是调度链已跑通的证据，**不是最终效率收益**；最终要结合完整窗口、工作量、测试分数、
GPU 利用率、队列等待及拒绝动作判读。单次按顺序运行还存在缓存、热状态和顺序混杂。

## 已完成：策略窗口

每个窗口包含两份 Jigsaw 和两份 Cactus，48 epochs；四个 execution 均成功，工作量、代码哈希、
分数和环境校验均通过。时间是端到端 makespan，包含模型决策延迟。

| 策略 | 队列/容量 | makespan |
| --- | --- | ---: |
| 显式容量提示 agent | grouped，动态 2→4 | **787.78 s** |
| 原 agent | grouped，动态容量 | **780.80 s** |
| 固定交错 | interleaved，容量 2 | **1031.49 s** |
| 固定交错 | interleaved，容量 4 | **763.34 s** |
| 固定分组 | grouped，容量 2 | **1313.14 s** |
| 显式容量提示 agent | interleaved，动态容量 | **781.41 s** |

结论是有限且硬件相关的：容量 2 下，交错相对同容量分组的吞吐加速比为 **1.273 倍**（耗时减少 **21.4%**）；固定交错从容量 2
提升到 4 后降到 **763.34 秒**，略快于 agent 的 787.78 秒，因此 agent 没有证明优于
一个容量设置足够高的简单基线。同为 grouped 的原 agent 与显式容量提示 agent 只差 **6.98 秒**，
不能据此声称容量提示有效；同为交错顺序时 agent 仍比固定容量 4 慢约 **2.4%**。

任务比例窗口中，三份 Jigsaw + 一份 Cactus 的固定交错容量 4 为 **782.74 秒**，对应
显式容量提示 agent 为 **831.81 秒**，agent 慢 **6.3%**。一份 Jigsaw + 三份 Cactus 的
固定交错容量 4 为 **799.09 秒**；allocation 即将到期，未启动对应 agent，因此该比例没有
完整 agent 对照。结果文件见 `artifacts/3090-23131-sweep/compare-*.json`，总状态见
`artifacts/3090-23131-sweep/state.json`。不能将这些数外推到 Blackwell、长上下文或真实 Dojo 搜索。

## 手动复现本报告

先按 [3090 demo](../experiments/RTX3090_DEMO.md) 启动单卡模型，再手动执行每个窗口；
不得直接运行历史 `runtime/` 中的 sweep 脚本，它依赖已删除的编排模块且包含过期 allocation。
共同设置：Cactus 48 epochs、seed 42、每 execution 2 个 affinity CPU ID、池最大容量 4、
显存余量 4096 MiB、宿主预算 32768 MiB/可用下限 4096 MiB、调度回复 768 tokens/超时 180 秒。

| 窗口 | Jigsaw:Cactus | order | mode | prompt variant | 固定容量 |
| --- | --- | --- | --- | --- | --- |
| balanced-agent-guided | 2:2 | grouped | agent | capacity_consistent | 不适用 |
| balanced-interleaved-2 | 2:2 | interleaved | colocated | 不适用 | 2 |
| balanced-interleaved-4 | 2:2 | interleaved | colocated | 不适用 | 4 |
| balanced-agent-baseline | 2:2 | grouped | agent | baseline | 不适用 |
| balanced-grouped-2 | 2:2 | grouped | colocated | 不适用 | 2 |
| balanced-agent-interleaved | 2:2 | interleaved | agent | capacity_consistent | 不适用 |
| cpu-heavy-interleaved-4 | 3:1 | interleaved | colocated | 不适用 | 4 |
| cpu-heavy-agent | 3:1 | grouped | agent | capacity_consistent | 不适用 |
| gpu-heavy-interleaved-4 | 1:3 | interleaved | colocated | 不适用 | 4 |

例如固定交错容量 4：在 demo 中将池改为 `colocated`、`POOL_COLOCATED_CAPACITY=4`，
负载使用 `--cpu-jobs 2 --gpu-jobs 2 --epochs 48 --order interleaved`；其余步骤不变。
agent 容量从 0 开始由模型动作建立，不把历史状态里的 capacity=2 理解为强制启动容量。
窗口按表中顺序执行，每次新建池/输出目录并清理旧池；保留每个窗口评分、资源与模型动作。
该顺序没有做逆序或多次重复，不能提供统计显著性结论。各配对使用
[结果比较](../experiments/EXPERIMENT_LIFECYCLE.md#结果比较) 命令生成独立 comparison 文件。

容量提示不是“无论资源如何都跑满 max capacity”：它明确总活跃数、剩余名额和同动作扩容的语义，
CPU、RAM、显存检查仍必须通过。尚需未知任务类别、异构显存需求、错峰到达和真实搜索等实验，
才能验证 agent 是否能以更少先验或更强适应性弥补推理成本；这些目前是研究问题，不是已证实收益。
