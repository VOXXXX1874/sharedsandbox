# 真实 MLE 搜索下的共享 GPU 调度

## 结论

本轮把中期的固定程序负载扩展为 **20 个真实 Dojo 端到端窗口、80 个并发搜索、240 次候选执行**。
覆盖同题、随机异题、明确 CPU/GPU 约束的互补任务，并额外保留自然混合任务。
每个窗口四搜索争用一张执行卡，另一张卡专门提供候选生成和调度模型；不是两张卡都用于训练。
20 个窗口均正常结束、清理回执全部通过，耗时 **15.74–29.33 分钟**，没有窗口超过三小时。
80 个搜索中 53 个找到求解器认可的有效解；正常结束不等于找到有效解。

**没有证据证明 agent 稳定优于强固定基线。** 它在互补组有较好的耗时/有效解权衡，但固定 4 槽更快，
固定 2 槽的有解率更高；同题组中 agent 没有胜出。真实生成代码的错误、下载失败、训练量变化和模型调用成本
不能被解释为纯粹的调度效果。这些负结果与强基线必须保留在期末报告中。

主图：`artifacts/real-search-30586/overview.png`，另有 PDF/SVG。
图中点为单窗口，柱为均值，范围线仅为两次观测的 min–max，**不是置信区间**。

## 负载、策略与控制条件

执行流程是真实 `PoolGreedy` 的 draft、debug/improve、analyze 与执行反馈，不是模板复制或人工编写最优解。
同一搜索串行，不同搜索并发。每窗四个搜索，每搜索三次实际候选迭代，另有一个空 root 和一次 data preview。

| 项目 | 设置 |
| --- | --- |
| 节点 / GPU | `projgpu39`，两张 96 GB RTX PRO 6000 Blackwell；一张模型卡、一张执行卡 |
| allocation | 正式窗口为 `30586`；启动故障和基础设施检查为此前的 `29975` |
| CPU | 模型 step 6、池 step 5、客户端 step 1；每候选一个 affinity CPU ID，最大并发 4 |
| 生成与调度模型 | `cyankiwi/Qwen3.8-27B-AWQ-BF16-INT4`，revision `dc430725f831dd90d9271738b877879a46a82239` |
| 生成采样 | temperature 0.6、max output 8192 tokens、关闭 thinking；生成与调度共享模型服务 |
| 模型服务 | max context 131072、max sequences 8、GPU memory utilization 0.85、eager、`VLLM_CUDA_COMPAT=1` |
| 执行 / 搜索 / 窗口预算 | 300 / 1800 / 2700 秒；执行预算包含容器和 kernel 启动；排队计入搜索预算 |
| seed 组 | 首轮四搜索 42–45；互补组另有 52–55。生成 API 未固定采样 seed，不是相同代码的配对实验 |
| 镜像 | 所有窗口复用同一执行和 vLLM SIF；SHA-256 见 `artifacts/real-search-30586/images.sha256` |

四种策略：

- **naive**：`colocated` 模式、固定容量 1，每张执行卡最多一个候选容器。
- **colocate=2**：固定容量 2，GPU OOM 经清理验证后，本窗口该卡永久降为容量 1；同一候选仅重试一次。
- **colocate=4**：固定容量 4，作为与 agent 并发上限匹配的强规则基线，具有相同 OOM 回退。
- **agent**：`capacity_consistent` 提示，最大容量 4，根据候选代码、队列和资源观测准入；保留原 admission guard。
  宿主 RSS 预算 32768 MiB、最低可用 RAM 4096 MiB、GPU headroom 8192 MiB，调用间隔 3 秒。
  启动仍显式设置 `POOL_COLOCATED_CAPACITY=2`，仅用于配置校验，不决定 agent 的动态容量。

“共置”在本实现中是 **多个独立候选容器共享一张 GPU**，不是多个候选共享一个 Python 容器或解释器状态。

| 场景 | 四个搜索的任务 | 提示与资源类型 |
| --- | --- | --- |
| 同题 | Cactus × 4 | `natural`：保留 Dojo 的五折要求，不强制选 GPU 模型 |
| 随机异题 | Spooky、Leaf、Cactus、Leaf | `natural`；用 `random.Random(20261124).choices([Cactus, Jigsaw, Leaf, Spooky], k=4)` 固定 |
| 互补 | Cactus、Jigsaw、Cactus、Jigsaw | `complementary`：Cactus 为从头训练的 CUDA CNN，Jigsaw 为 CPU 稀疏文本分类；不下载权重，固定验证 holdout |
| 自然混合（额外对照） | Cactus、Jigsaw、Cactus、Jigsaw | `natural`，不把题目名称直接视为已实现 GPU/CPU 互补 |

互补配置仍由 LLM 自行生成、调试和改进代码，但明确约束资源类型；为了短预算，用 holdout 覆盖算子的五折要求。
因此不能与 natural 合并为同一实验。首轮各场景切换策略顺序；互补组首轮 agent→2 槽→naive，
第二组 naive→agent→2 槽；固定 4 槽为后补控制，顺序效应仍未消除。

## 结果一：同题、随机异题与自然混合

每格为 **端到端分钟数 / 有解搜索数（共 4 个）**。这是单窗口观测，不是多次重复均值。
端到端时间包括生成、排队、容器执行、可信评分与搜索收尾；即使更早失败，也不能据此宣称吞吐提升。

| 策略 | 同题 Cactus | 随机异题 | 自然混合 |
| --- | --- | --- | --- |
| naive | 20.29 / 4 | 24.05 / 1 | 29.33 / 2 |
| colocate=2 | 15.74 / 3 | 25.90 / 2 | 24.45 / 1 |
| colocate=4 | 17.77 / 4 | 23.89 / 3 | 17.52 / 1 |
| agent | 20.71 / 3 | 22.30 / 3 | 22.89 / 3 |

- 同题组：固定 4 槽比 agent 更快且有解搜索更多；固定 2 槽最快，但比 naive/4 槽少一个有效解。
- 随机组：agent 本轮略快于固定 4 槽，二者均 3/4 有解；只有一轮，不能证明稳定优势。
- 自然混合组：agent 比 naive 更早完成且有解搜索更多；但固定 4 槽更快，只得到 1/4 有效解。
  不能只展示相对于 naive 的耗时比，隐藏强基线和质量差异。

## 结果二：资源约束互补组，两个 seed 组

每组均为四个搜索。这里均值只在相同互补任务配置下计算，不混入 natural。

| 策略 | seed 42–45：分钟 / 有解 | seed 52–55：分钟 / 有解 | 平均分钟 | 有解搜索总数 / 8 | 平均候选累计排队秒 |
| --- | --- | --- | ---: | ---: | ---: |
| naive | 24.95 / 2 | 20.10 / 2 | 22.53 | 4 | 2151.39 |
| colocate=2 | 20.02 / 4 | 24.11 / 4 | 22.07 | 8 | 821.66 |
| colocate=4 | 17.09 / 2 | 16.51 / 2 | 16.80 | 4 | 2.33 |
| agent | 18.27 / 4 | 17.27 / 3 | 17.77 | 7 | 202.61 |

agent 比固定 2 槽平均更早结束，但少一个有解搜索；固定 4 槽耗时最短、几乎没有排队，但有效解更少。
**并发、时间和解质量之间有权衡，当前没有同时占优的唯一策略。**
不能从这些自适应代码轨迹推断固定 4 槽导致质量下降：生成代码和实际训练量不同，本轮没有匹配候选因果对照。
两个 seed 组也不足以给出可靠的置信区间或显著性结论。

可信评分按不可变 attempt 的 submission 计算，搜索仍按模型从 stdout 提取的验证分数选节点，
`use_test_score=false`。分析再读取所选节点的 private score，不按 private score 重新挑选。
完整每搜索验证/私有分数见 `artifacts/real-search-30586/searches.csv`；不同题目的 AUC、log loss 方向不同，
不做跨题目的原始分数平均。初轮互补 agent 的 Cactus private AUC 为 0.99977、0.99963，
Jigsaw 为 0.97851、0.97727；其余窗口和无解项全部保留在 CSV 中。

## 系统层发现与证据边界

1. **真实搜索不等于固定训练任务。** 240 次候选中，74 次执行成功、126 次失败、40 次超时。
   执行成功表示产出新的 submission artifact，并不自动等价于通过全部评分/分析或新增一个有解搜索。
   观测到 shape/stride/API 错误、缺失离线权重、五折训练超时等；它们构成实际服务负载，但不是调度器可直接消除的成本。
2. **题名不能代替遥测。** 自然混合 naive 的执行 GPU 时间加权利用率仅 0.486%。
   互补首轮 agent 的 CUDA/CPU 候选租约重叠 477.55 秒，第二组为 335.30 秒；这只是跨任务执行重叠，
   不等价于 GPU 饱和。互补首轮固定 2 槽 GPU 均值 28.94%，agent 为 0.972%，不能只用利用率评判搜索效果。
3. **强规则不可省略。** 互补固定 4 槽平均排队约 2.33 秒，而 agent 为 202.61 秒。
   显存宽裕、最多四搜索时，简单高容量已经可以消除排队；agent 需要靠更异构的资源压力证明其额外成本值得。
4. **调度推理有真实成本。** 五个 agent 窗口各 13–15 次调用，累计延迟 202.18–230.79 秒，
   prompt tokens 约 36.1–44.3 万、completion tokens 2500–2740，未观察到调用错误。
   这些调用与生成/执行重叠，不能把延迟总和直接相加到 makespan；同时共享模型卡可能干扰候选生成。
5. **自然窗口没有触发 OOM。** 20 窗的 OOM 回退数为 0，不能把回退当成本轮加速机制。
   独立真实 CUDA OOM 注入验证了：清理通过→降容量到 1→等待邻居结束→相同代码重试成功。
   该故障注入产生的是未评分的合成 submission，明确不计入 80 搜索/240 候选或质量结果。

## 复现与产物索引

先遵循 [实验生命周期](../experiments/EXPERIMENT_LIFECYCLE.md) 和
[PRO 6000 配置](../experiments/PRO6000_EXPERIMENT.md)，分阶段启动模型、池和 CPU-only 客户端。
新实验使用新 label，不覆盖已有 runtime/token 或 artifact。以下以互补固定 2 槽为例：

```bash
export ALLOCATION=<running-allocation>
source scripts/common.sh
VLLM_CUDA_COMPAT=1 bash scripts/serve_model.sh
```

在另一持续存活的终端运行 `bash scripts/probe_model.sh`，通过后另开终端启动池：

```bash
export LABEL=real-complement-colocate-new
POOL_MAX_CAPACITY=4 POOL_COLOCATED_CAPACITY=2 \
  bash scripts/serve_pool.sh colocated "$LABEL"
```

客户端也加载同样的 allocation/环境后执行：

```bash
/usr/bin/env -u SLURM_GPUS_PER_NODE srun --jobid="$ALLOCATION" --exclusive \
  --ntasks=1 --cpus-per-task=1 --gres=gpu:0 \
  "$PYTHON_BIN" -m sharedsandbox.experiments.search_window \
  --directory "runtime/$LABEL" --output "artifacts/$LABEL" \
  --tasks aerial-cactus-identification jigsaw-toxic-comment-classification-challenge \
          aerial-cactus-identification jigsaw-toxic-comment-classification-challenge \
  --steps 3 --timeout 300 --budget 1800 --wall-seconds 2700 --seed 42 \
  --resource-profile complementary
```

naive/4 槽分别改容量 1/4；agent 改模式，并设置 `POOL_AGENT_PROMPT_VARIANT=capacity_consistent`。
natural 去掉 profile 或设为 `natural`；同题/随机任务列表见上表。客户端退出不会自动停止手动模型或池，
切换前确认 terminal/cleanup receipt，按生命周期取消自己的旧池 step。

| 产物 | 内容 |
| --- | --- |
| `artifacts/real-search-30586-analysis.json` | 20 窗统一分析，明确 `matched_candidate_work=false` |
| `artifacts/real-search-30586/windows.csv`、`searches.csv` | 全部窗口指标和逐搜索所选验证/private 分数，含无解项 |
| `artifacts/real-search-30586/overview.{png,pdf,svg}` | 报告图；由同目录 `plot_results.py` 重建 |
| `artifacts/real-search-30586/audit.json`、`audit_results.py` | 覆盖矩阵、80 搜索正常退出、全部清理、同模型/资源/调度源码、代码与 154 个归档文件一致性审计 |
| `artifacts/real-search-30586/completion.json` | 最终覆盖、测试与 GPU 清理检查；历史驱动的延迟可见误报不代表仍有窗口在运行 |
| `artifacts/real-{same,random,complement,mixed}-*-30586-*` | 每窗 plan、配置/源码 hash、命令/退出码、Dojo checkpoint/代码/评分、attempt 副本、遥测、agent 决策 |
| `artifacts/real-complement-repeat-*-30586-r1` | 第二 seed 组 52–55；label 的 r1 不是与首组相同的 seed |
| `artifacts/real-search-30586/oom-calibration/verification.json` | 独立 CUDA OOM 故障注入；`benchmark_result=false` |
| `artifacts/real-search-30586/matrix_driver.py`、`confirmation_driver.py` | allocation 专属运行记录；独立建池、限时、验证清理再接续，不是通用一键部署入口 |
| `runtime/tests-real-search-final-verification.log` | `bash scripts/test.sh`：123 unittest + 54 pytest 通过 |

分析入口：`python -m sharedsandbox.experiments.analyze_search <窗口目录...> --output <analysis.json>`。
它拒绝含 invalid/unsafe 或未验证清理的窗口，区分候选与 preview，并按验证分数选节点。
完整本轮矩阵审计可运行 `python artifacts/real-search-30586/audit_results.py`；不会启动训练。

## 启动故障与未计入窗口

本节时间统一为 **2026-11-24 HKT**（对应美国西海岸 2026-11-23），不混入策略性能统计。

- `29975.2` 模型 step 在 Slurm 控制器中占卡，但节点无对应进程；取消/强杀/超时未清除。
  保留失败搜索 `artifacts/final-smoke-29975/cactus-s42`，结束旧 allocation 后，重新申请同节点双卡得到 `30586`。
  当前站点新申请 CPU/GPU 配额规则要求本次用 12 CPUs；16/24 CPUs 的申请未通过。
- 训练与评分基础设施检查 `artifacts/final-infra-29975` 成功：Jigsaw 0.98018、Cactus 0.99218，
  总计 838.56 秒；这是固定模板检查，不是真实搜索对照。
- vLLM 镜像为 PyTorch 2.13.0+cu130，默认宿主驱动只报告 CUDA 12.8，模型初始化失败。
  镜像 `/usr/local/cuda/compat` 的实际 GPU 张量探针通过后，使用 opt-in `VLLM_CUDA_COMPAT=1`，未修改系统驱动或训练镜像。
- 最初 240 秒候选窗口中，一次 timeout 的 kernel 未在 3 秒强杀等待内退出，池正确隔离 GPU。
  `artifacts/real-mixed-naive-30586-r1/invalid.json` 留证。后续把清理验证等待上限改为 30 秒，
  没有绕过 quarantine；20 个正式窗口未再发生 cleanup_failed，但这不等于证明所有挂死都能被清理。
- 一次 agent 在 workload 前因默认 colocated capacity 6 大于 max capacity 4 启动失败；修正显式参数后运行新 label。
  归档驱动也遇到共享文件系统上的产物延迟可见，曾在结果已完成时报告缺失；人工核对原 step 与终态后只接续未完成窗口，
  没有重复运行已完成搜索。最终覆盖以 `audit.json` 为准，而不是旧 runtime 进度文件。
- OOM 验证脚本首次在保留 SQLite 游标时发 HTTP 请求导致验证读取超时；改为 fetchall/关闭连接后，
  对同一组三条既有记录复核通过，未重新触发 OOM 或重跑候选。

## 下一步

期末可报告：真实搜索接入、资源/生命周期鲁棒性、三类负载及强规则对照、时间—质量权衡、LLM 调度开销，
以及“没有证明 agent 普遍更好”的证据边界。
后续若研究调度因果收益，应从这些带来源轨迹构造匹配候选回放，控制实际训练量与到达过程，再增加 seed 和更异构的显存压力；
不能用当前不同代码的耗时比替代这项证据。
