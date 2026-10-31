# Dojo 与 MLEBench 的接入

## 源码与修改范围

| 部分 | 职责 | 本项目处理方式 |
| --- | --- | --- |
| `src/sharedsandbox/` | 执行池、调度和适配 | 新的调度与资源管理优先留在这里 |
| `vendor/aira-dojo/` | 搜索器、任务、配置与通用运行设施 | 固定源码快照，保留许可证，适配记录见 `SOURCE.json` |
| `vendor/mle-bench/` | 比赛定义、准备、提交校验与评分 | 固定版本，保留既有 `data.py` diskcache size_limit 补丁 |

源版本分别记录在两个 vendor 根目录的 `SOURCE.json`。数据和镜像不是 Python 源码快照的一部分，
通过 `assets/` 链接复用；模型用 `HF_HOME`。不依赖原研究目录或其 Git 历史。

## 为什么不直接修改 Dojo 的全局执行器

每个搜索 run 创建自己的 `PoolInterpreter`（`dojo_adapter.py`），实现 Dojo `Interpreter` 接口，
但将完整候选提交给 `PoolClient`，由 HTTPS 服务租用 CPU/GPU。run ID、seed、超时、工作区和结果
身份明确传递；同一个 interpreter 拒绝重叠调用，不保留跨候选 Python kernel 状态。
数据预览也是独立池任务，与训练候选使用不同 artifact，避免把旧提交误认作本次结果。

`PoolGreedy`（`dojo_solver.py`）组合原有 Greedy 搜索器，处理异步模型分析，并让数据预览走池。
`ArchivedMLEBenchTask`（`dojo_task.py`）继承原 MLEBench 任务，只在成功执行、取得本次新归档并
验证提交后评分；失败和超时不能回退到先前 `submission.csv`。private 答案由可信宿主评分代码读取。

`experiments/dojo_search.py` 将配置、client、interpreter、task 和 solver 组装起来。它是实际搜索入口；
固定负载实验只复用执行和评分链，不调用搜索器。运行方式见 [搜索接入](../experiments/EXPERIMENT_LIFECYCLE.md#dojo-搜索接入)。

## vendored Dojo 的必要适配

以下修改记录在 `vendor/aira-dojo/SOURCE.json`，不是新的调度策略：

- 去掉私人研究扩展，保留框架与通用设施。
- 无 Git 历史时使用 vendored 根目录和记录的源码 revision。
- Slurm 源码快照同时携带独立 benchmark 包，避免依赖旧工作目录的安装。
- Jupyter 镜像目录推迟到配置构造时读取，让清理环境后的 worker 也能导入 kernel 客户端。
- Slurm account、partition、QoS 改为每次启动可选设置，不在模块导入时强制要求环境变量；默认时限 24 小时。

`layout.py` 和 `scripts/common.sh` 组织本项目、Dojo、MLEBench 的源码导入路径。
后续调度功能应留在执行池层；只有通用框架兼容问题才修改 vendored 源码并更新来源记录。

## 数据准备与评分保持什么一致

Dojo 的准备包装脚本与 `mlebench.cli prepare` 使用同一 `download_and_prepare_dataset`，
因此共享比赛划分与底层校验逻辑。Dojo 额外解压 public 文件并生成 `public.tar`；两者入口不完全等价。
本池直接挂载 public 目录，不消费 tar。Cactus 训练需要解压后的图片目录，补解压步骤见
[数据检查](../experiments/EXPERIMENT_LIFECYCLE.md#数据检查)。

评分仍调用 vendored MLEBench 定义，不另写一套成绩规则。不同 attempt 的输出独立归档，
由 `grade_replay.py` 或适配任务读取对应归档进行可信评分，再由比较模块核对代码、seed、训练量与环境。

## 验证入口

`bash scripts/test.sh` 覆盖池的状态、执行、调度、归档和 Dojo 适配测试，并运行选定的框架基础设施测试。
`test_standalone.py` 验证源码独立性和 Slurm 快照，`test_preparation.py` 检查准备入口的后处理差别，
`test_dojo_adapter.py`、`test_dojo_task.py` 验证接口和归档评分边界。迁移后完整配对的执行与清理证据见
[固定负载调度实验](../findings/FIXED_WORKLOAD_SCHEDULING.md#生命周期证据与复现)，不把历史验收当作当前环境的就绪检查。
