# Sharedsandbox 执行池设计

## 模块边界

`ledger.py` 持久化队列、run、租约与内存预留；`engine.py` 控制准入、worker 接管和回收。`worker.py`、`processes.py` 管超时与子进程，`gateway.py`、`kernel.py` 在隔离容器中运行候选。`http_service.py`、`client.py` 提供带令牌与证书的调用边界。

`observations.py` 汇总代码、反馈、预算及硬件；`model_policy.py` 异步请求模型；`admission_guard.py` 校验结构化动作。`dojo_adapter.py`、`dojo_solver.py`、`dojo_task.py` 通过继承和组合接入基础框架。`layout.py` 定义本项目及 vendored 源码路径，worker 不再依赖旧目录的 editable 安装。

实验目录保留固定负载生成、replay、可信评分、配对比较、时间统计和一个复现驱动。旧暂停/恢复驱动、故障探测脚本、容量矩阵接续脚本及逐次流水账未迁入。

## 基础框架

基础源码和通用基础设施位于 `vendor/aira-dojo`，单独保留许可证及来源。MLEBench 在 `vendor/mle-bench`。Slurm 源码快照创建时会将框架和独立 benchmark 源码一起放入快照；源码 revision 从 `SOURCE.json` 获取，运行不依赖 Git 历史。自定义 critic 搜索器、微调模型实验配置和旧机器模型端点已剔除。

部署从 `.env.local` 读取机器路径、Hugging Face 缓存和模型配置；设备 UUID 在各 Slurm step 内按 CUDA 实际可见设备识别，不静态配置。模型直接复用 `HF_HOME`，数据与镜像通过 `assets/` 链接复用。服务证书与 API 令牌在新 runtime 创建，原项目的 `.env`、访问凭证、Git 历史、训练输出和研究子模块均未迁入。

## 一次候选执行的数据流

```text
Dojo 或固定负载客户端
  -> PoolClient -> HTTPS -> Ledger 注册 run、候选与队列
  -> Engine 选择准入 -> CPU/GPU 租约 -> Worker 监督超时和进程
  -> Runner -> Gateway/Singularity -> Jupyter Kernel 执行候选
  -> 独立 attempt 产物归档 -> 客户端取结果 -> 可信 MLEBench 评分
```

`Ledger` 的持久化状态与 `Engine` 的单控制器锁防止重复调度；同一 run 的候选串行，
不同 run 在容量与 CPU 槽允许时共置。worker 回执支持服务恢复时接管，而不是重跑已启动候选。
超时和取消须确认子进程已回收才释放租约，清理失败不能直接把资源当成空闲。

## 调度与安全边界

固定容量、OOM 降级重试、agent 可见信息与决策频率的具体流程见 [调度行为说明](SCHEDULING_BEHAVIOR.md)。

固定策略由账本选择可执行候选；agent 策略由 `observations.py` 组织代码、反馈、预算和资源观测，
`model_policy.py` 异步请求模型，`admission_guard.py` 校验结构化容量与准入动作，再由同一租约链执行。
模型的建议不直接启动进程。`hardware.py`、`telemetry.py` 记录宿主和 GPU 资源供决策与分析使用。

HTTPS 证书与 token 约束客户端访问，输入根目录由服务端配置，候选不能任意指定宿主挂载；
public 数据只读提供给候选，private 留给评分端。这里的调度预算、CPU affinity 和进程清理不等于
完整的操作系统级 RAM/显存硬隔离；不要把模型 guard 当成任意不可信代码的绝对安全沙箱。

## 部署与实验层

`scripts/` 提供各阶段用户入口，`deploy/` 将配置转为 Slurm step、容器和服务进程；
`slurm_gpu.py` 在 step 内识别 CUDA 可见设备，避免把某次 allocation 的 UUID 固化到配置。
`experiments/` 只组织负载、归档、评分、统计和配对，不改变 Dojo 的全局 interpreter 注册表。
配置入口与生效时机见 [实验配置](../experiments/EXPERIMENT_LIFECYCLE.md#配置来源与覆盖规则)。
