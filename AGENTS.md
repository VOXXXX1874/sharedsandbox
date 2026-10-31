# Sharedsandbox

这个仓库的主要目的是对付课程项目（后续也可能扩展成研究项目），初期的开发主要是基于我私人的研究项目完成的，现在独立出来成为一个仓库。

- `src/sharedsandbox/` 是执行池与 Dojo 适配层，`vendor/aira-dojo/` 是基础框架；新增调度功能优先放执行池。
- `deploy/` 管理 Slurm、Singularity、vLLM 启动；`scripts/` 是用户入口。
- 资产路径使用 `assets/` 的软链接和 `.env.local`；令牌仅在新 runtime 中创建。
- 调试和日志写入 `runtime/`，正式复现结果写入 `artifacts/`。文档只保留入门、实验流程和关键发现。
- 修改文件使用 apply_patch；不提交、不新建分支。保留第三方原有许可证。
- 测试：`bash scripts/test.sh`。实验按 `docs/experiments/EXPERIMENT_LIFECYCLE.md` 手动分阶段运行；各报告的复现配置放在 `docs/findings/`。
