# ML Systems course project proposal

英文 proposal，使用基础 `article` 双栏模板、10pt 正文和 TikZ 系统图。**最终 PDF 共两页，包含参考文献。**

- [proposal.pdf](proposal.pdf)：可直接阅读/提交的文件。
- [proposal.tex](proposal.tex)：正文与可编辑系统图。
- [references.bib](references.bib)：13 条参考文献（含 AIRA-dojo 论文），PDF 中的文献标题可点击访问原始来源。
- [扩展调研](../survey/system/shared_sandbox/scheduling_virtualization_extension.md)：中文记录经典调度文献、CPU/GPU 虚拟化边界、新颖性修正和实验注意事项。

核心问题是：在候选到达不可预测、难以获得干净 profile 的长期 MLE 搜索中，共享执行系统如何提高资源利用率和评估吞吐。系统结合监控、代码语义和历史执行记录进行负载估计与调度；LLM agent 是分析代码、检索经验并建议资源分配的内部组件。评估包含固定配额、静态共享、telemetry-only 和代码启发式基线，以及语义/检索/干扰上下文消融。

编译（在本目录运行）：

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build proposal.tex
cp build/proposal.pdf proposal.pdf
```

仅使用 TeX Live 常规包，无需外部图片、shell escape 或下载会议模板。`build/` 存放编译中间文件，不纳入版本管理；根目录的 `proposal.pdf` 是交付件。

验证：已用 `latexmk` 完成编译，并逐页渲染检查系统图与正文排版。PDF 两页，无未解析引用或 overfull box。
