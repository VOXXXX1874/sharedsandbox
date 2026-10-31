"""Local solver extension for explicit pool-compatible data preview behavior."""

import asyncio

from dojo.solvers.greedy import Greedy

from .data_preview import PREVIEW_CODE


class PoolGreedy(Greedy):
    def _analyze(self, node):
        analysis, metrics = asyncio.run(self.analyze_fn(self.task_desc, node))
        node.operators_used.append("analysis")
        node.operators_metrics.append(metrics)
        self.logger.info(f"Node analysis completed: {metrics}")
        return analysis

    def update_data_preview(self, state):
        if self.cfg.data_preview:
            result = state["solver_interpreter"].run_preview(PREVIEW_CODE)
            if result.exit_code != 0 or result.timed_out:
                raise RuntimeError("pool data preview failed: " + "\n".join(result.term_out))
            self.data_preview = "\n".join(result.term_out)
        else:
            self.data_preview = "(No data preview requested)"
