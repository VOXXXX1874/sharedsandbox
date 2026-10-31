"""Run an existing Dojo solver against the independent HTTPS interpreter."""

import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=3, help="candidate iterations after the solver's initial root")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--budget", type=int, default=1800)
    parser.add_argument("--model-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--pool-url", default="https://localhost:18443")
    parser.add_argument("--data-preview", action="store_true")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[3]
    directory = args.directory.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("search output directory must be empty")
    os.environ["PRIMARY_KEY_QWEN3_8_27B"] = (repository / "runtime/model/token").read_text().strip()
    os.environ["HOST_QWEN3_8_27B"] = args.model_url
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ["HARDWARE"] = "one shared NVIDIA RTX PRO 6000 Blackwell GPU and one CPU thread"
    os.environ["TIME_LIMIT_SECS"] = str(args.budget)
    os.environ["TIME_LIMIT"] = f"{args.budget} seconds"
    os.environ["STEP_LIMIT"] = str(args.steps + 1)

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from dojo.config_dataclasses.omegaconf.resolvers import register_new_resolvers
    from dojo.utils.logger import config_logger
    from sharedsandbox.client import PoolClient
    from sharedsandbox.dojo_adapter import PoolInterpreter
    from sharedsandbox.dojo_task import ArchivedMLEBenchTask
    from sharedsandbox.dojo_solver import PoolGreedy

    register_new_resolvers()
    overrides = ["task=mlebench/aerial-cactus-identification", "solver=mlebench/greedy", "interpreter=jupyter",
                 f"task.name={args.task}", f"metadata.seed={args.seed}", "metadata.git_issue_id=sharedsandbox",
                 f"+logger.output_dir={output}", "logger.use_wandb=false", "logger.write_env_vars=false", "logger.print_config=false",
                 f"solver.step_limit={args.steps + 1}", f"solver.execution_timeout={args.timeout}",
                 f"solver.time_limit_secs={args.budget}", "solver.num_drafts=1", "solver.improvement_steps=1",
                 f"solver.data_preview={str(args.data_preview).lower()}"]
    for operator in ("draft", "improve", "debug", "analyze"):
        overrides.append(f"solver/client@solver.operators.{operator}.llm.client=litellm_qwen3.8-27b")
    with initialize_config_dir(config_dir=str(repository / "vendor/aira-dojo/src/dojo/configs"), version_base="1.3"):
        raw = compose(config_name="default_run", overrides=overrides)
    instantiated = instantiate(raw)
    configuration = OmegaConf.structured(instantiated)
    OmegaConf.resolve(configuration)
    cfg = OmegaConf.to_object(configuration)
    for operator in cfg.solver.operators.values():
        operator.llm.client.base_url = args.model_url
        operator.llm.generation_kwargs.update({"max_tokens": 8192, "temperature": 0.6,
                                               "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
    cfg.save()
    logger = config_logger(cfg)
    client = PoolClient(args.pool_url, (directory / "tls/token").read_text().strip(), directory / "tls/server.crt")
    interpreter = PoolInterpreter(client, run_id=output.name, input_ref=args.task, timeout=args.timeout,
                                  seed=args.seed, deadline=time.time() + args.budget)
    task = ArchivedMLEBenchTask(cfg.task)
    state = None
    started = time.time()
    try:
        state, task_info = task.prepare(solver_interpreter=interpreter, eval_interpreter=None)
        solver = PoolGreedy(cfg.solver, task_info=task_info)
        solver.load_checkpoint()
        state, solution, best_node = solver(task, state)
        summary = {"task": args.task, "seed": args.seed, "started": started, "finished": time.time(),
                   "has_solution": solution is not None, "best_metric": str(getattr(best_node, "metric", None))}
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
    finally:
        if state is not None:
            task.close(state)
        else:
            interpreter.close()
        logger.stop()


if __name__ == "__main__":
    main()
