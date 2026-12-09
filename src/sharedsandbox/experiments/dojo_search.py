"""Run an existing Dojo solver against the independent HTTPS interpreter."""

import argparse
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


def resource_instructions(task, profile):
    if profile == "natural":
        return ""
    common = ("\nThis is a resource-complementary search workload. No network or pretrained model downloads are available. "
              "Use one fixed stratified training/validation split instead of five-fold cross-validation for this short budget. "
              "Print the held-out validation metric, not a training metric. Reserve time to predict all test rows and write submission.csv. ")
    if task == "aerial-cactus-identification":
        return common + ("Train a compact PyTorch CNN from scratch on CUDA; do not use a CPU-only feature classifier. "
                         "Set torch.set_num_threads(1) and DataLoader num_workers=0. "
                         "Bound training to at most 180 seconds using a wall-clock check and always perform test inference afterwards. ")
    if task == "jigsaw-toxic-comment-classification-challenge":
        return common + ("Use a CPU-only sparse text classifier such as hashing or bounded TF-IDF with SGDClassifier or naive Bayes. "
                         "Do not use CUDA, transformers, pretrained embeddings or dense conversions. "
                         "Bound feature extraction and fitting so all six target columns finish within the candidate limit. ")
    raise ValueError("complementary profile supports Cactus and Jigsaw only")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=3, help="candidate iterations after the solver's initial root")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--budget", type=int, default=1800)
    parser.add_argument("--model-url", default=os.environ.get("MODEL_URL", "http://127.0.0.1:18080/v1"))
    parser.add_argument("--pool-url", default="https://localhost:18443")
    parser.add_argument("--data-preview", action="store_true")
    parser.add_argument("--resource-profile", choices=("natural", "complementary"), default="natural")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[3]
    directory = args.directory.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("search output directory must be empty")
    model_directory = Path(os.environ.get("MODEL_RUNTIME_DIR", str(repository / "runtime/model")))
    token_file = Path(os.environ.get("MODEL_TOKEN_FILE", str(model_directory / "token")))
    os.environ["PRIMARY_KEY_QWEN3_8_27B"] = token_file.read_text().strip()
    os.environ["HOST_QWEN3_8_27B"] = args.model_url
    proxy_hosts = {"127.0.0.1", "localhost", urlsplit(args.model_url).hostname, urlsplit(args.pool_url).hostname}
    no_proxy = ",".join(sorted(host for host in proxy_hosts if host))
    os.environ["NO_PROXY"] = no_proxy
    os.environ["no_proxy"] = no_proxy
    os.environ["HARDWARE"] = os.environ.get("SEARCH_HARDWARE", "one shared NVIDIA RTX PRO 6000 Blackwell GPU and one CPU thread")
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
        if args.resource_profile == "complementary":
            for name in ("init_user_message_prompt_template", "user_message_prompt_template"):
                template = getattr(operator, name, None)
                if template is not None:
                    template.template = template.template.replace("5-FOLD CROSS-VALIDATION", "FIXED HELD-OUT VALIDATION").replace(
                        "5-fold cross-validation", "fixed held-out validation")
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
        from dojo.core.tasks.constants import TASK_DESCRIPTION
        task_info[TASK_DESCRIPTION] += (f"\nEach candidate execution has a hard limit of {args.timeout} seconds. "
                                        "Use a bounded training workload that finishes and writes submission.csv within that limit. "
                                        "The total search budget also includes queueing and model calls.")
        task_info[TASK_DESCRIPTION] += resource_instructions(args.task, args.resource_profile)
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
