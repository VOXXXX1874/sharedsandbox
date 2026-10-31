"""Disposable Gateway/kernel runner, monitored by the lease supervisor."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import sys
import time

from .processes import atomic_json, identity


def run(specification):
    attempt = Path(specification["attempt_directory"])
    request = specification["request"]
    started = time.time()
    if specification["backend"] == "fake":
        random.seed(request["seed"])
        try:
            exec(compile(request["code"], "candidate.py", "exec"), {"__name__": "__main__"})
        except BaseException:
            atomic_json(attempt / "runner_result.json", {"exit_code": 1, "exec_time": time.time() - started})
            raise
        atomic_json(attempt / "runner_result.json", {"exit_code": 0, "exec_time": time.time() - started})
        return 0

    from .gateway import Gateway
    from .kernel import KernelSession

    gateway = None
    executor = None
    try:
        gateway = Gateway(specification)
        atomic_json(attempt / "gateway_identity.json", {**identity(gateway.process.pid), "port": gateway.connection_info.port})
        executor = KernelSession(gateway, timeout=max(1, int(request["timeout_seconds"])))
        startup_seconds = time.time() - started
        seed = request["seed"]
        code = f"import random\nrandom.seed({seed})\nimport numpy as np\nnp.random.seed({seed})\n" + request["code"]
        result = executor.execute(code)
        atomic_json(attempt / "runner_result.json", {**asdict(result), "startup_seconds": startup_seconds})
        return result.exit_code
    finally:
        try:
            if executor is not None:
                executor.close()
        finally:
            if gateway is not None:
                gateway.stop()


if __name__ == "__main__":
    sys.exit(run(json.loads(Path(sys.argv[1]).read_text())))
