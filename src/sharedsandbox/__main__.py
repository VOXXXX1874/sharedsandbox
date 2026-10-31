import argparse
import logging
import faulthandler
import signal
from pathlib import Path

from .config import PoolConfig
from .agent_config import AgentConfig
from .engine import Engine
from .http_service import PoolHTTPServer
from .ledger import Ledger


def interrupt_service(signum, frame):
    raise KeyboardInterrupt(f"received signal {signum}")


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    signal.signal(signal.SIGTERM, interrupt_service)
    parser = argparse.ArgumentParser(description="Candidate execution pool HTTPS service")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18443)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = PoolConfig.load(args.config)
    if config.worker_backend == "singularity":
        import os
        if not set(config.cpu_ids) <= os.sched_getaffinity(0):
            parser.error("configured CPUs must be in the Slurm step's CPU affinity")
    ledger = Ledger(config)
    engine = Engine(ledger, AgentConfig.load(args.agent_config) if args.agent_config else None)
    server = PoolHTTPServer((args.host, args.port), ledger, args.token_file.read_text().strip(),
                            args.certificate, args.private_key, health=engine.health)
    try:
        engine.start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
