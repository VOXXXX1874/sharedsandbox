"""One controlled replay followed by trusted CPU grading."""

import argparse
import json
from pathlib import Path
import time

from sharedsandbox.client import PoolClient

from .grade_replay import grade
from .replay import replay
from .summarize_window import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--pool-url", default="https://localhost:18443")
    args = parser.parse_args()
    deadline = time.monotonic() + 120
    while True:
        try:
            client = PoolClient(args.pool_url, (args.directory / "tls/token").read_text().strip(),
                                args.directory / "tls/server.crt")
            if client.health()["ready"]:
                break
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("pool did not become ready")
        time.sleep(1)
    replay(args.directory.resolve(), args.manifest.resolve(), args.output.resolve(), args.pool_url, require_idle=True)
    grade(args.output.resolve(), args.data_directory.resolve())
    (args.output / "measurements.json").write_text(json.dumps(summarize(args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
