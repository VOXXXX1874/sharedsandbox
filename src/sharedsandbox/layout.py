"""Source roots for the standalone project and its vendored dependencies."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOJO_ROOT = PROJECT_ROOT / "vendor/aira-dojo"
PYTHONPATH = os.pathsep.join(str(path) for path in (
    PROJECT_ROOT / "src", DOJO_ROOT / "src", PROJECT_ROOT / "vendor/mle-bench"))
