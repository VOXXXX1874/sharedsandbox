#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON_BIN" -m unittest discover -s src/sharedsandbox/tests -t src -v
"$PYTHON_BIN" -m pytest -q \
  vendor/aira-dojo/tests/test_slurm_migration.py \
  vendor/aira-dojo/tests/test_singularity_jupyter_server.py \
  vendor/aira-dojo/tests/test_local_gpu_pool.py \
  vendor/aira-dojo/tests/test_linux_sandbox.py \
  vendor/aira-dojo/tests/test_blind_ts.py \
  vendor/aira-dojo/tests/test_journal_to_fig.py
