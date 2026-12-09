import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from sharedsandbox.layout import PROJECT_ROOT
from sharedsandbox.experiments import window


class DeploymentTests(unittest.TestCase):
    def test_multigpu_pool_uses_remote_model_and_isolated_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {"PROJECT_ROOT": str(root), "SLURM_JOB_ID": "123", "SLURM_STEP_ID": "4",
                           "POOL_PORT": "18443", "MODEL_PORT": "18081", "MODEL_NAME": "test-model",
                           "POOL_GPUS": "4", "MODEL_URL": "http://gpu35:18081/v1",
                           "MODEL_TOKEN_FILE": str(root / "private-token")}
            devices = [f"GPU-device-{ordinal}" for ordinal in range(4)]
            with patch.dict(os.environ, environment, clear=True), \
                    patch("sys.argv", ["start_pool.py", str(root), "agent"]), \
                    patch("sharedsandbox.slurm_gpu.step_gpu_uuids", return_value=devices), \
                    patch("os.sched_getaffinity", return_value={2, 3, 4, 5}), \
                    patch("subprocess.check_output", return_value="EndTime=2030-01-01T00:00:00"), \
                    patch("os.execv"):
                runpy.run_path(str(PROJECT_ROOT / "deploy/start_pool.py"), run_name="__main__")
            self.assertEqual(json.loads((root / "config.json").read_text())["gpu_uuids"], devices)
            agent = json.loads((root / "agent-config.json").read_text())
            self.assertEqual(agent["model_url"], "http://gpu35:18081/v1")
            self.assertEqual(agent["token_file"], str(root / "private-token"))

    def test_task_client_waits_for_pool_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            credentials = root / "tls"

            def create_credentials(seconds):
                credentials.mkdir()
                (credentials / "token").write_text("new-token")

            client = Mock()
            client.health.return_value = {"ready": True}
            arguments = ["window", "--directory", str(root), "--manifest", str(root / "manifest.json"),
                         "--output", str(root), "--data-directory", str(root)]
            with patch("sys.argv", arguments), patch.object(window, "PoolClient", return_value=client) as connect, \
                    patch.object(window.time, "sleep", side_effect=create_credentials), \
                    patch.object(window, "replay") as replay, patch.object(window, "grade") as grade, \
                    patch.object(window, "summarize", return_value={"completed": True}):
                window.main()
            self.assertEqual(connect.call_args.args[1], "new-token")
            replay.assert_called_once()
            grade.assert_called_once()

    def test_existing_pool_label_cannot_replace_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            credentials = root / "runtime/existing/tls"
            credentials.mkdir(parents=True)
            (credentials / "token").write_text("existing-token")
            for name in ("common.sh", "serve_pool.sh"):
                shutil.copyfile(PROJECT_ROOT / "scripts" / name, root / "scripts" / name)
            result = subprocess.run(["bash", "scripts/serve_pool.sh", "colocated", "existing"], cwd=root,
                                    env={**os.environ, "ALLOCATION": "123"}, text=True,
                                    capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((credentials / "token").read_text(), "existing-token")

    def test_pool_configuration_exposes_resource_and_policy_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "runtime/test"
            directory.mkdir(parents=True)
            environment = {"PROJECT_ROOT": str(root), "SLURM_JOB_ID": "123", "SLURM_STEP_ID": "4",
                           "POOL_PORT": "18443", "MODEL_PORT": "18080", "MODEL_NAME": "test-model",
                           "POOL_MAX_CAPACITY": "3", "POOL_COLOCATED_CAPACITY": "2",
                           "POOL_CPUS_PER_EXECUTION": "2", "POOL_AGENT_INTERVAL_SECONDS": "7",
                           "POOL_AGENT_MAX_OUTPUT_TOKENS": "512", "POOL_AGENT_REQUEST_TIMEOUT_SECONDS": "30",
                           "POOL_GPU_HEADROOM_MIB": "2048", "POOL_HOST_MEMORY_MIB": "16384",
                           "POOL_HOST_AVAILABLE_MIB": "1024", "POOL_AGENT_PROMPT_VARIANT": "capacity_consistent"}
            with patch.dict(os.environ, environment, clear=True), \
                    patch("sys.argv", ["start_pool.py", str(directory), "agent"]), \
                    patch("sharedsandbox.slurm_gpu.step_gpu_uuid", return_value="GPU-test"), \
                    patch("os.sched_getaffinity", return_value={2, 3, 4, 5}), \
                    patch("subprocess.check_output", return_value="EndTime=2030-01-01T00:00:00"), \
                    patch("os.execv") as launch:
                runpy.run_path(str(PROJECT_ROOT / "deploy/start_pool.py"), run_name="__main__")
            configuration = json.loads((directory / "config.json").read_text())
            agent = json.loads((directory / "agent-config.json").read_text())
            self.assertEqual(configuration["gpu_uuids"], ["GPU-test"])
            self.assertEqual(configuration["cpu_ids"], [2, 3, 4, 5])
            self.assertEqual(configuration["cpus_per_execution"], 2)
            self.assertEqual(configuration["max_capacity"], 3)
            self.assertEqual(configuration["colocated_capacity"], 2)
            for name, expected in {"interval_seconds": 7, "max_output_tokens": 512,
                                   "request_timeout_seconds": 30, "memory_headroom_mib": 2048,
                                   "host_memory_budget_mib": 16384, "minimum_host_available_mib": 1024,
                                   "prompt_variant": "capacity_consistent"}.items():
                self.assertEqual(agent[name], expected)
            self.assertIn("--agent-config", launch.call_args.args[1])

    def test_split_pool_uses_the_reserved_endpoint_and_token(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model-lanes"
            model.mkdir()
            (model / "step.json").write_text(json.dumps({"job_id": "123", "gpu_uuid": "GPU-model"}))
            environment = {"PROJECT_ROOT": str(root), "SLURM_JOB_ID": "123", "SLURM_STEP_ID": "4",
                           "POOL_PORT": "18443", "MODEL_PORT": "18080", "MODEL_NAME": "test-model",
                           "MODEL_URL": "http://127.0.0.1:18080/v1", "MODEL_TOKEN_FILE": str(model / "token"),
                           "MODEL_LANES": "split", "MODEL_RUNTIME_DIR": str(model), "SCHEDULER_MODEL_PORT": "18161"}
            with patch.dict(os.environ, environment, clear=True), \
                    patch("sys.argv", ["start_pool.py", str(root), "agent"]), \
                    patch("sharedsandbox.slurm_gpu.step_gpu_uuid", return_value="GPU-model") as gpu, \
                    patch("subprocess.check_output", return_value="EndTime=2030-01-01T00:00:00"), patch("os.execv"):
                with self.assertRaisesRegex(RuntimeError, "different GPUs"):
                    runpy.run_path(str(PROJECT_ROOT / "deploy/start_pool.py"), run_name="__main__")
                gpu.return_value = "GPU-pool"
                runpy.run_path(str(PROJECT_ROOT / "deploy/start_pool.py"), run_name="__main__")
            agent = json.loads((root / "agent-config.json").read_text())
            self.assertEqual(agent["model_url"], "http://127.0.0.1:18161/v1")
            self.assertEqual(agent["token_file"], str(model / "scheduler/token"))

    def test_model_arguments_can_be_changed_without_a_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("scripts", "deploy", "bin"):
                (root / name).mkdir()
            for name in ("scripts/common.sh", "deploy/model_step.sh"):
                shutil.copyfile(PROJECT_ROOT / name, root / name)
            driver = root / "bin/driver"
            driver.write_text(f"#!{sys.executable}\n"
                              "import json, os, pathlib, sys\n"
                              "if pathlib.Path(sys.argv[0]).name == 'singularity':\n"
                              "    pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
                              "elif sys.argv[1:] == ['-m', 'sharedsandbox.slurm_gpu']:\n"
                              "    print('GPU-selected')\n"
                              "else:\n"
                              f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n")
            driver.chmod(0o755)
            for name in ("python", "singularity"):
                (root / "bin" / name).symlink_to(driver)
            environment = {**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                           "PYTHON_BIN": str(root / "bin/python"), "HF_HOME": str(root / "hf"),
                           "ASSET_BIND_ROOT": str(root), "SLURM_JOB_ID": "123", "SLURM_STEP_ID": "4",
                           "MODEL_ID": "different/model", "MODEL_REVISION": "", "VLLM_REASONING_PARSER": "",
                           "VLLM_MAX_MODEL_LEN": "8192", "VLLM_MAX_NUM_SEQS": "1",
                           "VLLM_GPU_MEMORY_UTILIZATION": "0.75", "VLLM_KV_CACHE_DTYPE": "auto",
                           "VLLM_CUDA_COMPAT": "0",
                           "CAPTURE": str(root / "arguments.json")}
            for custom in (True, False):
                if not custom:
                    environment.update({"MODEL_REVISION": "pinned", "VLLM_REASONING_PARSER": "qwen3", "VLLM_CUDA_COMPAT": "1"})
                result = subprocess.run(["bash", "deploy/model_step.sh"], cwd=root, env=environment,
                                        text=True, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                arguments = json.loads((root / "arguments.json").read_text())
                self.assertEqual(arguments[arguments.index("serve") + 1], "different/model")
                for flag, value in {"--max-model-len": "8192", "--max-num-seqs": "1",
                                    "--gpu-memory-utilization": "0.75"}.items():
                    self.assertEqual(arguments[arguments.index(flag) + 1], value)
                self.assertEqual("--revision" in arguments, not custom)
                self.assertEqual("--reasoning-parser" in arguments, not custom)
                self.assertIn("CUDA_VISIBLE_DEVICES=GPU-selected", arguments)
                self.assertEqual("LD_LIBRARY_PATH=/usr/local/cuda/compat:/.singularity.d/libs" in arguments, not custom)
