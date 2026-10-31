import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from sharedsandbox.experiments.workloads import prepare_workload
from sharedsandbox.layout import DOJO_ROOT, PROJECT_ROOT, PYTHONPATH


class StandaloneTests(unittest.TestCase):
    def test_kernel_import_works_in_sanitized_worker_environment(self):
        environment = {name: value for name, value in os.environ.items()
                       if name in {"PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL"}}
        environment["PYTHONPATH"] = PYTHONPATH
        environment.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        command = ("from sharedsandbox.kernel import KernelSession; "
                   "from dojo.config_dataclasses.interpreter.jupyter import JupyterInterpreterConfig; "
                   "assert JupyterInterpreterConfig(superimage_directory='/explicit/image').superimage_directory "
                   "== '/explicit/image'")
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, "-c", command], cwd=temporary, env=environment,
                                    capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_framework_excludes_research_extensions(self):
        from dojo.config_dataclasses.solver import SOLVER_MAP
        self.assertNotIn("ForeTSSolverConfig", SOLVER_MAP)
        sources = DOJO_ROOT / "src/dojo"
        self.assertFalse((sources / "solvers/fore_ts/fore_ts.py").exists())
        self.assertFalse(list((sources / "configs").rglob("*lora*")))
        for directory in ("mle_critic", "mle_policy", "verl"):
            self.assertFalse((PROJECT_ROOT / "src" / directory).exists())

    def test_dependencies_resolve_inside_project(self):
        import dojo
        import aira_core
        import mlebench
        import sharedsandbox
        for module in (dojo, aira_core, mlebench, sharedsandbox):
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(PROJECT_ROOT), module.__file__)
        for path in PYTHONPATH.split(":"):
            self.assertTrue(Path(path).is_dir())

    def test_vendored_identity_works_without_git_history(self):
        from dojo.config_dataclasses.omegaconf.resolvers import get_git_commit_id
        from dojo.utils.git import get_git_top_level
        expected = json.loads((DOJO_ROOT / "SOURCE.json").read_text())["source_commit"]
        self.assertEqual(get_git_commit_id(), expected)
        self.assertEqual(Path(get_git_top_level()), DOJO_ROOT)

    def test_ordering_changes_only_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grouped = prepare_workload(root / "grouped")
            interleaved = prepare_workload(root / "interleaved", "interleaved")
            before = json.loads(grouped.read_text())["candidates"]
            after = json.loads(interleaved.read_text())["candidates"]
            self.assertEqual(len(before), 12)
            self.assertEqual(sorted(before, key=lambda item: item["run_id"]),
                             sorted(after, key=lambda item: item["run_id"]))
            self.assertEqual([item["run_id"] for item in after[:4]], ["jigsaw-0", "cactus-0", "jigsaw-1", "cactus-1"])
            self.assertEqual((grouped.parent / "cactus.py").read_bytes(), (interleaved.parent / "cactus.py").read_bytes())

    def test_invalid_workload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for order, count, epochs in [("unknown", 6, 144), ("grouped", 0, 144), ("grouped", 6, 0)]:
                with self.assertRaises(ValueError):
                    prepare_workload(Path(temporary) / "invalid", order, count, epochs)

    def test_unbalanced_interleaving_preserves_all_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for cpu_jobs, gpu_jobs in ((3, 1), (1, 3), (0, 2), (2, 0)):
                grouped = prepare_workload(root / f"grouped-{cpu_jobs}-{gpu_jobs}", cpu_jobs=cpu_jobs, gpu_jobs=gpu_jobs)
                interleaved = prepare_workload(root / f"interleaved-{cpu_jobs}-{gpu_jobs}", "interleaved",
                                               cpu_jobs=cpu_jobs, gpu_jobs=gpu_jobs)
                before = json.loads(grouped.read_text())["candidates"]
                after = json.loads(interleaved.read_text())["candidates"]
                self.assertEqual(len(after), cpu_jobs + gpu_jobs)
                self.assertEqual(sorted(before, key=lambda item: item["run_id"]),
                                 sorted(after, key=lambda item: item["run_id"]))

    def test_empty_or_negative_mix_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for cpu_jobs, gpu_jobs in ((0, 0), (-1, 2), (2, -1)):
                with self.assertRaises(ValueError):
                    prepare_workload(Path(temporary) / "invalid", cpu_jobs=cpu_jobs, gpu_jobs=gpu_jobs)

    def test_workload_cli_generates_inspectable_sources_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "workload"
            result = subprocess.run([sys.executable, "-m", "sharedsandbox.experiments.workloads",
                                     "--output", str(output), "--jobs-per-task", "1", "--epochs", "2",
                                     "--order", "interleaved"], env={**os.environ, "PYTHONPATH": PYTHONPATH},
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), output / "manifest.json")
            candidates = json.loads((output / "manifest.json").read_text())["candidates"]
            self.assertEqual([item["run_id"] for item in candidates], ["jigsaw-0", "cactus-0"])
            self.assertIn("epochs_per_fit = 2", (output / "cactus.py").read_text())

    def test_slurm_configuration_does_not_require_site_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            from dojo.config_dataclasses.launcher.slurm import SlurmConfig
            configuration = SlurmConfig()
            self.assertIsNone(configuration.account)
            self.assertIsNone(configuration.partition)
            self.assertIsNone(configuration.qos)
            selected = SlurmConfig(account="chosen-account", partition="chosen-partition", qos="chosen-qos")
            self.assertEqual((selected.account, selected.partition, selected.qos),
                             ("chosen-account", "chosen-partition", "chosen-qos"))

    def test_slurm_snapshot_contains_both_framework_and_benchmark(self):
        from dojo.main_runner_job_array import create_snapshot
        with tempfile.TemporaryDirectory() as temporary:
            with patch("dojo.main_runner_job_array.get_log_dir", return_value=temporary):
                snapshot = create_snapshot()
            self.assertTrue((snapshot / "src/dojo/main_run.py").is_file())
            self.assertTrue((snapshot / "src/dojo/tasks/mlebench/mle-bench/mlebench/grade.py").is_file())
            self.assertTrue((snapshot / "SOURCE.json").is_file())
            self.assertFalse((snapshot / ".git").exists())
