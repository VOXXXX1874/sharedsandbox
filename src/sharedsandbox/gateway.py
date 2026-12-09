"""Private Singularity Gateway with explicit selected-device mounts."""

import os
from pathlib import Path
import queue
import secrets
import signal
import socket
import subprocess
import threading
import time


def driver_binds(gpu_uuid):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    if gpu_uuid not in output.splitlines():
        raise ValueError("leased GPU is not present on this node")
    devices = {}
    for information in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = dict(line.split(":", 1) for line in information.read_text().splitlines() if ":" in line)
        devices[fields["GPU UUID"].strip()] = fields["Device Minor"].strip()
    paths = [Path(f"/dev/nvidia{devices[gpu_uuid]}")]
    paths.extend(Path(device) for device in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools") if Path(device).exists())
    binds = [(str(path), str(path)) for path in paths]
    libraries = subprocess.check_output(["/sbin/ldconfig", "-p"], text=True)
    selected = set()
    for line in libraries.splitlines():
        fields = line.split()
        if len(fields) < 4 or not fields[0].startswith(("libcuda.", "libnvidia-", "libnvcuvid.")) or "x86-64" not in line:
            continue
        name, source = fields[0], fields[-1]
        if name in selected or not Path(source).is_file():
            continue
        selected.add(name)
        binds.append((str(Path(source).resolve()), f"/usr/local/lib/sharedsandbox/{name}"))
    if "libcuda.so.1" not in selected:
        raise RuntimeError("host CUDA driver library is unavailable")
    return binds


def build_command(specification, token, port, binds):
    workspace = Path(specification["workspace"])
    runtime = Path(specification["attempt_directory"]) / "runtime"
    command = ["singularity", "exec", "--containall", "--cleanenv", "--no-home", "--no-mount", "hostfs,bind-paths",
               "--bind", f"{workspace}:/workspace:rw",
               "--bind", f"{specification['input_directory']}:/workspace/data:ro",
               "--bind", f"{runtime}:/attempt:rw"]
    for source, destination in binds:
        command.extend(["--bind", f"{source}:{destination}:ro"])
    environment = {"HOME": "/workspace/.home", "PYTHONUSERBASE": "/workspace/.local",
                   "JUPYTER_RUNTIME_DIR": "/attempt/jupyter", "TMPDIR": "/attempt/tmp",
                   "CUDA_VISIBLE_DEVICES": specification["gpu_uuid"], "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "LD_LIBRARY_PATH": "/usr/local/lib/sharedsandbox",
                   "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled", "HF_HOME": "/workspace/.cache/huggingface"}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(len(specification["cpu_ids"]))
    for name, value in environment.items():
        command.extend(["--env", f"{name}={value}"])
    command.extend(["--pwd", "/workspace", specification["image"], "python", "-m", "jupyter", "kernelgateway",
                    "--KernelGatewayApp.ip=127.0.0.1", f"--KernelGatewayApp.port={port}",
                    "--KernelGatewayApp.port_retries=0", f"--KernelGatewayApp.auth_token={token}",
                    "--JupyterApp.answer_yes=True", "--JupyterWebsocketPersonality.list_kernels=True",
                    "--KernelManager.cache_ports=False"])
    return command


class Gateway:
    def __init__(self, specification, startup_timeout=120):
        self.specification = specification
        self.process = None
        self.output_thread = None
        workspace = Path(specification["workspace"])
        for relative in (".home", ".local", ".cache", "data"):
            directory = workspace / relative
            if directory.is_symlink():
                raise ValueError(f"run directory must not be a symlink: {relative}")
            directory.mkdir(exist_ok=True)
        runtime = Path(specification["attempt_directory"]) / "runtime"
        for relative in ("jupyter", "tmp"):
            (runtime / relative).mkdir(exist_ok=True)
        binds = driver_binds(specification["gpu_uuid"])
        deadline = time.monotonic() + startup_timeout
        for attempt in range(3):
            try:
                self._start(binds, deadline)
                return
            except PortCollision:
                if attempt == 2 or time.monotonic() >= deadline:
                    raise

    def _start(self, binds, deadline):
        from dojo.core.interpreters.jupyter.base import JupyterConnectionInfo

        token = secrets.token_hex(24)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        self.connection_info = JupyterConnectionInfo(host="127.0.0.1", use_https=False, port=port, token=token)
        command = build_command(self.specification, token, port, binds)
        environment = {name: value for name, value in os.environ.items()
                       if name in {"PATH", "LANG", "LC_ALL", "SLURM_JOB_ID", "SLURM_STEP_ID"}}
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        bufsize=1, env=environment, start_new_session=True)
        messages = queue.Queue()

        def read_output():
            for line in self.process.stdout:
                line = line.replace(token, "<gateway-token>")
                print(line, end="", flush=True)
                messages.put(line)
            messages.put(None)

        self.output_thread = threading.Thread(target=read_output, daemon=True)
        self.output_thread.start()
        collision = False
        try:
            while time.monotonic() < deadline:
                try:
                    line = messages.get(timeout=min(0.5, max(0.001, deadline - time.monotonic())))
                except queue.Empty:
                    continue
                if line is None:
                    if collision:
                        raise PortCollision("Gateway loopback port was occupied during startup")
                    raise RuntimeError(f"Gateway exited during startup: {self.process.poll()}")
                collision |= f"The port {port} is already in use" in line
                if "is available at http://" in line:
                    return
            raise TimeoutError("Gateway startup timed out")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=3)
            except ProcessLookupError:
                pass
        if self.output_thread:
            self.output_thread.join(timeout=1)
        if self.process.stdout:
            self.process.stdout.close()


class PortCollision(RuntimeError):
    pass
