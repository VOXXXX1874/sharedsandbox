"""Device-level observations; shared GPU use is not charged to individuals."""

import json
from pathlib import Path
import subprocess
import time


def gpu_observation(gpu_uuids):
    command = ["nvidia-smi", "--query-gpu=uuid,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw",
               "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True, timeout=5)
    devices = {}
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if fields[0] not in gpu_uuids:
            continue
        device = {"uuid": fields[0]}
        for name, value in zip(("memory_total_mib", "memory_used_mib", "gpu_utilization_percent", "memory_utilization_percent", "power_watts"), fields[1:]):
            try:
                device[name] = float(value)
            except ValueError:
                device[name] = None
        devices[fields[0]] = device
    processes = []
    process_output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                                              "--format=csv,noheader,nounits"], text=True, timeout=5)
    for line in process_output.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 3 or fields[0] not in gpu_uuids:
            continue
        try:
            processes.append({"gpu_uuid": fields[0], "pid": int(fields[1]), "memory_used_mib": float(fields[2])})
        except ValueError:
            processes.append({"gpu_uuid": fields[0], "pid": int(fields[1]), "memory_used_mib": None})
    return {"timestamp": time.time(), "devices": devices, "compute_processes": processes}


def process_resources(records):
    result = []
    for record in records:
        try:
            status = Path(f"/proc/{record['pid']}/status").read_text()
            fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
            result.append({**record, "rss_kib": int(fields.get("VmRSS", "0 kB").split()[0]),
                           "threads": int(fields["Threads"]), "cpu_affinity": fields["Cpus_allowed_list"].strip()})
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result
