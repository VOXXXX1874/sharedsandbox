"""Stop experimental windows that cross their declared memory safety limits."""

import json


class HardwareLimit(RuntimeError):
    pass


def check_limits(path, limits):
    if not path.exists():
        return
    with path.open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 65536))
        chunk = stream.read()
    lines = chunk.splitlines()
    if not chunk.endswith(b"\n"):
        lines = lines[:-1]
    if not lines:
        return
    record = json.loads(lines[-1])
    host = record.get("host", {})
    if host.get("pool_process_rss_mib", 0) > limits["host_memory_mib"]:
        raise HardwareLimit(f"pool summed RSS crossed {limits['host_memory_mib']} MiB")
    if host.get("host_available_mib", float("inf")) < limits["host_available_mib"]:
        raise HardwareLimit("host available RAM crossed the experimental safety margin")
    for gpu_uuid, device in record["devices"].items():
        total, used = device.get("memory_total_mib"), device.get("memory_used_mib")
        if total is not None and used is not None and total - used < limits["gpu_headroom_mib"]:
            raise HardwareLimit(f"GPU {gpu_uuid} free memory crossed the experimental safety margin")
