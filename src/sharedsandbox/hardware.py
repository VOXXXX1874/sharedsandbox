"""CPU, RAM and process observations scoped to the execution pool."""

import os
from pathlib import Path
import time

from .telemetry import process_resources


class HardwareSampler:
    def __init__(self, cpu_ids):
        self.cpu_ids = tuple(cpu_ids)
        self.previous = None
        self.clock_ticks = os.sysconf("SC_CLK_TCK")
        self.topology = {}
        for cpu_id in self.cpu_ids:
            root = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/topology")
            self.topology[str(cpu_id)] = {name: (root / name).read_text().strip()
                                          for name in ("physical_package_id", "core_id", "thread_siblings_list")}

    def sample(self, processes):
        timestamp = time.monotonic()
        counters = {}
        for line in Path("/proc/stat").read_text().splitlines():
            fields = line.split()
            if fields and fields[0].startswith("cpu") and fields[0][3:].isdecimal():
                cpu_id = int(fields[0][3:])
                if cpu_id in self.cpu_ids:
                    values = [int(value) for value in fields[1:9]]
                    counters[cpu_id] = (sum(values), values[3], values[4])
        memory = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", 1)
            memory[name] = int(value.split()[0]) / 1024
        process_cpu = {}
        for process in processes:
            try:
                fields = Path(f"/proc/{process['pid']}/stat").read_text().rsplit(")", 1)[1].split()
                process_cpu[(process["pid"], int(fields[19]))] = (int(fields[11]) + int(fields[12])) / self.clock_ticks
            except (FileNotFoundError, ProcessLookupError):
                continue
        resources = process_resources(processes)
        busy = []
        iowait = []
        cpu_cores = None
        interval = None
        if self.previous is not None:
            previous_time, previous_counters, previous_processes = self.previous
            interval = timestamp - previous_time
            for cpu_id, values in counters.items():
                before = previous_counters.get(cpu_id)
                if before is None:
                    continue
                total, idle, waiting = [after - old for after, old in zip(values, before)]
                if total > 0:
                    busy.append(100 * max(0, total - idle - waiting) / total)
                    iowait.append(100 * max(0, waiting) / total)
            if interval > 0:
                cpu_cores = sum(max(0, seconds - previous_processes.get(key, seconds))
                                for key, seconds in process_cpu.items()) / interval
        self.previous = (timestamp, counters, process_cpu)
        physical = {(entry["physical_package_id"], entry["core_id"]) for entry in self.topology.values()}
        return {"interval_seconds": interval, "cpu_ids": list(self.cpu_ids), "physical_cores": len(physical),
                "cpu_topology": self.topology,
                "assigned_cpu_busy_percent": sum(busy) / len(busy) if busy else None,
                "assigned_cpu_iowait_percent": sum(iowait) / len(iowait) if iowait else None,
                "pool_process_cpu_cores": cpu_cores, "pool_process_count": len(resources),
                "pool_process_threads": sum(record["threads"] for record in resources),
                "pool_process_rss_mib": sum(record["rss_kib"] for record in resources) / 1024,
                "host_available_mib": memory["MemAvailable"], "host_total_mib": memory["MemTotal"],
                "host_swap_used_mib": memory["SwapTotal"] - memory["SwapFree"],
                "host_load_average": list(os.getloadavg())}
