"""Integrate irregular hardware samples over their observed time intervals."""

import math


GPU_METRICS = ("gpu_utilization_percent", "memory_used_mib", "power_watts")
HOST_METRICS = ("assigned_cpu_busy_percent", "assigned_cpu_iowait_percent", "pool_process_cpu_cores",
                "pool_process_rss_mib", "host_available_mib", "host_swap_used_mib")
INTERVAL_METRICS = {"assigned_cpu_busy_percent", "assigned_cpu_iowait_percent", "pool_process_cpu_cores"}


def integrate_metric(samples, section, metric, gpu_uuid=None):
    integral = 0.0
    seconds = 0.0
    for previous, current in zip(samples, samples[1:]):
        duration = current["timestamp"] - previous["timestamp"]
        if duration <= 0:
            continue
        before = previous.get(section, {})
        after = current.get(section, {})
        if gpu_uuid is not None:
            before, after = before.get(gpu_uuid, {}), after.get(gpu_uuid, {})
        values = (before.get(metric), after.get(metric))
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
            continue
        value = values[1] if section == "host" and metric in INTERVAL_METRICS else sum(values) / 2
        integral += value * duration
        seconds += duration
    return {"mean": integral / seconds if seconds else None, "observed_seconds": seconds, "integral": integral}


def summarize_timeline(resources):
    samples = [record for record in resources if isinstance(record.get("timestamp"), (int, float))
               and math.isfinite(record["timestamp"])]
    intervals = [current["timestamp"] - previous["timestamp"] for previous, current in zip(samples, samples[1:])
                 if current["timestamp"] > previous["timestamp"]]
    devices = sorted({gpu_uuid for record in samples for gpu_uuid in record.get("devices", {})})
    return {
        "method": "Trapezoids for point readings; right endpoint for backward-looking host CPU intervals. No extrapolation beyond samples.",
        "timestamped_samples": len(samples),
        "observed_seconds": sum(intervals),
        "maximum_sample_gap_seconds": max(intervals) if intervals else None,
        "devices": {gpu_uuid: {metric: integrate_metric(samples, "devices", metric, gpu_uuid) for metric in GPU_METRICS}
                    for gpu_uuid in devices},
        "host": {metric: integrate_metric(samples, "host", metric) for metric in HOST_METRICS},
    }
