"""Measure lease occupancy and pending work from completed replay timestamps."""

from collections import defaultdict


def summarize_schedule(executions, started, finished):
    if finished <= started:
        raise ValueError("replay end must follow its start")
    events = defaultdict(lambda: [0, 0])
    for execution in executions.values():
        submitted = execution["submitted"]
        admitted = execution["admitted"]
        ended = execution["finished"]
        if not started <= submitted <= ended <= finished:
            raise ValueError("execution timestamps must fall within the replay")
        events[submitted][1] += 1
        if admitted is None:
            events[ended][1] -= 1
        else:
            if not submitted <= admitted <= ended:
                raise ValueError("admission must fall between submission and completion")
            events[admitted][0] += 1
            events[admitted][1] -= 1
            events[ended][0] -= 1
    events[finished]
    active = 0
    pending = 0
    previous = started
    occupancy = defaultdict(float)
    queue_integral = 0.0
    pending_seconds = 0.0
    idle_with_pending_seconds = 0.0
    for timestamp, (active_change, pending_change) in sorted(events.items()):
        duration = timestamp - previous
        occupancy[active] += duration
        queue_integral += pending * duration
        if pending:
            pending_seconds += duration
            if not active:
                idle_with_pending_seconds += duration
        active += active_change
        pending += pending_change
        previous = timestamp
    duration = finished - started
    return {"observed_seconds": duration,
            "lease_concurrency_seconds": {str(count): seconds for count, seconds in sorted(occupancy.items()) if seconds > 0},
            "mean_active_leases": sum(count * seconds for count, seconds in occupancy.items()) / duration,
            "mean_pending_executions": queue_integral / duration,
            "total_queue_seconds": queue_integral,
            "pending_seconds": pending_seconds,
            "idle_with_pending_seconds": idle_with_pending_seconds}
