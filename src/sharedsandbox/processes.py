"""Host process identities and bounded cleanup of one worker's descendants."""

import ctypes
import json
import os
from pathlib import Path
import signal
import time


def identity(pid=None):
    pid = os.getpid() if pid is None else pid
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": pid, "start_ticks": int(fields[19]),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID")}
    except (FileNotFoundError, ProcessLookupError):
        return None


def is_alive(record):
    current = identity(record["pid"])
    return current is not None and all(current[key] == record[key] for key in ("pid", "start_ticks", "boot_id"))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def become_subreaper():
    library = ctypes.CDLL(None, use_errno=True)
    if library.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot enable child subreaper")


def descendants(parent_pid):
    processes = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            processes[int(entry.name)] = (int(fields[1]), fields[0])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    owned = {parent_pid}
    while True:
        expanded = owned | {pid for pid, (parent, _) in processes.items() if parent in owned}
        if expanded == owned:
            break
        owned = expanded
    return [record for pid in owned - {parent_pid} if processes.get(pid, (None, "Z"))[1] != "Z"
            and (record := identity(pid)) is not None]


def reap_children():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                break
        except ChildProcessError:
            break


def clean_descendants(grace_seconds=3, kill_seconds=30):
    observed = {}
    for sent_signal, budget in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, kill_seconds)):
        deadline = time.monotonic() + budget
        while True:
            current = descendants(os.getpid())
            for record in current:
                observed[(record["pid"], record["start_ticks"])] = record
                if is_alive(record):
                    try:
                        os.kill(record["pid"], sent_signal)
                    except ProcessLookupError:
                        pass
            reap_children()
            if not descendants(os.getpid()):
                return {"verified": True, "observed": list(observed.values()), "remaining": []}
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    return {"verified": False, "observed": list(observed.values()), "remaining": descendants(os.getpid())}
