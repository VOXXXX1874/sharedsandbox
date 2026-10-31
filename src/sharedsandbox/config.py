"""Validated service configuration; no candidate-controlled host mounts."""

from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class PoolConfig:
    root: Path
    gpu_uuids: tuple[str, ...]
    cpu_ids: tuple[int, ...]
    input_roots: dict[str, Path] = field(default_factory=dict)
    workspace_roots: tuple[Path, ...] = ()
    mode: str = "shared"
    cpus_per_execution: int = 2
    max_capacity: int = 4
    colocated_capacity: int = 2
    image: Path | None = None
    worker_backend: str = "singularity"
    poll_seconds: float = 0.25

    def __post_init__(self):
        if self.mode not in {"fixed", "shared", "colocated", "agent"}:
            raise ValueError("mode must be fixed, shared, colocated or agent")
        if not self.gpu_uuids or len(set(self.gpu_uuids)) != len(self.gpu_uuids):
            raise ValueError("GPU UUIDs must be nonempty and unique")
        if any(not device.startswith("GPU-") for device in self.gpu_uuids):
            raise ValueError("devices must use full GPU UUIDs")
        if len(set(self.cpu_ids)) != len(self.cpu_ids) or any(core < 0 for core in self.cpu_ids):
            raise ValueError("CPU IDs must be unique nonnegative integers")
        if self.cpus_per_execution < 1 or len(self.cpu_ids) < self.cpus_per_execution:
            raise ValueError("not enough CPU cores for one execution")
        if self.max_capacity < 2:
            raise ValueError("max_capacity must be at least two")
        if isinstance(self.colocated_capacity, bool) or not isinstance(self.colocated_capacity, int) or not 1 <= self.colocated_capacity <= self.max_capacity:
            raise ValueError("colocated_capacity must be between one and max_capacity")
        if self.worker_backend not in {"singularity", "fake"}:
            raise ValueError("unknown worker backend")
        if self.worker_backend == "singularity" and (self.image is None or not self.image.is_file()):
            raise ValueError("Singularity image must exist")
        if self.poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")

    @classmethod
    def load(cls, path: str | Path):
        payload = json.loads(Path(path).read_text())
        payload["root"] = Path(payload["root"]).resolve()
        payload["gpu_uuids"] = tuple(payload["gpu_uuids"])
        payload["cpu_ids"] = tuple(payload["cpu_ids"])
        payload["input_roots"] = {
            name: Path(source).resolve() for name, source in payload.get("input_roots", {}).items()
        }
        payload["workspace_roots"] = tuple(Path(root).resolve() for root in payload.get("workspace_roots", []))
        if payload.get("image"):
            payload["image"] = Path(payload["image"]).resolve()
        return cls(**payload)
