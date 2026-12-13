"""Runtime settings for the optional LLM admission policy."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit


@dataclass(frozen=True)
class AgentConfig:
    model_url: str
    token_file: Path
    model: str = "qwen3.8-27b"
    interval_seconds: float = 10
    request_timeout_seconds: float = 60
    max_output_tokens: int = 768
    memory_headroom_mib: int = 8192
    minimum_reservation_mib: int = 1024
    host_memory_budget_mib: int = 32768
    minimum_host_available_mib: int = 4096
    telemetry_max_age_seconds: float = 5
    pending_limit: int = 24
    code_characters: int = 3500
    feedback_characters: int = 2500
    deadline: float | None = None
    prompt_variant: str = "baseline"
    workload_profile_file: str | None = None
    slurm_job_id: str | None = None
    relay_directory: str | None = None
    action_wire: str = 'full'

    def __post_init__(self):
        if self.action_wire not in {'full', 'alias', 'brief'}:
            raise ValueError('invalid action wire')
        if self.slurm_job_id is not None and (not isinstance(self.slurm_job_id, str)
                or re.fullmatch(r'[0-9]{1,20}', self.slurm_job_id) is None):
            raise ValueError('invalid model Slurm job ID')
        if self.relay_directory is not None and self.slurm_job_id is None:
            raise ValueError('model relay requires a Slurm allocation identity')
        if self.prompt_variant not in {"baseline", "capacity_consistent", "compact_aggressive"}:
            raise ValueError("unknown scheduler prompt variant")
        parsed = urlsplit(self.model_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
            raise ValueError("invalid model service URL")
        if not self.token_file.is_file() or not self.token_file.read_text().strip():
            raise ValueError("model token file is missing or empty")
        for name in ("interval_seconds", "request_timeout_seconds", "telemetry_max_age_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("max_output_tokens", "memory_headroom_mib", "minimum_reservation_mib", "host_memory_budget_mib",
                     "minimum_host_available_mib", "pending_limit", "code_characters", "feedback_characters"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.deadline is not None and (not math.isfinite(self.deadline) or self.deadline <= 0):
            raise ValueError("deadline must be a positive timestamp")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        payload["token_file"] = Path(payload["token_file"]).resolve()
        return cls(**payload)
