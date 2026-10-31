"""Small request contract shared by HTTPS and the persistent ledger."""

import math
from pathlib import PurePosixPath
import re


TERMINAL = frozenset({"succeeded", "failed", "cancelled", "timed_out", "expired"})
ACTIVE = frozenset({"starting", "running", "cleaning", "cleanup_failed"})
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")


class RequestError(ValueError):
    status = 400


class Conflict(RequestError):
    status = 409


class NotFound(RequestError):
    status = 404


def identifier(value, name):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise RequestError(f"invalid {name}")
    return value


def finite_number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"{name} must be a number")
    if not math.isfinite(value) or value < minimum:
        raise RequestError(f"invalid {name}")
    return float(value)


def validate_execution(payload):
    if not isinstance(payload, dict):
        raise RequestError("request must be a JSON object")
    allowed = {"run_id", "candidate_id", "attempt_id", "code", "seed", "timeout_seconds", "deadline", "queue_timeout_seconds", "idempotency_key", "artifacts", "metadata"}
    if payload.keys() - allowed:
        raise RequestError(f"unknown execution fields: {sorted(payload.keys() - allowed)}")
    request = dict(payload)
    for name in ("run_id", "candidate_id", "attempt_id"):
        identifier(request.get(name), name)
    code = request.get("code")
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > 2_000_000:
        raise RequestError("code must contain 1..2000000 bytes")
    seed = request.setdefault("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise RequestError("seed must be an unsigned 32-bit integer")
    request["timeout_seconds"] = finite_number(request.get("timeout_seconds", 600), "timeout_seconds", 0.01)
    request["queue_timeout_seconds"] = finite_number(request.get("queue_timeout_seconds", 3600), "queue_timeout_seconds", 0.01)
    if request.get("deadline") is not None:
        request["deadline"] = finite_number(request["deadline"], "deadline")
    if request.get("idempotency_key") is not None:
        identifier(request["idempotency_key"], "idempotency_key")
    artifacts = request.setdefault("artifacts", ["submission.csv"])
    if not isinstance(artifacts, list) or not 1 <= len(artifacts) <= 32:
        raise RequestError("artifacts must contain 1..32 relative paths")
    for artifact in artifacts:
        if not isinstance(artifact, str) or not artifact or "\\" in artifact:
            raise RequestError("invalid artifact path")
        path = PurePosixPath(artifact)
        if path.is_absolute() or any(part in {"..", "."} for part in path.parts) or artifact != str(path):
            raise RequestError("artifacts must be normalized relative paths")
    if not isinstance(request.setdefault("metadata", {}), dict):
        raise RequestError("metadata must be an object")
    return request
