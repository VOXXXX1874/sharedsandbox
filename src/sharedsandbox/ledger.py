"""SQLite resource ledger. Every admission and release is one transaction."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from .config import PoolConfig
from .contracts import TERMINAL, Conflict, NotFound, RequestError, identifier, validate_execution


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Ledger:
    def __init__(self, config: PoolConfig):
        self.config = config
        self.root = config.root
        (self.root / "control").mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "control" / "ledger.sqlite3"
        self.transaction_lock = threading.RLock()
        with self.transaction() as database:
            database.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, specification TEXT NOT NULL, workspace TEXT NOT NULL,
                    input_ref TEXT NOT NULL, home_gpu TEXT, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS executions (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
                    run_id TEXT NOT NULL REFERENCES runs(id), candidate_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL, idempotency_key TEXT UNIQUE,
                    fingerprint TEXT NOT NULL, request TEXT NOT NULL, state TEXT NOT NULL,
                    submitted REAL NOT NULL, admitted REAL, finished REAL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0, result TEXT,
                    UNIQUE(run_id, candidate_id, attempt_id)
                );
                CREATE TABLE IF NOT EXISTS leases (
                    execution_id TEXT PRIMARY KEY REFERENCES executions(id),
                    run_id TEXT UNIQUE NOT NULL, gpu_uuid TEXT NOT NULL,
                    cpu_ids TEXT NOT NULL, identity TEXT
                );
                CREATE TABLE IF NOT EXISTS devices (
                    uuid TEXT PRIMARY KEY, capacity INTEGER NOT NULL, quarantined TEXT
                );
                CREATE TABLE IF NOT EXISTS reservations (
                    execution_id TEXT PRIMARY KEY REFERENCES leases(execution_id) ON DELETE CASCADE,
                    gpu_mib INTEGER NOT NULL, host_mib INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL, kind TEXT NOT NULL, execution_id TEXT, payload TEXT NOT NULL
                );
            """)
            database.execute("BEGIN IMMEDIATE")
            signature = encode({"gpus": config.gpu_uuids, "cpus": config.cpu_ids,
                                "cpus_per_execution": config.cpus_per_execution, "mode": config.mode})
            prior = database.execute("SELECT value FROM settings WHERE key='resources'").fetchone()
            if prior and prior[0] != signature:
                raise Conflict("pool resource configuration differs from persisted ledger")
            database.execute("INSERT OR IGNORE INTO settings VALUES ('resources', ?)", (signature,))
            for gpu_uuid in config.gpu_uuids:
                capacity = 0 if config.mode == "agent" else config.colocated_capacity if config.mode == "colocated" else 1
                database.execute("INSERT OR IGNORE INTO devices VALUES (?, ?, NULL)", (gpu_uuid, capacity))
            database.execute("UPDATE devices SET capacity=MIN(capacity, ?)", (config.max_capacity,))

    @contextmanager
    def transaction(self):
        with self.transaction_lock:
            with self._transaction() as database:
                yield database

    @contextmanager
    def _transaction(self):
        database = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        database.row_factory = sqlite3.Row
        database.execute("PRAGMA foreign_keys=ON")
        database.execute("PRAGMA busy_timeout=30000")
        database.execute("BEGIN IMMEDIATE")
        try:
            yield database
            if database.in_transaction:
                database.execute("COMMIT")
        except BaseException:
            if database.in_transaction:
                database.execute("ROLLBACK")
            raise
        finally:
            database.close()

    def event(self, database, kind, execution_id=None, payload=None):
        database.execute("INSERT INTO events(timestamp,kind,execution_id,payload) VALUES (?,?,?,?)",
                         (time.time(), kind, execution_id, encode(payload or {})))

    def register_run(self, payload):
        if not isinstance(payload, dict) or payload.keys() - {"run_id", "input_ref", "workspace", "home_gpu"}:
            raise RequestError("unknown run fields or invalid request")
        run_id = identifier(payload.get("run_id"), "run_id")
        input_ref = payload.get("input_ref")
        if not isinstance(input_ref, str) or input_ref not in self.config.input_roots:
            raise RequestError("input_ref must name a configured public dataset")
        source = self.config.input_roots[input_ref]
        if not source.is_dir():
            raise RequestError("configured public dataset is missing")
        workspace = self.root / "runs" / run_id / "workspace_agent"
        if payload.get("workspace") is not None:
            if not isinstance(payload["workspace"], str):
                raise RequestError("workspace must be a path string")
            workspace = Path(payload["workspace"]).resolve()
            if not any(workspace.is_relative_to(root) and workspace != root for root in self.config.workspace_roots):
                raise RequestError("workspace is outside allowed workspace roots")
        workspace = workspace.resolve()
        home = payload.get("home_gpu")
        if home is not None and not isinstance(home, str):
            raise RequestError("home_gpu must be a GPU UUID string")
        if self.config.mode == "fixed" and home is None:
            raise RequestError("fixed mode requires home_gpu")
        if home is not None and home not in self.config.gpu_uuids:
            raise RequestError("home_gpu is not in the pool")
        specification = encode({"run_id": run_id, "workspace": str(workspace), "input_ref": input_ref, "home_gpu": home})
        with self.transaction() as database:
            prior = database.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if prior:
                if prior["specification"] != specification:
                    raise Conflict("run already exists with different registration")
                return dict(prior)
            for other in database.execute("SELECT workspace FROM runs"):
                other_path = Path(other[0])
                if workspace.is_relative_to(other_path) or other_path.is_relative_to(workspace):
                    raise Conflict("run workspaces cannot overlap")
            workspace.mkdir(parents=True, exist_ok=True, mode=0o700)
            database.execute("INSERT INTO runs VALUES (?,?,?,?,?,?)", (run_id, specification, str(workspace), input_ref, home, time.time()))
            self.event(database, "run_registered", payload={"run_id": run_id})
            return dict(database.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())

    def submit(self, payload):
        request = validate_execution(payload)
        fingerprint = hashlib.sha256(encode(request).encode()).hexdigest()
        with self.transaction() as database:
            prior = database.execute(
                "SELECT * FROM executions WHERE (run_id=? AND candidate_id=? AND attempt_id=?) OR idempotency_key=?",
                (request["run_id"], request["candidate_id"], request["attempt_id"], request.get("idempotency_key")),
            ).fetchall()
            if prior:
                if any(row["fingerprint"] != fingerprint for row in prior) or len(prior) != 1:
                    raise Conflict("attempt or idempotency key already has a different request")
                return self._execution(prior[0])
            if not database.execute("SELECT id FROM runs WHERE id=?", (request["run_id"],)).fetchone():
                raise NotFound("run is not registered")
            execution_id = uuid.uuid4().hex
            database.execute("""INSERT INTO executions
                (id,run_id,candidate_id,attempt_id,idempotency_key,fingerprint,request,state,submitted)
                VALUES (?,?,?,?,?,?,?,'queued',?)""",
                (execution_id, request["run_id"], request["candidate_id"], request["attempt_id"],
                 request.get("idempotency_key"), fingerprint, encode(request), time.time()))
            self.event(database, "submitted", execution_id)
            return self._execution(database.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone())

    def _execution(self, row):
        execution = dict(row)
        execution["request"] = json.loads(execution["request"])
        execution["result"] = json.loads(execution["result"]) if execution["result"] else None
        return execution

    def get(self, execution_id):
        with self.transaction() as database:
            row = database.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
            if row is None:
                raise NotFound("unknown execution")
            result = self._execution(row)
            lease = database.execute("SELECT * FROM leases WHERE execution_id=?", (execution_id,)).fetchone()
            result["lease"] = dict(lease) if lease else None
            return result

    def cancel(self, execution_id):
        with self.transaction() as database:
            row = database.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
            if row is None:
                raise NotFound("unknown execution")
            if row["state"] not in TERMINAL:
                database.execute("UPDATE executions SET cancel_requested=1 WHERE id=?", (execution_id,))
                if row["state"] == "queued":
                    database.execute("UPDATE executions SET state='cancelled',finished=?,result=? WHERE id=?",
                                     (time.time(), encode({"state": "cancelled", "cleanup_verified": True}), execution_id))
                self.event(database, "cancel_requested", execution_id)
        return self.get(execution_id)

    def _expire_queue(self, database, now):
        for row in database.execute("SELECT * FROM executions WHERE state='queued'").fetchall():
            request = json.loads(row["request"])
            deadline = min(row["submitted"] + request["queue_timeout_seconds"], request.get("deadline") or float("inf"))
            if now >= deadline:
                result = {"state": "expired", "error": "queue deadline exceeded", "cleanup_verified": True}
                database.execute("UPDATE executions SET state='expired',finished=?,result=? WHERE id=?", (now, encode(result), row["id"]))
                self.event(database, "expired", row["id"])

    def admit(self, execution_id=None, gpu_uuid=None, reservation=None):
        if reservation is not None:
            if self.config.mode != "agent" or len(reservation) != 2 or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in reservation):
                raise RequestError("invalid memory reservation")
        with self.transaction() as database:
            now = time.time()
            self._expire_queue(database, now)
            leases = database.execute("SELECT * FROM leases").fetchall()
            occupied_runs = {lease["run_id"] for lease in leases}
            occupied_cpus = {core for lease in leases for core in json.loads(lease["cpu_ids"])}
            free_cpus = [core for core in self.config.cpu_ids if core not in occupied_cpus]
            if len(free_cpus) < self.config.cpus_per_execution:
                return None
            devices = database.execute("SELECT * FROM devices").fetchall()
            available = []
            for device in devices:
                count = sum(lease["gpu_uuid"] == device["uuid"] for lease in leases)
                if not device["quarantined"] and count < device["capacity"]:
                    available.append((count, self.config.gpu_uuids.index(device["uuid"]), device["uuid"]))
            if not available:
                return None
            order = sorted(available) if self.config.mode in {"colocated", "agent"} else sorted(available, key=lambda item: item[1])
            skipped_runs = set()
            for row in database.execute("SELECT e.*,r.home_gpu FROM executions e JOIN runs r ON e.run_id=r.id WHERE state='queued' ORDER BY sequence").fetchall():
                run_id = row["run_id"]
                if run_id in occupied_runs or run_id in skipped_runs:
                    continue
                skipped_runs.add(run_id)
                if execution_id is not None and row["id"] != execution_id:
                    continue
                if execution_id is not None and self.config.mode != "agent":
                    raise Conflict("explicit admission requires agent mode")
                choices = [device for _, _, device in order if (gpu_uuid is None or device == gpu_uuid)
                           and (self.config.mode != "fixed" or device == row["home_gpu"])]
                if not choices:
                    continue
                selected = choices[0]
                cores = free_cpus[:self.config.cpus_per_execution]
                database.execute("INSERT INTO leases VALUES (?,?,?,?,NULL)", (row["id"], run_id, selected, encode(cores)))
                if reservation is not None:
                    database.execute("INSERT INTO reservations VALUES (?,?,?)", (row["id"], *reservation))
                database.execute("UPDATE executions SET state='starting',admitted=? WHERE id=?", (now, row["id"]))
                self.event(database, "admitted", row["id"], {"gpu_uuid": selected, "cpu_ids": cores})
                return {"execution_id": row["id"], "gpu_uuid": selected, "cpu_ids": cores, "run_id": run_id}
            return None

    def attach_worker(self, execution_id, identity):
        with self.transaction() as database:
            lease = database.execute("SELECT identity FROM leases WHERE execution_id=?", (execution_id,)).fetchone()
            if lease is None or lease[0] is not None:
                raise Conflict("lease has no worker slot")
            database.execute("UPDATE leases SET identity=? WHERE execution_id=?", (encode(identity), execution_id))
            database.execute("UPDATE executions SET state='running' WHERE id=?", (execution_id,))
            self.event(database, "worker_attached", execution_id, identity)

    def mark_cleaning(self, execution_id):
        with self.transaction() as database:
            updated = database.execute("UPDATE executions SET state='cleaning' WHERE id=? AND state IN ('starting','running')", (execution_id,))
            if updated.rowcount:
                self.event(database, "cleaning", execution_id)

    def finish(self, execution_id, result):
        state = result.get("state")
        if state not in TERMINAL:
            raise RequestError("invalid result state")
        with self.transaction() as database:
            row = database.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
            if row is None:
                raise NotFound("unknown execution")
            if row["state"] in TERMINAL:
                return
            lease = database.execute("SELECT * FROM leases WHERE execution_id=?", (execution_id,)).fetchone()
            if lease is None:
                raise Conflict("execution has no lease")
            result = {**result, "gpu_uuid": lease["gpu_uuid"], "cpu_ids": json.loads(lease["cpu_ids"]),
                      "submitted": row["submitted"], "admitted": row["admitted"],
                      "queue_seconds": row["admitted"] - row["submitted"]}
            if not result.get("cleanup_verified"):
                database.execute("UPDATE devices SET quarantined=? WHERE uuid=?", (f"unverified cleanup: {execution_id}", lease["gpu_uuid"]))
                database.execute("UPDATE executions SET state='cleanup_failed',result=? WHERE id=?", (encode(result), execution_id))
                self.event(database, "cleanup_failed", execution_id, result)
                return
            database.execute("UPDATE executions SET state=?,finished=?,result=? WHERE id=?", (state, time.time(), encode(result), execution_id))
            database.execute("DELETE FROM leases WHERE execution_id=?", (execution_id,))
            if self.config.mode == "colocated" and result.get("oom_fallback"):
                database.execute("UPDATE devices SET capacity=1 WHERE uuid=?", (lease["gpu_uuid"],))
                self.event(database, "oom_fallback", execution_id, {"gpu_uuid": lease["gpu_uuid"], "capacity": 1})
            self.event(database, "finished", execution_id, result)

    def quarantine(self, gpu_uuid, reason):
        with self.transaction() as database:
            device = database.execute("SELECT quarantined FROM devices WHERE uuid=?", (gpu_uuid,)).fetchone()
            if device is None or device[0] == reason:
                return
            database.execute("UPDATE devices SET quarantined=? WHERE uuid=?", (reason, gpu_uuid))
            self.event(database, "quarantined", payload={"gpu_uuid": gpu_uuid, "reason": reason})

    def set_capacity(self, gpu_uuid, capacity):
        if self.config.mode != "agent":
            raise Conflict("capacity changes require agent mode")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 0 <= capacity <= self.config.max_capacity:
            raise RequestError("capacity outside configured bounds")
        with self.transaction() as database:
            if not database.execute("SELECT uuid FROM devices WHERE uuid=?", (gpu_uuid,)).fetchone():
                raise NotFound("GPU is not in pool")
            database.execute("UPDATE devices SET capacity=? WHERE uuid=?", (capacity, gpu_uuid))
            self.event(database, "capacity_changed", payload={"gpu_uuid": gpu_uuid, "capacity": capacity})

    def snapshot(self):
        with self.transaction() as database:
            self._expire_queue(database, time.time())
            return {"mode": self.config.mode,
                    "devices": [dict(row) for row in database.execute("SELECT * FROM devices")],
                    "leases": [dict(row) for row in database.execute("SELECT * FROM leases")],
                    "queued": [self._execution(row) for row in database.execute("SELECT * FROM executions WHERE state='queued' ORDER BY sequence")],
                    "counts": {row[0]: row[1] for row in database.execute("SELECT state,count(*) FROM executions GROUP BY state")}}

    def run(self, run_id):
        with self.transaction() as database:
            row = database.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound("unknown run")
            return dict(row)
