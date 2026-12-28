"""Transactional, local queue. OS locks cover the entire lifetime of a claim."""

from __future__ import annotations

from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import time
import uuid


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def job_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("expected a job ID")
    return value


def backend_name(value):
    if value not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    return value


def _lock(path):
    """Keep the descriptor open. Kernel releases it on process death."""
    f = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            if f.seek(0, 2) == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        f.close()
        if exc.errno in (11, 13, 35, 36):
            return None
        raise
    return f


@dataclass(frozen=True)
class Claim:
    id: str
    spec: dict
    slot: str


class Queue:
    """Shared user pool, one CPU worker by default and one slot for CUDA device 0.

    A queue is a local trusted file. All workers sharing hardware should agree on
    FORKFEM_POOL and FORKFEM_CPU_SLOTS. Jobs never hold a DB transaction while solving.
    """

    def __init__(self, root, pool=None):
        self.root = Path(root).resolve()
        self.db = self.root / "jobs.sqlite3"
        self.pool = Path(
            pool or os.environ.get("FORKFEM_POOL") or Path.home() / ".forkfem-pool"
        ).resolve()
        self.cpu_slots = int(os.environ.get("FORKFEM_CPU_SLOTS", "1"))
        if not 1 <= self.cpu_slots <= min(os.cpu_count() or 1, 32):
            raise ValueError("invalid FORKFEM_CPU_SLOTS")

    @contextmanager
    def _db(self, write=False):
        if write:
            self.root.mkdir(parents=True, exist_ok=True)
            location = self.db.as_uri() + "?mode=rwc"
        else:
            location = self.db.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(location, uri=True, timeout=15, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request_key TEXT UNIQUE, spec TEXT NOT NULL,
                    backend TEXT NOT NULL, priority INTEGER NOT NULL, status TEXT NOT NULL,
                    created REAL NOT NULL, started REAL, ended REAL, step INTEGER,
                    slot TEXT, error TEXT, receipt TEXT)""")
            yield db
            if write:
                db.commit()

    def submit(self, spec, key=None):
        if key is not None and (
            not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", key)
        ):
            raise ValueError("invalid request key")
        body = encode(spec)
        with self._db(True) as db:
            if key is not None:
                old = db.execute("SELECT id,spec FROM jobs WHERE request_key=?", (key,)).fetchone()
                if old:
                    if old["spec"] != body:
                        raise ValueError("request key already used with different arguments")
                    return old["id"]
            uid = uuid.uuid4().hex
            db.execute(
                """INSERT INTO jobs(id,request_key,spec,backend,priority,status,created,step)
                          VALUES(?,?,?,?,?,'QUEUED',?,?)""",
                (uid, key, body, spec["backend"], spec["priority"], time.time(), spec["start"]),
            )
            return uid

    def get(self, uid):
        job_id(uid)
        if not self.db.exists():
            raise ValueError("unknown job")
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (uid,)).fetchone()
        if not row:
            raise ValueError("unknown job")
        return {**dict(row), "spec": json.loads(row["spec"])}

    def recent(self):
        if not self.db.exists():
            return []
        with self._db() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,backend,status,step,priority,created FROM jobs ORDER BY rowid DESC LIMIT 50"
                )
            ]

    def control(self, uid, action):
        transitions = {
            ("QUEUED", "pause"): "HELD",
            ("HELD", "release"): "QUEUED",
            ("RUNNING", "pause"): "PAUSING",
            ("QUEUED", "cancel"): "CANCELLED",
            ("HELD", "cancel"): "CANCELLED",
        }
        with self._db(True) as db:
            row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id(uid),)).fetchone()
            state = transitions.get((row[0], action)) if row else None
            if not state:
                raise ValueError("action unavailable for this job state")
            ended = time.time() if state == "CANCELLED" else None
            db.execute("UPDATE jobs SET status=?,ended=? WHERE id=?", (state, ended, uid))
        return state

    @contextmanager
    def claim(self, backend):
        backend_name(backend)
        self.pool.mkdir(exist_ok=True, parents=True)
        with ExitStack() as locks:
            claim = None
            with self._db(True) as db:
                row = db.execute(
                    """SELECT * FROM jobs WHERE status='QUEUED' AND backend=?
                    ORDER BY priority + CAST((? - created) / 60 AS INTEGER) DESC, rowid LIMIT 1""",
                    (backend, time.time()),
                ).fetchone()
                if row:
                    for idx in range(self.cpu_slots if backend == "cpu" else 1):
                        slot = backend + str(idx)
                        reservation = _lock(self.pool / (slot + ".lock"))
                        if reservation is None:
                            continue
                        locks.callback(reservation.close)
                        marker = _lock(self.root / (row["id"] + ".owner"))
                        if marker is None:
                            raise RuntimeError("job already held by a worker")
                        locks.callback(marker.close)
                        db.execute(
                            "UPDATE jobs SET status='RUNNING',started=?,slot=? WHERE id=?",
                            (time.time(), slot, row["id"]),
                        )
                        claim = Claim(row["id"], json.loads(row["spec"]), slot)
                        break
            try:
                yield claim
                if claim and self.get(claim.id)["status"] in ("RUNNING", "PAUSING"):
                    raise RuntimeError("worker exited without committing a result")
            except BaseException as exc:
                if claim:
                    with self._db(True) as db:
                        db.execute(
                            """UPDATE jobs SET status='FAILED',ended=?,error=?
                            WHERE id=? AND status IN ('RUNNING','PAUSING')""",
                            (time.time(), f"{type(exc).__name__}: {exc}"[:500], claim.id),
                        )
                raise

    def progress(self, uid, step):
        with self._db(True) as db:
            db.execute("UPDATE jobs SET step=? WHERE id=?", (step, uid))
            return (
                db.execute("SELECT status FROM jobs WHERE id=?", (uid,)).fetchone()[0] == "PAUSING"
            )

    def finish(self, uid, status, receipt, step):
        if status not in ("COMPLETED", "PAUSED", "REJECTED"):
            raise ValueError("invalid worker termination")
        with self._db(True) as db:
            n = db.execute(
                """UPDATE jobs SET status=?,ended=?,receipt=?,step=?
                WHERE id=? AND status IN ('RUNNING','PAUSING')""",
                (status, time.time(), receipt, step, uid),
            ).rowcount
            if n != 1:
                raise RuntimeError("worker lost ownership")

    def recover(self):
        """Mark orphaned claims interrupted. Never delete a lock or resubmit a job."""
        interrupted = []
        with self._db(True) as db:
            for row in db.execute(
                "SELECT id FROM jobs WHERE status IN ('RUNNING','PAUSING')"
            ).fetchall():
                uid = job_id(row[0])
                marker = _lock(self.root / (uid + ".owner"))
                if marker is not None:
                    with marker:
                        db.execute(
                            "UPDATE jobs SET status='INTERRUPTED',ended=? WHERE id=?",
                            (time.time(), uid),
                        )
                        interrupted.append(uid)
        return interrupted
