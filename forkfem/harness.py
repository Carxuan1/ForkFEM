"""Loopback-only Harness. The HTTP process cannot run a worker or replay a solve."""

from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
from threading import Lock

from . import __version__, qwen
from .agent import Tools, decode
from .impact import Impact, summarize
from .model import Mesh, Model, integer, real
from .queue import backend_name, encode, job_id

ASSETS = {
    "/": ("harness.html", "text/html"),
    "/harness.css": ("harness.css", "text/css"),
    "/harness.js": ("harness.js", "text/javascript"),
}
STATES = (
    "QUEUED", "HELD", "RUNNING", "PAUSING", "PAUSED",
    "COMPLETED", "REJECTED", "FAILED", "CANCELLED", "INTERRUPTED",
)
PAGE = 25
IMPACT_COLUMNS = (
    "time_s", "force_n", "center_m", "ball_m", "ball_m_s", "overlap_m", "plate_kinetic_j",
    "ball_kinetic_j", "strain_j", "contact_j", "total_j", "support_n", "momentum_kg_m_s",
)


def _fields(data, *names):
    if not isinstance(data, dict) or set(data) != set(names):
        raise ValueError("unexpected or missing arguments")


def _rows(queue, page, state, search):
    integer(page, 0, 1_000_000, "page")
    if state not in ("", *STATES) or not isinstance(search, str) or len(search) > 80:
        raise ValueError("invalid filter")
    if not queue.db.exists():
        return {"counts": {}, "total": 0, "jobs": []}
    where = """ WHERE (? = '' OR status = ?) AND
                 instr(lower(id || ' ' || coalesce(request_key, '')), lower(?)) > 0"""
    args = (state, state, search.strip())
    with queue._db() as db:
        db.execute("BEGIN")
        counts = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status"))
        total = db.execute("SELECT COUNT(*) FROM jobs" + where, args).fetchone()[0]
        rows = db.execute(
            "SELECT id, request_key, status, step, backend, priority, created, spec FROM jobs"
            + where + " ORDER BY rowid DESC LIMIT ? OFFSET ?", (*args, PAGE, page * PAGE)
        )
        jobs = []
        for row in rows:
            item = dict(row)
            spec = json.loads(item.pop("spec"))
            item.update(start=spec["start"], steps=spec["steps"], mode=spec["model"]["mode"],
                        parent=spec["parent"])
            jobs.append(item)
    return {"counts": counts, "total": total, "jobs": jobs}


def _details(lab, uid):
    row = lab.status(uid)
    spec = row["spec"]
    related = []
    with lab.queue._db() as db:
        if spec["parent"] and row["status"] == "COMPLETED":
            # Eligibility is checked again against the actual states during compare.
            keys = ("parent", "parent_receipt", "model", "backend", "source", "start", "steps", "stride")
            for other in db.execute(
                "SELECT id, request_key, spec FROM jobs WHERE status='COMPLETED' AND id!=? "
                "AND backend=? ORDER BY rowid DESC", (uid, row["backend"])
            ):
                saved = json.loads(other["spec"])
                if all(saved[k] == spec[k] for k in keys):
                    related.append({"id": other["id"], "key": other["request_key"]})
    return {**row, "siblings": related}


def _curve(lab, uid):
    job_id(uid)
    rec, frames, verdict = lab._read(uid, replay=False)
    mesh = Mesh(Model(**rec["spec"]["model"]))
    tip = frames[:, 0, :, mesh.axis][:, mesh.sensor].mean(axis=1) * 1000
    return {
        "id": uid, "steps": rec["steps"], "dt_s": rec["dt_s"],
        "tip_mm": tip.tolist(), "review": verdict,
    }


def _impact_path(root, uid):
    path = root / "impacts" / job_id(uid) / "impact.json"
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 2 << 20:
        raise ValueError("invalid impact record path or size")
    return path


def _impacts(root):
    directory = root / "impacts"
    if directory.resolve() != directory or not directory.is_dir():
        return []
    rows = []
    for entry in directory.iterdir():
        try:
            path = _impact_path(root, entry.name)
            rows.append((path.stat().st_mtime, entry.name))
        except (OSError, RuntimeError, ValueError):
            continue
    return [{"id": uid, "modified": stamp} for stamp, uid in sorted(rows, reverse=True)]


def impact_record(root, uid):
    """Check selected values against the samples of an unsealed report. No solve."""
    path = _impact_path(Path(root).resolve(), uid)
    report = decode(path.read_text("utf8"))
    if not isinstance(report, dict) or report.get("schema") != "forkfem.impact.v1":
        raise ValueError("unknown impact schema")
    _fields(report["model"], *(field.name for field in fields(Impact)))
    case = Impact(**report["model"])
    steps = integer(report["steps"], 1, 20_000, "steps")
    stride = integer(report["stride"], 1, steps, "stride")
    dt = real(report["dt_s"], 0, 1, "dt_s")
    history = report["history"]
    _fields(history, *IMPACT_COLUMNS)
    t = history["time_s"]
    if not isinstance(t, list) or len(t) != math.ceil(steps / stride) + 1 or len(t) > 2001:
        raise ValueError("invalid sample count")
    for key, column in history.items():
        if not isinstance(column, list) or len(column) != len(t):
            raise ValueError("unaligned impact columns")
        for value in column:
            real(value, -1e100, 1e100, key)
    if (
        not math.isclose(steps * dt, case.duration_s)
        or any(not math.isclose(time, min(i * stride, steps) * dt) for i, time in enumerate(t))
        or min(history["force_n"]) < 0
        or history["total_j"][0] <= 0
        or not history["momentum_kg_m_s"][0]
    ):
        raise ValueError("invalid impact time, force or initial state")
    summary = summarize(history)
    saved = report["summary"]
    if not isinstance(saved, dict) or any(
        key not in saved or type(saved[key]) is not type(value) or saved[key] != value
        for key, value in summary.items()
    ):
        raise ValueError("impact summary disagrees with its samples")
    return {
        "id": uid, "model": asdict(case), "backend": backend_name(report["backend"]),
        "steps": steps, "stride": stride, "dt_s": dt, "summary": summary,
        "history": {key: history[key] for key in IMPACT_COLUMNS},
    }


class Dashboard:
    def __init__(self, lab, *, backend="cpu", manage=False, model=None, ollama_port=11434):
        self.lab = lab
        self.tools = Tools(lab, backend=backend, execute=manage)
        self.manage = manage
        if model is not None and model not in qwen.MODELS:
            raise ValueError("unsupported Qwen model")
        self.model = model
        self.port = integer(ollama_port, 1, 65535, "Ollama port")
        self.busy = Lock()
        self.review_lock = Lock()

    def call(self, op, args):
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
        if op == "settings":
            _fields(args)
            return {
                "version": __version__, "backend": self.tools.backend,
                "manage": self.manage, "model": self.model,
                "ollama_port": self.port, "page_size": PAGE, "states": STATES,
                "cpu_slots": self.lab.queue.cpu_slots,
            }
        if op == "recording":
            _fields(args)
            return qwen.recording()
        if op == "jobs":
            _fields(args, "page", "state", "search")
            return _rows(self.lab.queue, **args)
        if op == "job":
            _fields(args, "id")
            return _details(self.lab, args["id"])
        if op in ("plan", "submit", "pause", "release", "cancel"):
            return self.tools.call(op, args)
        if op in ("preview", "analyze"):
            return self._comment(op, args)
        with self.review_lock:
            if op == "impacts":
                _fields(args)
                return _impacts(self.lab.root)
            if op == "impact":
                _fields(args, "id")
                return impact_record(self.lab.root, args["id"])
            if op == "fork":
                return self.tools.call(op, args)
            if op == "curve":
                _fields(args, "id")
                return _curve(self.lab, args["id"])
            if op == "compare":
                result = self.tools.call(op, args)
                curves = [_curve(self.lab, args[name]) for name in ("left", "right")]
                return {"result": result, "curves": curves}
        raise ValueError("unknown operation")

    def _comment(self, op, args):
        send = op == "analyze"
        if send and self.model is None:
            raise ValueError("start Harness with --qwen to enable local inference")
        impact = "impact_id" in args
        _fields(args, "impact_id" if impact else "ids", "lang", *(["digest"] if send else []))
        with self.review_lock:
            if impact:
                data = qwen.impact_summary(impact_record(self.lab.root, args["impact_id"]))
            else:
                data = qwen.summary(self.lab, args["ids"])
        body = qwen.request_body(data, self.model or qwen.DEFAULT_MODEL, args["lang"])
        digest = hashlib.sha256(encode(body).encode()).hexdigest()
        if not send:
            return {"payload": body, "digest": digest}
        if args["digest"] != digest:
            raise ValueError("measurements changed, preview again")
        if not self.busy.acquire(blocking=False):
            raise ValueError("a local model request is in progress")
        try:
            return {"model": self.model, "text": qwen.ask(body, self.port)}
        finally:
            self.busy.release()


class _Handler(BaseHTTPRequestHandler):
    server_version = "ForkFEM"
    sys_version = ""
    timeout = 10

    def log_message(self, *args):
        pass  # Keep job IDs, paths and model text out of access logs.

    def _reply(self, status, content, mime="application/json"):
        payload = content if isinstance(content, bytes) else encode(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def _allowed(self, post=False):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get_all("Host") != [host]:
            return False
        if not post:
            return True
        return (
            self.headers.get_all("Origin") == ["http://" + host]
            and self.headers.get("X-ForkFEM") == "dashboard"
            and self.headers.get_content_type() == "application/json"
            and not self.headers.get_all("Transfer-Encoding")
            and len(self.headers.get_all("Content-Length", [])) == 1
        )

    def do_GET(self):
        if not self._allowed():
            return self._reply(403, {"error": "forbidden host"})
        if self.path not in ASSETS:
            return self._reply(404, {"error": "not found"})
        name, mime = ASSETS[self.path]
        self._reply(200, Path(__file__).with_name(name).read_bytes(), mime)

    def do_POST(self):
        if not self._allowed(True):
            return self._reply(403, {"error": "use the local dashboard"})
        if self.path != "/api":
            return self._reply(404, {"error": "not found"})
        try:
            length = int(self.headers["Content-Length"])
            if not 1 <= length <= 16_384:
                return self._reply(413, {"error": "invalid message length"})
            packet = decode(self.rfile.read(length).decode("utf8"))
            _fields(packet, "op", "args")
            if not isinstance(packet["op"], str):
                raise ValueError("invalid operation")
            result = self.server.dashboard.call(packet["op"], packet["args"])
        except (ValueError, TypeError, RecursionError) as exc:
            return self._reply(400, {"error": str(exc)[:300]})
        except (OSError, sqlite3.Error, KeyError, RuntimeError, IndexError):
            return self._reply(409, {"error": "local record unavailable or incompatible"})
        self._reply(200, result)


def server(dashboard, port=8789):
    httpd = ThreadingHTTPServer(("127.0.0.1", integer(port, 0, 65535, "port")), _Handler)
    httpd.dashboard = dashboard
    return httpd


def serve(lab, args):
    dashboard = Dashboard(
        lab, backend=args.backend, manage=args.manage,
        model=args.model if args.qwen else None, ollama_port=args.ollama_port,
    )
    with server(dashboard, args.port) as httpd:
        mode = "queue controls enabled" if args.manage else "read only"
        print(f"ForkFEM Harness   http://127.0.0.1:{httpd.server_port}/   ({mode})", flush=True)
        print(f"Lab: {lab.root}\nNo worker started. Press Ctrl+C to stop.", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
