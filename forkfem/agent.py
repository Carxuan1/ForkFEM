"""One bounded tool set for Python, JSON Lines and MCP stdio clients."""

from __future__ import annotations

import json
import sys

from . import __version__
from .model import Model
from .queue import backend_name, encode

ID = {"type": "string", "pattern": "^[0-9a-f]{32}$"}
INT = {"type": "integer"}
NUMBER = {"type": "number"}
ARRAY = {"type": "array", "minItems": 3, "maxItems": 3}
MODEL = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "cells": {**ARRAY, "items": INT},
        "size_m": {**ARRAY, "items": NUMBER},
        "mode": {"type": "string", "enum": ["bend", "twist", "axial"]},
        **{k: NUMBER for k in ("young_pa", "poisson", "density_kg_m3", "speed_m_s", "safety")},
    },
}
WINDOW = {
    "steps": {**INT, "minimum": 1, "maximum": 20000},
    "stride": {**INT, "minimum": 1, "maximum": 256},
    "priority": {**INT, "minimum": 0, "maximum": 9},
}
KEY = {"key": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,80}$"}}
RUN = {**WINDOW, "model": MODEL, "backend": {"type": "string", "enum": ["cpu", "cuda"]}}
READ = {
    "plan": ("Preview SI geometry, step and storage. No job or GPU allocation.", RUN, []),
    "list_jobs": ("Show the last 50 jobs in this lab.", {}, []),
    "status": ("Get a job, step, source and parent.", {"id": ID}, ["id"]),
    "review": ("Recheck saved states and ancestry. PASS is numerical only.", {"id": ID}, ["id"]),
    "compare": (
        "Minimize sampled absolute sensor motion on two completed siblings.",
        {"left": ID, "right": ID},
        ["left", "right"],
    ),
}
WRITE = {
    "submit": ("Queue a bounded job. Use a stable key for retries.", {**RUN, **KEY}, ["key"]),
    "fork": (
        "Queue a continuation. kick_m_s adds a signed velocity profile once at the fork.",
        {"parent": ID, "kick_m_s": NUMBER, **WINDOW, **KEY},
        ["parent", "key"],
    ),
    "pause": ("Hold a waiting job or request pause at the next sample.", {"id": ID}, ["id"]),
    "release": ("Return a HELD job to the queue. Use fork for a PAUSED job.", {"id": ID}, ["id"]),
    "cancel": ("Cancel a queued or held job.", {"id": ID}, ["id"]),
}
DRIVE = {
    "work": ("Run one eligible queued job on the operator-authorized backend.", {}, []),
    "replay": ("Replay one saved segment on CPU and check each stored field.", {"id": ID}, ["id"]),
}


def _strict(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def decode(line):
    def invalid(_):
        raise ValueError("non-finite JSON number")

    value = json.loads(line, object_pairs_hook=_strict, parse_constant=invalid)
    # JSON exponential literals can overflow a double without a NaN token.
    encode(value)
    return value


class Tools:
    def __init__(self, lab, *, execute=False, drive=False, backend="cpu"):
        if drive and not execute:
            raise ValueError("drive requires execute")
        self.lab, self.backend, self.drive = lab, backend_name(backend), drive
        self.tools = {**READ, **(WRITE if execute else {}), **(DRIVE if drive else {})}
        if drive:
            desc, schema, fields = self.tools["compare"]
            self.tools["compare"] = (desc + " Also replays both siblings on CPU.", schema, fields)

    def describe(self):
        return [
            {
                "name": name,
                "description": description,
                "inputSchema": {
                    "type": "object",
                    "properties": fields,
                    "additionalProperties": False,
                    "required": required,
                },
            }
            for name, (description, fields, required) in self.tools.items()
        ]

    def call(self, op, args=None):
        if not isinstance(op, str) or op not in self.tools:
            raise ValueError("unknown or unauthorized operation")
        args = {} if args is None else args
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
        _, fields, required = self.tools[op]
        if set(args) - fields.keys() or not set(required) <= args.keys():
            raise ValueError("unexpected or missing arguments")
        args = args.copy()
        if "key" in fields and not isinstance(args.get("key"), str):
            raise ValueError("request key must be a string")
        if op in ("submit", "plan"):
            model = args.pop("model", {})
            if not isinstance(model, dict) or set(model) - MODEL["properties"].keys():
                raise ValueError("unrecognized model input")
            args["model"] = Model(**model)
            args.setdefault("backend", self.backend)
            if op == "plan":
                return self.lab.plan(**args)
            if args["backend"] != self.backend:
                raise ValueError("backend disabled for this session")
            return {"id": self.lab.submit(**args)}
        if op == "list_jobs":
            return {"jobs": self.lab.queue.recent()}
        if op == "compare":
            return self.lab.compare(**args, replay=self.drive)
        if op == "work":
            return {"backend": self.backend, "result": self.lab.work(self.backend)}
        if op == "fork":
            if self.lab.status(args["parent"])["backend"] != self.backend:
                raise ValueError("parent backend disabled for this session")
            return {"id": self.lab.fork(**args)}
        uid = args["id"]
        if op == "status":
            return self.lab.status(uid)
        if op in ("review", "replay"):
            return self.lab.review(uid, replay=op == "replay")
        if self.lab.status(uid)["backend"] != self.backend:
            raise ValueError("job backend disabled for this session")
        return {"id": uid, "state": self.lab.control(uid, op)}


def _error(uid, code, message):
    return {"jsonrpc": "2.0", "id": uid, "error": {"code": code, "message": message}}


class Session:
    """Sequential stdio. Control of an active job belongs to a second session."""

    def __init__(self, tools, *, mcp=False):
        self.tools, self.mcp, self.phase = tools, mcp, "new"

    def handle(self, packet):
        if not isinstance(packet, dict):
            return (
                _error(None, -32600, "Expected object")
                if self.mcp
                else {"ok": False, "error": "Expected object"}
            )
        uid = packet.get("id")
        if not self.mcp:
            try:
                if set(packet) - {"id", "op", "args"}:
                    raise ValueError("expected id, op and args")
                data = self.tools.call(packet.get("op"), packet.get("args", {}))
                return {"id": uid, "ok": True, "data": data}
            except Exception as exc:
                return {"id": uid, "ok": False, "error": str(exc)}
        name, params = packet.get("method"), packet.get("params", {})
        if packet.get("jsonrpc") != "2.0" or not isinstance(name, str):
            return _error(None, -32600, "Invalid JSON-RPC request")
        if "id" not in packet:
            if name == "notifications/initialized" and self.phase == "negotiated":
                self.phase = "ready"
            return None
        if type(uid) not in (str, int):
            return _error(None, -32600, "Invalid ID")
        if not isinstance(params, dict):
            return _error(uid, -32602, "Expected parameter object")
        if name == "initialize" and self.phase == "new":
            self.phase = "negotiated"
            data = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "forkfem", "version": __version__},
            }
        elif name == "ping":
            data = {}
        elif self.phase != "ready":
            return _error(uid, -32002, "Initialize the session first")
        elif name == "tools/list":
            data = {"tools": self.tools.describe()}
        elif name == "tools/call":
            if not isinstance(params.get("name"), str) or params["name"] not in self.tools.tools:
                return _error(uid, -32602, "Unknown tool")
            try:
                result = self.tools.call(params["name"], params.get("arguments", {}))
                data = {
                    "content": [{"type": "text", "text": encode(result)}],
                    "structuredContent": result,
                    "isError": False,
                }
            except Exception as exc:
                data = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        else:
            return _error(uid, -32601, "Unknown method")
        return {"id": uid, "jsonrpc": "2.0", "result": data}


def serve(tools, *, mcp=False):
    session = Session(tools, mcp=mcp)
    source = sys.stdin.buffer
    while line := source.readline(65537):
        try:
            if len(line) > 65536:
                while line and not line.endswith(b"\n"):
                    line = source.readline(65537)
                raise ValueError("message too long")
            response = session.handle(decode(line.decode("utf-8")))
        except (ValueError, RecursionError):
            response = (
                _error(None, -32700, "Invalid JSON")
                if mcp
                else {"ok": False, "error": "Invalid JSON"}
            )
        if response is not None:
            sys.stdout.buffer.write((encode(response) + "\n").encode())
            sys.stdout.buffer.flush()
