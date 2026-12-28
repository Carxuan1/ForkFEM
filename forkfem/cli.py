"""Command line for operators and agents. Run the solver only by explicit action."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

from . import Lab, __version__
from .agent import Tools, decode, serve
from .demo import demo


def parse(argv):
    p = argparse.ArgumentParser(prog="forkfem", description="Local, forkable Hex8 experiments")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "call", "worker", "agent", "tools", "recover"):
        t = sub.add_parser(name)
        if name != "recover":
            t.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
        if name == "demo":
            t.add_argument("--mode", choices=("bend", "twist", "axial"), default="bend")
            t.add_argument(
                "--out", type=Path, help="New directory. Defaults to a unique folder in runs/"
            )
        else:
            t.add_argument("--root", type=Path, default=Path(".forkfem"))
        if name in ("call", "agent", "tools"):
            t.add_argument("--execute", action="store_true", help="Allow queue changes")
            t.add_argument("--drive", action="store_true", help="Also allow work and CPU replay")
        if name == "call":
            t.add_argument("op")
            t.add_argument(
                "payload", nargs="?", default="{}", help="JSON arguments or - to read stdin"
            )
        if name == "worker":
            t.add_argument(
                "--limit", type=int, default=1, help="Bounded foreground jobs, default 1"
            )
        if name == "agent":
            t.add_argument("--mcp", action="store_true", help="MCP stdio instead of JSON Lines")
    return p.parse_args(argv)


def run(a):
    if a.cmd == "demo":
        unique = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
        return demo(a.out or Path("runs") / unique, a.backend, a.mode)
    lab = Lab(a.root)
    if a.cmd == "recover":
        return {"interrupted": lab.queue.recover()}
    if a.cmd == "worker":
        if not 1 <= a.limit <= 128:
            raise ValueError("limit must be 1..128")
        results = []
        for _ in range(a.limit):
            result = lab.work(a.backend)
            if result is None:
                break
            results.append(result)
        return {"processed": results, "backend": a.backend}
    tools = Tools(lab, execute=a.execute, drive=a.drive, backend=a.backend)
    if a.cmd == "tools":
        return tools.describe()
    if a.cmd == "agent":
        serve(tools, mcp=a.mcp)
        return None
    line = sys.stdin.read(65537) if a.payload == "-" else a.payload
    if len(line.encode("utf8")) > 65536:
        raise ValueError("payload too long")
    return tools.call(a.op, decode(line))


def main(argv=None):
    try:
        result = run(parse(argv))
        if result is not None:
            print(json.dumps(result, allow_nan=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 1
