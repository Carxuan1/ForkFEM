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
from . import qwen


def parse(argv):
    p = argparse.ArgumentParser(prog="forkfem", description="Local, forkable Hex8 experiments")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "impact", "call", "worker", "agent", "tools", "recover", "harness", "qwen"):
        t = sub.add_parser(name)
        if name not in ("recover", "qwen"):
            t.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
        if name == "demo":
            t.add_argument("--mode", choices=("bend", "twist", "axial"), default="bend")
            t.add_argument(
                "--out", type=Path, help="New directory. Defaults to a unique folder in runs/"
            )
        else:
            t.add_argument("--root", type=Path, default=Path(".forkfem"))
        if name == "impact":
            from .impact import Impact

            t.description = "One clamped plate impact from first touch. SI units."
            t.add_argument("--mass-kg", type=float, default=Impact.mass_kg)
            t.add_argument("--radius-m", type=float, default=Impact.radius_m)
            launch = t.add_mutually_exclusive_group()
            launch.add_argument("--speed-m-s", type=float, default=Impact.speed_m_s,
                                help="positive incident speed")
            launch.add_argument("--height-m", type=float, help="equivalent drop height")
            t.add_argument("--thickness-m", type=float, default=Impact.size_m[2])
            t.add_argument("--cells", type=int, nargs=3, default=Impact.cells,
                           metavar=("X", "Y", "Z"))
            t.add_argument("--duration-s", type=float, default=Impact.duration_s)
            t.add_argument("--stride", type=int, help="steps between saved samples")
        if name in ("harness", "qwen"):
            t.add_argument("--model", choices=qwen.MODELS, default=qwen.DEFAULT_MODEL)
            t.add_argument("--ollama-port", type=int, default=11434, help="Ollama on 127.0.0.1")
        if name == "harness":
            t.add_argument("--port", type=int, default=8789, help="HTTP port on 127.0.0.1")
            t.add_argument("--manage", action="store_true", help="Enable queue edits, never solve")
            t.add_argument("--qwen", action="store_true", help="Allow explicit local analysis")
        if name == "qwen":
            t.add_argument("--lang", choices=("en", "zh"), default="en")
            t.add_argument("--impact", metavar="ID", help="review one impact report")
            t.add_argument("--send", action="store_true", help="Call local Ollama after preview")
            t.add_argument("ids", nargs="*", help="Zero for sample, one record or two sibling IDs")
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
    if a.cmd == "impact":
        from .impact import Impact
        from .impact_report import run_impact

        inputs = dict(mass_kg=a.mass_kg, radius_m=a.radius_m, cells=a.cells,
                      size_m=(*Impact.size_m[:2], a.thickness_m), duration_s=a.duration_s)
        case = (Impact.from_height(a.height_m, **inputs) if a.height_m is not None
                else Impact(speed_m_s=a.speed_m_s, **inputs))
        return run_impact(case, root=a.root, backend=a.backend, stride=a.stride)
    if a.cmd == "demo":
        unique = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
        return demo(a.out or Path("runs") / unique, a.backend, a.mode)
    lab = Lab(a.root)
    if a.cmd == "harness":
        from .harness import serve as start_harness

        return start_harness(lab, a)
    if a.cmd == "qwen":
        if a.impact is not None:
            from .harness import impact_record

            if a.ids:
                raise ValueError("choose an impact report or beam jobs")
            data = qwen.impact_summary(impact_record(lab.root, a.impact))
        else:
            data = qwen.summary(lab, a.ids)
        body = qwen.request_body(data, a.model, a.lang)
        if not a.send:
            return {"preview": body, "sent": False}
        return {"model": a.model, "text": qwen.ask(body, a.ollama_port), "sent": True}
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
            print(json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 1
