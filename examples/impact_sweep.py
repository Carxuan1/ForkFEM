"""Generate a deterministic plan or run a selected slice, sequentially, on CPU."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from forkfem.agent import decode
from forkfem.impact import Impact, ImpactMesh
from forkfem.impact_report import run_impact
from forkfem.model import integer


def cases(count=3):
    """10 masses x 10 speeds, interleaved so even a short prefix varies both."""
    for i in range(integer(count, 1, 100, "count")):
        yield Impact(mass_kg=(12 + i % 10 * 2) / 1000,
                     speed_m_s=(60 + ((i % 10 + i // 10) % 10) * 10) / 1000)


def generate(path, count):
    data = [asdict(case) for case in cases(count)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    return {"planned": len(data), "executed": 0, "manifest": str(path)}


def execute(path, start, limit, root):
    if path.stat().st_size > 256 * 1024:
        raise ValueError("manifest over 256 KiB")
    rows = decode(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("expected a list of 1..100 cases")
    integer(start, 0, len(rows) - 1, "zero-based start")
    integer(limit, 1, len(rows) - start, "limit")
    selected = [Impact(**row) for row in rows[start:start + limit]]
    for case in selected:
        ImpactMesh(case)  # preflight work limits before starting the first case
    for i, case in enumerate(selected, start):
        print(json.dumps({"row": i, **run_impact(case, root=root)}, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="write a new manifest only")
    plan.add_argument("path", type=Path)
    plan.add_argument("--count", default=3, type=int)
    run = actions.add_parser("run", help="run the selected rows only")
    run.add_argument("path", type=Path)
    run.add_argument("--start", type=int, default=0)
    run.add_argument("--limit", type=int, default=1)
    run.add_argument("--root", type=Path, default=Path(".forkfem"))
    args = p.parse_args()
    if args.action == "plan":
        print(json.dumps(generate(args.path, args.count)))
    else:
        execute(args.path, args.start, args.limit, args.root)


if __name__ == "__main__":
    main()
