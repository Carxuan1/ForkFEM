"""Paired CPU and CUDA checks for the default elastic impact. Reserve a GPU first."""

import argparse
from dataclasses import asdict
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from examples.impact_benchmark import check_run, compare
from forkfem.impact import Impact, ImpactCPU, ImpactMesh, leased, simulate
from forkfem.impact_cuda import ImpactCUDA


def full_run(case, backend):
    start = perf_counter()
    result = simulate(case, backend=backend, stride=1)
    elapsed = perf_counter() - start
    if result["backend"] != backend or result["device"]["backend"] != backend:
        raise ValueError("wrong backend")
    check_run(result)
    return result, elapsed


def final_state(case, backend):
    """A separate run without intermediate samples. Include final sync and readback."""
    solver = ImpactCUDA if backend == "cuda" else ImpactCPU
    with leased(backend):
        mesh = ImpactMesh(case)
        with solver(mesh, *mesh.initial()) as engine:
            engine.snapshot()  # finish setup and transfers outside the clock
            start = perf_counter()
            engine.advance(mesh.steps)
            state = engine.snapshot()
            elapsed = perf_counter() - start
    return state, elapsed


def state_errors(cpu, cuda):
    result = {}
    for name, ref, trial in zip(("u_m", "half_m_s", "z_m", "ball_half_m_s"), cpu, cuda,
                                strict=True):
        ref, trial = np.asarray(ref), np.asarray(trial)
        scale = float(np.linalg.norm(ref))
        absolute = np.abs(ref - trial)
        relative = float(np.linalg.norm(absolute)) / max(scale, 1e-14)
        if not relative < 1e-8:
            raise ValueError(f"final state mismatch in {name}: {relative}")
        result[name] = {"relative_l2": relative, "max_abs": float(absolute.max())}
    return result


def paired(repeat=4):
    if type(repeat) is not int or repeat not in (2, 4):
        raise ValueError("choose 2 or 4 pairs for balanced order")
    case = Impact()
    rows = []
    for i in range(repeat):
        order = ("cpu", "cuda") if i % 2 == 0 else ("cuda", "cpu")
        runs, states, full, advance = {}, {}, {}, {}
        for backend in order:
            runs[backend], full[backend] = full_run(case, backend)
        errors = compare(runs["cpu"], runs["cuda"])
        errors["max_abs"] = {
            name: float(np.max(np.abs(np.subtract(values, runs["cuda"]["history"][name]))))
            for name, values in runs["cpu"]["history"].items() if name != "time_s"
        }
        for backend in order:
            states[backend], advance[backend] = final_state(case, backend)
        rows.append({
            "order": order, "full_s": full, "advance_and_readback_s": advance,
            "summary": {b: runs[b]["summary"] for b in order},
            "history_errors": errors,
            "state_errors": state_errors(states["cpu"], states["cuda"]),
        })
    timings = {}
    for key in ("full_s", "advance_and_readback_s"):
        times = {b: [row[key][b] for row in rows] for b in ("cpu", "cuda")}
        timings[key] = {
            b: {"min": min(v), "median": median(v), "max": max(v)} for b, v in times.items()
        }
        timings[key]["cpu_over_cuda_medians"] = median(times["cpu"]) / median(times["cuda"])
    return {
        "model": asdict(case), "python": platform.python_version(), "pairs": rows,
        "steps": runs["cpu"]["steps"], "dt_s": runs["cpu"]["dt_s"], "stride": 1,
        "devices": {b: runs[b]["device"] for b in ("cpu", "cuda")}, "timings": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", required=True,
                        help="explicitly run both backends on a reserved machine")
    parser.add_argument("--repeat", type=int, default=4, choices=(2, 4))
    args = parser.parse_args()
    print(json.dumps(paired(args.repeat), indent=2, allow_nan=False))
