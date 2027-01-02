"""From a checkout: python -m examples.impact_benchmark [--cuda] [--repeat 3].

Each wall time covers one complete simulate() call, including mesh creation,
slot acquisition, backend setup (CUDA context, NVRTC and uploads), stepping,
synchronized samples, diagnostics and cleanup. No warm-up or report files.
"""

import argparse
import ctypes as c
import ctypes.util
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from forkfem.impact import Impact, simulate


def compile_only():
    """Exercise both source files without opening a driver or requesting a GPU."""
    from forkfem.cuda import _compile
    from forkfem.impact_cuda import _contact_ptx

    if os.name == "nt":
        root = os.getenv("CUDA_PATH") or os.getenv("CUDA_HOME")
        if not root:
            raise RuntimeError("point CUDA_PATH at the toolkit")
        libs = sorted(Path(root).glob("bin/**/nvrtc64_*.dll"))
        if not libs:
            raise RuntimeError("NVRTC missing from toolkit")
        rt = c.WinDLL(str(libs[-1].resolve()))
    else:
        rt = c.CDLL(ctypes.util.find_library("nvrtc") or "libnvrtc.so")
    plate, info = _compile(rt, 80)
    contact, extra = _contact_ptx(rt, info["ptx_target"])
    if b".entry leapfrog(" not in plate or b".entry hertz_kick(" not in contact:
        raise RuntimeError("missing PTX entry point")
    return {"mode": "offline compilation", "device_executed": False, **info, **extra}


def check_run(result):
    """Sanity limits for this fixed case with every integration step sampled."""
    s = result["summary"]
    if not (
        s["separated"] and s["final_ball_m_s"] > 0 and s["peak_force_n"] > 0
        and s["max_relative_energy_drift"] < 1e-3
        and s["max_relative_momentum_error"] < 1e-7
    ):
        raise ValueError(f'{result["backend"]} failed impact diagnostics: {s}')


def compare(reference, trial):
    a, b = reference["history"], trial["history"]
    if any(reference[k] != trial[k] for k in ("model", "steps", "dt_s", "stride")):
        raise ValueError("simulation settings differ")
    if a.keys() != b.keys() or a["time_s"] != b["time_s"]:
        raise ValueError("sample grids or quantities differ")
    l2 = {}
    for key in a.keys() - {"time_s"}:
        x = np.asarray(a[key])
        error = np.linalg.norm(x - b[key])
        scale = np.linalg.norm(x)
        if not scale and error:
            raise ValueError(f"nonzero {key} for an all-zero reference")
        l2[key] = float(error / scale) if scale else 0.0
    s, t = reference["summary"], trial["summary"]
    peaks = {k: abs(t[k] / s[k] - 1) for k in ("peak_force_n", "peak_center_m")}
    if not all(x < 1e-8 for x in (*l2.values(), *peaks.values())):
        raise ValueError(f"impact parity failed: relative L2 {l2}, relative peak errors {peaks}")
    return {
        "relative_l2": l2, "relative_peak_error": peaks,
        "energy_drift_difference": abs(
            t["max_relative_energy_drift"] - s["max_relative_energy_drift"]
        ),
    }


def benchmark(cuda=False, repeat=1):
    case = Impact()
    report = {"timing": "wall seconds per simulate call, including setup and diagnostics"}
    reference = None
    for backend in (("cpu", "cuda") if cuda else ("cpu",)):
        times, errors = [], []
        for _ in range(repeat):
            start = perf_counter()
            run = simulate(case, backend=backend, stride=1)
            times.append(perf_counter() - start)
            if run["backend"] != backend or run["device"]["backend"] != backend:
                raise RuntimeError("unexpected backend")
            check_run(run)
            if reference is None:
                reference = run
                report.update({k: run[k] for k in ("model", "steps", "dt_s", "stride")})
            if backend == "cuda":
                errors.append(compare(reference, run))
        report[backend] = {
            "device": run["device"], "seconds": times, "median_s": median(times),
            "last_summary": run["summary"],
        }
        if errors:
            report[backend]["errors_vs_first_cpu_run"] = errors
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", action="store_true", help="also run on a reserved NVIDIA device")
    mode.add_argument("--nvrtc-only", action="store_true", help="compile only, no device required")
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    result = compile_only() if args.nvrtc_only else benchmark(args.cuda, args.repeat)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
