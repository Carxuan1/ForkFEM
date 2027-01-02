"""Small CPU verification of the public elastic impact model, with no file output."""

import json

import numpy as np

from forkfem import operators as op
from forkfem.impact import Impact, ImpactCPU, ImpactMesh, leased, sample, simulate


def integration_check(case):
    """Compare assembled K with direct stress integration during loading."""
    mesh = ImpactMesh(case)
    with leased("cpu"), ImpactCPU(mesh, *mesh.initial()) as engine:
        engine.advance(mesh.steps // 8)
        u, half, z, vz = engine.snapshot()
        reported = sample(mesh, u, half, z, vz)
        _, grad, dv = op.quadrature(mesh.xyz[mesh.conn])
        eps = op.strain(u[mesh.conn], grad)
        sig = op.stress(eps, op.isotropic(case.young_pa, case.poisson))
        f = op.assemble(mesh.conn, op.internal_force(sig, grad, dv), len(u))
        reference = op.strain_energy(eps, sig, dv)
        return {
            "mesh": op.mesh_quality(mesh.xyz, mesh.conn),
            "strain_energy_relative_gap": abs(reported["strain_j"] / reference - 1),
            "force_relative_l2": float(np.linalg.norm(f - mesh.force(u)) / np.linalg.norm(f)),
        }


def time_check():
    """Compare the same 949 physical instants while halving the integration step."""
    runs = [simulate(refinement=r, stride=r) for r in (1, 2, 4)]
    gaps = {}
    for key in ("force_n", "center_m", "ball_m"):
        gaps[key] = []
        for coarse, fine in zip(runs, runs[1:]):
            a, b = coarse["history"], fine["history"]
            if a["time_s"] != b["time_s"]:
                raise ValueError("unequal time grids")
            err = np.linalg.norm(np.subtract(a[key], b[key])) / np.linalg.norm(b[key])
            gaps[key].append(float(err))
    return {
        "steps": [r["steps"] for r in runs],
        "dt_s": [r["dt_s"] for r in runs],
        "relative_energy_drift": [r["summary"]["max_relative_energy_drift"] for r in runs],
        "successive_relative_l2": gaps,
    }


def mesh_sensitivity():
    """Keep the contact point at a face center. Element size changes the load footprint."""
    rows = []
    for n, nz in ((7, 2), (9, 2), (13, 3), (17, 4)):
        case = Impact(cells=(n, n, nz))
        run = simulate(case, stride=1)
        summary = run["summary"]
        rows.append({"cells": case.cells, "steps": run["steps"],
                     "peak_force_n": summary["peak_force_n"],
                     "peak_center_m": summary["peak_center_m"],
                     "final_ball_m_s": summary["final_ball_m_s"]})
    return rows


if __name__ == "__main__":
    result = {"quadrature": integration_check(Impact()), "time": time_check(),
              "mesh_sensitivity": mesh_sensitivity()}
    print(json.dumps(result, indent=2, allow_nan=False))
