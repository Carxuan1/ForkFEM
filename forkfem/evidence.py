"""Read-only checks for saved states. No solver output can grant physical validity."""

from __future__ import annotations

from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from .model import CPU, GAUSS, SIGNS, gradients
from .queue import encode, job_id

SCHEMA = "forkfem/1"
ENERGY_TOL = 1e-8
GRADIENT_LIMIT = 0.02
REPLAY_TOL = 1e-8


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def source_id():
    folder = Path(__file__).parent
    return digest(
        encode(
            {
                name: digest((folder / name).read_bytes())
                for name in ("model.py", "cuda.py", "step.cu", "evidence.py", "lab.py", "queue.py")
            }
        ).encode()
    )


def save(root, uid, record, frames):
    """The DB publishes the receipt only after both exclusive writes complete."""
    folder = root / job_id(uid)
    folder.mkdir(exist_ok=False)
    payload = io.BytesIO()
    np.save(payload, frames, allow_pickle=False)
    data = payload.getvalue()
    record = {**record, "state_sha256": digest(data), "state_bytes": len(data)}
    meta = (encode(record) + "\n").encode()
    for name, content in (("states.npy", data), ("record.json", meta)):
        with (folder / name).open("xb") as file:
            file.write(content)
    return digest(meta)


def load(root, row):
    if not row["receipt"]:
        raise ValueError("job has no sealed result")
    folder = root / job_id(row["id"])
    if folder.resolve() != folder:
        raise ValueError("unexpected record location")

    def read(name, ceiling):
        path = folder / name
        if path.resolve() != path or path.stat().st_size > ceiling:
            raise ValueError("invalid record path or size")
        return path.read_bytes()

    meta = read("record.json", 1 << 20)
    if digest(meta) != row["receipt"]:
        raise ValueError("record digest mismatch")
    rec = json.loads(meta)
    if (
        rec["id"] != row["id"]
        or rec["schema"] != SCHEMA
        or rec["spec"] != row["spec"]
        or rec["status"] != row["status"]
        or rec["steps"][-1] != row["step"]
        or rec["device"]["backend"] != row["backend"]
    ):
        raise ValueError("job and record disagree")
    if rec["source"] != source_id():
        raise ValueError("source changed, check out the producing version")
    data = read("states.npy", (64 << 20) + 4096)
    if digest(data) != rec["state_sha256"] or len(data) != rec["state_bytes"]:
        raise ValueError("state digest mismatch")
    arr = np.load(io.BytesIO(data), allow_pickle=False)
    return rec, arr


def _independent_energy(mesh, u, v):
    """Direct Gauss integration of 1/2 epsilon:sigma, without multiplying by K.

    The leapfrog invariant uses u_n and u_(n-1) in the elastic bilinear form.
    The latter equals u_n - dt * v_(n-1/2).
    """
    nu = mesh.model.poisson
    mu = mesh.model.young_pa / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    x = u[mesh.conn]
    y = (u - mesh.dt * v)[mesh.conn]
    value = 0.0
    for p in GAUSS:
        d = gradients(mesh.h, p)
        a = np.einsum("eai,aj->eij", x, d)
        b = np.einsum("eai,aj->eij", y, d)
        trace = np.sum(np.trace(a, axis1=1, axis2=2) * np.trace(b, axis1=1, axis2=2))
        value += lam * trace + mu * np.sum((a + a.transpose(0, 2, 1)) * b)
    return float(0.5 * (np.sum(mesh.mass * v**2) + value * np.prod(mesh.h) / 8))


def _geometry(mesh, u):
    cells = u[mesh.conn]
    largest, minimum = 0.0, float("inf")
    for p in SIGNS:
        grad = np.einsum("eai,aj->eij", cells, gradients(mesh.h, p))
        largest = max(largest, float(np.max(np.sum(grad * grad, axis=(1, 2)))))
        minimum = min(minimum, float(np.min(np.linalg.det(grad + np.eye(3)))))
    return largest**0.5, minimum


def _energy(mesh, u, v):
    return float(0.5 * (np.sum(mesh.mass * v**2) + np.sum(mesh.force(u) * (u - mesh.dt * v))))


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-14))


def verify(mesh, spec, steps, frames, initial, *, replay=False):
    """Apply identical checks at production and on independent file readback."""
    stop = spec["start"] + spec["steps"]
    if type(steps) is not list or len(steps) < 2 or not spec["start"] < steps[-1] <= stop:
        raise ValueError("incomplete sample grid")
    expected = list(range(spec["start"], steps[-1], spec["stride"])) + [steps[-1]]
    if steps != expected or (steps[-1] < stop and (steps[-1] - steps[0]) % spec["stride"]):
        raise ValueError("invalid sample grid")
    if frames.shape != (len(steps), 2, mesh.model.nodes, 3) or frames.dtype != np.float64:
        raise ValueError("unexpected state shape or precision")
    if not np.isfinite(frames).all():
        raise ValueError("non-finite state")
    if not np.array_equal(frames[0], initial):
        raise ValueError("state does not match its initial condition or parent intervention")
    if np.any(frames[:, :, mesh.fixed]):
        raise ValueError("clamped face moved")
    energies = np.array([_energy(mesh, *frame) for frame in frames])
    direct = [_independent_energy(mesh, *frames[i]) for i in (0, -1)]
    if not np.isfinite(energies).all() or not np.isfinite(direct).all():
        raise ValueError("non-finite energy")
    scale = max(abs(direct[0]), 1e-18)
    drift = float(np.max(np.abs(energies - direct[0])) / scale)
    difference = float(np.max(np.abs(energies[[0, -1]] - direct)) / scale)
    grad, det = zip(*(_geometry(mesh, f[0]) for f in frames))
    reasons = []
    if drift > ENERGY_TOL or difference > ENERGY_TOL or min(energies) < -1e-18:
        reasons.append("ENERGY")
    if min(det) <= 0:
        reasons.append("CORNER_INVERSION")
    if max(grad) > GRADIENT_LIMIT:
        reasons.append("SMALL_GRADIENT_LIMIT")
    discrepancy = None
    if replay:
        discrepancy = 0.0
        with CPU(mesh, *initial) as reference:
            for i in range(1, len(steps)):
                reference.advance(steps[i] - steps[i - 1])
                for a, b in zip(frames[i], reference.snapshot()):
                    discrepancy = max(discrepancy, _rel(a, b))
        if discrepancy > REPLAY_TOL:
            reasons.append("CPU_REPLAY")
    tips = frames[:, 0, :, mesh.axis][:, mesh.sensor].mean(axis=1)
    peak = float(np.max(np.abs(tips)))
    return {
        "numerics": "PASS" if not reasons else "REVIEW",
        "reasons": reasons,
        "sampled_peak_tip_m": peak,
        "final_tip_m": float(tips[-1]),
        "projection_m_s": mesh.projection(*frames[-1]),
        "invariant_J": direct[0],
        "final_invariant_J": direct[-1],
        "max_relative_drift": drift,
        "endpoint_quadrature_relative_gap": difference,
        "min_corner_det_F": min(det),
        "max_corner_gradient": max(grad),
        "max_cpu_replay_relative_l2": discrepancy,
        "physics": "UNVALIDATED",
        "training_eligible": False,
    }
