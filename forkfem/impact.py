"""Centered normal impact of a rigid sphere on an elastic Hex8 plate, in SI.

The mobile sphere has one translational DOF. Its reference is first touch.
All z displacements and velocities are positive upwards.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math

import numpy as np

from . import operators as op
from .model import CPU, Mesh, Model, integer, real
from .queue import Queue, _lock, backend_name


@dataclass(frozen=True)
class Impact:
    cells: tuple[int, int, int] = (9, 9, 2)
    size_m: tuple[float, float, float] = (0.09, 0.09, 0.006)
    mass_kg: float = 0.020
    radius_m: float = 0.040
    speed_m_s: float = 0.10
    young_pa: float = 70e9
    poisson: float = 0.30
    density_kg_m3: float = 2700.0
    safety: float = 0.70
    duration_s: float = 0.00030

    def __post_init__(self):
        plate = self.plate()
        object.__setattr__(self, "cells", plate.cells)
        object.__setattr__(self, "size_m", plate.size_m)
        if min(self.cells[:2]) < 2:
            raise ValueError("need an interior node in each in-plane direction")
        real(self.mass_kg, 1e-6, 100, "mass_kg")
        real(self.radius_m, 1e-5, 1, "radius_m")
        real(self.speed_m_s, 1e-5, 10, "speed_m_s")
        real(self.duration_s, 1e-9, 0.1, "duration_s")

    def plate(self):
        return Model(cells=self.cells, size_m=self.size_m, young_pa=self.young_pa,
                     poisson=self.poisson, density_kg_m3=self.density_kg_m3,
                     speed_m_s=0.0, safety=self.safety)

    @classmethod
    def from_height(cls, height_m, **kwargs):
        """Convert vacuum drop height into incident speed. Gravity then switches off."""
        if "speed_m_s" in kwargs:
            raise ValueError("specify either height or speed")
        twice_g = 2 * 9.80665
        h = real(height_m, 1e-5**2 / twice_g, 10**2 / twice_g, "height_m")
        return cls(speed_m_s=math.sqrt(twice_g * h), **kwargs)


def top_center(cells):
    """Indices and bilinear weights on a structured top face in Mesh node order."""
    nx, ny, nz = cells
    i, j = nx // 2, ny // 2
    a, b = nx / 2 - i, ny / 2 - j
    ij = np.array([[i, j], [i, j + 1], [i + 1, j], [i + 1, j + 1]])
    w = np.array([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b])
    ids = (ij[:, 0] * (ny + 1) + ij[:, 1]) * (nz + 1) + nz
    return ids[w > 0].astype(np.int32), w[w > 0]


def hertz_contact(center, ball, coefficient):
    """Return compression [m], upward force on sphere [N] and potential [J]."""
    overlap = max(center - ball, 0.0)
    force = coefficient * overlap * math.sqrt(overlap)
    return overlap, force, 0.4 * force * overlap


def rigid_step(z, half, force, mass, dt):
    """One leapfrog step for a translational DOF or independent Cartesian components."""
    half = half + dt * force / mass
    return z + dt * half, half


class ImpactMesh(Mesh):
    """All three DOFs fixed on the four lateral faces. Top and bottom otherwise free."""

    def __init__(self, case, refinement=1):
        super().__init__(case.plate())
        self.case = case
        self.fixed = np.ones(self.shape, dtype=bool)
        self.fixed[1:-1, 1:-1, :] = False
        self.fixed = self.fixed.ravel()
        self.inv = 1 / self.mass
        self.inv[self.fixed] = 0
        self.contact_nodes, self.weights = top_center(case.cells)
        self.ball_mass = case.mass_kg
        self.hertz = 4 / 3 * math.sqrt(case.radius_m) * case.young_pa / (1 - case.poisson**2)
        # Add the contact tangent eigenvalue in mass-scaled coordinates to the
        # existing row-sum bound. Use twice the initial energy as a guard.
        energy = 0.5 * case.mass_kg * case.speed_m_s**2
        self.overlap_guard = (2 * energy / (0.4 * self.hertz)) ** 0.4
        tangent = 1.5 * self.hertz * math.sqrt(self.overlap_guard)
        mobility = 1 / self.ball_mass + self.weights**2 @ self.inv[self.contact_nodes, 0]
        bound = (2 * case.safety / self.dt)**2 + tangent * mobility
        base_steps = math.ceil(case.duration_s * math.sqrt(bound) / (2 * case.safety))
        self.steps = base_steps * integer(refinement, 1, 16, "refinement")
        if self.steps > 20_000 or len(self.conn) * self.steps > 40_000_000:
            raise ValueError("reduce duration or mesh (20000 steps, 40M element steps)")
        self.dt = case.duration_s / self.steps

    def plan(self):
        return {
            "model": asdict(self.case), "steps": self.steps, "dt_s": self.dt,
            "plate_nodes": self.model.nodes, "cells": len(self.conn),
            "dofs_including_constraints": 3 * self.model.nodes + 1,
            "plate_mass_kg": float(self.mass.sum()), "ball_mass_kg": self.ball_mass,
            "contact_nodes": self.contact_nodes.tolist(), "weights": self.weights.tolist(),
            "hertz_n_m32": self.hertz, "overlap_guard_m": self.overlap_guard,
        }

    def initial(self):
        return np.zeros_like(self.xyz), np.zeros_like(self.xyz), 0.0, -self.case.speed_m_s

    def contact(self, u, z):
        center = float(self.weights @ u[self.contact_nodes, 2])
        overlap, force, energy = hertz_contact(center, z, self.hertz)
        if overlap > self.overlap_guard:
            raise ValueError("compression exceeded the time-step estimate")
        return center, overlap, force, energy

    def external(self, force):
        """Transpose of the center interpolation, preserving force and virtual work."""
        load = np.zeros_like(self.xyz)
        load[self.contact_nodes, 2] = -self.weights * force
        return load


class ImpactCPU(CPU):
    def __init__(self, mesh, u, half, z, vz):
        super().__init__(mesh, u, half)
        self.z, self.vz = z, vz

    def advance(self, steps):
        m = self.mesh
        for _ in range(steps):
            _, _, force, _ = m.contact(self.u, self.z)
            self.half += m.dt * m.inv * (m.external(force) - m.force(self.u))
            self.u += m.dt * self.half
            self.z, self.vz = rigid_step(self.z, self.vz, force, m.ball_mass, m.dt)

    def snapshot(self):
        return *super().snapshot(), self.z, self.vz


@contextmanager
def leased(backend, pool=None):
    """Share worker locks without creating queue entries or waiting on a busy device."""
    backend_name(backend)
    queue = Queue(".", pool=pool)
    queue.pool.mkdir(exist_ok=True, parents=True)
    for i in range(queue.cpu_slots if backend == "cpu" else 1):
        handle = _lock(queue.pool / f"{backend}{i}.lock")
        if handle:
            with handle:
                yield
            return
    raise RuntimeError(f"no free {backend} slot")


def sample(m, u, half, z, vz):
    """Synchronize velocities to integer time before measuring momentum and energy."""
    if np.any(u[m.fixed]) or np.any(half[m.fixed]):
        raise ValueError("clamped face moved")
    center, delta, force, potential = m.contact(u, z)
    internal, external = m.force(u), m.external(force)
    reaction = op.reactions(internal, external, m.fixed)
    v = half + 0.5 * m.dt * m.inv * (external - internal)
    speed = vz + 0.5 * m.dt * force / m.ball_mass
    plate_ke = op.kinetic_energy(m.mass, v)
    ball_ke = 0.5 * m.ball_mass * speed**2
    strain = 0.5 * np.sum(u * internal)
    return dict(
        force_n=force, center_m=center, ball_m=z, ball_m_s=speed, overlap_m=delta,
        plate_kinetic_j=plate_ke, ball_kinetic_j=ball_ke, strain_j=strain,
        contact_j=potential, total_j=plate_ke + ball_ke + strain + potential,
        support_n=reaction[:, 2].sum(),
        momentum_kg_m_s=op.momentum(m.mass, v)[2] + m.ball_mass * speed,
    )


def summarize(history):
    t = np.asarray(history["time_s"])
    energy = np.asarray(history["total_j"])
    momentum = np.asarray(history["momentum_kg_m_s"])
    support = np.asarray(history["support_n"])
    impulse = np.cumsum(0.5 * (support[1:] + support[:-1]) * np.diff(t))
    residual = momentum[1:] - momentum[0] - impulse
    force = np.asarray(history["force_n"])
    gap = np.asarray(history["ball_m"]) - history["center_m"]
    release = np.flatnonzero((np.maximum.accumulate(force) > 0) & (gap > 0))
    return {
        "peak_force_n": float(force.max()),
        "peak_center_m": float(np.max(np.abs(history["center_m"]))),
        "max_relative_energy_drift": float(np.max(np.abs(energy / energy[0] - 1))),
        "max_relative_momentum_error": float(np.max(np.abs(residual)) / abs(momentum[0])),
        "separated": bool(release.size),
        "first_separation_s": float(t[release[0]]) if release.size else None,
        "final_ball_m_s": history["ball_m_s"][-1],
    }


def simulate(case=Impact(), *, backend="cpu", stride=None, refinement=1, pool=None):
    """Return sampled SI histories. No file output or automatic backend fallback."""
    m = ImpactMesh(case, refinement)
    if stride is None:
        stride = math.ceil(m.steps / 2000)
    integer(stride, 1, m.steps, "stride")
    if math.ceil(m.steps / stride) > 2000:
        raise ValueError("increase stride to fit 2001 samples")
    engine = ImpactCPU
    with leased(backend, pool):
        if backend == "cuda":
            from .impact_cuda import ImpactCUDA

            engine = ImpactCUDA
        with engine(m, *m.initial()) as solver:
            history = {}
            previous = 0
            for step in [*range(0, m.steps, stride), m.steps]:
                solver.advance(step - previous)
                row = sample(m, *solver.snapshot())
                for key, value in dict(time_s=step * m.dt, **row).items():
                    if not math.isfinite(value):
                        raise ValueError("non-finite state")
                    history.setdefault(key, []).append(float(value))
                previous = step
            return {
                "schema": "forkfem.impact.v1", "model": asdict(case), "backend": backend,
                "device": solver.info, "dt_s": m.dt, "steps": m.steps, "stride": stride,
                "summary": summarize(history), "history": history,
                "physics": "UNVALIDATED", "training_eligible": False,
            }
