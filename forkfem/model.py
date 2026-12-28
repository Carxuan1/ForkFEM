"""SI, small strain, uniform rectangular Hex8 cells and a lumped mass matrix."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math

import numpy as np

# Local node number is 4*x + 2*y + z on the unit cell.
CORNERS = np.array(list(product((0, 1), repeat=3)))
SIGNS = 2 * CORNERS - 1
GAUSS = SIGNS / math.sqrt(3)


def real(x, lo, hi, name):
    if type(x) not in (int, float) or not lo <= x <= hi or not math.isfinite(x):
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}]")
    return float(x)


def integer(x, lo, hi, name):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return x


@dataclass(frozen=True)
class Model:
    """A clamped face at x=0, traction-free elsewhere. All inputs are in SI."""

    cells: tuple[int, int, int] = (24, 6, 3)
    size_m: tuple[float, float, float] = (0.24, 0.06, 0.03)
    young_pa: float = 70e9
    poisson: float = 0.30
    density_kg_m3: float = 2700.0
    safety: float = 0.80
    mode: str = "bend"
    speed_m_s: float = 0.85

    def __post_init__(self):
        for key in ("cells", "size_m"):
            value = getattr(self, key)
            if not isinstance(value, (tuple, list)) or len(value) != 3:
                raise ValueError(f"{key} needs x, y and z")
            object.__setattr__(self, key, tuple(value))
        for n in self.cells:
            integer(n, 1, 256, "cell count")
        if math.prod(self.cells) > 65_536:
            raise ValueError("At most 65536 cells per job")
        for length in self.size_m:
            real(length, 1e-5, 100, "size_m")
        h = [x / n for x, n in zip(self.size_m, self.cells)]
        if max(h) / min(h) > 30:
            raise ValueError("Keep cell aspect ratios below 30")
        real(self.young_pa, 1e3, 1e13, "young_pa")
        real(self.density_kg_m3, 1e-2, 1e6, "density_kg_m3")
        real(self.poisson, -0.8, 0.49, "poisson")
        real(self.safety, 0.01, 0.95, "safety")
        real(self.speed_m_s, -100.0, 100.0, "speed_m_s")
        if self.mode not in ("bend", "twist", "axial"):
            raise ValueError("mode must be bend, twist or axial")

    def spec(self):
        return {**asdict(self), "cells": list(self.cells), "size_m": list(self.size_m)}

    @property
    def nodes(self):
        return math.prod(i + 1 for i in self.cells)


def gradients(h, point):
    """Eight dN/dX vectors in the undeformed brick."""
    p = 1 + SIGNS * point
    return SIGNS * p[:, [1, 2, 0]] * p[:, [2, 0, 1]] / (4 * h)


def element(h, young, nu):
    """Full 2x2x2 integration with engineering shear strains xy, yz, zx."""
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young / (2 * (1 + nu))
    d = np.diag([2 * mu] * 3 + [mu] * 3)
    d[:3, :3] += lam
    k = np.zeros((24, 24))
    for point in GAUSS:
        x, y, z = gradients(h, point).T
        b = np.zeros((6, 24))
        b[0, 0::3], b[1, 1::3], b[2, 2::3] = x, y, z
        b[3, 0::3], b[3, 1::3] = y, x
        b[4, 1::3], b[4, 2::3] = z, y
        b[5, 2::3], b[5, 0::3] = x, z
        k += (b.T @ d @ b) * (np.prod(h) / 8)
    return (k + k.T) / 2


class Mesh:
    """Store one stiffness matrix and gather by connectivity, never a dense global K."""

    def __init__(self, model: Model):
        self.model = model
        self.shape = tuple(c + 1 for c in model.cells)
        self.h = np.array(model.size_m) / model.cells
        self.xyz = np.indices(self.shape).reshape(3, -1).T * self.h
        ids = np.arange(model.nodes, dtype=np.int32).reshape(self.shape)
        origins = ids[:-1, :-1, :-1].ravel()
        self.conn = np.ascontiguousarray(origins[:, None] + ids[tuple(CORNERS.T)])
        self.dofs = (3 * self.conn[:, :, None] + np.arange(3, dtype=np.int32)).reshape(-1, 24)
        self.counts = np.bincount(self.conn.ravel(), minlength=model.nodes)
        self.node_share = float(np.prod(self.h)) * model.density_kg_m3 / 8
        self.mass = self.counts[:, None] * self.node_share
        self.fixed = self.xyz[:, 0] == 0
        self.inv = 1 / self.mass
        self.inv[self.fixed] = 0
        self.k = element(self.h, model.young_pa, model.poisson)
        # Row-sum bound on M^-1 K. Each incident cell contributes the same mass.
        self.dt = float(
            2 * model.safety * np.sqrt(self.node_share / np.max(np.abs(self.k).sum(axis=1)))
        )
        self.profile = self._profile(model.mode)
        self.tip = self.xyz[:, 0] == self.xyz[:, 0].max()
        self.axis = 0 if model.mode == "axial" else 2
        self.sensor = self.tip.copy()
        if model.mode == "twist":
            self.sensor &= self.xyz[:, 1] == self.xyz[:, 1].max()

    def _profile(self, mode):
        x, y, z = (self.xyz / self.model.size_m).T
        v = np.zeros_like(self.xyz)
        if mode == "axial":
            v[:, 0] = np.sin(np.pi * x / 2)
        elif mode == "twist":
            v[:, 2] = x * (2 * y - 1)
            v[:, 1] = -x * (2 * z - 1) * self.model.size_m[2] / self.model.size_m[1]
        else:
            # Smooth cantilever kick, including a small sectional rotation.
            v[:, 2] = x**2 * (3 - x) / 2
            v[:, 0] = (
                -(z - 0.5) * self.model.size_m[2] / self.model.size_m[0] * (3 * x - 1.5 * x**2)
            )
        return np.ascontiguousarray(v)

    def initial(self):
        # u_n and v_(n-1/2). At u_0 = 0, a_0 = 0 as well.
        return np.zeros((self.model.nodes, 3)), self.model.speed_m_s * self.profile

    def force(self, u):
        # Use direct contraction without dispatching many tiny GEMMs to threaded BLAS.
        local = np.einsum("ij,ej->ei", self.k, u.ravel()[self.dofs], optimize=False)
        return np.bincount(self.dofs.ravel(), local.ravel(), minlength=u.size).reshape(-1, 3)

    def centered(self, u, half):
        return half - 0.5 * self.dt * self.inv * self.force(u)

    def projection(self, u, half):
        weights = self.mass * self.profile
        return float(np.sum(weights * self.centered(u, half)) / np.sum(weights * self.profile))

    def plan(self):
        return {
            "nodes": self.model.nodes,
            "cells": len(self.conn),
            "dt_s": self.dt,
            "mass_kg": float(self.mass.sum()),
            "dofs": 3 * self.model.nodes,
            "model": self.model.spec(),
        }


class CPU:
    """FP64 reference leapfrog stepper. The state is private to a single branch."""

    def __init__(self, mesh, u, half):
        self.mesh, self.u, self.half = mesh, u.copy(), half.copy()
        self.info = {"backend": "cpu", "precision": "float64", "numpy": np.__version__}

    def advance(self, steps):
        m = self.mesh
        for _ in range(steps):
            self.half -= m.dt * m.inv * m.force(self.u)
            self.u += m.dt * self.half

    def snapshot(self):
        return self.u.copy(), self.half.copy()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass
