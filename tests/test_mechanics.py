"""Physical limiting cases, analytic modes and checks independent of CUDA."""

import itertools
import os
import unittest

import numpy as np

from forkfem import Model
from forkfem.model import CPU, Mesh, GAUSS, gradients
from forkfem.evidence import verify

SMALL = (6, 2, 2)


class Mechanics(unittest.TestCase):
    def test_partition(self):
        mesh = Mesh(Model())
        np.testing.assert_allclose(
            mesh.mass.sum(), np.prod(mesh.model.size_m) * mesh.model.density_kg_m3
        )
        for p in GAUSS:
            g = gradients(mesh.h, p)
            np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-12)
            np.testing.assert_allclose(mesh.xyz[mesh.conn[0]].T @ g, np.eye(3), atol=1e-12)

    def test_stiffness_rank_and_rigid_motion(self):
        m = Mesh(Model(cells=SMALL))
        vals = np.linalg.eigvalsh(m.k)
        self.assertEqual(np.count_nonzero(vals > 1e-10 * vals[-1]), 18)
        self.assertTrue(np.all(np.abs(vals[:6]) < 1e-12 * vals[-1]))
        for axis in np.eye(3):
            for v in (np.zeros_like(m.xyz) + axis, np.cross(m.xyz, axis)):
                self.assertLess(np.max(np.abs(m.force(v))) / np.max(m.k), 1e-12)

    def test_constant_strain_patch(self):
        m = Mesh(Model(cells=(4, 3, 3)))
        u = m.xyz @ np.array(
            [[0.001, -0.003, 0.002], [0.004, -0.005, 0.001], [0.004, 0.003, 0.001]]
        )
        f = m.force(u)
        interior = f.reshape(*m.shape, 3)[1:-1, 1:-1, 1:-1]
        np.testing.assert_allclose(interior, 0, atol=1e-7)
        np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-7)

    def test_exact_discrete_axial_mode(self):
        # At nu=0 the 3D solution is constant on each section and is also a 1D bar mode.
        for n in (5, 10, 20):
            m = Mesh(Model(cells=(n, 2, 2), mode="axial", poisson=0.0, safety=0.7))
            c = np.sqrt(m.model.young_pa / m.model.density_kg_m3)
            omega = 2 * c / m.h[0] * np.sin(np.pi / (4 * n))
            theta = 2 * np.arcsin(0.5 * m.dt * omega)
            u, v = m.initial()
            with CPU(m, u, v) as engine:
                for i in range(1, 64):
                    engine.advance(1)
                    q, p = engine.snapshot()
                    analytic = v * m.dt * np.sin(i * theta) / np.sin(theta)
                    previous = v * m.dt * np.sin((i - 1) * theta) / np.sin(theta)
                    np.testing.assert_allclose(q, analytic, atol=1e-15)
                    np.testing.assert_allclose(p, (analytic - previous) / m.dt, atol=1e-11)

    def test_continuum_frequency_refinement(self):
        errors = []
        for n in (4, 8, 16, 32):
            m = Mesh(Model(cells=(n, 2, 2), mode="axial", poisson=0))
            v = m.profile
            omega = np.sqrt((v * m.force(v)).sum() / (m.mass * v**2).sum())
            expected = (
                np.pi * np.sqrt(m.model.young_pa / m.model.density_kg_m3) / (2 * m.model.size_m[0])
            )
            errors.append(abs(omega / expected - 1))
        for a, b in zip(errors, errors[1:]):
            self.assertGreater(a / b, 3.95)

    def test_input_limits(self):
        for args in (
            {"cells": (0, 3, 1)},
            {"cells": (2, 2, True)},
            {"size_m": (-1, 1, 1)},
            {"safety": 1},
            {"poisson": 0.5},
            {"mode": "invalid"},
            {"young_pa": float("nan")},
            {"speed_m_s": float("inf")},
            {"cells": (64, 64, 64)},
            {"size_m": (1, 1, 1e-4)},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Model(**args)

    def test_rejected_geometry_and_invalid_samples(self):
        m = Mesh(Model(cells=SMALL))
        initial = np.stack(m.initial())
        spec = {"stride": 1, "start": 0, "steps": 1}
        frames = np.array([initial, initial])
        frames[1, 0, -1] = -2 * m.h
        result = verify(m, spec, [0, 1], frames, initial, replay=True)
        self.assertIn("CORNER_INVERSION", result["reasons"])
        self.assertIn("ENERGY", result["reasons"])
        self.assertIn("CPU_REPLAY", result["reasons"])
        for invalid in (np.nan, 0.5):
            frames[1, 0, 0, 0] = invalid
            with self.assertRaises(ValueError):
                verify(m, spec, [0, 1], frames, initial)


@unittest.skipUnless(
    os.getenv("FORKFEM_TEST_CUDA") == "1", "explicit CUDA test permission required"
)
class CudaParity(unittest.TestCase):
    def test_full_fields(self):
        # Public device checks exercise the normal leasing path.
        import tempfile
        from pathlib import Path
        from forkfem import Lab

        with tempfile.TemporaryDirectory() as tmp:
            lab = Lab(Path(tmp) / "evidence")
            for mode, n in itertools.product(("bend", "twist", "axial"), (15, 16)):
                model = Model(mode=mode, cells=(12, 3, 2))
                uid = lab.submit(model, backend="cuda", steps=n, stride=5)
                self.assertEqual(lab.work("cuda")["id"], uid)
                r = lab.review(uid, replay=True)
                self.assertEqual(r["device"]["backend"], "cuda")
                self.assertEqual(r["numerics"], "PASS")
                self.assertLess(r["max_cpu_replay_relative_l2"], 1e-9)

    def test_gpu_branch(self):
        import tempfile
        from forkfem import Lab

        with tempfile.TemporaryDirectory() as tmp:
            lab = Lab(tmp)
            root = lab.submit(backend="cuda", steps=33, stride=11)
            lab.work("cuda")
            child = lab.fork(root, steps=44, stride=11)
            ref = lab.submit(backend="cuda", steps=77, stride=11)
            lab.work("cuda")
            lab.work("cuda")
            self.assertEqual(lab._read(ref)[1][-5:].tobytes(), lab._read(child)[1].tobytes())
