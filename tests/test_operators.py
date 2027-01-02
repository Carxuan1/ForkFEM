"""CPU checks for general Hex8 geometry, material frames and force balance."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from forkfem import operators as op
from forkfem.model import CORNERS, GAUSS, SIGNS, Mesh, Model, gradients


def wedge():
    # Unit square base with vertical height 1+x. Volume = 3/2 m^3.
    cell = CORNERS.astype(float)
    cell[:, 2] *= 1 + cell[:, 0]
    return cell


class Geometry(unittest.TestCase):
    def test_shapes_mapping_and_linear_patch(self):
        cell = wedge()
        assert_allclose(op.shape(SIGNS)[0], np.eye(8))
        p = np.array([-0.4, 0.5, 0.6])
        n, deriv = op.shape(p)
        assert_allclose(n.sum(), 1.0)
        assert_allclose(deriv.sum(axis=0), 0, atol=1e-15)
        x, grad, det = op.mapping(cell, p)
        assert_allclose(x, [0.3, 0.75, 0.8 * 1.3])
        assert_allclose(det, 1.3 / 8)
        assert_allclose(cell.T @ grad, np.eye(3), atol=1e-15)
        h = np.arange(9).reshape(3, 3)
        assert_allclose(op.strain(cell @ h, grad), [0, 4, 8, 4, 12, 8], atol=1e-14)
        _, g, dv = op.quadrature(cell)
        self.assertAlmostEqual(dv.sum(), 1.5)
        assert_allclose(op.strain(np.cross(cell, [1, 2, 3]), g), 0, atol=2e-15)

    def test_mass_and_quality(self):
        conn = [np.arange(8)]
        m = op.lumped_mass(wedge(), conn, 1.0)
        # Integral of (1+x) times the linear x factor in N, times 1/4 for y,z.
        assert_allclose(m[:, 0], [1 / 6] * 4 + [5 / 24] * 4)
        q = op.mesh_quality(CORNERS * [1, 2, 3], conn)
        self.assertAlmostEqual(q["min_det_j"], 6 / 8)
        self.assertAlmostEqual(q["min_scaled_jacobian"], 1)
        self.assertAlmostEqual(q["max_condition"], 3)

    def test_corner_inversion_missed_by_gauss_rule(self):
        bad = CORNERS.astype(float)
        bad[-1, 2] = -0.2
        self.assertGreater(op.quadrature(bad)[2].min(), 0)
        with self.assertRaises(ValueError):
            op.mesh_quality(bad, [np.arange(8)])
        with self.assertRaises(ValueError):
            op.quadrature(CORNERS[:, ::-1])
        with self.assertRaises(ValueError):
            op.quadrature(CORNERS * [1, 0, 1])
        for index in (-1, 1, 8, 0.5):
            with self.subTest(index=index), self.assertRaises(ValueError):
                op.mesh_quality(CORNERS, [[index, *range(1, 8)]])
        with self.assertRaises(ValueError):
            op.lumped_mass(CORNERS, [np.arange(8)], -1.0)


class Elasticity(unittest.TestCase):
    def test_material_axes_and_engineering_shear(self):
        basis = op.material_frame([2, 2, 0], [0, 1, 0])
        assert_allclose(op.rotate_vector([1, 0, 0], basis), np.sqrt(0.5) * np.array([1, 1, 0]))
        assert_allclose(op.rotate_vector([1, 1, 0], basis, to_local=True), [np.sqrt(2), 0, 0])
        matrix = np.diag([10, 20, 30, 4, 5, 6])
        # At 45 degrees the local strain is [1/2, 1/2, 0, -1, 0, 0].
        sig = op.stress([1, 0, 0, 0, 0, 0], matrix, basis)
        assert_allclose(sig, [11.5, 3.5, 0, -2.5, 0, 0])
        random_basis = op.material_frame([1, 2, 3], [4, 1, 2])
        e = np.arange(1.0, 7.0)
        d = op.isotropic(5, 0.25)  # lambda = mu = 2
        assert_allclose(op.stress(e, d, random_basis), [16, 20, 24, 8, 10, 12])

    def test_invalid_materials(self):
        for second in ([0, 0, 0], [-2, 0, 0]):
            with self.assertRaises(ValueError):
                op.material_frame([1, 0, 0], second)
        with self.assertRaises(ValueError):
            op.rotate_tensor(np.eye(3), np.diag([1, 1, -1]))
        for d in (np.zeros((6, 6)), np.eye(6) + np.eye(6, k=1)):
            with self.assertRaises(ValueError):
                op.stress(np.ones(6), d)
        with self.assertRaises(ValueError):
            op.isotropic(1, 0.5)

    def test_distorted_virtual_work(self):
        cell = wedge()
        _, g, dv = op.quadrature(cell)
        rng = np.random.default_rng(7)
        u, v = rng.normal(size=(2, 8, 3))
        d = op.isotropic(9.0, 0.3)

        def energy(q):
            eps = op.strain(q, g)
            return op.strain_energy(eps, op.stress(eps, d), dv)

        f = op.internal_force(op.stress(op.strain(u, g), d), g, dv)
        # Central difference is exact for the quadratic form in exact arithmetic.
        assert_allclose(np.sum(v * f), (energy(u + v) - energy(u - v)) / 2, rtol=1e-13)
        assert_allclose(f.sum(axis=0), 0, atol=1e-13)
        assert_allclose(np.cross(cell, f).sum(axis=0), 0, atol=1e-13)

    def test_uniform_mesh_against_existing_operators(self):
        m = Mesh(Model(cells=(3, 2, 2)))
        u = np.random.default_rng(42).normal(size=m.xyz.shape) * 1e-5
        _, grad, dv = op.quadrature(m.xyz[m.conn])
        assert_allclose(grad[0], [gradients(m.h, p) for p in GAUSS], atol=1e-13)
        eps = op.strain(u[m.conn], grad)
        sig = op.stress(eps, op.isotropic(m.model.young_pa, m.model.poisson))
        f = op.assemble(m.conn, op.internal_force(sig, grad, dv), m.model.nodes)
        assert_allclose(f, m.force(u), rtol=1e-12, atol=1e-9)
        self.assertAlmostEqual(op.strain_energy(eps, sig, dv), 0.5 * np.sum(u * m.force(u)))
        rho = np.full(len(m.conn), m.model.density_kg_m3)
        assert_allclose(op.lumped_mass(m.xyz, m.conn, rho), m.mass)

    def test_reactions_momentum_and_energy(self):
        fi = np.array([[2, -1, 0], [-2, 1, 0]])
        fe = np.array([[1, 0, 0], [0, 0, 0]])
        r = op.reactions(fi, fe, [True, False])
        assert_allclose(r, [[1, -1, 0], [0, 0, 0]])
        mask = np.array([[True, False, False], [False, False, False]])
        assert_allclose(op.reactions(fi, fe, mask), [[1, 0, 0], [0, 0, 0]])
        mass = np.array([[1], [2]])
        v = (fe + r - fi) / mass  # unit time from rest under constant forces
        assert_allclose(op.momentum(mass, v), (fe + r).sum(axis=0))
        self.assertAlmostEqual(op.kinetic_energy(mass.ravel(), v), 1.25)
        with self.assertRaises(ValueError):
            op.momentum([-1, 0], v)
        with self.assertRaises(ValueError):
            op.reactions(fi, fe, [1, 0])
