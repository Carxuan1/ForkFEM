"""NumPy reference operators for small-strain Hex8 calculations in SI.

Local corners follow model.CORNERS. Stress and engineering strain use
xx, yy, zz, xy, yz, zx, with doubled shear only in strain. Material axes
are columns in global coordinates. Forces use M a + f_int = f_ext + R.

For a public uniform Mesh, a direct check of mesh.force(u) is

    N, grad, det = quadrature(mesh.xyz[mesh.conn])
    eps = strain(u[mesh.conn], grad)
    sig = stress(eps, isotropic(mesh.model.young_pa, mesh.model.poisson))
    f = assemble(mesh.conn, internal_force(sig, grad, det), len(u))

Use subsets of cells for large meshes. The production uniform-grid path
avoids storing a separate gradient table for every element.
"""

from __future__ import annotations

import numpy as np

from .model import GAUSS, SIGNS, integer


def _array(value, tail):
    a = np.asarray(value, dtype=float)
    if a.shape[-len(tail):] != tail or not np.isfinite(a).all():
        raise ValueError(f"expected finite array ending in {tail}")
    return a


def shape(point):
    """Return N (..., 8) and natural derivatives (..., 8, 3) on [-1,1]^3."""
    p = _array(point, (3,))[..., None, :]
    factors = 1 + SIGNS * p
    deriv = SIGNS * factors[..., [1, 2, 0]] * factors[..., [2, 0, 1]] / 8
    return factors.prod(axis=-1) / 8, deriv


def _jacobians(cells, derivatives):
    # Subtract a common origin to reduce cancellation for translated cells.
    jac = np.einsum("...ai,qaj->...qij", cells - cells[..., :1, :], derivatives)
    det = np.linalg.det(jac)
    if not np.isfinite(det).all() or np.any(det <= 0):
        raise ValueError("nonpositive or nonfinite sampled Hex8 Jacobian")
    return jac, det


def _map(cells, points):
    values, natural = shape(points)
    jac, det = _jacobians(cells, natural)
    return values, natural @ np.linalg.inv(jac), det


def mapping(xyz, point):
    """Physical point, spatial dN/dX and det J for one cell and natural point."""
    cell = _array(xyz, (8, 3))
    p = _array(point, (3,))
    if cell.ndim != 2 or p.ndim != 1:
        raise ValueError("mapping expects one cell and one point")
    values, grad, det = _map(cell, p[None])
    return values[0] @ cell, grad[0], float(det[0])


def quadrature(xyz):
    """For (...,8,3) cells return N (8,8), gradients (...,8,8,3), dV (...,8).

    All eight weights for the tensor-product two-point Gauss rule are one.
    The first of the two length-eight gradient axes enumerates points.
    """
    return _map(_array(xyz, (8, 3)), GAUSS)


def _connectivity(conn, nodes):
    ids = np.asarray(conn)
    if (
        ids.ndim != 2 or not len(ids) or ids.shape[1] != 8
        or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= nodes
        or np.any(np.diff(np.sort(ids), axis=1) == 0)
    ):
        raise ValueError("expected eight distinct valid node indices per cell")
    return ids.astype(np.intp, copy=False)


def _mesh(xyz, conn):
    coords = _array(xyz, (3,))
    if coords.ndim != 2:
        raise ValueError("expected (nodes,3) coordinates")
    ids = _connectivity(conn, len(coords))
    return coords[ids], ids


def mesh_quality(xyz, conn):
    """Screen corners and Gauss points. Passing cannot certify the entire cell.

    Reject nonpositive sampled determinants. Report the minimum determinant
    (m^3), minimum determinant normalized by the product of column lengths,
    and largest 2-norm condition number of J across all samples.
    """
    cells, _ = _mesh(xyz, conn)
    _, natural = shape(np.vstack((SIGNS, GAUSS)))
    jac, det = _jacobians(cells, natural)
    # The ratio is at most one in exact arithmetic (Hadamard's inequality).
    scaled = np.minimum(1.0, det / np.linalg.norm(jac, axis=-2).prod(axis=-1))
    return {
        "min_det_j": float(det.min()),
        "min_scaled_jacobian": float(scaled.min()),
        "max_condition": float(np.linalg.cond(jac).max()),
    }


def lumped_mass(xyz, conn, density):
    """Row-summed nodal masses (nodes,1) in kg, with kg/m^3 scalar or per cell."""
    cells, ids = _mesh(xyz, conn)
    rho = np.broadcast_to(np.asarray(density, dtype=float), (len(cells),))
    if not np.isfinite(rho).all() or np.any(rho <= 0):
        raise ValueError("expected positive density")
    values, natural = shape(GAUSS)
    _, det = _jacobians(cells, natural)
    local = rho[:, None] * (det @ values)
    return np.bincount(ids.ravel(), local.ravel(), minlength=len(xyz))[:, None]


def material_frame(first, second):
    """Right-handed basis from the local x direction and a vector in the x-y plane."""
    directions = _array([first, second], (2, 3))
    if directions.ndim != 2:
        raise ValueError("expected two directions")
    lengths = np.linalg.norm(directions, axis=1)
    if (lengths == 0).any() or not np.isfinite(lengths).all():
        raise ValueError("invalid direction length")
    x, other = directions / lengths[:, None]
    z = np.cross(x, other)
    if np.linalg.norm(z) < 1e-12:
        raise ValueError("nearly parallel directions")
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def _rotation(basis, to_local):
    r = _array(basis, (3, 3))
    if (
        r.ndim != 2 or np.linalg.det(r) <= 0
        or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-10)
    ):
        raise ValueError("expected one right-handed orthonormal basis")
    return r.T if to_local else r


def rotate_vector(v, basis, *, to_local=False):
    """Map vectors (...,3) to global components or, with to_local, back."""
    return _array(v, (3,)) @ _rotation(basis, to_local).T


def rotate_tensor(t, basis, *, to_local=False):
    """Map second-order tensors (...,3,3) by R T R^T or its inverse."""
    r = _rotation(basis, to_local)
    return r @ _array(t, (3, 3)) @ r.T


_I, _J = [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]


def _tensor(values, shear_factor):
    components = values.copy()
    components[..., 3:] *= shear_factor
    t = np.empty((*values.shape[:-1], 3, 3))
    t[..., _I, _J] = t[..., _J, _I] = components
    return t


def _engineering(t):
    eps = t[..., _I, _J]
    eps[..., 3:] *= 2
    return eps


def strain(u, grad):
    """Engineering strains from nodal displacements (...,8,3) and Gauss gradients."""
    g = _array(grad, (8, 3))
    u = _array(u, (8, 3))
    du = u.swapaxes(-2, -1)
    h = du @ g if g.ndim == 2 else du[..., None, :, :] @ g
    return _engineering(0.5 * (h + h.swapaxes(-2, -1)))


def isotropic(young, nu):
    """3D Hooke stiffness (Pa) with engineering shear components."""
    if not np.isfinite(young) or young <= 0 or not -1 < nu < 0.5:
        raise ValueError("expected E > 0 and -1 < nu < 0.5")
    mu = young / (2 * (1 + nu))
    d = np.diag([2 * mu] * 3 + [mu] * 3)
    d[:3, :3] += 2 * mu * nu / (1 - 2 * nu)
    return d


def stress(eps, stiffness, basis=None):
    """Global stresses (Pa) for one symmetric positive-definite 6x6 elastic matrix.

    Supply the matrix in material coordinates when passing a material basis.
    """
    e = _array(eps, (6,))
    d = _array(stiffness, (6, 6))
    if d.ndim != 2 or not np.allclose(d, d.T, rtol=1e-12, atol=0):
        raise ValueError("expected a symmetric 6x6 stiffness")
    try:
        np.linalg.cholesky(d)
    except np.linalg.LinAlgError as exc:
        raise ValueError("expected positive-definite stiffness") from exc
    if basis is None:
        return e @ d.T
    local = _engineering(rotate_tensor(_tensor(e, 0.5), basis, to_local=True))
    return rotate_tensor(_tensor(local @ d.T, 1), basis)[..., _I, _J]


def internal_force(sigma, grad, detJ):
    """Full Gauss integral of B^T sigma in N, returning (...,8,3)."""
    s = _tensor(_array(sigma, (8, 6)), 1)
    g = _array(grad, (8, 8, 3))
    dv = _array(detJ, (8,))
    if (dv <= 0).any():
        raise ValueError("expected positive integration volumes")
    return np.einsum("...qij,...qaj,...q->...ai", s, g, dv)


def assemble(conn, local, nodes):
    """Sum element vectors (cells,8,3) into a (nodes,3) nodal field."""
    ids = _connectivity(conn, integer(nodes, 1, np.iinfo(np.intp).max, "nodes"))
    f = _array(local, ids.shape + (3,))
    if f.ndim != 3:
        raise ValueError("expected one vector per element node")
    out = np.zeros((nodes, 3))
    np.add.at(out, ids, f)
    return out


def reactions(internal, external, fixed):
    """Support force on the body for stationary constraints, zero on free DOFs."""
    fi, fe = _array(internal, (3,)), _array(external, (3,))
    mask = np.asarray(fixed)
    if (
        fi.ndim != 2 or fi.shape != fe.shape or mask.dtype.kind != "b"
        or mask.shape not in (fi.shape, fi.shape[:1])
    ):
        raise ValueError("expected two (nodes,3) fields and a boolean node or DOF mask")
    return np.where(mask[:, None] if mask.ndim == 1 else mask, fi - fe, 0.0)


def _mass_velocity(mass, v):
    velocity = _array(v, (3,))
    m = np.asarray(mass, dtype=float)
    if (
        velocity.ndim != 2 or m.shape not in ((len(v),), (len(v), 1))
        or not np.isfinite(m).all() or (m < 0).any()
    ):
        raise ValueError("expected one nonnegative mass per node")
    return m.reshape(-1, 1), velocity


def momentum(mass, v):
    """Total linear momentum in kg m/s for nodal velocities in m/s."""
    m, velocity = _mass_velocity(mass, v)
    return np.sum(m * velocity, axis=0)


def kinetic_energy(mass, v):
    """Total kinetic energy (J). Use centered velocity for same-time comparisons."""
    m, velocity = _mass_velocity(mass, v)
    return float(0.5 * np.sum(m * velocity**2))


def strain_energy(eps, sigma, detJ):
    """Total quadratic elastic energy (J) integrated over all supplied cells."""
    e, s = _array(eps, (8, 6)), _array(sigma, (8, 6))
    dv = _array(detJ, (8,))
    if e.shape != s.shape or (dv <= 0).any():
        raise ValueError("expected matching Gauss fields and positive volumes")
    return float(0.5 * np.sum(np.sum(e * s, axis=-1) * dv))
