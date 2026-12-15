# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Clamped inextensible Kirchhoff rod as a chain of rigid segments; float64 JAX on CPU.

Generalized coordinates are world-frame rotation-vector perturbations of each segment frame,
q_i = exp(phi_i) q_i_ref, with local +Z the material tangent (as for SolverVBD rods). Joint i couples
segment i-1 (or the clamp) and segment i. Its strain is u_i = log(q_{i-1}^-1 q_i) in the parent frame
and its energy (u - u0)^T C (u - u0) / (2 l_i), with C = diag(EI, EI, GJ), l_0 = h/2 and l_i = h.
Gravity acts along -Y on segment centres. Static equilibrium is found by Newton's method on the exact
energy Hessian with gravity continuation and a backtracking line search. Near convergence the energy
decrease of a Newton step falls below the round-off of the energy itself; there a full step is
accepted if it lowers the gradient norm instead.

This module does not import Newton; it is an independent forward model and benchmark.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

_EPS = 1e-10
_ROUND_OFF = 1e3 * np.finfo(np.float64).eps  # relative round-off of the summed energy


def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def qconj(q):
    return q * jnp.array([1.0, -1.0, -1.0, -1.0])


def qexp(phi):
    """Rotation vector -> unit quaternion (w, x, y, z), smooth at zero."""
    s = jnp.sum(phi * phi, -1)
    big = s > _EPS
    n = jnp.sqrt(jnp.where(big, s, 1.0))
    c = jnp.where(big, jnp.cos(n / 2), 1 - s / 8 + s * s / 384)
    k = jnp.where(big, jnp.sin(n / 2) / n, 0.5 - s / 48 + s * s / 3840)
    return jnp.concatenate([c[..., None], k[..., None] * phi], -1)


def qlog(q):
    """Unit quaternion -> shortest rotation vector, smooth at the identity."""
    q = jnp.where(q[..., :1] < 0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    s = jnp.sum(v * v, -1)
    big = s > _EPS
    n = jnp.sqrt(jnp.where(big, s, 1.0))
    f = jnp.where(big, jnp.arctan2(n, w) / n, (1 / w) * (1 - s / (3 * w * w)))
    return 2 * f[..., None] * v


def qrot(q, v):
    qv = jnp.concatenate([jnp.zeros((*v.shape[:-1], 1)), v], -1)
    return qmul(qmul(q, qv), qconj(q))[..., 1:]


def from_scipy(rotation):
    """scipy Rotation (x, y, z, w) -> quaternion array (w, x, y, z)."""
    q = np.atleast_2d(rotation.as_quat())
    return np.concatenate([q[:, 3:], q[:, :3]], 1)


@dataclass(frozen=True)
class Rod:
    n: int
    length: float
    rho: float
    radius: float
    g: float = 9.81

    @property
    def h(self):
        return self.length / self.n

    @property
    def dual(self):
        d = np.full(self.n, self.h)
        d[0] = self.h / 2
        return jnp.asarray(d)

    def frames(self, phi, q_ref):
        return qmul(qexp(phi.reshape(-1, 3)), q_ref)

    def strains(self, q, q_clamp):
        parent = jnp.concatenate([q_clamp[None], q[:-1]], 0)
        return qlog(qmul(qconj(parent), q))

    def nodes(self, q):
        """n+1 centreline nodes, clamp face at the origin."""
        t = qrot(q, jnp.array([0.0, 0.0, 1.0])) * self.h
        return jnp.concatenate([jnp.zeros((1, 3)), jnp.cumsum(t, 0)], 0)

    def energy(self, phi, q_ref, q_clamp, u0, stiffness, g):
        q = self.frames(phi, q_ref)
        du = self.strains(q, q_clamp) - u0
        elastic = jnp.sum(jnp.sum(stiffness * du * du, -1) / (2 * self.dual))
        nodes = self.nodes(q)
        centres = (nodes[:-1] + nodes[1:]) / 2
        return elastic + g * self.rho * self.h * jnp.sum(centres[:, 1])


_COMPILED = {}


def _compiled(rod):
    if rod not in _COMPILED:
        _COMPILED[rod] = (
            jax.jit(rod.energy),
            jax.jit(jax.grad(rod.energy)),
            jax.jit(jax.hessian(rod.energy)),
        )
    return _COMPILED[rod]


def solve_static(rod, q_start, q_clamp, u0, EI, GJ, *, steps=8, tol=1e-9, max_iter=200):
    """Static equilibrium frames (n, 4). Raises RuntimeError if Newton's method cannot converge.

    Converged when the generalized-torque norm is below tol times the larger of max(EI, GJ)/h and
    rho g L^2. Gravity is ramped over `steps` stages.
    """
    E, G, H = _compiled(rod)
    stiffness = jnp.array([EI, EI, GJ])
    q = jnp.asarray(q_start)
    scale = max(EI, GJ) / rod.h
    floor = tol * max(scale, rod.rho * rod.g * rod.length**2)
    z = jnp.zeros(3 * rod.n)
    for k in range(1, steps + 1):
        gk = rod.g * k / steps
        for _ in range(max_iter):
            args = (q, q_clamp, u0, stiffness, gk)
            grad = np.asarray(G(z, *args))
            if np.linalg.norm(grad) < floor:
                break
            hess = np.asarray(H(z, *args))
            e0 = float(E(z, *args))
            lam, moved = 0.0, False
            for _ in range(30):
                try:
                    step = -np.linalg.solve(hess + lam * scale * np.eye(len(grad)), grad)
                except np.linalg.LinAlgError:
                    step = None
                if step is not None and grad @ step < 0:
                    if -(grad @ step) < _ROUND_OFF * max(abs(e0), 1e-300):
                        # the energy cannot resolve this step's decrease; use the gradient norm instead
                        trial = rod.frames(jnp.asarray(step), q)
                        if np.linalg.norm(np.asarray(G(z, trial, *args[1:]))) < np.linalg.norm(grad):
                            q, moved = trial, True
                            break
                    a = 1.0
                    while a > 1e-6 and float(E(jnp.asarray(a * step), *args)) > e0 + 1e-4 * a * grad @ step:
                        a /= 2
                    if a > 1e-6:
                        q = rod.frames(jnp.asarray(a * step), q)
                        moved = True
                        break
                lam = max(1e-6, 10 * lam)
            if not moved:
                raise RuntimeError(
                    f"static solve stalled at gravity stage {k}: |grad| {np.linalg.norm(grad):.3e} > {floor:.3e}"
                )
        else:
            raise RuntimeError(f"static solve did not converge at gravity stage {k}: |grad| {np.linalg.norm(grad):.3e}")
    return q
