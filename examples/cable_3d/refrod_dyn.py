# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dynamics of the clamped reference rod with generalized Maxwell bending and twisting (float64, CPU).

The rod is the chain of rigid segments of ``refrod`` (same strains, rest strains and gravity). Each
joint strain component c (bend, bend, twist) carries a relaxed stiffness and Maxwell branches b,

    M_c = C_inf,c e_c + sum_b C_b,c (e_c - eps_b,c),    d eps_b / dt = (e - eps_b) / tau_b,

with e = u - u0 and the joint energy divided by its dual length as in ``refrod``.

Time stepping is a discrete variational integrator: the discrete Lagrangian takes the kinetic energy
from the segment centre and body rotation increments and the potential at the midpoint configuration
(implicit midpoint; a trapezoidal potential is explicit and unstable at practical steps, since one
10 mm segment bends and twists at kHz). The discrete Euler-Lagrange equations, obtained by automatic
differentiation, are solved by Newton's method. The scheme adds no numerical damping. The
internal variables are held over a step and then updated exactly. A quasi-static phase (backward
Euler in the internal variables, inertia neglected) moves a point of the rod along a prescribed
path with a stiff spring, as a hand lifts and holds the cable; the dynamic phase starts from rest
at the end of that path.

This module does not import Newton.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

from .refrod import Rod, qconj, qexp, qlog, qmul, qrot

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class DynRod:
    rod: Rod

    @property
    def mass(self):
        return self.rod.rho * self.rod.h

    @property
    def inertia(self):
        """Body inertia of one segment about its centre: (transverse, transverse, axial)."""
        m, h, r = self.mass, self.rod.h, self.rod.radius
        it = m * (h * h / 12.0 + r * r / 4.0)
        return jnp.array([it, it, m * r * r / 2.0])

    # ---- energies (q are segment quaternions, (n, 4)) ----
    def elastic(self, q, q_clamp, u0, c_inf, c_br, eps):
        e = self.rod.strains(q, q_clamp) - u0
        w = 1.0 / (2.0 * self.rod.dual)[:, None]
        energy = jnp.sum(c_inf * e * e * w)
        if c_br.shape[0]:
            d = e[None] - eps
            energy = energy + jnp.sum(c_br[:, None, :] * d * d * w[None])
        return energy

    def gravity(self, q, g):
        nodes = self.rod.nodes(q)
        centres = 0.5 * (nodes[:-1] + nodes[1:])
        return g * self.mass * jnp.sum(centres[:, 1])

    def point(self, q, s):
        """Centreline point(s) at arc s from the clamp face (linear between nodes)."""
        nodes = self.rod.nodes(q)
        arc = jnp.arange(self.rod.n + 1) * self.rod.h
        s = jnp.atleast_1d(s)
        return jnp.stack([jnp.interp(s, arc, nodes[:, c]) for c in range(3)], -1)

    def potential(self, q, args):
        q_clamp, u0, c_inf, c_br, eps, g, ks, target, s_spring = args
        spring = 0.5 * ks * jnp.sum((self.point(q, s_spring)[0] - target) ** 2)
        return self.elastic(q, q_clamp, u0, c_inf, c_br, eps) + self.gravity(q, g) + spring

    def lagrangian(self, q0, q1, dt, args):
        n0, n1 = self.rod.nodes(q0), self.rod.nodes(q1)
        c0, c1 = 0.5 * (n0[:-1] + n0[1:]), 0.5 * (n1[:-1] + n1[1:])
        rel = qlog(qmul(qconj(q0), q1))  # body-frame rotation increment
        omega = rel / dt
        kinetic = 0.5 * self.mass * jnp.sum(((c1 - c0) / dt) ** 2) + 0.5 * jnp.sum(self.inertia * omega * omega)
        q_mid = qmul(q0, qexp(0.5 * rel))
        return dt * kinetic - dt * self.potential(q_mid, args)

    # ---- one variational step: find q_next from (q_prev, q_cur) ----
    def residual(self, phi, q_prev, q_cur, q_pred, dt, args):
        q_next = qmul(qexp(phi.reshape(-1, 3)), q_pred)

        def action(psi):
            qc = qmul(qexp(psi.reshape(-1, 3)), q_cur)
            return self.lagrangian(q_prev, qc, dt, args) + self.lagrangian(qc, q_next, dt, args)

        return jax.grad(action)(jnp.zeros(3 * self.rod.n))

    def residual_drag(self, phi, q_prev, q_cur, q_pred, dt, args, drag):
        """Residual with quadratic air drag on the segment centres (discrete Lagrange-d'Alembert).

        Force per segment -drag h |v_n| v_n, v_n the velocity normal to the segment (central
        difference over the step pair), drag = rho_air C_d d / 2 per unit length.
        """
        q_next = qmul(qexp(phi.reshape(-1, 3)), q_pred)
        n0, n2 = self.rod.nodes(q_prev), self.rod.nodes(q_next)
        v = (0.5 * (n2[:-1] + n2[1:]) - 0.5 * (n0[:-1] + n0[1:])) / (2.0 * dt)
        tangent = qrot(q_cur, jnp.array([0.0, 0.0, 1.0]))
        vn = v - jnp.sum(v * tangent, -1, keepdims=True) * tangent
        force = -drag * self.rod.h * jnp.sqrt(jnp.sum(vn * vn, -1, keepdims=True) + 1e-30) * vn

        def work(psi):
            nodes = self.rod.nodes(qmul(qexp(psi.reshape(-1, 3)), q_cur))
            return jnp.sum(force * 0.5 * (nodes[:-1] + nodes[1:]))

        z = jnp.zeros(3 * self.rod.n)
        return self.residual(phi, q_prev, q_cur, q_pred, dt, args) + dt * jax.grad(work)(z)


_JIT = {}


def _compiled(dyn):
    if dyn not in _JIT:
        res = jax.jit(dyn.residual)
        jac = jax.jit(jax.jacfwd(dyn.residual))
        pot = jax.jit(lambda phi, q, args: dyn.potential(qmul(qexp(phi.reshape(-1, 3)), q), args))
        pgrad = jax.jit(jax.grad(pot))
        phess = jax.jit(jax.hessian(pot))
        strains = jax.jit(lambda q, qc, u0: dyn.rod.strains(q, qc) - u0)
        point = jax.jit(dyn.point)
        _JIT[dyn] = (res, jac, pot, pgrad, phess, strains, point)
    return _JIT[dyn]


_JIT_DRAG = {}


def _compiled_drag(dyn):
    if dyn not in _JIT_DRAG:
        _JIT_DRAG[dyn] = (jax.jit(dyn.residual_drag), jax.jit(jax.jacfwd(dyn.residual_drag)))
    return _JIT_DRAG[dyn]


@dataclass
class Material:
    """Relaxed stiffness (3,) and branches: stiffness (B, 3), relaxation times (B,), yield curvatures (B,).

    A branch with finite tau relaxes viscously (Maxwell). A branch with a finite yield curvature has
    a friction slider (Jenkins element): its strain offset follows the joint strain whenever the
    branch strain exceeds the yield strain (yield curvature times the joint's dual length; bending
    by the norm of its two components, twisting by its magnitude), and otherwise holds. tau = inf
    gives a pure friction branch; yield = inf (default) a pure Maxwell branch.
    """

    c_inf: np.ndarray
    c_br: np.ndarray
    tau: np.ndarray
    yield_curvature: np.ndarray | None = None

    def __post_init__(self):
        self.c_inf = np.asarray(self.c_inf, float).reshape(3)
        self.c_br = np.asarray(self.c_br, float).reshape(-1, 3)
        self.tau = np.asarray(self.tau, float).reshape(-1)
        if self.yield_curvature is None:
            self.yield_curvature = np.full(len(self.tau), np.inf)
        self.yield_curvature = np.asarray(self.yield_curvature, float).reshape(-1)
        if (
            len(self.tau) != len(self.c_br)
            or len(self.yield_curvature) != len(self.tau)
            or (self.tau <= 0).any()
            or (self.yield_curvature <= 0).any()
            or (self.c_inf <= 0).any()
            or (self.c_br < 0).any()
        ):
            raise ValueError("invalid Maxwell/friction material")

    @property
    def has_friction(self):
        return bool(np.isfinite(self.yield_curvature).any())


class Simulator:
    """Quasi-static and dynamic stepping of one rod; state is (q, q_prev, eps)."""

    CHORD_LIMIT = 30

    def __init__(self, rod, q_clamp, u0, material, *, g=None, tol=1e-9, max_iter=100, drag=0.0):
        self.dyn = DynRod(rod)
        self.drag = float(drag)
        if not self.drag >= 0.0:
            raise ValueError("drag must be non-negative")
        self.rod, self.qc, self.u0 = rod, jnp.asarray(q_clamp), jnp.asarray(u0)
        self.mat = material
        self.g = rod.g if g is None else float(g)
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.fns = _compiled(self.dyn)
        self.scale = float(np.max(material.c_inf + material.c_br.sum(0))) / rod.h
        self._lu, self._lu_dt = None, None  # factored step Jacobian, reused while Newton converges fast
        self.jacobian_evaluations = 0

    def _args(self, c_br, eps, ks=0.0, target=None, s_spring=0.0):
        target = jnp.zeros(3) if target is None else jnp.asarray(target)
        return (
            self.qc,
            self.u0,
            jnp.asarray(self.mat.c_inf),
            jnp.asarray(c_br),
            jnp.asarray(eps),
            self.g,
            float(ks),
            target,
            jnp.asarray([float(s_spring)]),
        )

    def strain(self, q):
        return np.asarray(self.fns[5](q, self.qc, self.u0))

    def relaxed_state(self, q):
        """Internal variables of a fully relaxed configuration q (eps_b = e)."""
        return np.repeat(self.strain(q)[None], len(self.mat.tau), 0)

    def quasi_static(self, q, eps, h, ks, target, s_spring):
        """One backward-Euler quasi-static step of length h with the spring target; returns (q, eps)."""
        a = np.where(np.isfinite(self.mat.tau), self.mat.tau / (self.mat.tau + h), 1.0)
        c_br = self.mat.c_br * a[:, None]
        args = self._args(c_br, eps, ks, target, s_spring)
        pot, pgrad, phess = self.fns[2], self.fns[3], self.fns[4]
        z = jnp.zeros(3 * self.rod.n)
        floor = self.tol * max(self.scale, self.rod.rho * self.g * self.rod.length**2 + ks * self.rod.length**2)
        for _ in range(self.max_iter * 4):
            grad = np.asarray(pgrad(z, q, args))
            gnorm = np.linalg.norm(grad)
            if gnorm < floor:
                break
            hess = np.asarray(phess(z, q, args))
            e0 = float(pot(z, q, args))
            lam, moved = 0.0, False
            for _ in range(30):
                try:
                    step = -np.linalg.solve(hess + lam * self.scale * np.eye(len(grad)), grad)
                except np.linalg.LinAlgError:
                    step = None
                if step is not None and grad @ step < 0:
                    if -(grad @ step) < 1e3 * np.finfo(float).eps * max(abs(e0), 1e-300):
                        # the energy cannot resolve this decrease; accept if the gradient norm drops
                        trial = qmul(qexp(jnp.asarray(step).reshape(-1, 3)), q)
                        if np.linalg.norm(np.asarray(pgrad(z, trial, args))) < gnorm:
                            q, moved = trial, True
                            break
                    t = 1.0
                    while t > 1e-6 and float(pot(jnp.asarray(t * step), q, args)) > e0 + 1e-4 * t * grad @ step:
                        t *= 0.5
                    if t > 1e-6:
                        q, moved = qmul(qexp(jnp.asarray(t * step).reshape(-1, 3)), q), True
                        break
                lam = max(1e-6, 10.0 * lam)
            if not moved:
                raise RuntimeError(f"quasi-static step stalled: |grad| {gnorm:.3e} > {floor:.3e}")
        else:
            raise RuntimeError(f"quasi-static step did not converge: |grad| {gnorm:.3e} > {floor:.3e}")
        e = self.strain(q)
        eps = a[:, None, None] * eps + (1.0 - a)[:, None, None] * e[None]
        eps = self._yield(e, eps)
        return q, eps

    def dynamic(self, q_prev, q, eps, dt):
        """One variational step of length dt; returns (q_next, eps_next)."""
        args = self._args(self.mat.c_br, eps)
        if self.drag > 0.0:
            rd, jd = _compiled_drag(self.dyn)

            def res(*a):
                return rd(*a, self.drag)

            def jac(*a):
                return jd(*a, self.drag)
        else:
            res, jac = self.fns[0], self.fns[1]
        q_pred = qmul(qmul(q, qconj(q_prev)), q)  # constant angular velocity predictor
        q_pred = q_pred / jnp.linalg.norm(q_pred, axis=1, keepdims=True)
        phi = jnp.zeros(3 * self.rod.n)
        ref, previous, fresh, chord = None, None, False, 0
        if self._lu_dt != dt:
            self._lu = None
        for _ in range(self.max_iter):
            r = np.asarray(res(phi, q_prev, q, q_pred, dt, args))
            nr = np.linalg.norm(r)
            ref = nr if ref is None else ref
            if nr < self.tol * self.scale * dt:
                break
            # Newton with a reused Jacobian (chord iterations). The step Jacobian is dominated by the
            # mass term and changes little between steps; a chord iteration costs about 1 % of a
            # Jacobian (0.50 m, 5 mm: ~1 ms vs ~93 ms). The Jacobian is re-evaluated at the current
            # iterate when it is missing, when a chord iteration reduces the residual by less than 10 %,
            # or after CHORD_LIMIT chord iterations in one step. The convergence test is unchanged, so
            # the step solves the same equations to the same tolerance.
            stalled = previous is not None and nr > 0.9 * previous
            if self._lu is None or (not fresh and (stalled or chord >= self.CHORD_LIMIT)):
                self._lu = scipy.linalg.lu_factor(np.asarray(jac(phi, q_prev, q, q_pred, dt, args)))
                self._lu_dt, fresh, chord = dt, True, 0
                self.jacobian_evaluations += 1
            else:
                fresh, chord = False, chord + 1
            phi = phi - jnp.asarray(scipy.linalg.lu_solve(self._lu, r))
            previous = nr
        else:
            raise RuntimeError(f"variational step did not converge: |R| {nr:.3e} (start {ref:.3e})")
        q_next = qmul(qexp(phi.reshape(-1, 3)), q_pred)
        q_next = q_next / jnp.linalg.norm(q_next, axis=1, keepdims=True)
        decay = np.exp(-dt / self.mat.tau)
        e = self.strain(q_next)
        eps = decay[:, None, None] * eps + (1.0 - decay)[:, None, None] * e[None]
        eps = self._yield(e, eps)
        return q_next, eps

    def _yield(self, e, eps):
        """Friction sliders: limit each branch strain e - eps to its yield strain (return mapping)."""
        if not self.mat.has_friction:
            return eps
        limit = self.mat.yield_curvature[:, None] * np.asarray(self.rod.dual)[None, :]  # (B, n)
        d = e[None] - eps
        bend = np.linalg.norm(d[..., :2], axis=-1)
        scale_b = np.where(bend > limit, limit / np.maximum(bend, 1e-300), 1.0)
        twist = np.abs(d[..., 2])
        scale_t = np.where(twist > limit, limit / np.maximum(twist, 1e-300), 1.0)
        d = d * np.stack([scale_b, scale_b, scale_t], -1)
        return e[None] - d

    def points(self, q, s):
        return np.asarray(self.fns[6](q, jnp.asarray(s)))

    def energy(self, q_prev, q, eps, dt):
        """Kinetic (from the last increment) plus potential, for verification."""
        dyn = self.dyn
        n0, n1 = self.rod.nodes(q_prev), self.rod.nodes(q)
        c0, c1 = 0.5 * (n0[:-1] + n0[1:]), 0.5 * (n1[:-1] + n1[1:])
        omega = qlog(qmul(qconj(q_prev), q)) / dt
        kinetic = 0.5 * dyn.mass * jnp.sum(((c1 - c0) / dt) ** 2) + 0.5 * jnp.sum(dyn.inertia * omega * omega)
        return float(kinetic + dyn.potential(q, self._args(self.mat.c_br, eps)))


def modes(rod, q_eq, q_clamp, u0, c, count=4, g=None):
    """Small-oscillation frequencies (Hz) about the static equilibrium q_eq with elastic stiffness c."""
    dyn = DynRod(rod)
    g = rod.g if g is None else g
    args = (
        jnp.asarray(q_clamp),
        jnp.asarray(u0),
        jnp.asarray(c),
        jnp.zeros((0, 3)),
        jnp.zeros((0, rod.n, 3)),
        g,
        0.0,
        jnp.zeros(3),
        jnp.zeros(1),
    )
    z = jnp.zeros(3 * rod.n)
    K = np.asarray(jax.hessian(lambda p: dyn.potential(qmul(qexp(p.reshape(-1, 3)), q_eq), args))(z))
    K = 0.5 * (K + K.T)

    def centres(p):
        nodes = rod.nodes(qmul(qexp(p.reshape(-1, 3)), q_eq))
        return (0.5 * (nodes[:-1] + nodes[1:])).ravel()

    Jc = np.asarray(jax.jacfwd(centres)(z))
    M = dyn.mass * Jc.T @ Jc
    I_body = np.asarray(dyn.inertia)
    for i in range(rod.n):
        R = np.asarray(jnp.stack([qrot(q_eq[i], e) for e in jnp.eye(3)], -1))
        M[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += R @ np.diag(I_body) @ R.T
    w2 = np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real)
    if w2[0] <= 0:
        raise RuntimeError(f"not a stable equilibrium (lowest eigenvalue {w2[0]:.3e})")
    return np.sqrt(w2[:count]) / (2 * np.pi)
