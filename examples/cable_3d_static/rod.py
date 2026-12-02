# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static discrete Kirchhoff rod of a clamped cable under its own weight. NumPy only.

Conventions:
- A frame is a 3x3 matrix with columns (d1, d2, d3); d3 is the tangent toward the free tip.
- The rod is a chain of straight segments from the clamp to the tip. Segment 0 has zero length and
  carries the clamp frame. Node k (k = 1 ... n) joins segments k - 1 and k at point P[k]; its Darboux
  vector omega_k (material components, 1/m) acts over the Voronoi length ell_k = (l[k-1] + l[k]) / 2:
  F[k] = F[k-1] exp(omega_k ell_k). Node 1 is the clamp point.
- Inextensible, unshearable, linear elastic: K (omega_k - omega0_k) = m_k with K = diag(B, B, C), where
  m_k is the moment of the weight beyond node k, in the node frame F[k-1] exp(omega_k ell_k / 2).
- The weight of each segment acts at its midpoint. An unobserved length beyond the last point (the
  tip extension) is a point load on the extension of the last segment.

Without gravity every m_k vanishes and omega = omega0: the gravity-free shape is the rest shape,
integrated from the clamp.
"""

import numpy as np


class EquilibriumError(RuntimeError):
    """Newton's method did not reach static equilibrium."""


def skew(v):
    z = np.zeros(v.shape[:-1])
    return np.stack(
        [
            np.stack([z, -v[..., 2], v[..., 1]], -1),
            np.stack([v[..., 2], z, -v[..., 0]], -1),
            np.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def rotation(v):
    """Rotation matrices exp([v]x) of rotation vectors v (..., 3)."""
    theta = np.linalg.norm(v, axis=-1)[..., None, None]
    k = skew(v)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - theta**2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    return np.eye(3) + a * k + b * (k @ k)


class Rod:
    """One clamped rod with fixed geometry, rest curvature, stiffness and load.

    Args:
        origin: Clamp point [m], shape [3].
        clamp_frame: Frame of segment 0, shape [3, 3].
        lengths: Segment lengths [m], shape [n + 1]; ``lengths[0]`` is 0.
        rest: Rest Darboux vectors omega0 of nodes 1 ... n [1/m], shape [n, 3].
        compliance: (1/B, 1/B, 1/C) [1/(N m^2)], shape [3].
        weight: Weight per length, line density times the gravity vector [N/m], shape [3].
        tip_extension: Unobserved length beyond the last point [m].
    """

    def __init__(self, origin, clamp_frame, lengths, rest, compliance, weight, tip_extension):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.clamp_frame = np.asarray(clamp_frame, dtype=np.float64)
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.rest = np.asarray(rest, dtype=np.float64)
        self.compliance = np.asarray(compliance, dtype=np.float64)
        self.weight = np.asarray(weight, dtype=np.float64)
        self.tip_extension = float(tip_extension)
        self.n = len(self.lengths) - 1
        if self.lengths[0] != 0.0 or self.rest.shape != (self.n, 3) or (self.lengths[1:] <= 0).any():
            raise ValueError("invalid rod geometry")
        self.ell = 0.5 * (self.lengths[:-1] + self.lengths[1:])

    def shape(self, omega):
        """Frames, points and node frames for Darboux vectors omega [b, n, 3].

        Returns:
            Segment frames [b, n + 1, 3, 3], points [b, n + 2, 3] (P[0] = P[1] = clamp point,
            P[n + 1] = tip) and node frames [b, n, 3, 3].
        """
        b = omega.shape[0]
        step = rotation(omega * self.ell[None, :, None])
        half = rotation(0.5 * omega * self.ell[None, :, None])
        frames = np.empty((b, self.n + 1, 3, 3))
        frames[:, 0] = self.clamp_frame
        for k in range(self.n):
            frames[:, k + 1] = frames[:, k] @ step[:, k]
        nodes = frames[:, :-1] @ half
        offsets = np.cumsum(self.lengths[None, :, None] * frames[:, :, :, 2], axis=1)
        points = np.concatenate([np.broadcast_to(self.origin, (b, 1, 3)), self.origin + offsets], axis=1)
        return frames, points, nodes

    def moments(self, frames, points, load):
        """Moment of the weight beyond each node, world frame [N m], shape [b, n, 3]."""
        w = load * self.lengths[:, None] * self.weight[None]
        centres = 0.5 * (points[:, :-1] + points[:, 1:])
        first = np.cumsum(np.cross(centres, w[None])[:, ::-1], axis=1)[:, ::-1]
        force = np.cumsum(w[::-1], axis=0)[::-1]
        tip_w = load * self.tip_extension * self.weight
        if self.tip_extension > 0:
            tip_c = points[:, -1] + 0.5 * self.tip_extension * frames[:, -1, :, 2]
            first = first + np.cross(tip_c, tip_w)[:, None]
        force = force + tip_w
        k = np.arange(1, self.n + 1)
        return first[:, k] - np.cross(points[:, k], force[None, k])

    def residual(self, omega, load):
        """Equilibrium residual omega - omega0 - K^-1 m [1/m], shape [b, n, 3]."""
        frames, points, nodes = self.shape(omega)
        world = self.moments(frames, points, load)
        material = np.einsum("bkji,bkj->bki", nodes, world)
        return omega - self.rest[None] - material * self.compliance

    def _jacobian(self, omega, load, h=1e-7):
        size = omega.size
        rows = np.repeat(omega.reshape(1, size), size + 1, axis=0)
        rows[1:] += np.eye(size) * h
        f = self.residual(rows.reshape(size + 1, self.n, 3), load).reshape(size + 1, size)
        return f[0], (f[1:] - f[0]).T / h

    def _newton(self, omega, load, tolerance, max_iterations, jacobian=None, *, chord=False):
        """Newton's method from omega at a fixed load with a backtracking line search.

        The Jacobian is reused while the residual falls at least fourfold per step and recomputed
        otherwise; with ``chord`` the given ``jacobian`` is never recomputed (chord method).

        Returns:
            Darboux vectors [n, 3] and the last Jacobian used.
        """
        omega = omega.copy()
        f = self.residual(omega[None], load)[0].ravel()
        matrix, fresh = jacobian, False
        for _ in range(max_iterations):
            if not np.isfinite(f).all():
                break
            if np.abs(f).max() < tolerance:
                return omega, matrix
            if matrix is None:
                matrix, fresh = self._jacobian(omega, load)[1], True
            try:
                step = np.linalg.solve(matrix, -f).reshape(omega.shape)
            except np.linalg.LinAlgError:
                break
            norm, scale = np.linalg.norm(f), 1.0
            while scale > 1e-4:
                trial = omega + scale * step
                ft = self.residual(trial[None], load)[0].ravel()
                if np.isfinite(ft).all() and np.linalg.norm(ft) < norm:
                    break
                scale *= 0.5
            else:
                if chord or fresh:
                    break
                matrix = None  # retry from the same point with a fresh Jacobian
                continue
            omega, f = trial, ft
            if not chord and np.linalg.norm(f) > 0.25 * norm:
                matrix = None
            fresh = False
        raise EquilibriumError(f"no equilibrium at load {load:.4g} (|f| {np.abs(f).max():.3g} 1/m)")

    def jacobian(self, omega):
        """Finite-difference Jacobian of the full-load residual at omega, shape [3n, 3n]."""
        return self._jacobian(np.asarray(omega, dtype=np.float64), 1.0)[1]

    def equilibrium(self, *, tolerance, start=None, jacobian=None, max_iterations=40):
        """Darboux vectors [n, 3] of the static equilibrium under the full load.

        Without ``start`` the load is ramped from the rest shape (exact at zero load), with the
        increment halved where Newton's method fails; the result then depends only on the rod. With
        ``start`` Newton's method starts there at full load; a given ``jacobian`` is tried first as
        the chord-method matrix.
        """
        if start is not None:
            start = np.asarray(start, dtype=np.float64)
            if jacobian is not None:
                try:
                    return self._newton(start, 1.0, tolerance, max_iterations, jacobian, chord=True)[0]
                except EquilibriumError:
                    pass
            return self._newton(start, 1.0, tolerance, max_iterations)[0]
        omega, load, increment, matrix = self.rest.copy(), 0.0, 0.25, None
        while load < 1.0:
            target = min(1.0, load + increment)
            try:
                omega, matrix = self._newton(omega, target, tolerance, max_iterations, matrix)
                load = target
            except EquilibriumError:
                increment *= 0.5
                matrix = None
                if increment < 1.0 / 512:
                    raise
        return omega

    def points(self, omega):
        """Points [n + 2, 3] and node frames [n, 3, 3] for one set of Darboux vectors."""
        _, points, nodes = self.shape(np.asarray(omega)[None])
        return points[0], nodes[0]
