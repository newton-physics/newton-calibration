# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Lift, hold and release of one EXP-01 take on the dynamic reference rod.

The S2 statics define the rod (rest curvature, clamp frame with tilt and the take's roll, clamp
distance). Before the lift the rod is the relaxed equilibrium with every Maxwell branch relaxed. A
stiff spring then moves the arc of one band (the farthest band visible through the hold; the hand
often hides the outer bands) along the measured path of that band
(quasi-static, backward Euler in the internal variables) until the release, where the spring is
removed and the dynamic phase starts from rest. Band slots are compared relative to the first band,
as in S2; the measured frame of reference is aligned by the first band of the pre-lift shape.
"""

import jax.numpy as jnp
import numpy as np

from .geometry import KNOTS, chain, clamp_frame, knot_names, rest_strains
from .refrod import Rod, from_scipy, solve_static
from .refrod_dyn import Material, Simulator

SPRING = 50.0  # N/m: the hand; stiff against the weight of the free span (about 0.15 N)


def slot_arcs(pre_mm, pre_slots):
    """Arc of every band slot along the pre-lift chain from its first band (m); occluded slots midway."""
    pre = np.asarray(pre_mm, float) / 1000.0
    arcs = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pre, axis=0), axis=1))]
    return np.interp(np.arange(int(pre_slots[-1]) + 1), pre_slots, arcs)


class ReleaseModel:
    def __init__(self, settings, params, material, *, segment=0.01, tol=1e-9, drag=0.0):
        length = float(settings["free_length_m"])
        n = max(8, int(round(length / segment)))
        self.rod = Rod(n, length, float(params["linear_density"]), float(params["radius"]), float(params["gravity"]))
        clamp = clamp_frame(settings, params)
        self.u0 = rest_strains(
            length, n, KNOTS, [params[k] for k in knot_names("k1")], [params[k] for k in knot_names("k2")]
        )
        self.qc = jnp.asarray(from_scipy(clamp)[0])
        rots, _ = chain(clamp, self.u0, self.rod.h)
        c = material.c_inf
        self.q_eq = solve_static(
            self.rod, jnp.asarray(from_scipy(rots)), self.qc, jnp.asarray(self.u0), c[0], c[2], steps=12, tol=tol
        )
        self.sim = Simulator(self.rod, self.qc, self.u0, material, tol=tol, drag=drag)
        self.d0 = float(params[f"d0_{settings['length_key']}"])

    def run(self, slots_arc, path_t, path_mm, origin_mm, release_t, times, *, spring_slot=None, dt=5e-4, qs_step=0.05):
        """Band slot positions (len(times), slots, 3) in the measured frame (mm) at times after release.

        path_t/path_mm: measured position of the spring slot (default the last slot) from the lift to
        the release (mocap frame, mm, NaN-free); origin_mm aligns the model frame to the mocap frame.
        """
        sim = self.sim
        s_bands = self.d0 + np.asarray(slots_arc)
        if s_bands[-1] > self.rod.length + 1e-9:
            raise ValueError("band slots beyond the free length")
        k_spring = len(s_bands) - 1 if spring_slot is None else int(spring_slot)
        s_spring = float(s_bands[k_spring]) if path_t is not None else 0.0
        if path_t is not None and np.isnan(np.asarray(path_mm)).any():
            raise ValueError("the spring path has gaps")
        q, eps = self.q_eq, sim.relaxed_state(self.q_eq)
        held = None
        if path_t is not None:
            grid = np.arange(path_t[0], release_t + 1e-9, qs_step)
            grid[-1] = release_t
            target = np.column_stack([np.interp(grid, path_t, path_mm[:, c]) for c in range(3)]) / 1000.0
            target -= np.asarray(origin_mm) / 1000.0
            prev = grid[0]
            for t, x in zip(grid, target, strict=True):
                q, eps = sim.quasi_static(q, eps, max(t - prev, 1e-3), SPRING, x, s_spring)
                prev = t
            held = sim.points(q, s_bands) * 1000.0 + origin_mm
        out = np.empty((len(times), len(s_bands), 3))
        q_prev, t, k = q, 0.0, 0
        for i, ti in enumerate(times):
            while t < ti - 1e-12:
                q_next, eps = sim.dynamic(q_prev, q, eps, dt)
                q_prev, q = q, q_next
                t += dt
                k += 1
            out[i] = sim.points(q, s_bands) * 1000.0 + origin_mm
        return out, held

    def origin(self, pre_first_mm):
        """Mocap position of the model origin: measured first band minus the model first band."""
        return np.asarray(pre_first_mm, float) - self.sim.points(self.q_eq, [self.d0])[0] * 1000.0


def material_from(params, branches):
    """Relaxed stiffness from S2 and branches [(bending stiffness, tau)], twist scaled by GJ/EI."""
    EI, ratio = float(params["bending_rigidity"]), float(params["twist_ratio"])
    c_inf = np.array([EI, EI, EI * ratio])
    c_br = np.array([[cb, cb, cb * ratio] for cb, _ in branches]).reshape(-1, 3)
    return Material(c_inf, c_br, np.array([tau for _, tau in branches]))
