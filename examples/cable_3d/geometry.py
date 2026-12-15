# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rod geometry for a clamped cable with a 3D rest-curvature field. NumPy only.

Conventions:
- Local +Z of every segment frame is the material tangent (SolverVBD rod convention).
- The clamp frame has +Z along the clamp tangent and +Y as close to world +Y as possible, then
  rotated by the model roll angle about +Z.
- Rest strain of joint i (parent i-1, child i; parent 0 is the clamp) is the rotation vector
  u_i = k(sigma_i) * l_i in the parent frame, with l_0 = h/2 and l_i = h otherwise, and sigma_i the arc
  distance from the free tip to the centre of the joint's dual cell. Rest twist is zero.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

# Rest-curvature knots, metres from the free tip. Curvature is constant between the tip and the first
# knot: only the last tracked band sees that span, and a separate tip knot was not identifiable.
KNOTS = (0.1, 0.2, 0.3, 0.4, 0.5)
CLAMP_TANGENT = (-1.0, 0.0, 0.0)  # mocap frame: horizontal clamp, free span toward -X


def knot_names(prefix, knots=KNOTS):
    """Parameter names of a curvature component at the knots, by position in mm (k1_100 at 0.1 m)."""
    return [f"{prefix}_{int(round(k * 1000)):03d}" for k in knots]


def clamp_rotation(tangent, roll_deg, up=(0.0, 1.0, 0.0)):
    t = np.asarray(tangent, float)
    t = t / np.linalg.norm(t)
    y = np.asarray(up, float) - (np.asarray(up, float) @ t) * t
    if np.linalg.norm(y) < 1e-6:
        raise ValueError(f"up direction {up} is parallel to the clamp tangent {tangent}")
    y /= np.linalg.norm(y)
    frame = Rotation.from_matrix(np.column_stack([np.cross(y, t), y, t]))
    return frame * Rotation.from_rotvec(np.deg2rad(roll_deg) * np.array([0.0, 0.0, 1.0]))


CLAMP_TILT_KEYS = ("clamp_yaw_deg", "clamp_pitch_deg")


def clamp_frame(settings, p):
    """Clamp frame of one take: nominal tangent, roll, then the clamp tilt in the mocap frame.

    The roll is the nominal setting plus that take's correction, about the clamp axis. The tilt
    rotates the whole clamp rigidly: pitch about the horizontal normal +Z, then yaw about the
    vertical +Y. Runs recorded before the tilt was a parameter have no tilt keys and are rejected.
    """
    missing = [k for k in CLAMP_TILT_KEYS if k not in p]
    if missing:
        raise KeyError(f"parameters lack the clamp tilt {missing}; runs before the tilt need their own commit")
    roll = -(float(settings["roll_deg"]) + float(p[f"roll_{settings['roll_key']}"])) + float(p["roll_reference_deg"])
    tilt = Rotation.from_rotvec(
        np.deg2rad(float(p["clamp_yaw_deg"])) * np.array([0.0, 1.0, 0.0])
    ) * Rotation.from_rotvec(np.deg2rad(float(p["clamp_pitch_deg"])) * np.array([0.0, 0.0, 1.0]))
    return tilt * clamp_rotation(CLAMP_TANGENT, roll)


def rest_strains(length, n, knots, k1, k2):
    """Rest rotation vectors (n, 3) of the n joints for a curvature field on knots (m from the tip).

    The field is piecewise linear between knots and constant beyond the first and last knot.

    Joint i turns the frame across its dual cell: [0, h/2] for the clamp joint, [(i - 1/2) h, (i + 1/2) h]
    otherwise. The curvature is sampled at the centre of that cell (h/4 and i h from the clamp face),
    which keeps the discrete rest shape second-order accurate for a varying curvature field.
    """
    h = length / n
    s_joint = np.arange(n) * h
    s_joint[0] = h / 4
    sigma = length - s_joint
    k = np.zeros((n, 3))
    k[:, 0] = np.interp(sigma, knots, k1)
    k[:, 1] = np.interp(sigma, knots, k2)
    dual = np.full(n, h)
    dual[0] = h / 2
    return k * dual[:, None]


def chain(clamp, strains, h):
    """Segment rotations and the n+1 centreline nodes, clamp face at the origin."""
    rots, current = [], clamp
    for u in strains:
        current = current * Rotation.from_rotvec(u)
        rots.append(current)
    rots = Rotation.concatenate(rots)
    tangents = rots.apply([0.0, 0.0, 1.0])
    nodes = np.vstack([np.zeros(3), np.cumsum(tangents * h, axis=0)])
    return rots, nodes


def equal_chords(points, n, start_tangent=None, dense=4000):
    """n+1 points with equal chords on a cubic spline through `points`. Returns (points, length)."""
    p = np.asarray(points, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    bc = "not-a-knot" if start_tangent is None else ((1, np.asarray(start_tangent, float)), (2, np.zeros(3)))
    d = CubicSpline(s, p, axis=0, bc_type=bc)(np.linspace(0.0, s[-1], dense))
    sd = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]

    def at(u):
        return np.column_stack([np.interp(u, sd, d[:, c]) for c in range(3)])

    target = np.linspace(0.0, sd[-1], n + 1)
    out = at(target)
    for _ in range(50):
        chord = np.linalg.norm(np.diff(out, axis=0), axis=1)
        if np.ptp(chord) < 1e-9 * chord.mean():
            return out, float(chord.sum())
        target = target + np.r_[0.0, np.cumsum(np.full(n, chord.mean()))] - np.r_[0.0, np.cumsum(chord)]
        out = at(target)
    raise RuntimeError(f"equal-chord resampling did not converge (spread {np.ptp(chord):.2e} m)")


def transport(nodes, clamp):
    """Parallel-transported segment rotations along a polyline, starting from the clamp frame."""
    rots, current = [], clamp
    prev = clamp.apply([0.0, 0.0, 1.0])
    for edge in np.diff(nodes, axis=0):
        t = edge / np.linalg.norm(edge)
        axis = np.cross(prev, t)
        angle = np.arctan2(np.linalg.norm(axis), prev @ t)
        step = (
            Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle)
            if np.linalg.norm(axis) > 1e-12
            else Rotation.identity()
        )
        current = step * current
        rots.append(current)
        prev = t
    return Rotation.concatenate(rots)


def initial_curve(bands, d0, length, n, clamp):
    """Initial pose guess from measured band points (m, relative to the first band).

    The clamp face is at the origin; the first band lies d0 along the clamp tangent; the span beyond
    the last band continues straight. Equilibrium is solved from this guess; it does not enter the
    rest shape or the result except through the choice of equilibrium branch.
    """
    t0 = clamp.apply([0.0, 0.0, 1.0])
    pts = np.asarray(bands, float) - np.asarray(bands, float)[0] + d0 * t0
    pts = np.vstack([np.zeros(3), pts]) if d0 > 1e-6 else pts
    span = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))][-1]
    if span < length:
        tail = pts[-1] - pts[-2]
        pts = np.vstack([pts, pts[-1] + tail / np.linalg.norm(tail) * (length - span)])
    nodes, _ = equal_chords(pts, n, start_tangent=t0)
    nodes = nodes * (length / np.sum(np.linalg.norm(np.diff(nodes, axis=0), axis=1)))
    return nodes, transport(nodes, clamp)
