# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The identified parameters: layout, ranges, normalization, and their physical values.

Each config is a vector theta of 326 normalized values in [-1, 1]:

======================  =======  ===================================================================
block                   size     physical value
======================  =======  ===================================================================
mass                    30       m0 * (1 + r_m * theta), r_m = 0.05 (pelvis, torso: 0.10)
centre of mass          30 x 3   c0 + r_c * theta [m], r_c = 0.010 (pelvis, torso: 0.020), body frame
principal inertia       30 x 3   d0 * (1 + 0.20 * theta), principal axes unchanged
joint offset            29       0.01 * theta [rad] (encoder zero; the context's xi[1:30])
armature                29       A0 * (1 + 0.20 * theta)
Coulomb friction        29       0.005 * tau_max * (1 + theta) [N m], i.e. 0 to 1% of the effort limit
viscous damping         29       0.05 * Kd * (1 + theta) [N m s/rad], i.e. 0 to 10% of the PD damping
======================  =======  ===================================================================

The 30 bodies are the pelvis and the 29 joint links. The 9 fixed attachments (sensors, head, logo, rubber hands)
keep their nominal values. The ideal config has theta = 0 except friction and damping, whose nominal value 0 is
their lower bound, theta = -1. The controller's Kp and Kd always come from the nominal armature.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BODIES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)
LARGE = ("pelvis", "torso_link")
NB, NJ = len(BODIES), 29
BLOCKS = {  # name: (start, size)
    "mass": (0, NB),
    "com": (NB, 3 * NB),
    "inertia": (4 * NB, 3 * NB),
    "offset": (7 * NB, NJ),
    "armature": (7 * NB + NJ, NJ),
    "friction": (7 * NB + 2 * NJ, NJ),
    "damping": (7 * NB + 3 * NJ, NJ),
}
DIM = 7 * NB + 4 * NJ  # 326
R_MASS = np.array([0.10 if b in LARGE else 0.05 for b in BODIES])
R_COM = np.array([0.020 if b in LARGE else 0.010 for b in BODIES])
R_INERTIA = 0.20
R_OFFSET = 0.01
R_ARMATURE = 0.20
FRICTION_FRACTION = 0.01  # of the effort limit, upper bound
DAMPING_FRACTION = 0.10  # of the PD damping Kd, upper bound


def block(theta: np.ndarray, name: str) -> np.ndarray:
    start, size = BLOCKS[name]
    return theta[..., start : start + size]


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrices of quaternions (w, x, y, z), shape (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


@dataclass
class Ideal:
    """Nominal values: per body mass, CoM, principal moments and axes (w, x, y, z); per joint armature, effort
    limit and PD damping."""

    mass: np.ndarray  # (30,)
    com: np.ndarray  # (30, 3)
    diag: np.ndarray  # (30, 3)
    quat: np.ndarray  # (30, 4)
    armature: np.ndarray  # (29,)
    effort: np.ndarray  # (29,)
    kd: np.ndarray  # (29,)
    joints: list

    @staticmethod
    def load(path: Path | str) -> Ideal:
        d = json.loads(Path(path).read_text())
        if tuple(d["bodies"]) != BODIES:
            raise ValueError("ideal.json lists other bodies")
        return Ideal(
            **{
                k: np.asarray(d[k], dtype=np.float64)
                for k in ("mass", "com", "diag", "quat", "armature", "effort", "kd")
            },
            joints=d["joints"],
        )

    def theta(self) -> np.ndarray:
        """The ideal config's normalized vector."""
        theta = np.zeros(DIM)
        block(theta, "friction")[:] = -1.0
        block(theta, "damping")[:] = -1.0
        return theta

    def physical(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        """Physical values of configs theta (N, 326): per body mass, com, principal moments and the 3x3 inertia in
        the body frame; per joint offset, armature, friction, damping."""
        theta = np.atleast_2d(theta)
        diag = self.diag * (1 + R_INERTIA * block(theta, "inertia").reshape(-1, NB, 3))
        rotation = quat_matrix(self.quat)  # (30, 3, 3)
        inertia = np.einsum("bij,nbj,bkj->nbik", rotation, diag, rotation)
        return {
            "mass": self.mass * (1 + R_MASS * block(theta, "mass")),
            "com": self.com + R_COM[:, None] * block(theta, "com").reshape(-1, NB, 3),
            "diag": diag,
            "inertia": inertia,
            "offset": R_OFFSET * block(theta, "offset"),
            "armature": self.armature * (1 + R_ARMATURE * block(theta, "armature")),
            "friction": 0.5 * FRICTION_FRACTION * self.effort * (1 + block(theta, "friction")),
            "damping": 0.5 * DAMPING_FRACTION * self.kd * (1 + block(theta, "damping")),
        }


def triangle_ok(diag: np.ndarray, margin: float = 1e-9) -> np.ndarray:
    """Whether the principal moments of every body satisfy the triangle inequality, per config: (N,)."""
    a, b, c = diag[..., 0], diag[..., 1], diag[..., 2]
    ok = (a + b >= c + margin) & (b + c >= a + margin) & (a + c >= b + margin)
    return ok.all(axis=-1)
