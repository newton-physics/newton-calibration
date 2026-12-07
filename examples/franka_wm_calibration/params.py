# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Franka FR3 physical parameters read from the pinned Newton asset.

Identify the seven movable arm links. The fixed base, hand, and welded fingers
retain nominal inertias. Principal axes remain fixed; ``Ideal.quat`` uses wxyz.
Encoder convention: q_encoder = q_physical - offset; absolute encoder targets
become physical PD targets by adding offset. Controller gains are fixed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BODIES = tuple(f"fr3_link{i}" for i in range(1, 8))
JOINTS = tuple(f"fr3_joint{i}" for i in range(1, 8))
NB, NJ = len(BODIES), len(JOINTS)
BLOCKS = {
    "mass": (0, NB),
    "com": (NB, 3 * NB),
    "inertia": (4 * NB, 3 * NB),
    "offset": (7 * NB, NJ),
    "armature": (7 * NB + NJ, NJ),
    "friction": (7 * NB + 2 * NJ, NJ),
    "damping": (7 * NB + 3 * NJ, NJ),
}
DIM = 7 * NB + 4 * NJ
R_MASS = np.full(NB, 0.10)
R_COM = np.full(NB, 0.010)
R_INERTIA, R_OFFSET, R_ARMATURE = 0.20, 0.01, 0.20
FRICTION_FRACTION, DAMPING_FRACTION = 0.01, 0.10


def block(theta: np.ndarray, name: str) -> np.ndarray:
    start, size = BLOCKS[name]
    return theta[..., start : start + size]


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """wxyz quaternion rotation matrices."""
    q = np.asarray(q) / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
            np.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
            np.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1),
        ),
        -2,
    )


@dataclass
class Ideal:
    mass: np.ndarray
    com: np.ndarray
    diag: np.ndarray
    quat: np.ndarray
    armature: np.ndarray
    effort: np.ndarray
    kd: np.ndarray
    joints: list

    def __post_init__(self):
        for name, shape in (
            ("mass", (NB,)),
            ("com", (NB, 3)),
            ("diag", (NB, 3)),
            ("quat", (NB, 4)),
            ("armature", (NJ,)),
            ("effort", (NJ,)),
            ("kd", (NJ,)),
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"ideal {name} must have finite shape {shape}")
            setattr(self, name, value)
        if tuple(self.joints) != JOINTS:
            raise ValueError("ideal joints differ from the fixed Franka FR3 asset layout")
        if (
            (self.mass <= 0).any()
            or (self.armature <= 0).any()
            or (self.effort <= 0).any()
            or (self.kd < 0).any()
            or not triangle_ok(self.diag)
            or (np.linalg.norm(self.quat, axis=-1) < 1e-12).any()
        ):
            raise ValueError("ideal physical properties must be positive and realizable")

    @staticmethod
    def load(path: str | Path) -> Ideal:
        d = json.loads(Path(path).read_text())
        if tuple(d["bodies"]) != BODIES or tuple(d["joints"]) != JOINTS:
            raise ValueError("ideal layout differs from the fixed Franka FR3 asset layout")
        return Ideal(
            **{
                k: np.asarray(d[k], dtype=np.float64)
                for k in ("mass", "com", "diag", "quat", "armature", "effort", "kd")
            },
            joints=d["joints"],
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = {
            k: np.asarray(getattr(self, k)).tolist()
            for k in ("mass", "com", "diag", "quat", "armature", "effort", "kd")
        }
        d.update(
            bodies=list(BODIES),
            joints=list(self.joints),
            dim=DIM,
            blocks={k: list(v) for k, v in BLOCKS.items()},
            principal_quaternion_order="wxyz",
        )
        p.write_text(json.dumps(d, indent=2) + "\n")

    def theta(self) -> np.ndarray:
        t = np.zeros(DIM)
        block(t, "friction")[:] = -1
        block(t, "damping")[:] = -1
        return t

    def physical(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        t = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if t.shape[-1] != DIM or not np.isfinite(t).all() or np.any(np.abs(t) > 1.000001):
            raise ValueError(f"theta must be finite (...,{DIM}) within [-1,1]")
        shape = (*t.shape[:-1], NB, 3)
        diag = self.diag * (1 + R_INERTIA * block(t, "inertia").reshape(shape))
        r = quat_matrix(self.quat)
        return {
            "mass": self.mass * (1 + R_MASS * block(t, "mass")),
            "com": self.com + R_COM[:, None] * block(t, "com").reshape(shape),
            "diag": diag,
            "inertia": np.einsum("bij,...bj,bkj->...bik", r, diag, r),
            "offset": R_OFFSET * block(t, "offset"),
            "armature": self.armature * (1 + R_ARMATURE * block(t, "armature")),
            "friction": 0.5 * FRICTION_FRACTION * self.effort * (1 + block(t, "friction")),
            "damping": 0.5 * DAMPING_FRACTION * self.kd * (1 + block(t, "damping")),
        }


def triangle_ok(diag: np.ndarray, margin: float = 1e-9) -> np.ndarray:
    d = np.asarray(diag)
    return ((d > 0).all(-1) & (2 * d.max(-1) + margin <= d.sum(-1))).all(-1)


def sample_valid(ideal: Ideal, n: int, seed: int = 0, *, max_draws: int = 1000000) -> np.ndarray:
    """Uniform independent box draws conditioned on inertia realizability.

    Reject individual body's inertia triple, not entire 77-dimensional rows;
    this is exactly the same conditional box law and avoids exponential loss.
    Every block including principal inertia remains stochastic.
    """
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1, 1, (n, DIM))
    z = block(t, "inertia").reshape(n, NB, 3)
    draws = 0
    while True:
        d = ideal.diag * (1 + R_INERTIA * z)
        invalid = (2 * d.max(-1) + 1e-9 > d.sum(-1)) | (d <= 0).any(-1)
        count = int(invalid.sum())
        if not count:
            return t
        draws += count
        if draws > max_draws:
            raise RuntimeError("inertia conditional rejection exceeded max_draws")
        z[invalid] = rng.uniform(-1, 1, (count, 3))


sample_configs = sample_valid


def physical_torch(ideal: Ideal, theta):
    """Differentiable physical mapping for one or a batch of parameter rows."""
    import torch

    def t(a):
        return torch.as_tensor(a, dtype=theta.dtype, device=theta.device)

    def blk(name):
        return theta[..., BLOCKS[name][0] : sum(BLOCKS[name])]

    diag = t(ideal.diag) * (1 + R_INERTIA * blk("inertia").reshape(*theta.shape[:-1], NB, 3))
    r = t(quat_matrix(ideal.quat))
    return {
        "mass": t(ideal.mass) * (1 + t(R_MASS) * blk("mass")),
        "com": t(ideal.com) + t(R_COM)[:, None] * blk("com").reshape(*theta.shape[:-1], NB, 3),
        "diag": diag,
        "inertia": torch.einsum("bij,...bj,bkj->...bik", r, diag, r),
        "offset": R_OFFSET * blk("offset"),
        "armature": t(ideal.armature) * (1 + R_ARMATURE * blk("armature")),
        "friction": 0.5 * FRICTION_FRACTION * t(ideal.effort) * (1 + blk("friction")),
        "damping": 0.5 * DAMPING_FRACTION * t(ideal.kd) * (1 + blk("damping")),
    }
