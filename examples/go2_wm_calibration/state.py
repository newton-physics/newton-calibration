# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Go2 flat37 state and the G1 world model's frame-local state algebra.

All angular velocities are world-frame vectors, quaternions are xyzw, and
rotation matrices map body to world. q is encoder q = physical q - offset;
dq is physical joint velocity. Joint ordering is owned by ``params``.
Root position and root world linear velocity both refer to the root link
origin. The simulator adapter owns the Newton COM-to-link conversion.
"""

from __future__ import annotations

import torch

NUM_J = ACTION_DIM = 12
STATE_DIM = 37
WM_OUT = 36
INV_DIM = 37


def quaternion_to_matrix(q):
    if q.shape[-1] != 4:
        raise ValueError("Expected xyzw quaternion")
    q = q / q.square().sum(-1, keepdim=True).clamp_min(1e-24).sqrt()
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape((*q.shape[:-1], 3, 3))


def matrix_to_quaternion(R):
    """Stable xyzw quaternion, including rotations near pi; finite at identity."""
    r00, r01, r02 = R[..., 0, :].unbind(-1)
    r10, r11, r12 = R[..., 1, :].unbind(-1)
    r20, r21, r22 = R[..., 2, :].unbind(-1)
    scores = torch.stack((1 + r00 + r11 + r22, 1 + r00 - r11 - r22, 1 - r00 + r11 - r22, 1 - r00 - r11 + r22), -1)
    # Unselected zero candidates also lie on the autograd graph. Clamp before
    # sqrt, rather than after it, to avoid zero-times-infinite derivatives.
    roots = scores.clamp_min(1e-12).sqrt()
    candidates = torch.stack(
        (
            torch.stack((r21 - r12, r02 - r20, r10 - r01, roots[..., 0].square()), -1),
            torch.stack((roots[..., 1].square(), r10 + r01, r02 + r20, r21 - r12), -1),
            torch.stack((r10 + r01, roots[..., 2].square(), r21 + r12, r02 - r20), -1),
            torch.stack((r02 + r20, r21 + r12, roots[..., 3].square(), r10 - r01), -1),
        ),
        -2,
    ) / (2 * roots[..., :, None])
    index = scores.argmax(-1)
    q = torch.gather(candidates, -2, index[..., None, None].expand((*index.shape, 1, 4))).squeeze(-2)
    q = q / q.square().sum(-1, keepdim=True).clamp_min(1e-24).sqrt()
    return torch.where(q[..., 3:4] < 0, -q, q)


def so3_exp(v):
    theta2 = v.square().sum(-1, keepdim=True)
    theta = (theta2 + 1e-12).sqrt()
    a = torch.where(theta2 < 1e-8, 1 - theta2 / 6 + theta2.square() / 120, theta.sin() / theta)
    b = torch.where(theta2 < 1e-8, 0.5 - theta2 / 24 + theta2.square() / 720, (1 - theta.cos()) / (theta2 + 1e-12))
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape((*v.shape[:-1], 3, 3))
    return torch.eye(3, device=v.device, dtype=v.dtype) + a[..., None] * K + b[..., None] * (K @ K)


def so3_log(R):
    q = matrix_to_quaternion(R)
    xyz, w = q[..., :3], q[..., 3:4]
    norm2 = xyz.square().sum(-1, keepdim=True)
    norm = norm2.clamp_min(1e-24).sqrt()
    angle = 2 * torch.atan2(norm, w)
    factor = torch.where(norm2 < 1e-8, 2 + norm2 / 3 + 3 * norm2.square() / 20, angle / norm)
    return xyz * factor


def yaw_mat(R):
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    norm = (fx.square() + fy.square() + 1e-9).sqrt()
    c, s = fx / norm, fy / norm
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape((*R.shape[:-2], 3, 3))


def unflatten_state(s):
    if s.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected flat{STATE_DIM} state, got {s.shape}")
    p, quat, v, w, q, dq = s.split((3, 4, 3, 3, NUM_J, NUM_J), -1)
    return p, quaternion_to_matrix(quat), v, w, q, dq


def flatten_state(S):
    p, R, v, w, q, dq = S
    return torch.cat((p, matrix_to_quaternion(R), v, w, q, dq), -1)


def invariant_features(S):
    p, R, v, w, q, dq = S
    Rt = R.transpose(-1, -2)
    tilt = (yaw_mat(R).transpose(-1, -2) @ R)[..., :, :2].reshape((*p.shape[:-1], 6))
    return torch.cat(
        (p[..., 2:3], tilt, (Rt @ v.unsqueeze(-1)).squeeze(-1), (Rt @ w.unsqueeze(-1)).squeeze(-1), q, dq), -1
    )


def state_difference(S, S1):
    p, R, v, w, q, dq = S
    p1, R1, v1, w1, q1, dq1 = S1
    Rt, Ht = R.transpose(-1, -2), yaw_mat(R).transpose(-1, -2)
    return torch.cat(
        (
            (Ht @ (p1 - p).unsqueeze(-1)).squeeze(-1),
            so3_log(Rt @ R1),
            (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
            (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
            q1 - q,
            dq1 - dq,
        ),
        -1,
    )


def apply_difference(S, d):
    p, R, v, w, q, dq = S
    dp, dr, dv, dw, dj, djd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
    return (
        p + (yaw_mat(R) @ dp.unsqueeze(-1)).squeeze(-1),
        R @ so3_exp(dr),
        v + (R @ dv.unsqueeze(-1)).squeeze(-1),
        w + (R @ dw.unsqueeze(-1)).squeeze(-1),
        q + dj,
        dq + djd,
    )
