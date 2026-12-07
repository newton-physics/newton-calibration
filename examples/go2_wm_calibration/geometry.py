# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Torch quaternion operations. Public state quaternions are always xyzw."""

from __future__ import annotations

import torch


def quat_conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:4]), -1)


def quat_multiply(a, b):
    av, bv = a[..., :3], b[..., :3]
    return torch.cat(
        (
            a[..., 3:4] * bv + b[..., 3:4] * av + torch.cross(av, bv, dim=-1),
            a[..., 3:4] * b[..., 3:4] - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )


def quat_rotate(q, v):
    uv = torch.cross(q[..., :3], v, dim=-1)
    return v + 2 * (q[..., 3:4] * uv + torch.cross(q[..., :3], uv, dim=-1))


def quat_rotate_inverse(q, v):
    return quat_rotate(quat_conjugate(q), v)


def yaw_quaternion(yaw):
    z = torch.zeros_like(yaw)
    return torch.stack((z, z, torch.sin(yaw / 2), torch.cos(yaw / 2)), -1)


def quat_to_matrix(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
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
    ).reshape(*q.shape[:-1], 3, 3)
