# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static terrain of every motion clip as a height raster, and the height map a robot reads from it."""

from __future__ import annotations

import numpy as np
import torch

from .kinematics import yaw_mat

HEIGHT_MAP_SIZE = 1.5
"""Side [m] of the square height map around the robot's root."""
HEIGHT_MAP_SPACING = 0.15
"""Distance [m] between the height map's samples."""
CHUNK_SAMPLES = 2**24
"""Height samples looked up at once (a few hundred megabytes of intermediates)."""
HEIGHT_MAP_DIM = (int(round(HEIGHT_MAP_SIZE / HEIGHT_MAP_SPACING)) + 1) ** 2
"""Samples of the height map: 11 x 11."""


class TerrainField:
    """Ground height of each clip's terrain, in the clip's own frame.

    ``path`` is an ``.npz`` with ``heights`` (clips, rows, columns) over cell centres around ``center`` (clips, 2),
    the cell size ``cell``, the half-width ``half`` of the raster, the ``origin`` (clips, 3) at which each clip's
    terrain lies in the simulated scene and the clips' ``names`` in the motion library's order.
    """

    def __init__(self, path: str, device: str, spacing: float = HEIGHT_MAP_SPACING):
        data = np.load(path)
        self.heights = torch.tensor(data["heights"], device=device)
        self.center = torch.tensor(data["center"], dtype=torch.float32, device=device)
        self.origin = torch.tensor(data["origin"], dtype=torch.float32, device=device)
        self.names = [str(name) for name in data["names"]]
        self.cell, self.half = float(data["cell"]), float(data["half"])
        self.cells = self.heights.shape[-1]
        if self.heights.shape[-2] != self.cells:
            raise ValueError("The height rasters must be square.")
        self.spacing = spacing
        side = int(round(HEIGHT_MAP_SIZE / spacing)) + 1
        self.dim = side * side
        """Samples of this field's height map (``HEIGHT_MAP_DIM`` at the default spacing)."""
        axis = torch.linspace(-HEIGHT_MAP_SIZE / 2, HEIGHT_MAP_SIZE / 2, side)
        self.samples = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2).to(device)

    @torch.no_grad()
    def height(self, clip: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Ground height at ``xy`` (..., points, 2) on the terrain of ``clip`` (...): bilinear, held at the border.
        A value read from a map, without a gradient to the position."""
        u = (xy - self.center[clip].unsqueeze(-2) + self.half) / self.cell - 0.5
        u = u.clamp(0.0, self.cells - 1.001)
        low = u.floor().long()
        t = u - low
        base = (clip.unsqueeze(-1) * self.cells + low[..., 0]) * self.cells + low[..., 1]
        flat = self.heights.reshape(-1)
        h00, h01 = flat[base].float(), flat[base + 1].float()
        h10, h11 = flat[base + self.cells].float(), flat[base + self.cells + 1].float()
        return (h00 * (1 - t[..., 1]) + h01 * t[..., 1]) * (1 - t[..., 0]) + (h10 * (1 - t[..., 1]) + h11 * t[..., 1]) * t[..., 0]

    def height_map(self, p: torch.Tensor, R: torch.Tensor, clip: torch.Tensor):
        """Ground height minus root height at the samples around a root at ``p`` with rotation ``R``, in the root's
        heading frame, shape (..., ``dim``); and the ground height under the root, shape (...)."""
        lead = p.shape[:-1]
        p, R, clip = p.reshape(-1, 3), R.reshape(-1, 3, 3), clip.reshape(-1)
        # A fine map over many roots is looked up in pieces: the lookup's intermediates are several times its result.
        rows = max(CHUNK_SAMPLES // self.dim, 1)
        ground, under = [], []
        for start in range(0, p.shape[0], rows):
            piece = slice(start, start + rows)
            heading = yaw_mat(R[piece])[..., :2, :2]
            xy = p[piece, None, :2] + (heading.unsqueeze(-3) @ self.samples.unsqueeze(-1)).squeeze(-1)
            ground.append(self.height(clip[piece], xy))
            under.append(self.height(clip[piece], p[piece, None, :2])[..., 0])
        ground, under = torch.cat(ground), torch.cat(under)
        return (ground - p[:, 2:3]).reshape(*lead, self.dim), under.reshape(lead)

    @torch.no_grad()
    def depth_image(self, clip, position, rotation, shape, focal: float, depth_max: float, coarse: int = 12, refine: int = 3):
        """Depth image of the terrain alone from a camera at ``position`` (B, 3) with ``rotation`` (B, 3, 3; x along
        the optical axis, y left, z up): distance along the optical axis as a share of ``depth_max``, shape
        (B, rows, columns); a ray that meets no ground within range reads 1. ``focal`` is in pixels.

        Rays are marched in ``coarse`` equal steps of optical depth and the first crossing is bisected ``refine``
        times; heights are read at the nearest raster cell. No gradient: an image is an input value.
        """
        rows, cols = shape
        device = position.device
        v = (rows / 2 - (torch.arange(rows, device=device) + 0.5)) / focal
        u = (cols / 2 - (torch.arange(cols, device=device) + 0.5)) / focal
        local = torch.stack((torch.ones(rows, cols, device=device), u.expand(rows, -1), v[:, None].expand(-1, cols)), -1)
        rays = (rotation[:, None] @ local.reshape(1, -1, 3, 1)).squeeze(-1)  # (B, pixels, 3) per unit of optical depth
        center, base = self.center[clip][:, None], clip[:, None] * self.cells * self.cells
        flat = self.heights.reshape(-1)

        def above(t):  # height of the ray point over the ground, (B, pixels)
            point = position[:, None] + t.unsqueeze(-1) * rays
            cell = ((point[..., :2] - center + self.half) / self.cell).long().clamp(0, self.cells - 1)
            return point[..., 2] - flat[base + cell[..., 0] * self.cells + cell[..., 1]].float()

        step = depth_max / coarse
        near = torch.zeros(position.shape[0], rows * cols, device=device)
        hit = torch.zeros_like(near, dtype=torch.bool)
        for k in range(1, coarse + 1):
            below = (above(torch.full_like(near, k * step)) <= 0) & ~hit
            near = torch.where(below, torch.full_like(near, (k - 1) * step), near)
            hit |= below
        far = near + step
        for _ in range(refine):
            middle = (near + far) / 2
            under = above(middle) <= 0
            near, far = torch.where(under, near, middle), torch.where(under, middle, far)
        depth = torch.where(hit, (near + far) / 2, torch.full_like(near, depth_max))
        return (depth / depth_max).reshape(-1, rows, cols)
