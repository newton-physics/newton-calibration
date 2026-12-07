# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frozen Newton-asset Go2 velocity policy and its explicit observation contract.

The controller sees encoder coordinates and a nominal, fixed COM convention.
No fitted or ground-truth theta is provided to this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .geometry import quat_rotate, quat_rotate_inverse


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FrozenPolicy:
    def __init__(self, path, device="cpu"):
        self.path = Path(path).resolve()
        self.device = torch.device(device)
        self.contract = json.loads(self.path.with_suffix(".json").read_text())
        if self.contract["checkpoint_sha256"] != sha256(self.path):
            raise ValueError("Controller checkpoint differs from its frozen contract")
        if self.contract["observation_dim"] != 48 or self.contract["action_dim"] != 12:
            raise ValueError("Unexpected Go2 controller dimensions")
        self.model = torch.jit.load(str(self.path), map_location=self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.home = torch.tensor(self.contract["home"], dtype=torch.float32, device=self.device)
        self.nominal_com = torch.tensor(self.contract["nominal_root_com"], dtype=torch.float32, device=self.device)
        self.action_clip = float(self.contract["raw_action_clip"])

    def observations(self, state, commands, previous_action=None):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state.ndim == 1:
            state = state[None]
        commands = torch.as_tensor(commands, dtype=torch.float32, device=self.device)
        if commands.ndim == 1:
            commands = commands.expand(len(state), -1)
        previous = (
            torch.zeros((len(state), 12), device=self.device)
            if previous_action is None
            else torch.as_tensor(previous_action, dtype=torch.float32, device=self.device).reshape(len(state), 12)
        )
        if state.shape != (len(state), 37) or commands.shape != (len(state), 3):
            raise ValueError("Policy requires state[N,37], command[N,3]")
        q, omega = state[:, 3:7], state[:, 10:13]
        # The published policy uses native free-joint COM velocity. Reconstruct
        # that point with NOMINAL COM only, never with the hidden target COM.
        v_com_nominal = state[:, 7:10] + torch.cross(
            omega, quat_rotate(q, self.nominal_com.expand(len(state), -1)), dim=-1
        )
        gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(len(state), -1)
        return torch.cat(
            (
                quat_rotate_inverse(q, v_com_nominal),
                quat_rotate_inverse(q, omega),
                quat_rotate_inverse(q, gravity),
                commands,
                state[:, 13:25] - self.home,
                state[:, 25:37],
                previous,
            ),
            -1,
        )

    @torch.inference_mode()
    def act(self, state, command, step=0, previous_action=None):
        numpy = not torch.is_tensor(state)
        single = np.ndim(state) == 1 if numpy else state.ndim == 1
        action = self.model(self.observations(state, command, previous_action)).clamp(
            -self.action_clip, self.action_clip
        )
        if action.shape[-1] != 12 or not torch.isfinite(action).all():
            raise FloatingPointError("Frozen Go2 policy produced invalid raw actions")
        if single:
            action = action[0]
        return action.cpu().numpy() if numpy else action


def load_policy(path, device="cpu"):
    return FrozenPolicy(path, device)
