# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Encoder joint state algebra for the fixed-base Franka arm.

Flat states concatenate seven encoder positions [rad] and velocities [rad/s].
The finite joint ranges require ordinary subtraction without angle wrapping.
Torch is imported only when this optional numerical module is used.
"""

from __future__ import annotations

import torch

NUM_J = ACTION_DIM = 7
STATE_DIM = WM_OUT = INV_DIM = 14


def unflatten_state(state):
    """Split a flat state into encoder position and joint velocity."""
    if state.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected flat{STATE_DIM} state, got {state.shape}")
    return state.split(NUM_J, dim=-1)


def flatten_state(state):
    """Concatenate encoder positions and velocities along the last axis."""
    return torch.cat(state, dim=-1)


def invariant_features(state):
    """Return all fourteen joint observables for this fixed-base system."""
    return flatten_state(state)


def state_difference(target, prediction):
    """Return target minus prediction in joint position and velocity."""
    return torch.cat(tuple(a - b for a, b in zip(target, prediction, strict=True)), dim=-1)


def apply_difference(state, difference):
    """Add a position and velocity increment to the joint state."""
    if difference.shape[-1] != WM_OUT:
        raise ValueError(f"Expected {WM_OUT} state increments, got {difference.shape}")
    return tuple(a + b for a, b in zip(state, difference.split(NUM_J, dim=-1), strict=True))
