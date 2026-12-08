# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep the optional model dependency at its execution boundary.

"""Franka FR3 Euclidean state space and world-model constructor over the shared engine."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

from newton_calibration.world_model import EuclideanStateSpace, create_world_model

from .data import ACTION_DIM, CONTROL_DT, PHYSICS_DT, STATE_DIM, sampling_timing, timing_metadata
from .params import DIM

ARCHITECTURES = ("baseline",)
ERROR_FLOOR = (0.003,) * 7 + (0.05,) * 7

FRANKA_STATE_SPACE = EuclideanStateSpace(
    STATE_DIM,
    error_floor=ERROR_FLOOR,
    loss_denominator=STATE_DIM,
    metric_slices={"joint_pos": slice(0, 7), "joint_vel": slice(7, 14)},
)


def ParamWorldModel(
    theta_dim: int = DIM,
    *,
    amp_dtype="bfloat16",
    floor_scale: float = 0.1,
    architecture: str = "baseline",
    physics_dt: float = PHYSICS_DT,
    control_dt: float = CONTROL_DT,
    system: str = "franka",
    morphology: str = "franka",
    state_dim: int = STATE_DIM,
    action_dim: int = ACTION_DIM,
    input_dim: int = STATE_DIM + ACTION_DIM + DIM,
    output_dim: int = STATE_DIM,
):
    """Construct the Franka parameter-conditioned ParallelNeRD via the generic factory."""
    expected_dims = (DIM, STATE_DIM, ACTION_DIM, STATE_DIM + ACTION_DIM + DIM, STATE_DIM)
    if (
        (theta_dim, state_dim, action_dim, input_dim, output_dim) != expected_dims
        or system != "franka"
        or morphology != "franka"
    ):
        raise ValueError("Franka world model requires native state14/action7/theta77 dimensions")
    if architecture not in ARCHITECTURES or not math.isfinite(floor_scale) or floor_scale <= 0:
        raise ValueError("Invalid Franka world-model constructor")
    physics_dt, control_dt, _ = sampling_timing(physics_dt, control_dt)
    return create_world_model(
        FRANKA_STATE_SPACE,
        action_dim=action_dim,
        parameter_dim=theta_dim,
        floor_scale=floor_scale,
        amp_dtype=amp_dtype,
        physics_dt=physics_dt,
        control_dt=control_dt,
        system_name="franka",
    )


def load_world_model(path: str | Path, device="cpu", *, physics_dt=None, control_dt=None):
    """Load a Franka checkpoint bound to its system dimensions and sampling rate."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    system_tag = checkpoint.get("system", checkpoint.get("morphology"))
    if checkpoint.get("version") != 1 or system_tag != "franka":
        raise ValueError("A versioned Franka checkpoint is required; other system weights are forbidden")
    if not isinstance(checkpoint.get("model_config"), Mapping):
        raise ValueError("Franka checkpoint requires a model configuration")
    config = dict(checkpoint["model_config"])
    cfg_system = config.get("system", config.get("morphology"))
    dimensions = {
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "input_dim": STATE_DIM + ACTION_DIM + DIM,
        "output_dim": STATE_DIM,
        "theta_dim": DIM,
    }
    if cfg_system != "franka" or any(config.get(key) != value for key, value in dimensions.items()):
        raise ValueError("Franka checkpoint system/dimensions differ from the native arm")
    for name, native in (("physics_dt", PHYSICS_DT), ("control_dt", CONTROL_DT)):
        value = config.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isclose(value, native, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError(f"Franka checkpoint {name} has an incompatible sampling rate")
        if name in checkpoint and checkpoint[name] != value:
            raise ValueError(f"Checkpoint has conflicting {name} bindings")
    expected_timing = timing_metadata(config["physics_dt"], config["control_dt"])
    if any(key in checkpoint and checkpoint[key] != value for key, value in expected_timing.items()):
        raise ValueError("Checkpoint sampling metadata differs from its model configuration")
    for name, expected in (("physics_dt", physics_dt), ("control_dt", control_dt)):
        if expected is not None and config[name] != expected:
            raise ValueError(f"Checkpoint {name} differs from the selected system profile")
    model = ParamWorldModel(**config)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


def assert_model_timing(model, data):
    """Reject applying a fine-step learned transition at a different rate."""
    expected = timing_metadata(data.physics_dt, data.control_dt)
    actual = timing_metadata(model.physics_dt, model.control_dt)
    if actual != expected:
        raise ValueError(f"World-model/data sampling mismatch: model={actual}, data={expected}")
    return expected


def rmse_parts(prediction, target):
    """Return per-step squared encoder position and velocity errors."""
    return FRANKA_STATE_SPACE.rmse_parts(prediction, target)
