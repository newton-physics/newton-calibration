# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415

"""G1 floating-base state space and world-model constructor over the shared engine.

Importing this module needs neither Torch nor a simulator. Constructing a model
requires the bundled IsaacLab state math and PhysicsNeMo ParallelNeRD runtime.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from newton_calibration.world_model import StateSpace, create_world_model

from .parameters import DIM

__all__ = ["G1StateSpace", "ParamWorldModel", "load_world_model", "rmse_parts"]

PARAMETER_COUNT = 3_713_436
_ROOT_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3
_ERROR_FLOOR = _ROOT_FLOOR + (0.003,) * 29 + (0.05,) * 29


@lru_cache(maxsize=1)
def _runtime():
    import torch
    from isaaclab_rl.supermimic import networks
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    return torch, networks, unflatten_state


class G1StateSpace(StateSpace):
    """Floating-base 29-DoF G1 SE(3) state algebra and 61-channel sensor loss."""

    state_dim = 71
    feature_dim = 71
    increment_dim = 70
    error_floor = _ERROR_FLOOR
    observation_channels = 61
    loss_denominator = 70

    def unflatten(self, flat_state):
        _, _, unflatten_state = _runtime()
        return unflatten_state(flat_state)

    def invariant_features(self, state):
        _, networks, _ = _runtime()
        return networks.invariant_features(state)

    def state_difference(self, initial, following):
        _, networks, _ = _runtime()
        return networks.state_difference(initial, following)

    def apply_difference(self, state, difference):
        _, networks, _ = _runtime()
        return networks.apply_difference(state, difference)

    def observation_errors(self, prediction, reference, *, output_std, error_floor):
        from .objective import sensor_observable_errors, synthetic_sensor_observations

        observed = synthetic_sensor_observations(reference)
        return sensor_observable_errors(
            prediction,
            gyro_obs=observed.gyro_obs,
            q_obs=observed.q_obs,
            dq_obs=observed.dq_obs,
            output_std=output_std,
            error_floor=error_floor,
        )

    def rmse_parts(self, prediction, reference):
        return rmse_parts(prediction, reference)


def ParamWorldModel(
    theta_dim: int = DIM,
    *,
    amp_dtype="bfloat16",
    floor_scale: float = 0.1,
    architecture: str = "baseline",
    physics_dt: float = 0.002,
    control_dt: float = 0.02,
    **_extra,
):
    """Construct the G1 parameter-conditioned ParallelNeRD via the generic factory."""
    if theta_dim != DIM or architecture != "baseline":
        raise ValueError("Only the baseline 326-parameter G1 world model is supported")
    if not math.isclose(float(floor_scale), 0.1, rel_tol=0, abs_tol=1e-8):
        raise ValueError("The 2 ms G1 world model requires error-floor scale 0.1")
    if not math.isclose(float(physics_dt), 0.002, rel_tol=0, abs_tol=1e-12) or not math.isclose(
        float(control_dt), 0.02, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("G1 world-model physics/control timing must be 2 ms/20 ms")
    model = create_world_model(
        G1StateSpace(),
        action_dim=29,
        parameter_dim=theta_dim,
        floor_scale=floor_scale,
        amp_dtype=amp_dtype,
        physics_dt=physics_dt,
        control_dt=control_dt,
        system_name="g1",
    )
    if sum(p.numel() for p in model.net.parameters()) != PARAMETER_COUNT:
        raise RuntimeError("ParallelNeRD runtime does not match the 3,713,436-parameter baseline")
    return model


def load_world_model(path: str | Path, device="cpu", *, freeze=True, amp_dtype="checkpoint"):
    """Load strict baseline weights, including the retained unversioned checkpoint."""
    torch, _, _ = _runtime()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("World-model checkpoint must contain its complete model state")
    config = {
        "architecture": "baseline",
        "theta_dim": DIM,
        "amp_dtype": "bfloat16",
        "floor_scale": 0.1,
        "physics_dt": 0.002,
        "control_dt": 0.02,
    }
    raw_config = dict(checkpoint.get("model_config", {}))
    if raw_config.get("system") not in (None, "g1") or raw_config.get("morphology") not in (None, "g1"):
        raise ValueError("Checkpoint belongs to another system")
    config.update(raw_config)
    timing = checkpoint.get("timing", {})
    if timing.get("physics_dt", timing.get("simulation_dt", 0.002)) != 0.002 or timing.get("control_dt", 0.02) != 0.02:
        raise ValueError("Checkpoint timing differs from 2 ms/20 ms")
    if amp_dtype != "checkpoint":
        config["amp_dtype"] = amp_dtype
    model = ParamWorldModel(**config)
    model.load_state_dict(checkpoint["model"], strict=True)
    expected_floor = torch.tensor(_ERROR_FLOOR) * 0.1
    if not torch.allclose(model.error_floor.cpu(), expected_floor, rtol=1e-6, atol=0):
        raise ValueError("Checkpoint error floors differ from the fixed 2 ms baseline")
    model.to(device).eval()
    if freeze:
        model.requires_grad_(False)
    return model


def rmse_parts(prediction, reference):
    """Return per-step squared state errors for physical-unit training diagnostics."""
    _, _, unflatten_state = _runtime()
    from isaaclab_tasks.contrib.g1_tracking.kinematics import so3_log

    position, rotation, velocity, omega, q, dq = unflatten_state(reference)
    ph, rh, vh, wh, qh, dqh = prediction
    return {
        "joint_pos": ((qh - q) ** 2).mean(-1),
        "joint_vel": ((dqh - dq) ** 2).mean(-1),
        "root_pos": ((ph - position) ** 2).sum(-1),
        "root_ori": so3_log(rotation.transpose(-1, -2) @ rh).norm(dim=-1) ** 2,
        "root_lin_vel": ((vh - velocity) ** 2).sum(-1),
        "root_ang_vel": ((wh - omega) ** 2).sum(-1),
    }
