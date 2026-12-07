# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415

"""Sensor-only SysID scoring with a complete differentiable state rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "SensorObservations",
    "body_gyro",
    "dense_loss",
    "loss_contract",
    "sensor_observable_errors",
    "synthetic_sensor_observations",
]


def loss_contract():
    """Describe the fixed 61-observable SSE divided by 70 objective."""
    return {
        "supervised_observables": {"pelvis_body_gyro": 3, "joint_position": 29, "joint_velocity": 29},
        "supervised_dimensions": 61,
        "mean_denominator": 70,
        "gyro_residual": "R_hat_transpose@omega_hat_world - gyro_obs_body",
        "normalizer_original_channels": list(range(9, 70)),
        "normalization": "fixed_max_original_output_std_error_floor",
        "root_state_rollout_detached": False,
        "observation_gradients": False,
        "state_initialization": "privileged_complete_simulator_state71",
        "observation_source": "ideal_noiseless_sensor_proxy_from_simulated_state",
    }


def body_gyro(rotation_body_to_world, angular_velocity_world):
    """Represent pelvis angular velocity in its body frame [rad/s]."""
    return (rotation_body_to_world.transpose(-1, -2) @ angular_velocity_world.unsqueeze(-1)).squeeze(-1)


@dataclass(frozen=True)
class SensorObservations:
    """Detached pelvis-frame gyro and joint observations."""

    gyro_obs: Any
    q_obs: Any
    dq_obs: Any


def synthetic_sensor_observations(flat_states):
    """Adapt simulator state targets to ideal noiseless sensor proxies once.

    The reference root orientation is used only to construct body-frame gyro.
    It is never passed as a supervised target to the sensor loss. Real IMU
    measurements must first be calibrated into the pelvis frame.
    """
    import torch
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    with torch.no_grad():
        _, rotation, _, angular_velocity, q, dq = unflatten_state(flat_states.detach())
        return SensorObservations(body_gyro(rotation, angular_velocity).detach(), q.detach(), dq.detach())


def sensor_observable_errors(prediction, *, gyro_obs, q_obs, dq_obs, output_std, error_floor):
    """Return per-step normalized gyro3/q29/dq29 SSE divided by 70.

    Predicted rotation and angular velocity both retain their gradients.
    Original full-state output scales 9:70 remain frozen for SysID.
    """
    import torch

    _, rotation, _, omega, q, dq = prediction
    if output_std.shape != (70,) or error_floor.shape != (70,):
        raise ValueError("Sensor scoring requires the original 70-channel normalizer and error floor")
    for name, observed, predicted, dim in (("gyro", gyro_obs, omega, 3), ("q", q_obs, q, 29), ("dq", dq_obs, dq, 29)):
        if observed.shape != predicted.shape or observed.shape[-1] != dim:
            raise ValueError(f"Sensor {name} must match prediction shape and end in {dim} channels")
    residual = torch.cat((body_gyro(rotation, omega) - gyro_obs.detach(), q - q_obs.detach(), dq - dq_obs.detach()), -1)
    scale = torch.maximum(output_std.detach(), error_floor.detach())[9:70]
    return (residual / scale).square().sum(-1) / 70


def dense_loss(model, data, traj, starts, theta, device, *, window=32, grad=False, chunk=512):
    """Score native 500 Hz windows; optionally accumulate normalized gradients.

    With ``grad=True`` each chunk backpropagates its sum divided by the total
    number of windows. This exactly preserves the complete-batch mean gradient
    while bounding rollout memory. The caller owns zeroing ``theta.grad``.
    """
    import torch

    traj, starts = np.asarray(traj), np.asarray(starts)
    if len(traj) == 0 or starts.shape != traj.shape or chunk < 1:
        raise ValueError("A nonempty window batch and positive chunk size are required")
    total = 0.0
    with torch.set_grad_enabled(grad):
        for lo in range(0, len(traj), chunk):
            batch = data.load_batch(traj[lo : lo + chunk], starts[lo : lo + chunk], W=window)
            if tuple(batch.reference_steps) != tuple(range(1, window + 1)):
                raise ValueError("Dense scoring requires every original 2 ms endpoint")
            state0 = torch.from_numpy(batch.state0).to(device)
            actions = torch.from_numpy(batch.fine_actions).to(device)
            reference = torch.from_numpy(batch.references).to(device)
            prediction = model.rollout(state0, actions, theta.expand(len(state0), -1))
            observed = synthetic_sensor_observations(reference)
            errors = sensor_observable_errors(
                prediction,
                gyro_obs=observed.gyro_obs,
                q_obs=observed.q_obs,
                dq_obs=observed.dq_obs,
                output_std=model.out_norm.std(),
                error_floor=model.error_floor,
            )
            values = errors.sum(1)
            if grad:
                (values.sum() / len(traj)).backward()
            total += float(values.detach().sum())
    value = total / len(traj)
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite dense sensor loss")
    return value
