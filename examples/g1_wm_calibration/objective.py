# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415

"""G1 sensor-only observation residual delegating chunked rollout to the shared loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from newton_calibration.world_model import dense_world_model_loss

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
    """Adapt simulator state targets to ideal noiseless sensor proxies once."""
    import torch
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    with torch.no_grad():
        _, rotation, _, angular_velocity, q, dq = unflatten_state(flat_states.detach())
        return SensorObservations(body_gyro(rotation, angular_velocity).detach(), q.detach(), dq.detach())


def sensor_observable_errors(prediction, *, gyro_obs, q_obs, dq_obs, output_std, error_floor):
    """Return per-step normalized gyro3/q29/dq29 SSE divided by 70."""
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
    """Score native 500 Hz windows through the shared dense world-model loss."""
    return dense_world_model_loss(model, data, traj, starts, theta, device, window=window, grad=grad, chunk=chunk)
