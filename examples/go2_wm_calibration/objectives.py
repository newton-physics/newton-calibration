# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Go2 identification objectives with clean full-state WM rollout/init."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .state import WM_OUT, unflatten_state

ORIGINAL = "original"
SENSOR_OBSERVABLE = "sensor_observable_27_over_36"
OBJECTIVES = (ORIGINAL, SENSOR_OBSERVABLE)
MEAN_DENOMINATOR = WM_OUT
SYNTHETIC_SENSOR_SOURCE = "ideal_noiseless_sensor_proxy_from_simulated_state"


def body_gyro(rotation_body_to_world, angular_velocity_world):
    return (rotation_body_to_world.transpose(-1, -2) @ angular_velocity_world.unsqueeze(-1)).squeeze(-1)


@dataclass(frozen=True)
class SensorObservations:
    gyro_obs: torch.Tensor
    q_obs: torch.Tensor
    dq_obs: torch.Tensor
    source: str = SYNTHETIC_SENSOR_SOURCE


def synthetic_sensor_observations(flat_states):
    with torch.no_grad():
        _, R, _, w, q, dq = unflatten_state(flat_states.detach())
        return SensorObservations(body_gyro(R, w).detach(), q.detach(), dq.detach())


def loss_contract(objective):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}")
    contract = {
        "mean_denominator": 36,
        "window_initialization": "full_simulated_state",
        "world_model_inputs": "clean_full_state_invariant_features",
        "root_state_rollout_detached": False,
        "uses_privileged_window_initial_state": True,
        "is_end_to_end_sensor_only": False,
    }
    if objective == ORIGINAL:
        return {**contract, "supervised_dimensions": 36, "excluded_channels": []}
    return {
        **contract,
        "supervised_dimensions": 27,
        "supervised_observables": {"body_gyro": 3, "joint_position": 12, "joint_velocity": 12},
        "gyro_residual": "R_hat_transpose@omega_hat_world-gyro_obs_body",
        "target_interface": ["gyro_obs", "q_obs", "dq_obs"],
        "normalizer_original_channels": list(range(9, 36)),
        "normalization": "fixed_max_original_output_std_error_floor",
        "observation_gradients": False,
        "sensor_observation_source": SYNTHETIC_SENSOR_SOURCE,
    }


def sensor_observable_errors(S_hat, *, gyro_obs, q_obs, dq_obs, output_std, error_floor):
    if output_std.shape != (36,) or error_floor.shape != (36,):
        raise ValueError("Sensor objective requires original 36-channel std/floors")
    _, R, _, w, q, dq = S_hat
    for name, observation, prediction, size in (("gyro", gyro_obs, w, 3), ("q", q_obs, q, 12), ("dq", dq_obs, dq, 12)):
        if observation.shape != prediction.shape or observation.shape[-1] != size:
            raise ValueError(f"Mismatched {name} observation/prediction shape")
    residual = torch.cat((body_gyro(R, w) - gyro_obs.detach(), q - q_obs.detach(), dq - dq_obs.detach()), -1)
    std = torch.maximum(output_std.detach(), error_floor.detach())[9:36]
    return (residual / std).square().sum(-1) / 36


def trajectory_errors(model, S_hat, true_flat_states, *, objective=ORIGINAL, observations=None):
    if objective == ORIGINAL:
        return model.errors(S_hat, true_flat_states)
    if objective != SENSOR_OBSERVABLE:
        raise ValueError(f"Unknown objective {objective!r}")
    obs = observations if observations is not None else synthetic_sensor_observations(true_flat_states)
    return sensor_observable_errors(
        S_hat,
        gyro_obs=obs.gyro_obs,
        q_obs=obs.q_obs,
        dq_obs=obs.dq_obs,
        output_std=model.out_norm.std(),
        error_floor=model.error_floor,
    )
