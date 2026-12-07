# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415

"""The fixed parameter-conditioned NeRD transition used by this example.

Importing this module needs neither Torch nor a simulator. Constructing a model
requires the custom IsaacLab state math and PhysicsNeMo ParallelNeRD runtime.
The transition consumes the complete 71-component simulator state, including
privileged root pose and velocity. Sensor-only scoring does not change that
input or the privileged first-frame rollout initialization.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from .parameters import DIM

__all__ = ["ParamWorldModel", "load_world_model", "rmse_parts"]  # noqa: F822 -- lazy optional runtime

PARAMETER_COUNT = 3_713_436
_ROOT_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3
_ERROR_FLOOR = _ROOT_FLOOR + (0.003,) * 29 + (0.05,) * 29


@lru_cache(maxsize=1)
def _runtime():
    import torch
    from isaaclab_rl.supermimic import networks
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    return torch, networks, unflatten_state


@lru_cache(maxsize=1)
def _model_class():
    torch, networks, unflatten_state = _runtime()
    from physicsnemo_robotics.models.parallel_nerd import ParallelNeRD

    class ParamWorldModel(torch.nn.Module):
        """Baseline one-frame ParallelNeRD, with fixed 2 ms transition timing."""

        def __init__(
            self,
            theta_dim=DIM,
            *,
            amp_dtype="bfloat16",
            floor_scale=0.1,
            architecture="baseline",
            physics_dt=0.002,
            control_dt=0.02,
        ):
            super().__init__()
            if theta_dim != DIM or architecture != "baseline":
                raise ValueError("Only the baseline 326-parameter world model is supported")
            if not math.isclose(float(floor_scale), 0.1, rel_tol=0, abs_tol=1e-8):
                raise ValueError("The 2 ms world model requires error-floor scale 0.1")
            if physics_dt != 0.002 or control_dt != 0.02:
                raise ValueError("World-model physics/control timing must be 2 ms/20 ms")
            if isinstance(amp_dtype, str):
                if amp_dtype not in ("bfloat16", "float32"):
                    raise ValueError("amp_dtype must be bfloat16, float32, or None")
                amp_dtype = getattr(torch, amp_dtype)
            self.architecture, self.theta_dim = architecture, theta_dim
            self.floor_scale, self.amp_dtype = float(floor_scale), amp_dtype
            self.physics_dt, self.control_dt = physics_dt, control_dt
            self.input_dim = networks.INV_DIM + 29 + theta_dim
            self.net = ParallelNeRD(self.input_dim, networks.WM_OUT, temporal_attention_spans=(1, 1, 1, 1))
            if sum(p.numel() for p in self.net.parameters()) != PARAMETER_COUNT:
                raise RuntimeError("ParallelNeRD runtime does not match the 3,713,436-parameter baseline")
            torch.nn.init.zeros_(self.net.head_output.weight)
            torch.nn.init.zeros_(self.net.head_output.bias)
            self.in_norm = networks.RunningNorm(self.input_dim)
            self.out_norm = networks.RunningNorm(networks.WM_OUT, eps=1e-4)
            self.register_buffer("error_floor", torch.tensor(_ERROR_FLOOR) * floor_scale)

        def model_config(self):
            """Return JSON-safe settings needed to reconstruct this transition."""
            dtype = None if self.amp_dtype is None else str(self.amp_dtype).removeprefix("torch.")
            return {
                "architecture": self.architecture,
                "theta_dim": self.theta_dim,
                "amp_dtype": dtype,
                "floor_scale": self.floor_scale,
                "physics_dt": self.physics_dt,
                "control_dt": self.control_dt,
            }

        def trainable_parameters(self):
            yield from self.net.parameters()

        def inputs(self, state, action, theta):
            return torch.cat((networks.invariant_features(state), action, theta), -1)

        def step(self, state, action, theta):
            tokens = self.in_norm(self.inputs(state, action, theta)).unsqueeze(-2)
            increment = networks.run_network(self.net, tokens, self.amp_dtype).squeeze(-2)
            return networks.apply_difference(state, increment * self.out_norm.std() + self.out_norm.mean)

        def rollout(self, state0, actions, theta):
            """Predict every 2 ms state from full flat states and action29 rows."""
            state = unflatten_state(state0)
            predictions = []
            for step in range(actions.shape[1]):
                state = self.step(state, actions[:, step], theta)
                predictions.append(state)
            return tuple(torch.stack([item[i] for item in predictions], 1) for i in range(len(state)))

        def errors(self, prediction, reference):
            """Return the unchanged full 70-channel world-model training loss."""
            scale = torch.maximum(self.out_norm.std(), self.error_floor)
            return ((networks.state_difference(unflatten_state(reference), prediction) / scale) ** 2).mean(-1)

        def sensor_errors(self, prediction, *, gyro_obs, q_obs, dq_obs):
            from .objective import sensor_observable_errors

            return sensor_observable_errors(
                prediction,
                gyro_obs=gyro_obs,
                q_obs=q_obs,
                dq_obs=dq_obs,
                output_std=self.out_norm.std(),
                error_floor=self.error_floor,
            )

    return ParamWorldModel


def __getattr__(name):
    if name == "ParamWorldModel":
        return _model_class()
    raise AttributeError(name)


def load_world_model(path: str | Path, device="cpu", *, freeze=True, amp_dtype="checkpoint"):
    """Load strict baseline weights, including the original unversioned checkpoint.

    Missing ``model_config`` means the original baseline with bfloat16 network
    execution, 2 ms physics, 20 ms controls, and a 0.1 error-floor scale. The
    complete state dict, including normalizers and floors, is always required.
    """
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
    config.update(checkpoint.get("model_config", {}))
    timing = checkpoint.get("timing", {})
    if timing.get("physics_dt", timing.get("simulation_dt", 0.002)) != 0.002 or timing.get("control_dt", 0.02) != 0.02:
        raise ValueError("Checkpoint timing differs from 2 ms/20 ms")
    if amp_dtype != "checkpoint":
        config["amp_dtype"] = amp_dtype
    model = _model_class()(**config)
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
