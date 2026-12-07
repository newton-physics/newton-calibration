# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep the optional model dependency at its execution boundary.

"""Parameter-conditioned ParallelNeRD for the fixed-base Franka FR3 arm.

Each fine-step transition maps fourteen encoder observables, seven absolute
encoder targets and 77 physical parameters to fourteen state increments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from .data import CONTROL_DT, PHYSICS_DT, sampling_timing, timing_metadata
from .params import DIM
from .state import (
    ACTION_DIM,
    INV_DIM,
    STATE_DIM,
    WM_OUT,
    apply_difference,
    invariant_features,
    state_difference,
    unflatten_state,
)

ARCHITECTURES = ("baseline",)
ERROR_FLOOR = torch.tensor((0.003,) * 7 + (0.05,) * 7)


class RunningNorm(nn.Module):
    """Accumulate training-only feature or state-increment statistics."""

    def __init__(self, dim, *, max_count=2e8, eps=1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        x = x[torch.isfinite(x).all(-1)]
        if self.count >= self.max_count or not len(x):
            return
        n, mean, var = len(x), x.mean(0), x.var(0, unbiased=False)
        total, delta = self.count + n, mean - self.mean
        self.mean += delta * n / total
        self.var = (self.var * self.count + var * n + delta.square() * self.count * n / total) / total
        self.count.copy_(total)

    def std(self):
        return (self.var + self.eps**2).sqrt()

    def forward(self, x):
        return (x - self.mean) / self.std()


class ParamWorldModel(nn.Module):
    """Predict encoder position [rad] and velocity [rad/s] increments."""

    def __init__(
        self,
        theta_dim=DIM,
        *,
        amp_dtype=torch.bfloat16,
        floor_scale=0.1,
        architecture="baseline",
        physics_dt=PHYSICS_DT,
        control_dt=CONTROL_DT,
        morphology="franka",
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        input_dim=INV_DIM + ACTION_DIM + DIM,
        output_dim=WM_OUT,
    ):
        super().__init__()
        expected_dims = (DIM, STATE_DIM, ACTION_DIM, INV_DIM + ACTION_DIM + DIM, WM_OUT)
        if (theta_dim, state_dim, action_dim, input_dim, output_dim) != expected_dims or morphology != "franka":
            raise ValueError("Franka world model requires native state14/action7/theta77 dimensions")
        if architecture not in ARCHITECTURES or not math.isfinite(floor_scale) or floor_scale <= 0:
            raise ValueError("Invalid Franka world-model constructor")
        if amp_dtype not in (None, torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Unsupported Franka world-model AMP dtype")
        self.physics_dt, self.control_dt, _ = sampling_timing(physics_dt, control_dt)
        self.theta_dim, self.amp_dtype = int(theta_dim), amp_dtype
        self.architecture, self.floor_scale = architecture, float(floor_scale)
        self.input_dim = input_dim
        from physicsnemo_robotics.models.parallel_nerd import ParallelNeRD

        self.net = ParallelNeRD(self.input_dim, WM_OUT, temporal_attention_spans=(1, 1, 1, 1))
        nn.init.zeros_(self.net.head_output.weight)
        nn.init.zeros_(self.net.head_output.bias)
        self.in_norm = RunningNorm(self.input_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)
        self.register_buffer("error_floor", ERROR_FLOOR.clone() * self.floor_scale)

    def model_config(self):
        return {
            "morphology": "franka",
            "architecture": self.architecture,
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
            "input_dim": self.input_dim,
            "output_dim": WM_OUT,
            "theta_dim": self.theta_dim,
            "amp_dtype": None if self.amp_dtype is None else str(self.amp_dtype).removeprefix("torch."),
            "floor_scale": self.floor_scale,
            "physics_dt": self.physics_dt,
            "control_dt": self.control_dt,
        }

    def trainable_parameters(self):
        yield from self.net.parameters()

    def inputs(self, state, action, theta):
        features = invariant_features(state)
        if features.shape[-1] != STATE_DIM or action.shape[-1] != ACTION_DIM or theta.shape[-1] != DIM:
            raise ValueError("Franka world-model state/action/theta dimensional mismatch")
        return torch.cat((features, action, theta), dim=-1)

    def step(self, state, action, theta):
        tokens = self.in_norm(self.inputs(state, action, theta)).unsqueeze(-2)
        if self.amp_dtype in (None, torch.float32) or tokens.device.type != "cuda":
            prediction = self.net(tokens).float().squeeze(-2)
        else:
            with torch.autocast("cuda", dtype=self.amp_dtype):
                prediction = self.net(tokens).float().squeeze(-2)
        return apply_difference(state, prediction * self.out_norm.std() + self.out_norm.mean)

    def rollout(self, initial, actions, theta):
        if actions.ndim != 3 or actions.shape[1] < 1 or actions.shape[-1] != ACTION_DIM:
            raise ValueError("Franka rollout requires (batch, positive time, 7) actions")
        state, predictions = unflatten_state(initial), []
        for step in range(actions.shape[1]):
            state = self.step(state, actions[:, step], theta)
            predictions.append(state)
        return tuple(torch.stack([prediction[i] for prediction in predictions], dim=1) for i in range(2))

    def forward(self, initial, actions, theta):
        return self.rollout(initial, actions, theta)

    def errors(self, prediction, target):
        std = torch.maximum(self.out_norm.std(), self.error_floor)
        return (state_difference(unflatten_state(target), prediction) / std).square().mean(-1)

    def sensor_errors(self, prediction, *, q_obs, dq_obs):
        """Return normalized encoder loss with detached observation targets."""
        q, dq = prediction
        if q_obs.shape != q.shape or dq_obs.shape != dq.shape or q.shape[-1] != ACTION_DIM:
            raise ValueError("Mismatched Franka encoder observation/prediction shape")
        residual = torch.cat((q - q_obs.detach(), dq - dq_obs.detach()), dim=-1)
        std = torch.maximum(self.out_norm.std().detach(), self.error_floor.detach())
        return (residual / std).square().mean(-1)


def load_world_model(path: str | Path, device="cpu", *, physics_dt=None, control_dt=None):
    """Load a Franka checkpoint bound to its morphology and sampling rate."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1 or checkpoint.get("morphology") != "franka":
        raise ValueError("A versioned Franka checkpoint is required; other robot weights are forbidden")
    if not isinstance(checkpoint.get("model_config"), Mapping):
        raise ValueError("Franka checkpoint requires a model configuration")
    config = dict(checkpoint["model_config"])
    dimensions = {
        "morphology": "franka",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "input_dim": INV_DIM + ACTION_DIM + DIM,
        "output_dim": WM_OUT,
        "theta_dim": DIM,
    }
    if any(config.get(key) != value for key, value in dimensions.items()):
        raise ValueError("Franka checkpoint morphology/dimensions differ from the native robot")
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
            raise ValueError(f"Checkpoint {name} differs from the selected robot profile")
    dtype = config.get("amp_dtype")
    if dtype is not None:
        dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if dtype not in dtypes:
            raise ValueError("Unsupported checkpoint AMP dtype")
        config["amp_dtype"] = dtypes[dtype]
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
    q, dq = unflatten_state(target)
    q_hat, dq_hat = prediction
    return {"joint_pos": (q_hat - q).square().mean(-1), "joint_vel": (dq_hat - dq).square().mean(-1)}
