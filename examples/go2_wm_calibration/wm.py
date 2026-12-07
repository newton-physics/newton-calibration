# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Go2 parameter-conditioned ParallelNeRD with native quadruped dimensions.

Use frame-local increments and invariant features with twelve joints and
dynamically laid out Go2 parameters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from .data import CONTROL_DT, PHYSICS_DT, sampling_timing, timing_metadata
from .state import (
    ACTION_DIM,
    INV_DIM,
    WM_OUT,
    apply_difference,
    invariant_features,
    so3_log,
    state_difference,
    unflatten_state,
)

ARCHITECTURES = ("baseline",)
ERROR_FLOOR = torch.tensor((0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3 + (0.003,) * 12 + (0.05,) * 12)


class RunningNorm(nn.Module):
    """Accumulate the fixed feature and output normalization statistics."""

    def __init__(self, dim, max_count=2e8, eps=1e-2):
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
    def __init__(
        self,
        theta_dim=None,
        amp_dtype=torch.bfloat16,
        floor_scale=0.1,
        architecture="baseline",
        physics_dt=PHYSICS_DT,
        control_dt=CONTROL_DT,
    ):
        super().__init__()
        self.physics_dt, self.control_dt, _ = sampling_timing(physics_dt, control_dt)
        from physicsnemo_robotics.models.parallel_nerd import ParallelNeRD

        if theta_dim is None:
            from .params import DIM

            theta_dim = DIM
        if architecture not in ARCHITECTURES or theta_dim <= 0 or floor_scale <= 0:
            raise ValueError("Invalid Go2 world-model constructor")
        self.theta_dim, self.amp_dtype = int(theta_dim), amp_dtype
        self.architecture, self.floor_scale = architecture, float(floor_scale)
        self.input_dim = INV_DIM + ACTION_DIM + self.theta_dim
        self.net = ParallelNeRD(self.input_dim, WM_OUT, temporal_attention_spans=(1, 1, 1, 1))
        nn.init.zeros_(self.net.head_output.weight)
        nn.init.zeros_(self.net.head_output.bias)
        self.in_norm, self.out_norm = RunningNorm(self.input_dim), RunningNorm(WM_OUT, eps=1e-4)
        self.register_buffer("error_floor", ERROR_FLOOR.clone() * floor_scale)

    def model_config(self):
        return {
            "architecture": self.architecture,
            "theta_dim": self.theta_dim,
            "amp_dtype": None if self.amp_dtype is None else str(self.amp_dtype).removeprefix("torch."),
            "floor_scale": self.floor_scale,
            "physics_dt": self.physics_dt,
            "control_dt": self.control_dt,
        }

    def trainable_parameters(self):
        yield from self.net.parameters()

    def inputs(self, S, a, theta):
        if a.shape[-1] != ACTION_DIM or theta.shape[-1] != self.theta_dim:
            raise ValueError("Go2 WM action/theta dimensional mismatch")
        return torch.cat((invariant_features(S), a, theta), -1)

    def step(self, S, a, theta):
        tokens = self.in_norm(self.inputs(S, a, theta)).unsqueeze(-2)
        if self.amp_dtype is None or tokens.device.type != "cuda":
            y = self.net(tokens).float().squeeze(-2)
        else:
            with torch.autocast("cuda", dtype=self.amp_dtype):
                y = self.net(tokens).float().squeeze(-2)
        return apply_difference(S, y * self.out_norm.std() + self.out_norm.mean)

    def rollout(self, s0, a, theta):
        if a.ndim != 3 or a.shape[1] < 1:
            raise ValueError("Go2 rollout requires (batch, positive time, 12) actions")
        S, predictions = unflatten_state(s0), []
        for j in range(a.shape[1]):
            S = self.step(S, a[:, j], theta)
            predictions.append(S)
        return tuple(torch.stack([p[i] for p in predictions], 1) for i in range(6))

    def forward(self, s0, a, theta):
        return self.rollout(s0, a, theta)

    def errors(self, S_hat, s_true):
        std = torch.maximum(self.out_norm.std(), self.error_floor)
        return (state_difference(unflatten_state(s_true), S_hat) / std).square().mean(-1)

    def sensor_errors(self, S_hat, *, gyro_obs, q_obs, dq_obs):
        from .objectives import sensor_observable_errors

        return sensor_observable_errors(
            S_hat,
            gyro_obs=gyro_obs,
            q_obs=q_obs,
            dq_obs=dq_obs,
            output_std=self.out_norm.std(),
            error_floor=self.error_floor,
        )


def load_world_model(path: str | Path, device="cpu", *, physics_dt=None, control_dt=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("morphology") != "go2" or not isinstance(checkpoint.get("model_config"), Mapping):
        raise ValueError("A versioned Go2 checkpoint is required; G1 weights are forbidden")
    config = dict(checkpoint["model_config"])
    for name, native in (("physics_dt", PHYSICS_DT), ("control_dt", CONTROL_DT)):
        alias = config.pop(name + "_s", None)
        if alias is not None and name in config and alias != config[name]:
            raise ValueError(f"Checkpoint has conflicting {name} bindings")
        if name not in config and alias is None:
            raise ValueError(f"Checkpoint requires explicit {name}; historical sampling rates cannot be inferred")
        config[name] = config.get(name, alias)
        try:
            valid = math.isfinite(float(config[name])) and math.isclose(
                float(config[name]), native, rel_tol=0.0, abs_tol=1e-12
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"Checkpoint {name} has an incompatible sampling rate")
    expected_timing = timing_metadata(config["physics_dt"], config["control_dt"])
    for key, value in expected_timing.items():
        if key in checkpoint and checkpoint[key] != value:
            raise ValueError(f"Checkpoint {key} differs from its model configuration")
    for name in ("physics_dt", "control_dt"):
        if name in checkpoint and checkpoint[name] != config[name]:
            raise ValueError(f"Checkpoint has conflicting {name} bindings")
    for name, expected in (("physics_dt", physics_dt), ("control_dt", control_dt)):
        if expected is not None and config[name] != expected:
            raise ValueError(f"Checkpoint {name} differs from selected robot profile; incompatible sampling rate")
    dtype = config.get("amp_dtype")
    if dtype is not None:
        config["amp_dtype"] = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model = ParamWorldModel(**config)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


def assert_model_timing(model, data):
    """Reject applying a learned fine-step transition at another sample rate."""
    expected = timing_metadata(data.physics_dt, data.control_dt)
    actual = timing_metadata(model.physics_dt, model.control_dt)
    if actual != expected:
        raise ValueError(f"World-model/data sampling mismatch: model={actual}, data={expected}")
    return expected


def rmse_parts(S_hat, s_true):
    p, R, v, w, q, dq = unflatten_state(s_true)
    ph, Rh, vh, wh, qh, dqh = S_hat
    return {
        "joint_pos": (qh - q).square().mean(-1),
        "joint_vel": (dqh - dq).square().mean(-1),
        "root_pos": (ph - p).square().sum(-1),
        "root_ori": so3_log(R.transpose(-1, -2) @ Rh).square().sum(-1),
        "root_lin_vel": (vh - v).square().sum(-1),
        "root_ang_vel": (wh - w).square().sum(-1),
    }
