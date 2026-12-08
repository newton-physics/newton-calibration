# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional Torch and ParallelNeRD imports at execution boundaries.

"""Generic state spaces, conditional ParallelNeRD world models, and dense loss.

Nothing in this module assumes a specific robot morphology, coordinate frame,
or simulator. Systems with vector states can use :class:`EuclideanStateSpace`
directly; systems with Lie-group or partial-observation semantics supply a
subclass of :class:`StateSpace`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


class StateSpace(ABC):
    """Abstract state algebra and observation objective for any dynamical system.

    Experimental: this base class may change without a deprecation period.
    Subclasses define how flat state vectors are converted to structured states,
    how frame-local or Euclidean increments are computed and integrated, and
    how identification residuals are scored against observed trajectories.
    """

    state_dim: int
    feature_dim: int
    increment_dim: int
    error_floor: tuple[float, ...]
    observation_channels: int
    loss_denominator: int

    @abstractmethod
    def unflatten(self, flat_state: Any) -> Any:
        """Convert a flat state tensor ``[..., state_dim]`` to the state algebra."""

    @abstractmethod
    def invariant_features(self, state: Any) -> Any:
        """Map a state in the algebra to world-model input features ``[..., feature_dim]``."""

    @abstractmethod
    def state_difference(self, initial: Any, following: Any) -> Any:
        """Return the state increment from ``initial`` to ``following`` ``[..., increment_dim]``."""

    @abstractmethod
    def apply_difference(self, state: Any, difference: Any) -> Any:
        """Integrate ``difference`` ``[..., increment_dim]`` onto ``state``."""

    def observation_errors(
        self,
        prediction: Any,
        reference: Any,
        *,
        output_std: Any,
        error_floor: Any,
    ) -> Any:
        """Return per-step normalized identification loss over observed channels."""
        import torch

        scale = torch.maximum(output_std.detach(), error_floor.detach())
        diff = self.state_difference(self.unflatten(reference.detach()), prediction)
        return (diff / scale).square().sum(-1) / self.loss_denominator

    def rmse_parts(self, prediction: Any, reference: Any) -> dict[str, Any]:
        """Return named per-step squared errors for training diagnostics."""
        diff = self.state_difference(self.unflatten(reference), prediction)
        return {"state": diff.square().mean(-1)}


class EuclideanStateSpace(StateSpace):
    """Vector-space state algebra for fixed-base, joint-space, or generic ODE systems.

    Experimental: this class may change without a deprecation period.

    Args:
        state_dim: Total dimension of the flat state vector.
        error_floor: Per-channel minimum normalization floor (length ``state_dim``)
            or a single positive scalar broadcast across all channels.
        observation_indices: Optional integer sequence selecting observed channels
            for SysID scoring. When ``None``, all ``state_dim`` channels are scored.
        loss_denominator: Positive divisor applied to the summed squared normalized
            residuals. Defaults to ``state_dim``.
        metric_slices: Optional mapping from diagnostic metric name to a channel
            slice used by :meth:`rmse_parts`.
    """

    def __init__(
        self,
        state_dim: int,
        *,
        error_floor: float | Sequence[float] = 1e-2,
        observation_indices: Sequence[int] | None = None,
        loss_denominator: int | None = None,
        metric_slices: Mapping[str, slice] | None = None,
    ) -> None:
        if isinstance(state_dim, bool) or not isinstance(state_dim, int) or state_dim < 1:
            raise ValueError("state_dim must be a positive integer")
        if isinstance(error_floor, (int, float)) and not isinstance(error_floor, bool):
            floors = (float(error_floor),) * state_dim
        else:
            floors = tuple(float(value) for value in error_floor)
        if len(floors) != state_dim or any(not math.isfinite(value) or value <= 0 for value in floors):
            raise ValueError("error_floor must provide positive finite values matching state_dim")
        if observation_indices is None:
            indices: tuple[int, ...] | None = None
            obs_count = state_dim
        else:
            indices = tuple(int(i) for i in observation_indices)
            if not indices or any(not 0 <= i < state_dim for i in indices) or len(set(indices)) != len(indices):
                raise ValueError("observation_indices must contain unique indices in [0, state_dim)")
            obs_count = len(indices)
        denom = state_dim if loss_denominator is None else loss_denominator
        if isinstance(denom, bool) or not isinstance(denom, int) or denom < obs_count:
            raise ValueError("loss_denominator must be an integer >= observation_channels")
        self.state_dim = state_dim
        self.feature_dim = state_dim
        self.increment_dim = state_dim
        self.error_floor = floors
        self.observation_indices = indices
        self.observation_channels = obs_count
        self.loss_denominator = denom
        self.metric_slices = dict(metric_slices or {})

    def unflatten(self, flat_state: Any) -> Any:
        if flat_state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state width {self.state_dim}, got {flat_state.shape}")
        return flat_state

    def invariant_features(self, state: Any) -> Any:
        return state

    def state_difference(self, initial: Any, following: Any) -> Any:
        return following - initial

    def apply_difference(self, state: Any, difference: Any) -> Any:
        if difference.shape[-1] != self.increment_dim:
            raise ValueError(f"Expected increment width {self.increment_dim}, got {difference.shape}")
        return state + difference

    def observation_errors(
        self,
        prediction: Any,
        reference: Any,
        *,
        output_std: Any,
        error_floor: Any,
    ) -> Any:
        import torch

        residual = prediction - reference.detach()
        scale = torch.maximum(output_std.detach(), error_floor.detach())
        if self.observation_indices is not None:
            index = torch.as_tensor(self.observation_indices, dtype=torch.long, device=residual.device)
            residual = residual.index_select(-1, index)
            scale = scale.index_select(-1, index)
        return (residual / scale).square().sum(-1) / self.loss_denominator

    def rmse_parts(self, prediction: Any, reference: Any) -> dict[str, Any]:
        if not self.metric_slices:
            return super().rmse_parts(prediction, reference)
        diff_sq = (prediction - reference).square()
        return {name: diff_sq[..., region].mean(-1) for name, region in self.metric_slices.items()}


def _resolve_amp_dtype(amp_dtype: Any) -> Any:
    import torch

    if amp_dtype is None:
        return None
    if isinstance(amp_dtype, str):
        mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if amp_dtype not in mapping:
            raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")
        return mapping[amp_dtype]
    if amp_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")
    return amp_dtype


def create_world_model(
    state_space: StateSpace,
    *,
    action_dim: int,
    parameter_dim: int,
    floor_scale: float = 0.1,
    amp_dtype: Any = "bfloat16",
    physics_dt: float = 0.002,
    control_dt: float = 0.02,
    temporal_attention_spans: Sequence[int] = (1, 1, 1, 1),
    system_name: str | None = None,
) -> Any:
    """Create an experimental parameter-conditioned ParallelNeRD world model.

    The returned ``torch.nn.Module`` exposes ``net``, ``in_norm``, ``out_norm``,
    and ``error_floor`` buffers so checkpoints are portable across systems while
    retaining exact compatibility with existing ParallelNeRD weights.

    Args:
        state_space: System state algebra and observation scoring contract.
        action_dim: Dimension of the control input vector.
        parameter_dim: Dimension of the normalized physical parameter vector.
        floor_scale: Positive multiplier applied to ``state_space.error_floor``.
        amp_dtype: Optional CUDA autocast dtype (``"bfloat16"``, ``"float16"``,
            ``"float32"``, a ``torch.dtype``, or ``None``).
        physics_dt: Fine simulation / transition step interval [s].
        control_dt: Held-action control period [s], an integer multiple of ``physics_dt``.
        temporal_attention_spans: ParallelNeRD attention span tuple.
        system_name: Optional label recorded in :meth:`model_config`.

    Returns:
        An initialized ``torch.nn.Module`` implementing ``inputs``, ``step``,
        ``rollout``, ``errors``, ``observation_errors``, ``trainable_parameters``,
        and ``model_config``.
    """
    import torch
    from physicsnemo_robotics.models.parallel_nerd import ParallelNeRD
    from torch import nn

    if not isinstance(state_space, StateSpace):
        raise TypeError("state_space must be a StateSpace instance")
    for name, value in (("action_dim", action_dim), ("parameter_dim", parameter_dim)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(floor_scale, bool) or not math.isfinite(floor_scale) or floor_scale <= 0:
        raise ValueError("floor_scale must be finite and positive")
    for name, value in (("physics_dt", physics_dt), ("control_dt", control_dt)):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    ratio = control_dt / physics_dt
    if not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9) or ratio < 1:
        raise ValueError("control_dt must be a positive integer multiple of physics_dt")
    resolved_amp = _resolve_amp_dtype(amp_dtype)
    spans = tuple(int(span) for span in temporal_attention_spans)

    class RunningNorm(nn.Module):
        """Accumulate running mean and variance without gradients."""

        def __init__(self, dim: int, *, max_count: float = 2e8, eps: float = 1e-2) -> None:
            super().__init__()
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("var", torch.ones(dim))
            self.register_buffer("count", torch.zeros(()))
            self.max_count = max_count
            self.eps = eps

        @torch.no_grad()
        def update(self, x: torch.Tensor) -> None:
            x = x.reshape(-1, x.shape[-1]).float()
            x = x[torch.isfinite(x).all(-1)]
            if self.count >= self.max_count or not len(x):
                return
            n = len(x)
            mean = x.mean(0)
            var = x.var(0, unbiased=False)
            total = self.count + n
            delta = mean - self.mean
            self.mean += delta * n / total
            self.var = (self.var * self.count + var * n + delta.square() * self.count * n / total) / total
            self.count.copy_(total)

        def std(self) -> torch.Tensor:
            return (self.var + self.eps**2).sqrt()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x - self.mean) / self.std()

    class ConditionalWorldModel(nn.Module):
        """Autoregressive parameter-conditioned transition model."""

        def __init__(self) -> None:
            super().__init__()
            self.state_space = state_space
            self.system_name = system_name
            self.state_dim = state_space.state_dim
            self.action_dim = action_dim
            self.theta_dim = parameter_dim
            self.input_dim = state_space.feature_dim + action_dim + parameter_dim
            self.output_dim = state_space.increment_dim
            self.floor_scale = float(floor_scale)
            self.amp_dtype = resolved_amp
            self.physics_dt = float(physics_dt)
            self.control_dt = float(control_dt)
            self.architecture = "baseline"
            self.temporal_attention_spans = spans
            self.net = ParallelNeRD(self.input_dim, self.output_dim, temporal_attention_spans=spans)
            nn.init.zeros_(self.net.head_output.weight)
            nn.init.zeros_(self.net.head_output.bias)
            self.in_norm = RunningNorm(self.input_dim)
            self.out_norm = RunningNorm(self.output_dim, eps=1e-4)
            self.register_buffer(
                "error_floor",
                torch.tensor(state_space.error_floor, dtype=torch.float32) * self.floor_scale,
            )

        def model_config(self) -> dict[str, Any]:
            dtype = None if self.amp_dtype is None else str(self.amp_dtype).removeprefix("torch.")
            config: dict[str, Any] = {
                "architecture": self.architecture,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "input_dim": self.input_dim,
                "output_dim": self.output_dim,
                "theta_dim": self.theta_dim,
                "amp_dtype": dtype,
                "floor_scale": self.floor_scale,
                "physics_dt": self.physics_dt,
                "control_dt": self.control_dt,
            }
            if self.system_name is not None:
                config["system"] = self.system_name
            return config

        def trainable_parameters(self):
            yield from self.net.parameters()

        def inputs(self, state: Any, action: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
            features = self.state_space.invariant_features(state)
            if (
                features.shape[-1] != self.state_space.feature_dim
                or action.shape[-1] != self.action_dim
                or theta.shape[-1] != self.theta_dim
            ):
                raise ValueError("World-model state/action/parameter dimensional mismatch")
            return torch.cat((features, action, theta), dim=-1)

        def step(self, state: Any, action: torch.Tensor, theta: torch.Tensor) -> Any:
            tokens = self.in_norm(self.inputs(state, action, theta)).unsqueeze(-2)
            if self.amp_dtype in (None, torch.float32) or tokens.device.type != "cuda":
                prediction = self.net(tokens).float().squeeze(-2)
            else:
                with torch.autocast("cuda", dtype=self.amp_dtype):
                    prediction = self.net(tokens).float().squeeze(-2)
            return self.state_space.apply_difference(state, prediction * self.out_norm.std() + self.out_norm.mean)

        def rollout(self, initial: torch.Tensor, actions: torch.Tensor, theta: torch.Tensor) -> Any:
            if actions.ndim != 3 or actions.shape[1] < 1 or actions.shape[-1] != self.action_dim:
                raise ValueError(f"Rollout requires (batch, positive time, {self.action_dim}) actions")
            state = self.state_space.unflatten(initial)
            predictions = []
            for step_index in range(actions.shape[1]):
                state = self.step(state, actions[:, step_index], theta)
                predictions.append(state)
            if isinstance(predictions[0], tuple):
                return tuple(torch.stack([item[i] for item in predictions], dim=1) for i in range(len(predictions[0])))
            return torch.stack(predictions, dim=1)

        def forward(self, initial: torch.Tensor, actions: torch.Tensor, theta: torch.Tensor) -> Any:
            return self.rollout(initial, actions, theta)

        def errors(self, prediction: Any, target: torch.Tensor) -> torch.Tensor:
            scale = torch.maximum(self.out_norm.std(), self.error_floor)
            diff = self.state_space.state_difference(self.state_space.unflatten(target), prediction)
            return (diff / scale).square().mean(-1)

        def observation_errors(self, prediction: Any, reference: torch.Tensor) -> torch.Tensor:
            return self.state_space.observation_errors(
                prediction,
                reference,
                output_std=self.out_norm.std(),
                error_floor=self.error_floor,
            )

    return ConditionalWorldModel()


def dense_world_model_loss(
    model: Any,
    data: Any,
    trajectories: Any,
    starts: Any,
    theta: Any,
    device: Any,
    *,
    window: int = 32,
    grad: bool = False,
    chunk: int = 512,
) -> float:
    """Evaluate a chunked dense rollout loss and optionally backpropagate into ``theta``.

    Experimental: this callable may change without a deprecation period.
    With ``grad=True``, each chunk backpropagates its sum divided by the total
    number of windows so memory stays bounded while the gradient matches the
    full batch mean. The caller owns zeroing ``theta.grad``.

    Args:
        model: Frozen world model exposing ``rollout`` and ``observation_errors``
            (or ``errors`` as fallback).
        data: Dataset exposing ``gather(trajectories, starts, window)`` returning
            ``(states, actions, config_ids)`` with ``states`` shape
            ``(batch, window + 1, state_dim)`` and ``actions`` shape
            ``(batch, window, action_dim)``.
        trajectories: One-dimensional integer trajectory indices.
        starts: One-dimensional integer start step indices.
        theta: Normalized parameter tensor of shape ``(parameter_dim,)``.
        device: Torch execution device.
        window: Rollout horizon in fine steps.
        grad: When ``True``, accumulate gradients into ``theta``.
        chunk: Maximum number of windows evaluated simultaneously.

    Returns:
        Mean summed normalized loss across the requested windows.
    """
    import torch

    trajectories = np.asarray(trajectories)
    starts = np.asarray(starts)
    if len(trajectories) == 0 or starts.shape != trajectories.shape or chunk < 1:
        raise ValueError("A nonempty window batch and positive chunk size are required")
    score = getattr(model, "observation_errors", None) or model.errors
    total = 0.0
    with torch.set_grad_enabled(grad):
        for first in range(0, len(trajectories), chunk):
            states, actions, _ = data.gather(trajectories[first : first + chunk], starts[first : first + chunk], window)
            states_t = torch.from_numpy(np.ascontiguousarray(states)).to(device)
            actions_t = torch.from_numpy(np.ascontiguousarray(actions)).to(device)
            prediction = model.rollout(states_t[:, 0], actions_t, theta.expand(len(states_t), -1))
            values = score(prediction, states_t[:, 1:]).sum(1)
            if grad:
                (values.sum() / len(trajectories)).backward()
            total += float(values.detach().sum())
    result = total / len(trajectories)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite dense world-model loss")
    return result
