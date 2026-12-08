# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent, contact-free revolute joints in one Featherstone model."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import newton
import numpy as np
import warp as wp

from newton_calibration import Asset, BatchEnvironment, BatchResult, Environment, LevenbergMarquardt, Template, Trace

GAINS = ("joint_target_ke", "joint_target_kd")
INERTIA = 0.05
DT = 0.005
SCALE = 0.01
TRAIN = {"q0": 0.55, "v0": 0.0, "target": 0.0, "seed": 1}
HOLDOUT = {"q0": -0.22, "v0": 0.45, "target": 0.32, "seed": 2}


class Hinges(BatchEnvironment):
    def __init__(
        self,
        values: Sequence[Mapping[str, float]],
        settings: Mapping[str, Any],
        dt: float,
        *,
        differentiable: bool = False,
    ) -> None:
        self.dt = dt
        self.differentiable = differentiable
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for params in values:
            link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * params["inertia"]))
            joint = builder.add_joint_revolute(
                -1,
                link,
                axis=(0.0, 0.0, 1.0),
                target_q=settings["target"],
                target_ke=params[GAINS[0]],
                target_kd=params[GAINS[1]],
                damping=0.0,
                armature=0.0,
                limit_lower=-10.0,
                limit_upper=10.0,
            )
            builder.add_articulation([joint])
            builder.joint_q[-1], builder.joint_qd[-1] = settings["q0"], settings["v0"]
        self.model = builder.finalize(requires_grad=differentiable)
        self.solver = newton.solvers.SolverFeatherstone(self.model, angular_damping=0.0)
        columns = [getattr(self.model, name).numpy() for name in GAINS]
        columns.append(self.model.body_inertia.numpy()[:, 2, 2])
        self.applied_parameters = [
            dict(zip((*GAINS, "inertia"), map(float, row), strict=True)) for row in zip(*columns, strict=True)
        ]

    def angles(self, times: np.ndarray, *, deadline: float | None = None) -> list[wp.array[float]]:
        indices = np.rint(times / self.dt).astype(int)
        if (
            indices[0] <= 0
            or np.any(np.diff(indices) <= 0)
            or not np.allclose(times, indices * self.dt, rtol=0, atol=1.0e-10)
        ):
            raise ValueError("sample times must increase on the integrator grid")
        control, state, spare = self.model.control(), self.model.state(), self.model.state()
        samples = []
        sample_steps = set(indices)
        for step in range(1, indices[-1] + 1):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("hinge rollout deadline reached")
            # A tape needs each step's primal state during backward.
            nxt = self.model.state() if self.differentiable else spare
            state.clear_forces()
            self.solver.step(state, nxt, control, None, self.dt)
            state, spare = nxt, state
            if step in sample_steps:
                samples.append(state.joint_q if self.differentiable else wp.clone(state.joint_q))
        return samples

    def run(self, times: np.ndarray, *, seed: int, deadline: float | None) -> list[Trace]:
        rows = np.stack([q.numpy() for q in self.angles(times, deadline=deadline)], axis=1)
        traces = []
        for angles in rows:
            tip = 0.2 * np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=-1)
            traces.append(Trace(times.copy(), angles.astype(float)[:, None], tip[:, None, :]))
        return traces


class Hinge(Environment):
    def __init__(self, batch: Hinges) -> None:
        self.batch = batch
        self.applied_parameters = batch.applied_parameters[0]

    def run(self, times: np.ndarray, *, seed: int, deadline: float | None) -> Trace:
        return self.batch.run(times, seed=seed, deadline=deadline)[0]


class HingeAsset(Asset):
    def create_batch_environment(
        self,
        template: Template,
        parameter_values: Sequence[Mapping[str, float]],
        experiment_settings: Mapping[str, Any],
    ) -> Hinges:
        return Hinges(parameter_values, experiment_settings, template.numeric_settings["dt"])

    def create_environment(
        self, template: Template, parameter_values: Mapping[str, float], experiment_settings: Mapping[str, Any]
    ) -> Hinge:
        return Hinge(self.create_batch_environment(template, [parameter_values], experiment_settings))


class WarpHingeLM(LevenbergMarquardt):
    def residual_jacobian(self, result: BatchResult) -> np.ndarray:
        """Differentiate the 16 weighted angle residuals w.r.t. the physical drive gains."""
        (episode,) = result.episode_records
        trace = episode.trace
        if episode.experiment_id != "release" or trace is None:
            raise ValueError("expected one scored training release")
        count = len(trace.times)
        # Each copy owns its gains. Seeding a different sample on each copy gives
        # all Jacobian rows with one reverse sweep through the batched rollout.
        batch = Hinges([episode.applied_parameters] * count, TRAIN, DT, differentiable=True)
        with wp.Tape() as tape:
            samples = batch.angles(trace.times)
        seeds = np.eye(count, dtype=np.float32)
        tape.backward(grads={q: wp.array(seed, device=q.device) for q, seed in zip(samples, seeds, strict=True)})
        np.testing.assert_allclose(
            [q.numpy()[i] for i, q in enumerate(samples)], trace.values[:, 0], rtol=1.0e-6, atol=2.0e-6
        )
        angle_jacobian = np.column_stack([getattr(batch.model, name).grad.numpy() for name in GAINS])
        return angle_jacobian.astype(float) / (SCALE * np.sqrt(count))
