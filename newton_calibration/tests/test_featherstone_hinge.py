# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check a Warp Jacobian and recover the drive gains of a synthetic Featherstone hinge."""

from __future__ import annotations

import unittest
from importlib.util import find_spec

import numpy as np

from newton_calibration import (
    BatchResult,
    Episode,
    Evaluator,
    Experiment,
    LevenbergMarquardt,
    Parameter,
    Parameters,
    Trace,
    TrialBatch,
)

DT = 0.005
SAMPLE_STEPS = 8
TIMES = np.arange(1, 17) * (DT * SAMPLE_STEPS)
SCALE = 0.01
TRUTH = (4.0, 0.28)


class Hinges:
    """One independent revolute joint per (stiffness, damping) pair."""

    def __init__(self, gains, *, differentiable=False):
        import newton
        import warp as wp

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for ke, kd in gains:
            link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.05))
            joint = builder.add_joint_revolute(
                -1,
                link,
                axis=(0.0, 0.0, 1.0),
                target_pos=0.0,
                target_ke=ke,
                target_kd=kd,
                damping=0.0,
                armature=0.0,
                limit_lower=-10.0,
                limit_upper=10.0,
            )
            builder.add_articulation([joint])
            builder.joint_q[-1] = 0.55
        self.model = builder.finalize(requires_grad=differentiable)
        self.solver = newton.solvers.SolverFeatherstone(self.model, angular_damping=0.0)

    def angles(self):
        control, state = self.model.control(), self.model.state()
        samples = []
        for step in range(1, len(TIMES) * SAMPLE_STEPS + 1):
            # Each state must survive until the tape has propagated its adjoints.
            nxt = self.model.state()
            self.solver.step(state, nxt, control, None, DT)
            state = nxt
            if step % SAMPLE_STEPS == 0:
                samples.append(state.joint_q)
        return samples


def hinge_jacobian(result: BatchResult) -> np.ndarray:
    import warp as wp

    count = len(TIMES)
    hinges = Hinges(np.repeat(result.parameter_values, count, axis=0), differentiable=True)
    with wp.Tape() as tape:
        samples = hinges.angles()
    # Seeding a different sample on each independent hinge gives all rows in one reverse pass.
    seeds = np.eye(count, dtype=np.float32)
    tape.backward(grads={q: wp.array(seed, device=q.device) for q, seed in zip(samples, seeds, strict=True)})
    jac = np.column_stack([hinges.model.joint_target_ke.grad.numpy(), hinges.model.joint_target_kd.grad.numpy()])
    return jac.astype(float) / (SCALE * np.sqrt(count))


@unittest.skipUnless(find_spec("newton") and find_spec("warp"), "requires the newton extra")
class TestFeatherstoneHinge(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        import warp as wp

        self.enterContext(wp.ScopedDevice(self.device))
        reference = np.stack([q.numpy() for q in Hinges([TRUTH]).angles()])
        self.experiment = Experiment("release", "release", reference, TIMES, scale=SCALE).normalized()
        self.parameters = Parameters([Parameter("ke", (0.5, 10.0), 1.8), Parameter("kd", (0.06, 1.2), 0.65)])
        self.lm = LevenbergMarquardt(jacobian=hinge_jacobian, lambda_range=(1.0e-5, 1.0e2), num_damping_candidates=4)
        self.lm.initialize(self.parameters)

    def score(self, trials: TrialBatch) -> BatchResult:
        values = self.parameters.decode(trials.search_values)
        angles = np.stack([q.numpy() for q in Hinges(values).angles()], axis=1)
        episodes = tuple(
            Episode(key, "release", 0, "completed", Trace(TIMES, row[:, None]))
            for key, row in zip(trials.trial_ids, angles, strict=True)
        )
        scores = Evaluator().score_batch(episodes, trials.trial_ids, [self.experiment])
        return BatchResult(trials.trial_ids, trials.search_values, values, *scores, episodes, {}, "train")

    def test_warp_jacobian_matches_centered_scored_features(self):
        """Compare each Warp Jacobian column with a centered difference of the evaluator's weighted features."""
        base = self.score(self.lm.ask(1))
        self.lm.tell(base)
        x = base.search_values[0]
        h = 1.0e-3
        delta = h * np.eye(len(x))
        probes = self.score(TrialBatch(("k+", "d+", "k-", "d-"), np.vstack([x + delta, x - delta])))
        fd = (probes.features[:2] - probes.features[2:]).T / (2 * h)
        relative_error = np.linalg.norm(self.lm.jacobian - fd, axis=0) / np.linalg.norm(fd, axis=0)
        np.testing.assert_array_less(relative_error, 1.0e-3)

    def test_warp_lm_recovers_drive_gains(self):
        """Reach the angle error target and recover both generating gains in at most eight LM updates."""
        for _ in range(8):
            self.lm.tell(self.score(self.lm.ask(1)))
            steps = self.score(self.lm.ask(4))
            self.lm.tell(steps)
            if min(steps.objectives) <= 1.0e-8:
                break
        self.assertLessEqual(min(steps.objectives), 1.0e-8)
        np.testing.assert_allclose(self.parameters.decode(self.lm.x), TRUTH, rtol=1.0e-4)
