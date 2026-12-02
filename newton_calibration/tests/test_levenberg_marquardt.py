# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded Levenberg-Marquardt: convergence, bounds, active set, failures and lifecycle use."""

import unittest

import numpy as np

from newton_calibration import BatchResult, LevenbergMarquardt
from newton_calibration.examples import make_tuning
from newton_calibration.tests.unittest_utils import TempPathTestCase


class _UnitBox:
    """Parameter-space stub: rotated search coordinates and a physical box.

    The physical parameters are the search coordinates rotated by ``rotation``; they lie in
    [LOWER, upper], as the physical bounds limit a Tuning's orthogonalized search box. The lower
    bound is far enough away that it never binds. Like ``Parameters.check_bounds``, the bound test
    allows 1e-12 of round-off.
    """

    LOWER = -10.0

    def __init__(self, start, rotation=None, upper=10.0):
        self.baseline = np.asarray(start, dtype=float)
        self.dimension = len(self.baseline)
        self.rotation = np.eye(self.dimension) if rotation is None else np.asarray(rotation, dtype=float)
        self.upper = upper

    def encode(self, values):
        return np.asarray(values, dtype=float)

    def decode(self, rows):
        return np.asarray(rows, dtype=float) @ self.rotation.T

    def to_normalized(self, values):
        return (np.asarray(values, dtype=float) - self.LOWER) / (self.upper - self.LOWER)

    @property
    def bounds(self):
        return np.tile([self.LOWER, self.upper], (self.dimension, 1))

    def check_bounds(self, values):
        values = np.atleast_2d(values)
        return (
            np.isfinite(values).all(axis=1)
            & (values <= self.upper + 1e-12).all(axis=1)
            & (values >= self.LOWER - 1e-12).all(axis=1)
        )


def _drive(
    optimizer,
    residual,
    start,
    *,
    batches=80,
    invalid=lambda row: False,
    space=None,
    rounding=0.0,
    log=None,
    objective=None,
):
    """Minimal stand-in for the Tuning loop: ask, evaluate, tell, stop when exhausted.

    Like Tuning, rows that decode outside the physical bounds become invalid candidates.
    ``rounding`` models the Tuning decoding a batch with different round-off than the optimizer
    decodes single rows: a row is rejected unless it passes the bound test with every decoded value
    shifted by +/- rounding. Rejected rows are appended to ``log``. ``objective`` replaces the
    squared-error objective computed from the features.
    """
    space = space or _UnitBox(start)
    optimizer.initialize(space)
    for _ in range(batches):
        if optimizer.diagnostics()["exhausted"]:
            break
        trials = optimizer.ask(optimizer.batch_size)
        rows = trials.search_values
        decoded = space.decode(rows)
        outside = ~(space.check_bounds(decoded + rounding) & space.check_bounds(decoded - rounding))
        if log is not None:
            log.extend(rows[outside].tolist())
        bad = np.array([invalid(r) for r in rows]) | outside
        features = np.array([residual(r) for r in rows], dtype=float)
        features[bad] = np.nan
        squares = np.sum(np.nan_to_num(features) ** 2, axis=1)
        objectives = np.where(bad, np.inf, squares if objective is None else objective(features))
        b = len(rows)
        optimizer.tell(
            BatchResult(
                trials.trial_ids,
                rows,
                rows,
                objectives,
                np.zeros((b, 2)),
                np.zeros((b, 0)),
                ~bad,
                features,
                (),
                {},
                "train",
            )
        )
    return optimizer


class TestLevenbergMarquardt(unittest.TestCase):
    def test_converges_on_a_curved_valley_inside_the_box(self):
        """Reach the minimum of a curved valley and report exhaustion there."""
        residual = lambda u: np.array([10.0 * (u[1] - u[0] ** 2), 0.6 - u[0]])  # noqa: E731
        lm = _drive(LevenbergMarquardt(), residual, [0.2, 0.8])
        self.assertTrue(lm.diagnostics()["exhausted"])
        np.testing.assert_allclose(lm.x, [0.6, 0.36], atol=1e-4)

    def test_respects_the_box_and_skips_invalid_steps(self):
        """Stop on the search-box face and skip step candidates that fail to evaluate."""
        # The unconstrained minimum at u0 = 1.3 lies outside; steps beyond u1 > 0.95 are invalid.
        residual = lambda u: np.array([u[0] - 1.3, 2.0 * (u[1] - 0.5)])  # noqa: E731
        lm = _drive(LevenbergMarquardt(), residual, [0.1, 0.9], invalid=lambda r: r[1] > 0.95)
        self.assertAlmostEqual(lm.x[0], 1.0, places=9)
        self.assertAlmostEqual(lm.x[1], 0.5, places=4)

    def test_stays_inside_physical_bounds_of_a_rotated_space(self):
        """Keep every proposal inside physical bounds that cut across the search axes."""
        # p0 = (u0 + u1) / sqrt(2) is capped at 0.6 and the optimum presses on it; forward probes
        # and full steps along most search axes would leave the physical box.
        c = np.sqrt(0.5)
        space = _UnitBox([0.3, 0.3], rotation=[[c, c], [-c, c]], upper=0.6)
        residual = lambda u: np.array([(u[0] + u[1]) * c - 0.9, 3.0 * (u[0] - u[1])])  # noqa: E731
        lm = _drive(LevenbergMarquardt(), residual, [0.3, 0.3], space=space)
        self.assertTrue(lm.diagnostics()["exhausted"])
        self.assertAlmostEqual(float((lm.x[0] + lm.x[1]) * c), 0.6, places=4)
        self.assertAlmostEqual(float(lm.x[0] - lm.x[1]), 0.0, places=4)

    def test_probes_shrink_when_both_directions_leave_the_bounds(self):
        """Shorten a finite-difference probe that leaves the bounds forward and backward."""
        # Both physical parameters start 1e-4 below their 0.6 cap; search axis 0 is their
        # difference, so a full-length probe along it leaves the bounds in both directions.
        c = np.sqrt(0.5)

        class Corner(_UnitBox):
            def decode(self, rows):
                rows = np.asarray(rows, dtype=float)
                return 0.6 - 1e-4 + (rows - 0.5) @ np.array([[c, c], [-c, c]]).T

        space = Corner([0.5, 0.5], upper=0.6)

        def residual(u):
            return space.decode(u[None])[0] - 0.9  # The optimum lies beyond the cap.

        lm = _drive(LevenbergMarquardt(), residual, [0.5, 0.5], space=space)
        self.assertTrue(lm.diagnostics()["exhausted"])
        np.testing.assert_allclose(space.decode(lm.x[None])[0], [0.6, 0.6], atol=1e-4)

    def test_slides_along_an_active_physical_bound(self):
        """Hold a parameter on its bound and keep converging in the free direction."""
        # p0 = (u0 + u1) / sqrt(2) starts 1e-4 below its 0.6 cap with its optimum (0.9) beyond it;
        # p1 = (u1 - u0) / sqrt(2) starts far from its optimum 0. Without an active set every step
        # is cut at the cap and the search stops with p1 unconverged.
        c = np.sqrt(0.5)
        rotation = np.array([[c, c], [-c, c]])
        start = np.linalg.solve(rotation, [0.6 - 1e-4, 0.3])
        space = _UnitBox(start, rotation=rotation, upper=0.6)

        def residual(u):
            p = space.decode(u[None])[0]
            return np.array([p[0] - 0.9, 2.0 * p[1]])

        lm = _drive(LevenbergMarquardt(), residual, start, space=space)
        self.assertTrue(lm.diagnostics()["exhausted"])
        p = space.decode(lm.x[None])[0]
        self.assertAlmostEqual(float(p[0]), 0.6, places=6)
        self.assertAlmostEqual(float(p[1]), 0.0, places=4)

    def test_proposals_keep_clear_of_the_bound_tolerance(self):
        """Place held parameters on the bound itself, so a batch decode never rejects them."""
        # A bisection that leaves a held parameter at the bound plus almost all of the 1e-12
        # tolerance is rejected by a batch decode with different round-off.
        c = np.sqrt(0.5)
        rotation = np.array([[c, c], [-c, c]])
        start = np.linalg.solve(rotation, [0.6 - 1e-4, 0.3])
        space = _UnitBox(start, rotation=rotation, upper=0.6)

        def residual(u):
            p = space.decode(u[None])[0]
            return np.array([p[0] - 0.9, 2.0 * p[1]])

        rejected = []
        lm = _drive(LevenbergMarquardt(), residual, start, space=space, rounding=5e-13, log=rejected)
        self.assertEqual(rejected, [])
        self.assertTrue(lm.diagnostics()["exhausted"])
        p = space.decode(lm.x[None])[0]
        self.assertLessEqual(abs(float(p[0]) - 0.6), 1e-14)
        self.assertAlmostEqual(float(p[1]), 0.0, places=4)

    def test_failed_probe_and_asking_after_exhaustion_raise(self):
        """Raise on an incomplete Jacobian and on a request after exhaustion."""
        residual = lambda u: np.array([u[0] - 0.5, u[1] - 0.5])  # noqa: E731
        with self.assertRaisesRegex(RuntimeError, "probes failed for search coordinates"):
            _drive(LevenbergMarquardt(), residual, [0.2, 0.2], invalid=lambda r: abs(r[0] - 0.201) < 1e-9)
        lm = _drive(LevenbergMarquardt(), residual, [0.2, 0.2])
        self.assertTrue(lm.diagnostics()["exhausted"])
        with self.assertRaises(RuntimeError):
            lm.ask(lm.batch_size)

    def test_requires_squared_error_objectives(self):
        """Reject objectives that are not the sum of squared features."""
        residual = lambda u: np.array([u[0] - 0.5, u[1] - 0.5])  # noqa: E731
        with self.assertRaisesRegex(ValueError, "squared_error"):
            _drive(LevenbergMarquardt(), residual, [0.2, 0.2], objective=lambda f: np.sum(np.abs(f), axis=1))

    def test_rejects_invalid_settings_and_partial_batches(self):
        """Validate the settings and require complete batches."""
        for kwargs in ({"step": 0.0}, {"step": 0.5}, {"lambda_range": (1.0, 1.0)}, {"min_relative_decrease": 1.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LevenbergMarquardt(**kwargs)
        lm = LevenbergMarquardt()
        lm.initialize(_UnitBox([0.2, 0.2]))
        self.assertEqual(lm.batch_size, 3)
        with self.assertRaisesRegex(ValueError, "complete batch"):
            lm.ask(2)


class TestLevenbergMarquardtTuning(TempPathTestCase):
    def test_oscillator_demo_recovers_the_true_parameters(self):
        """Run the full lifecycle with LM and recover the synthetic oscillator's parameters."""
        tuning = make_tuning("oscillator", self.tmp_path, optimizer="lm", capacity=1)
        result = tuning.run()
        self.assertEqual(result.acceptance, "accepted", tuning.state.errors)
        np.testing.assert_allclose(
            [result.parameters["stiffness"], result.parameters["damping"]], [5.0, 0.7], rtol=1e-3
        )
        snapshot = tuning.state.optimizer_snapshot
        self.assertEqual(snapshot["state"]["kind"], "LevenbergMarquardt")
        self.assertGreater(snapshot["diagnostics"]["iterations"], 0)

    def test_unknown_demo_optimizer_is_rejected(self):
        """Reject an unknown optimizer name instead of falling back to CMA-ES."""
        with self.assertRaisesRegex(ValueError, "unknown optimizer"):
            make_tuning("oscillator", self.tmp_path, optimizer="nelder_mead")


if __name__ == "__main__":
    unittest.main(verbosity=2)
