# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton integration: the XPBD box-friction calibration, run once on the CPU.

These tests need the ``newton`` extra. Without it they report themselves as skipped; a skip is
not evidence that the Newton adapter works.
"""

import importlib
import importlib.util
import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

HAS_NEWTON = all(importlib.util.find_spec(name) is not None for name in ("newton", "warp"))

# The search grid has 41 levels on [0.05, 0.65]; the reference lies on it.
GRID_STEP = (0.65 - 0.05) / 40
# Float32 model storage; the same tolerance as the example's Rollout.
READBACK_RTOL = 1e-6
# Largest backward move between two samples [m] that still counts as a box at rest.
MAX_BACKWARD_STEP_M = 1e-5


@unittest.skipUnless(HAS_NEWTON, "Newton is not installed")
class TestNewtonBoxFrictionAdapter(unittest.TestCase):
    def test_adapter_builds_and_steps(self):
        """One short episode outside the lifecycle: an error here is a Newton interface change."""
        case = importlib.import_module("examples.box_friction_calibration.run")
        with tempfile.TemporaryDirectory() as directory:
            tuning = case.build_tuning(Path(directory))
        template = tuning.template
        values = {**dict(template.fixed_parameters), "friction": case.REFERENCE_FRICTION}
        environment = tuning.asset.create_environment(template, values, template.experiment_settings["slow"])
        try:
            self.assertTrue(environment.model.device.is_cpu)
            self.assertEqual(set(environment.applied_parameters), set(values))
            times = np.array([0.0, 0.025])
            trace = environment.run(times, seed=1, deadline=None)
            self.assertEqual(trace.values.shape, (2, 1))
            # 1.2 m/s for 25 ms, less the friction deceleration.
            self.assertAlmostEqual(trace.values[1, 0], 0.03, delta=0.002)
        finally:
            environment.close()


@unittest.skipUnless(HAS_NEWTON, "Newton is not installed")
class TestNewtonBoxFriction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.case = importlib.import_module("examples.box_friction_calibration.run")
        # A job sets this to keep the run records and upload them, also after a failure.
        workspace = os.environ.get("NEWTON_CALIBRATION_TEST_WORKSPACE")
        if workspace is None:
            directory = tempfile.TemporaryDirectory()
            cls.addClassCleanup(directory.cleanup)
            workspace = directory.name
        cls.tuning = cls.case.build_tuning(Path(workspace) / "box-friction")
        # Cold Warp compilation and CPU simulation can exceed the example's 180 s on hosted runners.
        cls.tuning.decision = replace(cls.tuning.decision, max_seconds=600.0)
        cls.result = cls.tuning.run()
        cls.run_directory = Path(cls.result.run_directory)
        cls.state = json.loads((cls.run_directory / "run_state.json").read_text())
        cls.batches = [json.loads(path.read_text()) for path in sorted((cls.run_directory / "batches").glob("*.json"))]

    def test_recovers_the_reference_friction(self):
        """The reference is identifiable here: one coefficient, two speeds, noiseless evidence."""
        self.assertEqual(self.result.acceptance, "accepted", self.state.get("errors"))
        self.assertLessEqual(abs(self.result.parameters["friction"] - self.case.REFERENCE_FRICTION), GRID_STEP / 2)

    def test_every_episode_ran_on_the_requested_parameters(self):
        fixed = self.tuning.template.fixed_parameters
        episodes = 0
        for batch in self.batches:
            requested = dict(zip(batch["trial_ids"], batch["parameter_values"], strict=True))
            for record in batch["episode_records"]:
                self.assertEqual(record["status"], "completed", record["error"])
                applied = record["applied_parameters"]
                self.assertEqual(set(applied), {"friction", "gravity"})
                (friction,) = requested[record["trial_id"]]
                self.assertTrue(math.isclose(applied["friction"], friction, rel_tol=READBACK_RTOL), record)
                self.assertTrue(math.isclose(applied["gravity"], fixed["gravity"], rel_tol=READBACK_RTOL), record)
                episodes += 1
        # Baseline, qualification, sensitivity, search, retest and validation all simulate.
        self.assertGreater(episodes, 50)

    def test_observations_are_finite_and_on_the_requested_times(self):
        evidence = self.tuning.evidence
        times = {x.id: x.times for x in evidence.train_data + evidence.validation_data}
        for batch in self.batches:
            for record in batch["episode_records"]:
                trace = record["trace"]
                np.testing.assert_array_equal(trace["times"], times[record["experiment_id"]])
                values = np.asarray(trace["values"], dtype=np.float64)
                self.assertEqual(values.shape, (len(trace["times"]), 1))
                self.assertTrue(np.isfinite(values).all())
                # The box starts at the origin and slides forward until it stops. XPBD lets it
                # creep back by up to 1.5 um as it stops; the fit resolves 1.5 mm.
                self.assertEqual(values[0, 0], 0.0)
                self.assertGreaterEqual(np.diff(values[:, 0]).min(), -MAX_BACKWARD_STEP_M, record["trial_id"])

    def test_qualification_retests_and_validation_passed(self):
        reports = self.state["analysis_reports"]
        self.assertTrue(reports["numerical"]["passed"])
        self.assertEqual(len(reports["numerical"]["probes"]), 2)
        self.assertTrue(reports["identifiability"]["conclusive"])
        self.assertEqual(reports["identifiability"]["rank"], 1)
        self.assertTrue(reports["training_retest"]["passed"])
        self.assertEqual({row["experiment"] for row in reports["training_retest"]["experiments"]}, {"slow", "fast"})

        validation = self.state["validation_report"]
        self.assertEqual(validation["status"], "evaluated")
        self.assertTrue(validation["passed"])
        self.assertEqual([row["experiment"] for row in validation["experiments"]], ["holdout"])
        self.assertEqual(len(validation["numerical_retest"]), 2)
        self.assertTrue(all(row["passed"] for row in validation["numerical_retest"]))

    def test_released_asset_rebuilds_the_calibrated_newton_model(self):
        template = self.tuning.template
        loaded = self.tuning.asset.reload(self.result.asset_path)
        self.assertEqual(dict(loaded.baseline_parameters), self.result.parameters)

        values = {**dict(template.fixed_parameters), **dict(loaded.baseline_parameters)}
        environment = loaded.create_environment(template, values, template.experiment_settings["holdout"])
        try:
            self.assertTrue(environment.model.device.is_cpu)
            applied = environment.applied_parameters
            for name, value in values.items():
                self.assertTrue(math.isclose(applied[name], value, rel_tol=READBACK_RTOL), (name, applied))
            # A fresh environment starts from rest at the origin, not from an earlier episode.
            position = environment.state_in.body_q.numpy()[environment.body, :3]
            np.testing.assert_allclose(position, [0.0, 0.0, 0.05], atol=1e-7)
        finally:
            environment.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
