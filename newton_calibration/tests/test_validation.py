# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import json
import unittest

from newton_calibration import Decision, Evidence, Template, Tuning
from newton_calibration.examples import make_tuning
from newton_calibration.tests.unittest_utils import TempPathTestCase

TRUTH = {"stiffness": 5.0, "damping": 0.7}


class TestValidation(TempPathTestCase):
    def setUp(self):
        super().setUp()
        tuning = make_tuning("oscillator", self.tmp_path / "unused")
        self.template = tuning.template
        self.settings = {
            "evidence": Evidence(validation_data=tuning.evidence.validation_data),
            "template": tuning.template,
            "evaluator": tuning.evaluator,
            "rollout": tuning.rollout,
            "validator": tuning.validator,
            "workspace": self.tmp_path / "validation",
        }
        self.baseline = tuning.asset
        self.calibrated = tuning.asset.reload(tuning.asset.export(TRUTH, self.tmp_path / "asset.json"))

    def validate(self, asset, decision=None):
        return Tuning(asset=asset, decision=decision or Decision(), **self.settings).validate()

    def test_accepts_a_calibrated_asset_and_writes_the_record(self):
        """Accept an asset with the true parameters and write a matching record."""
        result = self.validate(self.calibrated)
        self.assertEqual(result.acceptance, "accepted")
        self.assertEqual([x["experiment"] for x in result.report["experiments"]], ["holdout"])
        self.assertEqual(len(result.report["numerical_retest"]), len(self.template.refinements))
        record = json.loads((result.run_directory / "result.json").read_text())
        self.assertEqual(record["acceptance"], "accepted")
        self.assertEqual(record["identity"], result.identity)
        self.assertEqual(result.identity["asset"], self.calibrated.asset_id)
        state = json.loads((result.run_directory / "run_state.json").read_text())
        self.assertEqual(set(state["budget_usage"]), {"validation"})

    def test_rejects_an_asset_that_does_not_fit_the_data(self):
        """Reject the uncalibrated asset when its result is numerically stable."""
        result = self.validate(self.baseline)
        self.assertEqual(result.acceptance, "rejected_validation")
        self.assertFalse(result.report["experiments"][0]["passed"])
        self.assertTrue(all(c["passed"] for c in result.report["numerical_retest"]))

    def test_rejects_a_result_that_changes_under_refinement(self):
        """Report ``rejected_numerics`` when a refined time step changes an accepted result."""
        original = self.calibrated.create_environment
        nominal = self.template.numeric_settings["dt"]

        def create(template, values, settings):
            environment = original(template, values, settings)
            if template.numeric_settings["dt"] != nominal:
                run = environment.run

                def shifted(*args, **kwargs):
                    trace = run(*args, **kwargs)
                    trace.values += 1.0
                    return trace

                environment.run = shifted
            return environment

        self.calibrated.create_environment = create
        result = self.validate(self.calibrated)
        self.assertTrue(result.report["experiments"][0]["passed"])
        self.assertEqual(result.acceptance, "rejected_numerics")
        self.assertFalse(result.report["numerical_retest"][0]["passed"])

    def test_rejects_numerics_when_no_refinement_is_declared(self):
        """Report ``rejected_numerics`` with no report when the template declares no refinements."""
        settings = self.template.snapshot()
        settings["refinements"] = []
        self.settings["template"] = Template(**settings)
        result = self.validate(self.calibrated)
        self.assertEqual(result.acceptance, "rejected_numerics")
        self.assertIsNone(result.report)

    def test_fails_before_simulation_when_a_refinement_changes_nothing(self):
        """Report ``run_failed`` with no simulation when a refinement equals the nominal settings."""
        settings = self.template.snapshot()
        settings["refinements"] = [{"numeric_settings": {"dt": settings["numeric_settings"]["dt"]}}]
        self.settings["template"] = Template(**settings)
        tuning = Tuning(asset=self.calibrated, decision=Decision(), **self.settings)
        result = tuning.validate()
        self.assertEqual(result.acceptance, "run_failed")
        self.assertIn("refinement must actually change", tuning.state.fatal_error)
        self.assertEqual(tuning.state.budget_usage, {})

    def test_stops_as_unvalidated_when_the_budget_is_too_small(self):
        """Report ``unvalidated`` with the reason when ``Decision`` stops the work."""
        result = self.validate(self.calibrated, Decision(max_rollouts=1))
        self.assertEqual(result.acceptance, "unvalidated")
        self.assertEqual(result.report["reason"], "budget_exhausted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
