# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import unittest

from newton_calibration.tests.unittest_utils import skip_mismatches


class TestSkipReport(unittest.TestCase):
    def test_reports_uncovered_skips_and_stale_patterns(self):
        skipped = ["pkg.test_a.Case.test_one", "pkg.test_b.Case.test_two"]
        self.assertEqual(skip_mismatches(skipped, ["pkg.test_a.*", "pkg.test_b.Case.test_two"]), [])
        self.assertEqual(skip_mismatches([], []), [])
        self.assertEqual(skip_mismatches(skipped, ["pkg.test_a.*"]), ["unexpected skip: pkg.test_b.Case.test_two"])
        self.assertEqual(
            skip_mismatches(skipped[:1], ["pkg.test_a.*", "pkg.test_c.*"]),
            ["expected skip did not occur: pkg.test_c.*"],
        )

    def test_runner_fails_on_a_stale_expectation(self):
        """The selected test passes and skips nothing, so only the expectation decides the exit code."""
        command = [sys.executable, "-m", "newton_calibration.tests", "-k", "test_reports_uncovered_skips"]
        # Keep the nested runs out of the job summary of the run that contains this test.
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
        accepted = subprocess.run(
            [*command, "--expect-skips", ""], capture_output=True, text=True, check=False, env=env
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        stale = subprocess.run(
            [*command, "--expect-skips", "no.such.*"], capture_output=True, text=True, check=False, env=env
        )
        self.assertEqual(stale.returncode, 1, stale.stderr)
        self.assertIn("expected skip did not occur: no.such.*", stale.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
