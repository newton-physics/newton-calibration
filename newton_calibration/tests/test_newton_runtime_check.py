# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path

from scripts.ci.newton_runtime import mismatches, pinned_runtime

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


class TestNewtonRuntimeCheck(unittest.TestCase):
    def test_reads_the_pin_of_the_newton_extra(self):
        pin = pinned_runtime(PYPROJECT.read_text())
        self.assertRegex(pin["newton_revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(pin["warp"], r"^\d+\.\d+\.\d+$")

    def test_rejects_an_extra_without_an_exact_newton_commit(self):
        floating = '[project.optional-dependencies]\nnewton = ["newton>=1.6", "warp-lang==1.17.0"]\n'
        with self.assertRaisesRegex(ValueError, "must pin one Newton commit"):
            pinned_runtime(floating)

    def test_names_each_field_that_differs(self):
        expected = {"newton_revision": "a" * 40, "warp": "1.17.0"}
        self.assertEqual(mismatches({**expected, "numpy": "2.5.5"}, expected), [])
        other = {"newton_revision": "b" * 40, "warp": "1.17.0"}
        self.assertEqual(mismatches(other, expected), [f"newton_revision: expected {'a' * 40}, found {'b' * 40}"])
        self.assertEqual(mismatches({}, {"warp": "1.17.0"}), ["warp: expected 1.17.0, found None"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
