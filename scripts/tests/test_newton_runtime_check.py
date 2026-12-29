# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci.newton_runtime import installed_revision, mismatches, pinned_runtime

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


class TestNewtonRuntimeCheck(unittest.TestCase):
    def test_reads_the_pin_of_the_newton_extra(self):
        """Read exact release versions and require an index install for the PR job."""
        pin = pinned_runtime(PYPROJECT.read_text())
        self.assertRegex(pin["newton"], r"^\d+\.\d+\.\d+$")
        self.assertRegex(pin["warp"], r"^\d+\.\d+\.\d+$")
        self.assertIsNone(pin["newton_revision"])

    def test_rejects_unpinned_releases(self):
        """Reject a floating version of either package and a Git dependency."""
        for newton, warp in [
            ("newton>=1.6", "warp-lang==1.17.0"),
            ("newton==1.*", "warp-lang==1.17.0"),
            ("newton==1.8.0", "warp-lang>=1.17"),
            ("newton @ git+https://example.org/newton.git@" + "a" * 40, "warp-lang==1.17.0"),
        ]:
            table = f'[project.optional-dependencies]\nnewton = ["{newton}", "{warp}"]'
            with self.subTest(newton=newton, warp=warp), self.assertRaises(ValueError):
                pinned_runtime(table)

    @patch("importlib.metadata.distribution")
    def test_distinguishes_index_and_git_installs(self, distribution):
        """Keep release and scheduled Git checks distinct even for the same version."""
        read = distribution.return_value.read_text
        read.return_value = None
        self.assertIsNone(installed_revision("newton"))
        read.return_value = '{"vcs_info": {"vcs": "git", "commit_id": "abc123"}}'
        self.assertEqual(installed_revision("newton"), "abc123")
        read.return_value = '{"dir_info": {"editable": true}}'
        with self.assertRaises(ValueError):
            installed_revision("newton")

    def test_names_each_field_that_differs(self):
        """Report every mismatched version or source field."""
        expected = {"newton_revision": "a" * 40, "warp": "1.17.0"}
        self.assertEqual(mismatches({**expected, "numpy": "2.5.5"}, expected), [])
        other = {"newton_revision": "b" * 40, "warp": "1.17.0"}
        self.assertEqual(mismatches(other, expected), [f"newton_revision: expected {'a' * 40}, found {'b' * 40}"])
        self.assertEqual(mismatches({}, {"warp": "1.17.0"}), ["warp: expected 1.17.0, found None"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
