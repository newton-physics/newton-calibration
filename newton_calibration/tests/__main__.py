# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Discover and run the tests; every skipped test is listed by name and reason.

Without ``--start-directory`` the run covers the tests of the core package in this directory.
``--start-directory DIR`` (relative to the repository root) runs the tests of a source checkout
that live outside the package, for example ``examples`` or ``scripts/tests``. Discovery enters
only folders that have an ``__init__.py``. A run that finds no test fails.

``--expect-skips PATTERNS`` (comma-separated ``fnmatch`` patterns of test ids; an empty string
expects none) fails the run when a test outside the patterns is skipped, or when a pattern no
longer matches a skipped test. A skipped test verified nothing, so a job states which skips it
accepts.
"""

import argparse
import os
import sys
import unittest
from pathlib import Path

from newton_calibration.tests.unittest_utils import skip_mismatches

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--expect-skips", default=None)
    parser.add_argument("--start-directory", default=str(TESTS))
    options, remaining = parser.parse_known_args(sys.argv[1:])
    if not options.start_directory:
        parser.error("--start-directory must not be empty")

    program = unittest.main(
        module=None,
        argv=[sys.argv[0], "discover", "-s", str(ROOT / options.start_directory), "-t", str(ROOT), *remaining],
        exit=False,
    )
    skipped = sorted((test.id(), reason) for test, reason in program.result.skipped)
    lines = [f"skipped {len(skipped)} test(s)", *(f"  {test}: {reason}" for test, reason in skipped)]
    failed = not program.result.wasSuccessful()
    if program.result.testsRun == 0:
        lines.append("error: no tests ran")
        failed = True
    if options.expect_skips is not None:
        patterns = [pattern for pattern in options.expect_skips.split(",") if pattern]
        problems = skip_mismatches([test for test, _ in skipped], patterns)
        lines += [f"error: {problem}" for problem in problems]
        failed = failed or bool(problems)
    print("\n".join(lines), file=sys.stderr)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write("```\n" + "\n".join(lines) + "\n```\n")
    sys.exit(1 if failed else 0)
