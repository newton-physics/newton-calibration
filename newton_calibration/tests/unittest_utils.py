# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import fnmatch
import tempfile
import unittest
from pathlib import Path


class TempPathTestCase(unittest.TestCase):
    """Give each test a new temporary directory as ``self.tmp_path``."""

    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)


def skip_mismatches(skipped: list[str], patterns: list[str]) -> list[str]:
    """Compare skipped test ids with the ``fnmatch`` patterns a job accepts.

    Returns one message per skipped test that no pattern covers and per pattern that covers no
    skipped test, so a stale expectation fails like an unexpected skip does.
    """
    problems = [
        f"unexpected skip: {test}" for test in skipped if not any(fnmatch.fnmatchcase(test, p) for p in patterns)
    ]
    problems += [
        f"expected skip did not occur: {pattern}"
        for pattern in patterns
        if not any(fnmatch.fnmatchcase(test, pattern) for test in skipped)
    ]
    return problems
