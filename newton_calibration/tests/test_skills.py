# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that the bundled agent skills load: metadata and linked files.

This does not run a coding agent; how an agent behaves with the skills is evaluated separately.
"""

import re
import unittest
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / "codex-skills"
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)\s]*)?\)")


class TestSkills(unittest.TestCase):
    def test_metadata_names_the_skill_directory(self):
        skills = sorted(SKILLS.glob("*/SKILL.md"))
        self.assertGreaterEqual(len(skills), 5)
        for skill in skills:
            with self.subTest(skill=skill.parent.name):
                match = re.match(r"---\n(.*?)\n---\n", skill.read_text(), flags=re.DOTALL)
                self.assertIsNotNone(match, "SKILL.md must start with a metadata block")
                fields = dict(line.split(": ", 1) for line in match[1].splitlines())
                self.assertEqual(fields["name"], skill.parent.name)
                self.assertGreater(len(fields["description"]), 40)
                self.assertTrue((skill.parent / "agents" / "openai.yaml").is_file())

    def test_relative_links_resolve(self):
        links = 0
        for document in sorted(SKILLS.rglob("*.md")):
            for target in LINK.findall(document.read_text()):
                if "://" in target:
                    continue
                with self.subTest(document=str(document.relative_to(SKILLS)), target=target):
                    self.assertTrue((document.parent / target).is_file())
                links += 1
        self.assertGreater(links, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
