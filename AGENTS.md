<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Newton Calibration Development Guidelines

Read and follow the canonical [source code and public API guidelines](CODING_GUIDELINES.rst) before changing or reviewing code. This file contains agent-specific workflow instructions; the linked guide is authoritative for coding and API design.
For reviews, also read and apply the [review guidelines](REVIEW_GUIDELINES.rst).

- Create a feature branch on your fork before committing—never commit directly to `main`. Give the pull request a concise, descriptive title.
- Use imperative mood in commit messages ("Fix X", not "Fixed X"), with a roughly 50-character subject and a body wrapped at 72 characters that explains what and why.
- Verify regression tests fail without the fix before committing.

Run `uvx pre-commit run -a` to lint and format before committing. Use `uv` for all commands; fall back to `venv` or `conda` only if `uv` is unavailable.

```bash
# Install with the optional extras
uv sync --extra cma --extra cable --extra dev
uv run newton-calibration demo --case oscillator --optimizer cma_es
```

The default Ruff checks use the shared Newton profile in `ruff-newton.toml`.

## Tests

```bash
uv run --extra cma --extra dev -m newton_calibration.tests
uv run --extra cma --extra dev -m newton_calibration.tests -k test_workflow  # matching tests
uv run --extra cma --extra cable --extra actuator --extra usd --extra dev -m newton_calibration.tests --start-directory examples  # example tests
uv run --extra dev -m newton_calibration.tests --start-directory scripts/tests  # tests of the repository scripts and skills
python -m examples.cable_calibration.verify                                  # archived cable scoring, CPU
uv run --extra cma --extra actuator --extra newton --extra dev -m newton_calibration.tests --start-directory examples -k test_actuator_newton  # Newton, CUDA
```

`newton_calibration/tests/` holds the tests of the core package only. The tests of an example are in `examples/<name>/tests/`, and the tests of the repository scripts and of the skills are in `scripts/tests/`. Each `tests` folder needs an `__init__.py`; discovery does not enter a folder without one. Name a test file that needs Newton `test_*_newton.py`; the `newton` job selects these files by name.

The CPU suite uses synthetic cases and archived cable evidence. The runner lists every skipped test with its reason; a skipped test verified nothing.

```bash
uv run --extra newton -m newton_calibration.tests --start-directory examples -k test_box_friction_newton  # Newton XPBD on the CPU, about 2 min
uv run --extra newton -m newton_calibration.tests -k test_featherstone_hinge_newton         # Featherstone hinge tests on the CPU
uv run --extra newton python scripts/ci/newton_runtime.py --expect-pinned                   # which Newton and Warp are imported
```

The Newton tests need the `newton` extra and are skipped without it. The `newton` job runs the XPBD and Featherstone tests on CPU against the pinned PyPI release. Run the actuator integration test separately on CUDA with the [actuator simulation dependencies](examples/actuator_calibration/README.md). The scheduled `Newton main compatibility` workflow runs the box-friction tests against the current Newton main; a failure there opens an issue and does not block pull requests. CI jobs pass `--expect-skips` with the skips they accept, so a newly skipped test fails the job. Run other Newton simulations separately with the pinned solver and record the hardware and scope of validation.

## Documentation

```bash
uv run --extra docs -m sphinx -W --keep-going -b html docs docs/_build/html
```

The configuration follows Newton's documentation. List every site page in `docs/calibration/_toctree.rst`. The Markdown guides in `docs/` are also read on GitHub: write relative links, and the site build turns links to files outside the site into GitHub links. Design notes in `docs/` are excluded in `docs/conf.py`.

## PR Instructions

- If opening a pull request on GitHub, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- Changelog fragments (`changelog/README.md`) start with the first release; no fragment is needed until then.

## Portable, project-owned content

- Do not commit developer-machine paths, usernames, private environment names,
  or machine-specific setup assumptions. Use repository-relative paths,
  user-supplied paths, or clearly labeled generic examples.
- Do not reference personal repositories, personal forks, or personal hosted sites
  in documentation, code, configuration, reports, or provenance metadata.
  Use project-owned upstream repositories or bundled, repository-relative artifacts.
- Do not name individual contributors or coordination contacts in maintained prose,
  comments, examples, or report labels. Describe roles and technical responsibilities.
- Keep required copyright and third-party license notices intact. Scientific names
  and standard technical terminology are not contributor references.
- Retain reproducibility information: dependency versions, device requirements,
  source revisions, patch identities, units, and experimental conditions.
  Preserve retained original-evidence and historical-run hashes; they identify source
  records, not current exports. Use Git to track bundled-file revisions.

## Documentation scope

- Repository documentation describes current behavior, installation, usage,
  reproducibility, and limitations.
- Put one-time implementation plans, coordination notes, migration proposals,
  and dated validation summaries in the PR description.
- Link bundled reports and source evidence with relative paths. Do not imply
  that a hosted site or publication workflow exists unless it is configured.
- Check Markdown and HTML links, retained provenance records, and all tracked text
  for personal or machine-specific references before submitting changes.

## Focused changes and validation

- Follow CONTRIBUTING.md and preserve the existing public package and CLI.
- Keep the common Tuning lifecycle; extend members for case-specific behavior.
- Preserve measured data, numerical settings, archived scores, and solver behavior
  during documentation cleanup. Never reinterpret a historical rejection as acceptance.
- Run pre-commit and checks relevant to the change. For report/source-link edits,
  verify local links, retained provenance records, and archived scores. A documentation-only change
  does not require rerunning a calibration search.
