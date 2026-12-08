<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

[![Docs (main)](https://img.shields.io/badge/docs-main-blue)](https://newton-physics.github.io/newton-calibration/)
[![codecov](https://codecov.io/gh/newton-physics/newton-calibration/graph/badge.svg?token=wqMt9AVMQP)](https://codecov.io/gh/newton-physics/newton-calibration)

# Newton Calibration

Newton Calibration is a toolbox for fitting simulation parameters to measured data. It supplies components, for example `Evidence`, `Parameters`, `Asset`, `Evaluator`, `Optimizer` and `Validator`. You select, configure and extend these components to build a calibration workflow for your own system.

The goal is a collection of recipes: complete calibration workflows for typical problems that you can adapt to your own case.

> **Pre-release.** This package has not had a release yet. The API, file formats and command line can change without notice.

Start with a Newton XPBD box friction example, then connect your own measurements and model. The cable study shows how static and dynamic motion-capture experiments guide parameter estimation, model refinement and validation.

| Guide | Use it to |
|---|---|
| [Quick start](docs/quickstart.md) | Run a Newton calibration example, inspect the outputs, and connect your own observations and model |
| [Calibration workflow](docs/calibration-guide.md) | Define the problem, design experiments, and investigate calibration failures |
| [Integration guide](docs/integration-guide.md) | Connect the members, check the integration contracts, and read result files |
| [Cable case study](examples/cable_3d/README.md) | Follow the measured 3D cable case, inspect its results, and reproduce the workflow |

## Quickstart

Fit the friction of a sliding box with Newton's `SolverXPBD`. This example runs on CPU and compares simulated motion with analytical reference trajectories whose friction is known.

The core package requires Python 3.11+ and NumPy. From a repository checkout, activate a Python environment and install the Newton example dependencies.

```bash
python -m pip install -e ".[newton]"
python -m examples.box_friction_calibration.run --workspace workspace/newton-sliding
```

The `newton` extra selects the tested Newton 1.6.0.dev0 revision and Warp 1.17.0 from `pyproject.toml`. The first run compiles Warp kernels. See the [setup and scope](examples/box_friction_calibration/README.md) for environment details.

Expect `accepted` and a friction coefficient close to `0.35`. The command prints the run directory and accepted asset path. Open `result.json` for the outcome and `run_state.json` for the analysis and validation reports.

Continue with the **[step-by-step quickstart](docs/quickstart.md)** to inspect the saved run, assemble the calibration yourself, replace the simulator adapter, or switch from a single environment to multiple environments.

## Examples

| Example | What it demonstrates | Start here |
|---|---|---|
| Sliding box · Newton XPBD | Fit one physical parameter against analytical evidence, check numerical accuracy, and validate at a held-out initial speed | [Run and inspect](docs/quickstart.md) · [Source](examples/box_friction_calibration/) |
| Measured 3D cable · float64 reference rod, Newton VBD check | Use static shapes and release motion to fit parameters, interpret residuals, refine the model, and validate on held-out shapes | [Calibration workflow](docs/calibration-guide.md) · [Case study](examples/cable_3d/README.md) |

### Measured 3D cable

[![Vertical motion of the distal band during the first 2 s after release, measured and from the S3 model, for the take with the median training error at 0.30 m and at 0.50 m. At 0.30 m the model swings faster and decays more slowly than the measurement; at 0.50 m the two agree closely](examples/cable_3d/figures/release.png)](examples/cable_3d/README.md)

A 1.405 m network cable is clamped horizontally and tracked at 120 Hz by motion capture at 0.30, 0.40 and 0.50 m free length and four clamp rolls, each repeat re-clamped. Stage S2 fits the static shapes: bending and twist stiffness, rest curvature and clamp orientation, on a float64 reference rod. Fitted on the 0.30 and 0.50 m takes, it passed validation on the 12 static 0.40 m shapes: blind before a later clamp-tilt change, and as a consistency check after it. Stage S3 adds a fast and a slow viscoelastic (Maxwell) branch and fits the motion after a hand release; all 19 training takes pass their limits, but at 0.30 m the model damps the swing at about half the measured rate. Experiments in a second session rule out the lift amplitude, the hand release and clamp motion as causes, so the gap belongs to the material model; they also show that the 0.30 m swing frequency depends on the clamping. S3 has no independent validation yet, and both runs are recorded as `unvalidated` by the lifecycle, whose validation is external.

The result is an equivalent model for this cable and this clamp, not a transferable material constant. The [case study](examples/cable_3d/README.md) explains the experiments, models, numerical checks and limits; the [specification](examples/cable_3d/TUNING-SPEC.md) records every decision and run. The processed observations, configurations and archived run records are bundled; raw captures are not.

To check the archived cable results on CPU (needs the `rod` extra: JAX, Python 3.12 or later):

```bash
python -m pip install -e ".[cma,cable,rod]"
python -m examples.cable_3d.verify   # seconds, no simulation
python -m examples.cable_3d.replay   # a few minutes, re-simulates selected takes
```

`verify` rebuilds both stages from the bundled data, requires the identities recorded by the original runs and re-scores the archived predictions; `replay` re-simulates the 0.40 m validation shapes and one release with the reference rods. For lightweight sliding and oscillator demos using NumPy, see the [user guide](docs/user-guide.md).

## How it works

A `Tuning` instance brings together the evidence, simulator adapter, physical parameters, and search and validation rules:

```text
Define evidence and parameters → check baseline and numerical accuracy
→ search physical parameters with fixed numerical settings
→ reload the candidate → validate and recheck numerical accuracy
→ release an asset if accepted
```

The adapter owns model construction, parameter application, simulation, and observations. The calibration members handle execution, scoring, search, and validation through one `Tuning.run()` lifecycle.

- **[Calibration workflow](docs/calibration-guide.md):** choose the goal, design experiments, and decide what the evidence supports.
- **[Quickstart](docs/quickstart.md):** connect observations and a simulator, then run the workflow.
- **[Integration guide](docs/integration-guide.md):** configure members, implement adapters, and read result files.
- **[Capabilities and limits](docs/implementation-status.md):** check supported execution modes and the scope of diagnostics.

## Development

```bash
python -m pip install -e ".[cma,cable,rod,dev]"
python -m newton_calibration.tests
python -m examples.cable_3d.verify
uvx pre-commit run -a
```

See [Contributing](CONTRIBUTING.md) for development and validation guidelines, and [Codex skills](docs/codex-skills.md) for configuring calibration tasks with the bundled skills.

[Class diagram](docs/tuning-class-diagram.md) · [Workflow design](docs/generic-calibration-workflow-design.md) · [Repository instructions](AGENTS.md)

## License

Source code uses Apache-2.0 and project documentation uses CC-BY-4.0. See the license texts and attribution notice. [Apache-2.0](LICENSE) · [CC-BY-4.0](LICENSE-DOCS) · [NOTICE](NOTICE)
