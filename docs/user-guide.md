<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Newton Calibration user guide

[Home](../README.md) · [Skills](codex-skills.md) · [Real cable example](../examples/cable_calibration/README.md)

Start with the Newton XPBD example to run a calibration, inspect its outputs, and assemble all ten members. [Quick start](quickstart.md)

Use the calibration workflow to plan experiments and interpret residuals, and the integration guide to connect members and check contracts. [Calibration workflow](calibration-guide.md) · [Integration guide](integration-guide.md)

## 1. Install

Use Python 3.11 or newer in an environment of your choice:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[cma,dev]"
```

Run these commands from the repository root. On Windows, activate `.venv\Scripts\activate` instead. No particular Conda environment or developer-machine directory is required.

| Extra | Purpose |
|---|---|
| no extra | NumPy, GridSearch, LevenbergMarquardt, headless scoring and USDA export |
| newton | Pinned Newton and Warp releases from PyPI for the box friction example and optional Featherstone tests |
| cma | CMA-ES optimizer |
| gl | Pyglet playback of saved traces |
| usd | Read exported USDA files with USD Python bindings in the CPU tests |
| dev | Ruff, pre-commit and package build tools |
| cable | SciPy for the optional real-cable simulator adapters; Newton is installed separately |
| actuator | pandas, PyArrow, pydantic and OpenUSD for the actuator example's recordings and USD export; Newton and the MuJoCo solver are installed separately |

The examples under `examples/` are repository examples, not part of the installed core API. Run them from a checkout. The generic demos and archive verification run on the CPU. The real cable calibration uses Newton VBD with Warp CUDA for physics and NumPy on the CPU for scoring. Install the pinned Newton checkout (plus the SLS patch for stage C) using the [cable environment instructions](../examples/cable_calibration/README.md#5-construct-or-rerun-a-stage-with-newton). The cable extra alone does not install this solver. The recorded environment is documented there separately from the generic package requirements.

## 2. Run a complete synthetic calibration

```bash
newton-calibration demo --case sliding --optimizer grid --workspace workspace/sliding
newton-calibration demo --case oscillator --optimizer cma_es --capacity 4 --workspace workspace/oscillator
newton-calibration inspect workspace/oscillator/<run-id>
```

Replace `<run-id>` with the created UTC timestamp/random-suffix directory. Sliding fits friction; the oscillator fits stiffness and damping against independently calculated analytical observations. `--optimizer lm` runs either case with `LevenbergMarquardt`; on the oscillator it reaches the target with 18 training candidates where CMA-ES uses 136.

For a custom least-squares fit, `LevenbergMarquardt()` uses batched finite differences. Set `num_damping_candidates` to choose the step batch size independently. A differentiable model can supply a function with `LevenbergMarquardt(jacobian=fn)`. See the [Jacobian contract](integration-guide.md#optimizer-gridsearch-cmaes-and-levenbergmarquardt-propose-candidates).

The workspace root is reusable. Every new Tuning instance allocates a new run directory and leaves earlier runs intact.

CLI exit code 0 means the result is accepted; 1 means that a completed demo did not produce an accepted result. Inspect both `acceptance` and `termination_reason` instead of assuming every nonzero exit is a program crash.

## 3. Use the Python API

Import core objects directly from `newton_calibration`. Its `__all__` is the
supported core API:

| Purpose | Public objects |
|---|---|
| Lifecycle and result | `Tuning`, `TuningResult`, `ValidationResult`, `RunState` |
| Evidence and observations | `Evidence`, `Experiment`, `Trace`, `Episode` |
| Simulation | `Asset`, `Environment`, `BatchEnvironment`, `SimulationError`, `Template`, `Rollout` |
| Search and evaluation | `Parameter`, `Parameters`, `Optimizer`, `GridSearch`, `CMAES`, `LevenbergMarquardt`, `Evaluator`, `TrialBatch`, `BatchResult` |
| Decisions and validation | `Decision`, `DecisionResult`, `Validator`, `Play` |

For example, `from newton_calibration import Episode, Rollout` supplies the
episode record and execution member for a custom rollout. `Episode` identifies
one trial, experiment and repeat, together with its status, trace, error and
applied parameters. `BatchResult.episode_records` retains these records.

The `newton_calibration.sources` module fetches evidence and asset files that are pinned by
SHA-256: `FileSourceLocal` reads a directory and `FileSourceHuggingFace` downloads a
Hugging Face repository at a full commit hash. See
[Source files](integration-guide.md#filesource-fetches-pinned-source-files).

The separate `newton_calibration.examples` module provides the bundled synthetic
demo factory and its asset/environment classes; it does not define the core
lifecycle. Use it to try the API with an already assembled demo:

```python
from newton_calibration.examples import make_tuning

tuning = make_tuning(
    "oscillator",
    workspace="workspace/api_example",
    optimizer="cma_es",
    capacity=4,
)
# Construction creates no simulation and does not start optimization.
result = tuning.run()
print(result.acceptance)
print(result.termination_reason)
print(result.parameters)
print(result.run_directory)
print(result.asset_path)
```

Use a fresh instance for each run. Do not call `prepare()` followed by `run()` on the same instance: preparation already executes baseline and numerical qualification and starts the lifecycle.

To check an existing asset against data without a search, call `Tuning.validate()`. It simulates the asset with its own parameter values on the validation experiments, applies the validator and the numerical recheck, and returns a `ValidationResult`. It needs no `Parameters`, `Optimizer` or `Play`, and it does not use the training data:

```python
result = Tuning(
    evidence=Evidence(validation_data=experiments),
    asset=asset,
    template=template,
    validator=validator,
    evaluator=Evaluator(),
    rollout=Rollout(),
    decision=Decision(),
).validate()
print(result.acceptance)
print(result.report)
print(result.run_directory)
```

`Tuning.sensitivity()` and `Tuning.identifiability()` belong to this lifecycle; they are not separate scheduler objects. Rank deficiency normally stops the task as inconclusive. Opting into rank reduction restricts the searchable combinations and fixes unidentifiable directions; it does not identify every original physical parameter.

## 4. Assemble your own case

The Newton XPBD example shows the full construction of an asset, environment, evidence, and calibration members through the public API. The cable factory assembles real observations and custom solver members. [Full assembly example](quickstart.md#assemble-the-calibration-yourself) · [Cable factory](../examples/cable_calibration/run.py)

1. **Evidence:** create Experiment objects with reference `[T,D]`, times `[T]`, broadcastable positive scales, a Boolean `[T,D]` mask, weights and acquisition-group IDs. Separate training and validation acquisition groups. Slicing one recording does not create an independent experiment.
2. **Parameters:** define units, bounds, baselines and linear/log transforms. The asset baseline must match exactly. Define only the parameters you are actually fitting.
3. **Template:** declare fixed physics, initial states, excitations, seeds, numerical settings and discretization. Add refinement templates for timestep/iteration accuracy; decide explicitly whether spatial refinement is a gate or diagnostic.
4. **Asset / Environment:** implement `Asset.create_environment(template, parameter_values, experiment_settings)`. Each environment owns its mutable simulator state. `applied_parameters` must read back actual simulator values, not echo input.
5. **Environment.run(times, seed, deadline):** return a Trace aligned to the requested times. Values are `[T,D]`; optional positions are `[T,N,3]`. Use the template integration timestep and honor the monotonic-clock deadline. Raise SimulationError for candidate numerical failures; distinguish implementation errors.
6. **Rollout / Evaluator:** choose capacity and backend readback tolerances. Keep episode identity and batch order intact. Custom evaluators must preserve losses, metrics, constraints, valid masks and residual-feature contracts.
7. **Optimizer / Decision:** choose GridSearch, CMAES or LevenbergMarquardt and set all-phase budgets. Decision alone authorizes continuation.
8. **Validator / Play:** retest a reloaded frozen asset on training data and separate validation; save visual comparisons from recorded traces. Do not send validation scores back to the optimizer.
9. Compose a Tuning and call its existing `run()` once.

Asset's default JSON export contains parameters, adapter type and constructor configuration. It still needs the same adapter and template to create a simulator. Override export/reload for a different physical asset format.

### Numerical qualification policy

`Template` defaults to `qualification_mode="refinement"`. At least one actual change to numerical settings or discretization is required; an empty refinement list never silently disables qualification.

For a deliberately fixed solver configuration, select `qualification_mode="repeatability"` and `refinements=()`. The lifecycle runs independent environments with identical settings and seeds at representative parameters, then repeats the selected candidate after export/reload. The tolerance still compares normalized residual features. This checks repeatability with fixed seeds, not variability across random seeds or numerical convergence. Search is rejected if the comparison exceeds the tolerance.

The numerical analysis records `mode="repeatability"` and `scope="fixed_configuration_only"`; the final validation report and saved template also retain the selected policy. An accepted result is conditional on that policy. Budget reservation includes the final repeated evaluation. Combining this mode with refinements raises an error. It is not selected automatically for cable cases.

### Migrate a saved asset from task_tuning

To reuse an asset exported before the package rename, write a converted copy:

```bash
python -m newton_calibration.migrate_asset old-asset.json new-asset.json
```

The output path must be new. The converter updates the asset schema and the names of built-in
example classes, preserving parameter values, configuration and externally defined class names.
Pass the converted file to the matching asset's `reload()` method. Keep the original export
with its run records for provenance.

### Import compatibility

The former core module paths (`asset`, `data`, `decision`, `evaluator`, `evidence`,
`optimizer`, `parameters`, `play`, `rollout`, `template`, `tuning`, `validator`)
remain deprecated compatibility aliases. Replace imports such as
`from newton_calibration.data import Episode` with
`from newton_calibration import Episode`. No removal release is scheduled; removal
requires an agreed transition under the project's deprecation policy. Internal
helpers are outside the supported API.

The documented `newton_calibration.examples` helpers and
`newton_calibration.migrate_asset.migrate_asset` utility retain their entry points,
as do both command-line entry points. Built-in demo assets retain the type names
stored in existing asset exports, so implementation reorganization does not
require converting those exports. Externally defined asset classes retain their
own module and class identities.

## 5. Scores and thresholds

Default squared-error loss normalizes residuals by observation scales and weights. Do not confuse a dimensionless objective, physical coordinate RMSE and maximum coordinate error.

The evaluator also supports probability-distribution cross-entropy; its attainable minimum includes the reference entropy and should not automatically be set to zero.

`BatchResult` preserves:
- `search_values [B,K]`, `parameter_values [B,P]`;
- `objectives [B]`, `valid_mask [B]`;
- `metrics [B,M]`, `constraints [B,C]`, `features [B,F]`;
- episode records identifying trial, experiment and repeat.

Failed/missing simulations do not receive zero loss. Candidates outside the original physical bounds are invalid rather than clipped. Optimizer feedback uses feasibility penalties; original scores remain stored.

The cable case demonstrates why average coordinate error can pass while distal oscillations remain wrong. It also shows why changing the loss requires an explicitly named comparison protocol.

## 6. Budgets and acceptance

| Setting | Counts |
|---|---|
| max_trials | Training candidates |
| max_rollouts | Baseline, analysis, qualification, training, retest and validation episodes |
| max_generations | Completed optimizer generations |
| max_seconds | Wall time across the complete Tuning run |

Reserve budget for closing checks. A good training candidate can remain unvalidated if time or rollout budget is exhausted before reload/retest/refinement. Threaded deadlines are cooperative; a blocked simulator cannot be forcibly killed by the current rollout.

Typical outcomes include `accepted`, `rejected_training`, `rejected_validation`, `unvalidated` and `inconclusive`. Read the result and RunState for the reason. A numerical qualification failure is a reason to examine the backend/settings, not a physical measurement of the optimum.

## 7. Read the artifacts

```text
workspace/
  <run-id>/
    resolved.json
    run_state.json
    batches/*.json
    checkpoints/*.pkl
    candidate_asset.json       # once candidate export is reached
    result.json
    comparison.usda           # when comparison data are available
    release/                  # accepted results only
      asset.json              # or the asset's own export format, e.g. asset.usda
      template.json
      manifest.json
```

Batch/checkpoint references are relative to the run directory. Batch records are JSON; nonfinite values, such as the objectives of failed trials, are written as `null`. Checkpoints capture optimizer state; automatic resume is not implemented.

`resolved.json` stores observations, frozen settings, identities and versions. `run_state.json` records budget use and decisions. Its `analysis_reports.training_retest` and `validation_report` list each experiment's objective and maximum error, and under `channels` the RMSE and maximum absolute error of every observation channel in reference units. These per-channel values are diagnostics: a channel can get worse while the pooled objective improves, and they do not affect acceptance. Release files include rebuilding conditions; candidate parameters alone are insufficient.

New runs record production source hashes using paths relative to the installed
package, covering public entry points and nested implementation files. Test
sources are excluded. A source reorganization changes the code identity of new
runs; retained historical run records and their hashes remain unchanged.

## 8. Playback

```bash
python -m pip install -e ".[gl]"
newton-calibration demo --case sliding --optimizer grid --workspace workspace/view --gl
newton-calibration demo --case sliding --optimizer grid --workspace workspace/headless --headless-gl --gl-frames 30
```

These CLI commands run a new demo, then display saved comparison traces. Playback itself does not advance physics. GL currently uses an XY projection, and USDA export is animated points/trajectories, not a mesh or physical Newton scene. Headless GL still needs a working graphics context.

## 9. Troubleshooting

| Symptom | Check |
|---|---|
| Missing cma | Install the cma extra, or choose GridSearch |
| Parameter readback mismatch | Backend binding, units, root/segment scaling, float precision |
| Numerical qualification fails | Timestep, iterations, initialization, solver frame and refinement protocol |
| Rank deficient | Excitation/observations and parameter coupling; do not silently add more parameters |
| Low training loss but no release | Training retest, validation, numerical checks and remaining budget |
| Cable source mismatch | Use the specified Newton checkout/patch and a fresh Python process |
| Archive verification succeeds | Only confirms saved traces and scores agree; it is not a new calibration |

## 10. Checks

```bash
python -m newton_calibration.tests
python -m examples.cable_calibration.verify
ruff check newton_calibration examples/cable_calibration/run.py examples/cable_calibration/verify.py
```

The frozen cable backend files preserve historical source bytes and formatting for provenance. New factory/verification code is checked separately. See the case README for optional solver-dependent construction checks and their limits.

## Running candidates together

The oscillator example can integrate several candidates in one environment:

```python
from newton_calibration.examples import make_tuning

tuning = make_tuning("oscillator", optimizer="grid", batched=True, worlds=4)
result = tuning.run()
```

An asset opts in by implementing `Asset.create_batch_environment`. Its
`BatchEnvironment` reports the applied parameters for each member and returns
one `Trace` or `SimulationError` per candidate, in input order. Each chunk
uses one experiment and repeat. `Rollout(worlds=4)` limits the candidates per
chunk. Assets with only `create_environment` continue to use one environment
per episode with the configured thread capacity.
