<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Actuator calibration example

[Home](../../README.md) · [User guide](../../docs/user-guide.md)

This example identifies actuator and drive parameters of a fixed-base robot arm by replaying
recorded joint position commands in Newton and comparing simulated with measured joint
positions.

The [actuator recipe](../../docs/calibration/recipes/actuator.md) explains how to record and
prepare data for your own robot, which motions to command, and how to read the result.

## 1. What is calibrated

For every configured joint, five quantities are fitted independently:

| Parameter | Newton model array | Unit (revolute joint) |
|---|---|---|
| `<joint>.stiffness` | `joint_target_ke` | N m/rad |
| `<joint>.damping` | `joint_target_kd` | N m s/rad |
| `<joint>.dry_friction` | `joint_friction` | N m |
| `<joint>.viscous_friction` | `joint_damping` | N m s/rad |
| `<joint>.armature` | `joint_armature` | kg m² |

These are the quantities of the `joint_pd` drive model, the joint position-target PD drive
that `SolverMuJoCo` simulates. Joint groups in the configuration share a drive model,
bounds, baselines and transforms; they do not tie joints together. A bound with equal
limits fixes that quantity. Effort and velocity limits and the command delay (in control
steps) are fixed parameters, so every world reads them back from the Newton model before it
runs. `SolverMuJoCo` does not enforce the velocity limit.

## 2. How the case maps to the members

| Member | This example |
|---|---|
| Evidence | One Experiment per recording. `reference` is the measured joint position after each control interval, `inputs` hold the commanded positions and the measured initial state. The first `buffer_time` is masked. Weights equal scored sample counts. Each recording file is its own acquisition group. |
| Parameters | 30 parameters for SO-101 (6 joints × 5); gains use a log transform. |
| Template | Physics frequency, MuJoCo solver, integrator and iterations; control frequency (equal to the data rate); fixed clamps and delays; refinements to 2× physics frequency and 2× solver iterations. |
| Asset | `ArticulationAsset`: the source USD with baseline values applied. `export` writes a sparse `.usda` layer over the source; `reload` reads that layer through Newton's USD importer without overrides; `release` relocates the layer into `release/asset.usda` with a relative sublayer path. |
| Rollout | `Rollout(worlds=world_count)` on the batched path. For the training recordings, a chunk of `world_count` candidates replays all recordings in one pass of a model with one world per candidate and recording; the first request for the chunk runs the pass and the other recordings are served from it. Held-out recordings use a model with one world per candidate. Models are built and graph-captured once per Template. A smaller final chunk repeats its last candidate in the unused worlds. Joint and body positions are recorded on the device. |
| Evaluator | Standard squared error with 1 rad scales, i.e. pooled position MSE in rad² over all scored samples and joints. |
| Optimizer / Decision | CMA-ES with `world_count` candidates per generation, searching the original normalized coordinates (`analysis.orthogonalize` is false); generation, time and stagnation budgets from the configuration. |
| Validator | Per-recording MSE and maximum error thresholds on the training retest and on the held-out recordings. |
| Play | Body positions of the baseline and calibrated replays as a USDA point animation. |

Numerical qualification uses a pointwise tolerance in radians,
`pointwise_precision_tolerance_rad`, converted to Evaluator feature units as
`tolerance / sqrt(N · J)` for N scored training samples and J joints.

### Configuration file

A configuration is a JSON file in the `actuator-calibration/1` format, defined by the
pydantic models in [schema.py](schema.py). Loading rejects unknown keys, missing
quantities, out-of-range values and inconsistent rates, and each error names the path of
the offending field, for example `joint_groups.0.parameters.armature.bounds`.
[actuator-calibration.schema.json](actuator-calibration.schema.json) is generated from the
models. Point a configuration's `$schema` key at it, as
[configs/so101.json](configs/so101.json) does, so that editors can validate and complete the
file. After changing a model, regenerate the schema file with
`python -m examples.actuator_calibration.schema`. A test fails when the committed file is
out of date.

### Using the example from code

`make_tuning` also accepts a validated configuration or a case instead of a file path,
and calibrates against caller-supplied experiments when given `evidence`. The `dataset`
section is then optional, so recordings in any format can be used:

```python
from examples.actuator_calibration.case import make_tuning
from examples.actuator_calibration.data import experiment
from examples.actuator_calibration.schema import ActuatorConfig
from newton_calibration import Evidence

config = ActuatorConfig.model_validate(settings)  # the same fields as a JSON file, without dataset
evidence = Evidence(
    [experiment("sweep", command, measured, dt=0.02, buffer_steps=10, group="session-1")],
    [experiment("holdout", command_2, measured_2, dt=0.02, buffer_steps=10, group="session-2")],
)
tuning = make_tuning(config, "robot.usd", "workspace/my_robot", evidence=evidence)
tuning.run()
```

`command` and `measured` are joint positions in radians, one column per configured joint,
sampled at the control rate. Experiments built with `experiment` weight each recording by
its scored samples, so the objective is the pooled position MSE. The numerical
qualification tolerance is scaled by the scored samples counted from the experiment masks.

The pieces are also usable on their own: `build_case`, `make_template`, `make_search` and
`make_validator` in [config.py](config.py), and `ArticulationAsset` in [asset.py](asset.py),
combine with the core members as in [case.py](case.py). These modules belong to the
example, not to the `newton_calibration` public API, and may change.

### Drive models

A joint group's `drive` names a drive model in [drives.py](drives.py); it defaults to
`joint_pd`, the only model so far. The drive table declares each quantity, whether it can
be calibrated or only fixed, and the Newton model array that holds it. Configuration
validation, case construction, the Newton population and the USD export read it. Adding a
drive model, for example one of the `newton.actuators` drives with a different parameter
set, means adding its table entry, its parameter model in [schema.py](schema.py), and its
support in the population and the USD export.

## 3. Data and asset

[configs/so101.json](configs/so101.json) uses the `nvidia/Anchor-Lab` Hugging Face dataset
at a pinned revision: six of the dataset's `train` recordings for search and the eight
`heldout` recordings for validation. Every file is checked against its declared sha256.
For your own recordings, list the files under `dataset.train` and `dataset.validation`
as plain paths, or map a path to `null`, to skip the check; the run records the sha256 of
every file it reads in the evidence sources either way.
Recordings are long-form Parquet (`time_ns`, `experiment`, `field`, `value`). The example
uses each configured joint's `command_q` and `actual_q`, in radians, and ignores every other
field, so an unrelated signal cannot shorten a recording. These fields are resampled by
linear interpolation onto a uniform 0.02 s grid spanning their overlap.

Commands are interpolated like the measurements. A controller that holds each command until
the next one sees a staircase instead, so when the command stream is not already sampled at
the control rate, the interpolated commands lead the held ones by up to one sample. Resample
such recordings with a zero-order hold before passing them as evidence.

Each fitted joint must move in the training data. The table gives the command range
(rad) and measured velocity RMS (rad/s) per joint after resampling.

| Training recording | Duration | Rotation | Pitch | Elbow | Wrist_Pitch | Wrist_Roll | Jaw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random-waypoints` | 41 s | 1.14 / 0.26 | 0.49 / 0.14 | 0.56 / 0.16 | 0.74 / 0.25 | 0.94 / 0.34 | 0 / 0 |
| `staircase-motion` | 41 s | 1.60 / 0.14 | 0.25 / 0.04 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `wave-motion` | 34 s | 0 / 0 | 0.50 / 0.07 | 0.30 / 0.05 | 0 / 0 | 0.70 / 0.54 | 0 / 0 |
| `gripper-cycles` | 71 s | 0.30 / 0.03 | 0.50 / 0.05 | 0.20 / 0.02 | 0 / 0 | 0 / 0 | 0.80 / 0.49 |
| `multisine` | 120 s | 0.24 / 0.07 | 0.24 / 0.14 | 0.24 / 0.17 | 0.24 / 0.24 | 0.24 / 0.30 | 0.24 / 0.36 |
| `chirp-sweep` | 240 s | 0.30 / 0.39 | 0.30 / 0.45 | 0.30 / 0.39 | 0.30 / 0.39 | 0.30 / 0.39 | 0.30 / 0.39 |

Without the last three recordings the Jaw is never commanded during training, and its
parameters cannot be identified.

To command similar motions on your own robot, the
[Anchor Bench trajectory generator](https://github.com/NVIDIA/anchor-bench/blob/main/docs/trajectory.md)
builds commanded joint positions from holds, transitions, sines and chirps and writes them
to Parquet. It does not drive the robot: playing the commands on your controller and
logging the measured positions is up to you. The
[actuator recipe](../../docs/calibration/recipes/actuator.md#motions-to-command) explains
which motions to choose.

The robot is the dataset's `robot_assets/so101_camera_mass_23g_at_camera.usd`, an SO-101
with a 23 g camera payload. It is downloaded from the same revision and checked against
`asset.usd_sha256`; `--usd` substitutes a local file, which must have the same hash while
`asset.usd_sha256` is declared. Without it, the file is used as is and its hash is recorded
with the asset.

## 4. Install

The CPU tests for configuration and data handling need the `actuator` extra. It includes
pydantic for configuration validation:

```bash
python -m pip install -e ".[cma,actuator,dev]"
```

Simulation additionally needs the repository's pinned Newton revision with OpenUSD
import support and the MuJoCo solver. The unversioned `newton[sim,importers]` resolves to the
pinned revision and adds the MuJoCo and MuJoCo Warp versions that revision requires:

```bash
python -m pip install -e ".[cma,newton,actuator]" "newton[sim,importers]"
```

With these installed,
[test_actuator_newton.py](tests/test_actuator_newton.py) checks
the installation on a CUDA device in under a minute. It runs a shortened version of this
configuration through the whole lifecycle and checks that the result is accepted. It does
not check the identified values:

```bash
python -m newton_calibration.tests --start-directory examples -k test_actuator_newton
```

## 5. Run

```bash
python -m examples.actuator_calibration.run --workspace workspace/actuator
```

The first run downloads the pinned recordings and robot USD into
`~/.cache/newton-calibration/huggingface`;
`--data-root` reads them from a local directory with the same relative paths instead. `--device` selects
the Warp device. The command exits with 0 only for an accepted result. Outputs follow the
[standard run layout](../../docs/user-guide.md#7-read-the-artifacts), with
`candidate_asset.usda` and, if accepted, `release/asset.usda`.

With 30 free parameters the identifiability check can find a rank-deficient local
response and stop the run as `inconclusive`. Reduce or fix parameters, or set
`analysis.allow_rank_reduction`, as an explicit configuration decision.

### Fit on a held-out recording

The figure shows one accepted run of this configuration on the held-out `friction-gravity`
recording, which the search never sees. On the left are the commanded and measured
positions, and the simulation with the baseline values and with the released layer. On the
right is the simulated minus the measured position. The plot shows the first 30 s, and the
RMSE values cover the whole 120 s recording. The run used all 200 generations and reached a
training objective of 6.2e-5 rad². One generation takes about 23 s on one RTX PRO 6000
Blackwell GPU.

![Held-out friction-gravity recording: per-joint measured, commanded, baseline and fitted positions, and the simulation error. The Elbow error drops from 24.9 to 8.7 mrad RMSE, the Jaw error from 4.7 to 1.7 mrad and the Rotation error from 5.0 to 2.5 mrad.](reports/heldout_friction_gravity.png)

- **The Elbow improves the most.** With the baseline values it lags about 40 mrad behind
  the measurement on every downward stroke. The fitted values remove this offset, and its
  RMSE drops from 24.9 to 8.7 mrad.
- **Jaw and Rotation lose most of their reversal error.** With the baseline values, the
  error jumps by about 10 mrad at every reversal, which is the signature of friction. The
  fitted values halve the Rotation RMSE, from 5.0 to 2.5 mrad, and cut the Jaw RMSE from
  4.7 to 1.7 mrad.
- **Pitch, Wrist_Pitch and Wrist_Roll change by less than 1 mrad.** Wrist_Roll gets
  slightly worse, from 2.1 to 2.7 mrad. The objective sums the squared error of all
  joints, so joints that already track well contribute little to it.

Each run reports the position RMSE and maximum absolute error of every joint, in rad, for
every training and held-out recording. Find them under `channels` in
`analysis_reports.training_retest` and `validation_report` of `run_state.json`. Acceptance
uses only the pooled objective and the maximum error, so check these values for a joint
that the fit makes worse.

Position RMSE over all joints and for the Elbow, baseline → fitted, on every held-out
recording of the same run:

| Held-out recording | All joints (mrad) | Elbow (mrad) |
| --- | ---: | ---: |
| `backlash-detection` | 7.2 → 6.0 | 14.7 → 10.7 |
| `coupled-joints` | 7.1 → 6.6 | 15.1 → 12.2 |
| `custom-motion` | 8.5 → 5.4 | 18.7 → 10.0 |
| `diagonal-sweep` | 12.2 → 6.5 | 26.2 → 10.6 |
| `frequency-sweep` | 10.3 → 5.8 | 22.0 → 10.8 |
| `friction-gravity` | 11.0 → 4.8 | 24.9 → 8.7 |
| `hold-under-gravity` | 17.5 → 15.2 | 34.7 → 27.2 |
| `square-pattern` | 22.3 → 13.3 | 51.8 → 28.6 |

The fit improves every held-out recording. `hold-under-gravity` remains the worst: the
Pitch error stays at about 21 mrad with both parameter sets. No training recording holds a
pose under load, so the training data constrains the steady-state error under gravity only
weakly.

The search keeps improving slowly for many generations, and the best candidate of a single
generation is noisy. With `search.patience` at 5, the same search stopped on stagnation
after 24 generations, at a training objective of 7.8e-5 rad². Its held-out error was
5.9 mrad on `friction-gravity` instead of 4.8 mrad, and most of the reversal error of the
Jaw and Rotation remained. Keep `patience` well above a few generations when you adapt the
configuration.

### Several parameter sets can fit equally well

Expect the fit to be non-unique. Several combinations of gains, friction and armature can
reproduce a joint's recorded motion with almost the same loss. For example, PD stiffness
and damping trade off against viscous friction, and so do dry friction and a stiffer drive.
On this example, changing only the search seed, the starting point or the bounds can yield a
solution with a similar loss whose parameter values are completely different. Widening a
bound that a parameter had reached does not necessarily move that parameter further: the
search can settle elsewhere with no parameter near its limits. The identifiability check
does not detect this. It analyzes the response around three anchors and cannot see
separate minima elsewhere in the bounds.

For example, a run with the stiffness bounds narrowed to 1 to 80 N m/rad and the damping
bounds to 0.01 to 5 N m s/rad, otherwise unchanged, reaches the same held-out error,
8.8 mrad RMS over all held-out recordings. Some joints agree between the two runs and
others do not:

| Joint | Stiffness (N m/rad), narrow / wide bounds | Damping (N m s/rad), narrow / wide bounds |
| --- | ---: | ---: |
| Elbow | 12.9 / 12.8 | 0.12 / 0.10 |
| Pitch | 44.7 / 46.8 | 2.5 / 2.7 |
| Wrist_Pitch | 31.3 / 32.7 | 1.8 / 1.8 |
| Rotation | 58 / 4.4 | 3.7 / 0.04 |
| Wrist_Roll | 79 / 12 | 4.9 / 0.43 |
| Jaw | 80 / 133 | 4.5 / 8.5 |

The recordings determine the drive of the Elbow, Pitch and Wrist_Pitch. For Rotation,
Wrist_Roll and Jaw they determine only the joint behavior, not the individual values.

Before using the parameters, check whether the result is unique:

1. Repeat the run with a different `search.seed` in a fresh workspace, and once with
   different baselines or a larger `search.sigma`.
2. Compare the calibrated values in each run's `candidate_asset.usda` with the
   training and held-out scores. If the scores agree but the parameters do not, the
   recordings do not determine those parameters. They determine only the joint
   behavior that every solution reproduces.
3. Do not report a parameter as a physical motor constant unless it agrees across runs.

If the parameters disagree, use one of the following:

- Add recordings that separate the effects. For example, slow constant-velocity
  segments isolate friction, holds under load isolate stiffness, and fast reversals or
  chirps isolate armature and damping. Each recording should be its own acquisition
  group.
- Fix quantities that are known independently, such as datasheet armature or a
  measured friction, with equal bounds. Narrow the other bounds only with a physical
  justification.
- When the simulation only needs to reproduce joint behavior, accept any validated
  solution. In that case, treat the individual values as an equivalent model rather than
  measured properties.

Batch files keep candidate values, scores and statuses but not trajectories
(`record_traces` is false in the configuration), and the sensitivity Jacobians are
stored in `analysis/sensitivity.npz`. Full trajectory records for these recordings
take about 2 GB per batch.

The replay runs in blocks of 256 control intervals. The GPU holds the commands and recorded
joint positions of one block, so GPU memory does not grow with recording length; the host
still holds the joint positions of the whole pass, about 4 bytes per control step, world
and joint.

## 6. Limitations

- Only scalar (one-coordinate, one-DOF) joints and the `joint_pd` drive model are supported.
- Replay resets joint positions only. A floating base starts from the USD pose at rest, no
  ground or contact is added, and only joint positions are scored, so whole-robot legged
  calibration is out of scope.
- Replay starts from the measured joint positions with zero velocity.
- A single run returns one of possibly several equally good parameter sets; see
  [Several parameter sets can fit equally well](#several-parameter-sets-can-fit-equally-well).
