<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Robot arm actuators

This recipe calibrates the position-controlled drives of a fixed-base robot arm. It
replays recorded joint position commands in Newton and fits, per joint, the drive
stiffness and damping, the joint friction and the armature, so that the simulated joint
positions follow the measured ones.

The recipe needs:

- Recordings of the commanded and the measured joint positions of the robot, on one clock
- A USD of the robot with correct link masses and inertias
- The effort limit and the command delay of the drives

The [actuator calibration example](../../../examples/actuator_calibration/README.md)
implements the recipe for an SO-101 arm. Use the recipe to calibrate your own robot, or
to understand what the example data contains.

## What this recipe calibrates

The example fits the `joint_pd` drive model: the joint position-target PD drive that
Newton's `SolverMuJoCo` simulates. For every configured joint, it fits five quantities
independently:

| Parameter | Newton model array | Unit (revolute joint) | Bounds in the example |
|---|---|---|---|
| `<joint>.stiffness` | `joint_target_ke` | N m/rad | 1 to 500, log scale |
| `<joint>.damping` | `joint_target_kd` | N m s/rad | 0.01 to 20, log scale |
| `<joint>.dry_friction` | `joint_friction` | N m | 0 to 1 |
| `<joint>.viscous_friction` | `joint_damping` | N m s/rad | 0 to 2 |
| `<joint>.armature` | `joint_armature` | kg m² | 0 to 0.1 |

The SO-101 has six joints, so the example searches 30 parameters. A bound with equal
limits fixes a quantity instead of fitting it.

Each recording is replayed from the measured joint positions of its first sample. Every
control interval applies the recorded command, and the simulated joint positions are
compared with the measured ones. The objective is the position mean squared error in rad²,
pooled over all scored samples and joints of the training recordings.

The example makes these assumptions. Use the recipe only if your robot agrees with them.

- The base is fixed, and the robot touches nothing during a recording. Replay adds no
  ground or contact, so legged and whole-body calibration are out of scope.
- Every calibrated joint is a scalar joint (one coordinate, one degree of freedom).
- The drive tracks a joint position command with a PD law and constant gains. The effort
  limit and the command delay are fixed, not fitted.
- Every recording starts at rest: replay starts from the measured positions with zero
  velocity.
- The link masses and inertias in the USD are correct. The fit has no parameter for
  them, so a missing payload biases the drive parameters.
- The fitted values are an equivalent model of the drive in this controller at this
  command rate. They are not necessarily motor constants; see
  [Several parameter sets can fit equally well](../../../examples/actuator_calibration/README.md#several-parameter-sets-can-fit-equally-well).

## What you need

| Item | Use |
|---|---|
| The robot, with a joint position controller | The calibration object. The controller must accept joint position commands at a fixed rate. |
| Joint encoders | Measure the joint positions. The fit compares positions only. |
| A logger | Records commanded and measured positions with timestamps from one clock |
| A USD of the robot | Kinematics, masses and inertias for the replay. The example uses an SO-101 USD with a 23 g camera payload. |
| A computer with a CUDA GPU | Runs the Newton replay. The configuration checks run on the CPU. |

## Measure the robot directly

Do not fit quantities that you can measure or look up. The example fixes these values in
[configs/so101.json](../../../examples/actuator_calibration/configs/so101.json):

| Quantity | Example value | Where it goes |
|---|---|---|
| Drive effort limit | 3.35 N m | `effort_limit` of the joint group |
| Joint velocity limit | 30 rad/s | `velocity_limit`. It is recorded, but `SolverMuJoCo` does not enforce it. |
| Command delay | 0 ms | `delay_ms`, rounded to whole control steps |
| Command rate | 50 Hz | `simulation.control_freq`, and `dataset.dt` = 1 / rate |
| Payload and link inertias | 23 g camera | The USD |

Measure the command delay from step commands: it is the time from a command step to the
first measured motion. When the datasheet or a separate measurement gives a quantity of
the fit, such as the armature or the friction of a joint, fix it with equal bounds. Every
fixed quantity removes a direction in which the fit can trade one parameter for another.

## Record the data

Command the joints with your position controller and log the commands and the measured
positions. Start every recording at rest, and hold the start pose briefly before the
motion: the first `dataset.buffer_time` of each recording is replayed but not scored,
so that the replay can settle.

### Recording requirements

| Requirement | Why | In the example |
|---|---|---|
| Commanded and measured joint positions for every fitted joint | The replay applies the commands and scores the positions | `<joint>/command_q`, `<joint>/actual_q` |
| One clock for commands and measurements, in integer nanoseconds | A time offset between the two looks like a delay or a softer drive | `time_ns` |
| Positions in radians (meters for prismatic joints) | The fit scores position errors in these units | Radians |
| Measured positions faster than the control rate | They are resampled onto the control grid | About 490 Hz |
| Commands at the control rate, as the controller applied them | Logged commands are interpolated linearly; see [Process the recordings](#process-the-recordings) | About 60 Hz; `chirp-sweep` about 25 Hz. Control rate 50 Hz. |
| One file or experiment per motion | Each file is one acquisition group and one validation unit | 14 files |

Other logged signals are ignored, so log what else is useful, such as velocities, load,
temperature or voltage. The example files contain these as well.

### Motions to command

Every fitted joint must move in the training data. A joint that does not move leaves its
parameters undetermined, and in the example the Jaw is commanded only in the last three
training recordings. Beyond that, each parameter shows in a different kind of motion:

| Motion | What it shows | Example recording |
|---|---|---|
| Multisine, a different base frequency per joint | Stiffness, damping and armature of all joints at once, and their coupling. Separate frequencies keep the joints apart. | `multisine`: base frequencies 0.10 to 0.85 Hz |
| Chirp, a sine of rising frequency | Damping and armature. The tracking lag grows with frequency. | `chirp-sweep`, all joints together |
| Slow constant-velocity motions and reversals | Dry and viscous friction, which dominate at low speed and change sign at a reversal | `wave-motion` |
| Holds against gravity | Stiffness, from the steady position error under load | Held out only: `hold-under-gravity` |
| Command steps | The command delay, which is set rather than fitted | `staircase-motion` |
| Waypoint and task-like motions | A mix, close to the later use | `random-waypoints`, `gripper-cycles` |

The table gives the command range (rad) and measured velocity RMS (rad/s) of each
training recording after resampling:

| Training recording | Duration | Rotation | Pitch | Elbow | Wrist_Pitch | Wrist_Roll | Jaw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random-waypoints` | 41 s | 1.14 / 0.26 | 0.49 / 0.14 | 0.56 / 0.16 | 0.74 / 0.25 | 0.94 / 0.34 | 0 / 0 |
| `staircase-motion` | 41 s | 1.60 / 0.14 | 0.25 / 0.04 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `wave-motion` | 34 s | 0 / 0 | 0.50 / 0.07 | 0.30 / 0.05 | 0 / 0 | 0.70 / 0.54 | 0 / 0 |
| `gripper-cycles` | 71 s | 0.30 / 0.03 | 0.50 / 0.05 | 0.20 / 0.02 | 0 / 0 | 0 / 0 | 0.80 / 0.49 |
| `multisine` | 120 s | 0.24 / 0.07 | 0.24 / 0.14 | 0.24 / 0.17 | 0.24 / 0.24 | 0.24 / 0.30 | 0.24 / 0.36 |
| `chirp-sweep` | 240 s | 0.30 / 0.39 | 0.30 / 0.45 | 0.30 / 0.39 | 0.30 / 0.39 | 0.30 / 0.39 | 0.30 / 0.39 |

In every training recording, 95 % of the command power lies below about 2 Hz.

```{important}
The example data shows what this dataset contains, not a minimum. On the example, runs
with different seeds or bounds reach a similar loss with very different parameter
values, so these recordings do not determine every parameter. Recordings that separate
the effects, such as holds under gravity for the stiffness and slow reversals for the
friction, narrow this down.
```

Tips:

- **Choose amplitudes and speeds for the parameter you want.** An effect is identifiable
  only when it changes the measured position by clearly more than the encoder resolution
  and noise. Friction needs slow motions, where it is a large part of the torque. Damping
  and armature need fast changes, where the tracking lag is visible.
- **Stay away from joint limits and contacts.** The replay has no contact, and a joint
  limit hit is not part of the drive model.
- **Record the validation motions separately.** Use motions that the training set does
  not contain. The example holds out eight recordings, among them `coupled-joints`,
  `frequency-sweep` and `hold-under-gravity`.
- **Keep the run time in mind.** All training recordings are replayed for every
  generation of the search, so the run time grows with their total length: 547 s in the
  example.

## Process the recordings

The example reads long-form Parquet files with the columns `time_ns`, `experiment`,
`field` and `value`, one row per scalar sample. A file can contain several experiments.
The example uses the fields `<joint>/command_q` and `<joint>/actual_q` of every configured
joint and ignores all other fields. `dataset.joint_name_mapping` maps the joint names of
the recording to the USD joint names.

For each experiment, the example resamples these fields by linear interpolation onto a
uniform grid with interval `dataset.dt`, over the time span that all of them cover. The
first `dataset.buffer_time` of the grid is masked.

Commands are interpolated like the measurements. A controller that holds each command
until the next one sees a staircase instead, so when the command stream is not already
sampled at the control rate, the interpolated commands lead the held ones by up to one
sample. Resample such recordings with a zero-order hold before passing them as evidence,
or record the commands at the control rate.

Recordings in another format can skip the Parquet files: build the experiments in code
and pass them to the example, as
[Using the example from code](../../../examples/actuator_calibration/README.md#using-the-example-from-code)
shows.

## Arrange the data for the example

A run reads one configuration file in the `actuator-calibration/1` format. The example's
[configuration](../../../examples/actuator_calibration/configs/so101.json) points its
`$schema` key at the generated
[JSON Schema](../../../examples/actuator_calibration/actuator-calibration.schema.json), so
editors validate and complete the file. Loading rejects unknown keys, missing quantities,
out-of-range values and inconsistent rates, and names the path of the offending field.

To calibrate your own robot, copy the configuration and change these values:

| Where | Change it when |
|---|---|
| `asset.path`, `asset.usd_sha256` | Always: your USD. Omit the digest to record the hash of whichever file is used. |
| `joint_groups[].names` | Always: your USD joint names. Joints in one group share bounds and fixed values, but each joint gets its own parameters. |
| `effort_limit`, `velocity_limit`, `delay_ms` | Always: your measured or datasheet values |
| `joint_groups[].parameters` | Your drives are much stiffer or softer than the example's, or you fix known quantities with equal bounds |
| `simulation.control_freq`, `dataset.dt` | Always: your controller's command rate and its period |
| `simulation.physics_freq` | An integer multiple of the control rate. Raise it when the numerical check fails. |
| `dataset.buffer_time` | Your recordings start with a transient that the replay from rest does not reproduce |
| `dataset.provider`, `repo_id`, `revision` | Remove them for local files and pass `--data-root` |
| `dataset.train`, `dataset.validation` | Always: your files, as a list of paths, or as `{path: sha256}` to check each file |
| `dataset.joint_name_mapping` | The joint names in your recordings differ from the USD |
| `search.world_count` | Candidates per generation; lower it when GPU memory is short |
| `acceptance` | You need a stricter or looser acceptance |

## Run the example

Install the package with the `cma` and `actuator` extras, and Newton with OpenUSD import
support and the MuJoCo solver:

```bash
pip install -e ".[cma,newton,actuator]" "newton[sim,importers]"
python -m examples.actuator_calibration.run --workspace RUNS
```

`--config` selects your configuration, `--data-root` reads the recordings from a local
directory, `--usd` substitutes a local robot USD, and `--device` selects the Warp device.
The first run with the bundled configuration downloads the pinned recordings and the USD
into `~/.cache/newton-calibration/huggingface`. The command exits with 0 only for an
accepted result.

| Requirement | Value used in the example |
|---|---|
| Newton | Commit `d37f4d3` |
| Warp | 1.17.0 |
| GPU | One CUDA GPU |
| Optimizer | `CMAES`, 256 candidates per generation, at most 200 generations or 4 hours |

To check an installation first, run the
[installation check](../../../examples/actuator_calibration/README.md#4-install).
It runs the whole lifecycle on an 8 s excerpt of two recordings in well under a minute.

## Interpret the results

A run prints its result and writes a run directory. The
[quick start](../../quickstart.md#understand-the-result) explains the result fields and
the files.

Read the result in this order:

1. **Acceptance.** `accepted` means that the fit passed the numerical, identifiability,
   training and validation checks.
2. **Numerical qualification.** The run replays candidates again with each refinement of
   the configuration: twice the physics frequency, and twice the solver iterations. No joint position may change by more
   than `pointwise_precision_tolerance_rad`, 0.02 rad in the example.
3. **Identifiability.** With 30 free parameters, the local analysis can find directions
   that the recordings do not determine, and the run stops as `inconclusive`. Fix or
   remove parameters, add recordings, or set `analysis.allow_rank_reduction` as an
   explicit decision.
4. **Training retest.** Each training recording must stay within the acceptance
   thresholds: a position MSE of at most 0.0025 rad² and no error above 0.5 rad in the
   example.
5. **Validation.** Each held-out recording must stay within the same thresholds.

```{note}
The acceptance thresholds of the example are set in its configuration and were not
derived from a run. Review them for your robot and its later use before you rely on the
acceptance.
```

A single run returns one of possibly several equally good parameter sets. Before you
use the values as physical properties, repeat the run with another seed and compare, as
[Several parameter sets can fit equally well](../../../examples/actuator_calibration/README.md#several-parameter-sets-can-fit-equally-well)
describes.

| Pattern | Where to look |
|---|---|
| A parameter ends at its bound | Widen the bound and run again. If the loss stays the same and the other parameters move, the recordings do not determine it. |
| Runs with different seeds give the same loss but different values | Add recordings that separate the effects, or fix known quantities |
| The error is largest right after the start of every recording | `buffer_time`, or a recording that does not start at rest |
| The simulation leads or lags the measurement by a constant time | `delay_ms`, or the timestamps of the commands |
| One joint fits poorly while the others fit well | Its commands in the training data, its effort limit, or the inertia of the links it carries |

## Use the result

An accepted run writes `release/asset.usda`. It is a sparse USD layer that sublayers the
source USD through a relative path and authors only the joint drive, armature, friction,
damping and limit values, in USD drive units. Load it with Newton's USD importer in
place of the source USD.

The values are valid for this robot with this payload, controller and command rate, and
for motions like the recorded ones.

## Reference data

The example uses the `so101_arm_50motion` recordings of the
[`nvidia/Anchor-Lab`](https://huggingface.co/datasets/nvidia/Anchor-Lab) dataset at
revision `be6010113e7b769e68f2779fbdf321908725f929`: six training recordings for the search
and eight held-out recordings for validation. The
[configuration](../../../examples/actuator_calibration/configs/so101.json) lists every file
with its SHA-256, and the robot USD `robot_assets/so101_camera_mass_23g_at_camera.usd`
comes from the same revision.
