<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# World-model calibration

The experimental `newton_calibration.world_model` module provides a shared
configuration, learning, and parameter-identification layer. Robot examples
supply physical parameter mappings, state algebra, observations, datasets,
world-model construction, controllers, and simulator replay. The shared layer
does not import either robot example or select robots by name.

```mermaid
flowchart TD
    Config[JSON configuration] --> Profile[Shared profile loader]
    Profile --> Adapter[Configured adapter module]
    Adapter --> G1[G1 example]
    Adapter --> GO2[GO2 example]
    Adapter --> Franka[Franka FR3 example]
    Adapter --> Other[Another system adapter]
    G1 --> Case[Prepared model, observations, sampling and loss callbacks]
    GO2 --> Case
    Franka --> Case
    Other --> Case
    Case --> Learning[Shared world-model learning]
    Learning --> Identification[Shared frozen-WM parameter identification]
    Identification --> Candidate[Last-update parameter candidate]
    Candidate --> Replay[Adapter-owned physical evaluation]
```

## Switch examples

Run these commands from a repository checkout. The command and implementation
stay the same; `--config` selects the example and its separate workspace:

```bash
uv run -m examples.wm_calibration.run run \
  --config examples/wm_calibration/configs/g1.json --dry-run
uv run -m examples.wm_calibration.run run \
  --config examples/wm_calibration/configs/go2.json --dry-run
uv run -m examples.wm_calibration.run run \
  --config examples/wm_calibration/configs/franka.json --dry-run
```

Dry runs print the actual selected-runtime commands without creating files or
starting children. To execute a stage, provide `--runtime-python` for the
scientific environment, the example's input paths, and remove `--dry-run`.
`run` reuses a frozen model and executes `check`, optional `import-data`,
`prepare`, `identify`, `evaluate`, and `report`. Fresh collection and training
are explicit stages:

```bash
PROFILE=examples/wm_calibration/configs/go2.json
WM_RUNTIME_PYTHON=/path/to/runtime/.venv/bin/python
for stage in check probe configs collect-target collect-wm train-wm prepare identify evaluate report; do
  uv run -m examples.wm_calibration.run "$stage" \
    --config "$PROFILE" --runtime-python "$WM_RUNTIME_PYTHON"
done
```

Supply the controller and assets required by the selected example. See the
[G1 instructions](../examples/g1_wm_calibration/README.md),
[GO2 instructions](../examples/go2_wm_calibration/README.md), and
[Franka instructions](../examples/franka_wm_calibration/README.md). The scientific
environment differs from the optional solver pin used by the sliding-box
example; the base package dependency set stays unchanged.

The three bundled profiles use the same numerical recipe:

| Setting | G1, GO2 and Franka |
| --- | --- |
| Physics and recording | 2 ms / 500 Hz |
| Controller | 20 ms / 50 Hz; ten fine steps per action |
| SysID | Ideal → 800 Adam updates; W32, B512, lr 0.01, seed 0 |
| WM training | W32, B2048, Adam 2e−4, exactly 30,000 continuous updates, eval 1,000 |
| WM execution | One Adam state; constant learning rate; gradient clipping 1; floor scale 0.1; prefetch workers 4 |
| Evaluation | First 100 of 256 controls for open replay; three closed-loop rotations |

World-model training executes one continuous stage of 30,000 successful
updates with a single Adam optimizer state. The stage uses `fixed_steps: true`,
so development patience never stops it early. The selected checkpoint is
published from `weights/training` to `weights/world_model.pt`.
SysID executes exactly 800 successful updates. Nonfinite losses or gradients
fail a fixed-budget stage explicitly instead of silently reducing its update
count. The 30,000-update choice rounds the retained approximately three-hour
WM run; elapsed time is measured independently and can differ by robot/GPU.

Robot-intrinsic layouts remain in their adapters: G1 has 29 joints, state71,
theta326 and a 61-channel sensor loss divided by 70; GO2 has 12 joints,
state37, theta139 and a 27-channel sensor loss divided by 36. Both supervise
body gyro, joint position, and joint velocity. Neither uses root pose or
world linear velocity as a direct SysID target residual. Both examples still
initialize model windows from complete simulated state. A different adapter
can supply another state representation and observation objective.

Franka uses the pinned Newton Franka Research 3 (FR3) asset with a fixed base
and welded fingers: seven arm joints, state14, theta77, and a 14-channel
encoder position/velocity loss divided by 14. Its complete initial state is
onboard-observable. The internal joint PD controller tracks frozen multisine
encoder targets; it requires no pretrained motion policy. Its fit, development
and held-out trajectories use disjoint episode state footprints.

## Configuration and provenance

A profile declares `schema_version`, `adapter`, `robot`, `timing`,
`identification`, `world_model`, `dataset`, `evaluation`, `paths`, and `runtime`.
Optional `adapter_options` contains adapter-specific configuration. The shared
loader validates common fields and calls the selected adapter's
`validate_profile(profile)` for its own model and dataset contracts. WM
optimizer and update settings live under `world_model.training`; `--wm-updates`
and `--wm-lr` override its update count and learning rate.

Precedence is common defaults → adapter defaults → JSON values → explicit
command-line options. Paths written in a JSON file resolve relative to that
file. Explicit CLI paths resolve from the caller's directory. Runtime Python
paths preserve virtual-environment symlinks. Source configuration, effective
configuration, model, dataset, split, and source-code fingerprints are saved
with run artifacts. Dimensional and timing checks reject a model or recording
for another example; GO2's older 200 Hz artifacts are incompatible with the
bundled 500 Hz profile.

## Add another system

Create an example-owned adapter module and point a JSON file's `adapter` field
to it. No robot registry or shared optimizer edit is required. The workflow
adapter implements:

| Hook | Responsibility |
| --- | --- |
| `default_profile()` | Optional example defaults |
| `validate_profile(profile)` | Validate the example's morphology, assets, and data contract |
| `commands(stage, args, profile)` | Build argv lists without side effects |
| `execute(stage, args, profile)` | Launch the selected-runtime stage and retain its result |
| `runtime_environment(args, profile)` | Optional runtime isolation and dependency activation |

The adapter prepares a case for
`newton_calibration.world_model.fit_world_model_parameters`. Its required
runtime members are `model`, `data`, `fit`, integer development `windows`,
normalized `initial` parameters, named input `paths`, and `data_identity`.
Its required callbacks are:

```python
dense_loss(model, data, trajectories, starts, theta, device, *, window, grad=False)
sample(fit, batch, window, rng)  # integer trajectory/start vectors
map_starts(fit, trajectories, starts, window)  # source-coordinate starts
```

The loss returns a finite scalar and performs backward when `grad=True`.
Sampling and loss semantics belong to the adapter; the common optimizer owns
Adam, seeding, projection, update counts, frozen model weights, checkpointing,
and export/reload checks. Optional case fields bind source files, unchanged
input verification, supervised reference steps, and whether initialization
uses privileged state. The API also supports fixed-base state layouts;
state dimensions are not inferred from a floating-base robot formula.

WM data generation also uses a shared engine:
`collect_world_model_data(step, write_step, ...)`. The simulator adapter resets
the scene and writes the initial state. Each control callback returns the held
action, all fine-step states, and done/failure masks; the shared collector
checks cadence, dimensions, finite prefixes, termination and actual lengths.
Its writer callback persists the example's array format. A collection stopped
at a cap without natural termination is explicitly truncated and non-formal.
WM learning uses `run_world_model_training` plus the shared normalizer and
evaluation helpers, so example adapters do not duplicate optimizer loops.

## Outcome and verification

Parameter identification uses the existing `Tuning.run()` lifecycle. The
fixed training protocol records sensitivity and identifiability as
`not_assessed`, so its framework result is `inconclusive`. It exports the
last-update parameter candidate for physical evaluation and does not publish
an accepted calibrated asset. The candidate JSON is a parameter payload;
its temporary loss environment is process-local. The `.npy` parameter vector
is the portable physical replay input.

CPU tests cover both robot adapters, all 800 updates on small objectives,
profile-only dispatch, a third fixed-base system, model/recording rate guards,
sensor objectives, and checkpoint gradients. These are execution and numerical
checks; they do not establish new GPU training or physical-replay scores.
