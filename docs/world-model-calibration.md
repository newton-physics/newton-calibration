<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# World-model calibration

The experimental `newton_calibration.world_model` module provides a
system-agnostic world-model calibration layer:

- `StateSpace` and `EuclideanStateSpace`: state geometry, increment algebra, and
  observation residuals for any dynamical system;
- `create_world_model`: parameter-conditioned ParallelNeRD constructor with
  running input/output normalizers and error floors;
- `collect_world_model_data`: bounded fine-step transition collector;
- `fit_world_model_normalizers`, `world_model_evaluation_sets`,
  `evaluate_world_model`, and `run_world_model_training`: shared WM learning;
- `dense_world_model_loss` and `fit_world_model_parameters`: frozen-WM
  parameter identification integrated into the common `Tuning` lifecycle;
- `load_profile`, `validate_profile`, and `load_adapter`: versioned JSON
  configuration and registry-free adapter loading.

The shared module does not import any example, robot morphology, or simulator.
Two bundled examples plug into this interface: **G1** (floating-base SE(3)
humanoid) and **Franka FR3** (fixed-base 7-axis arm).

```mermaid
flowchart TD
    Config[JSON system profile] --> Profile[Shared profile loader]
    Profile --> Adapter[Configured adapter module]
    Adapter --> G1[G1 example]
    Adapter --> Franka[Franka FR3 example]
    Adapter --> Other[Any dynamical system adapter]
    G1 --> Space[StateSpace + ConditionalWorldModel]
    Franka --> Space
    Other --> Space
    Space --> Learning[Shared world-model training]
    Learning --> Identification[Shared frozen-WM parameter identification]
    Identification --> Candidate[Last-update parameter candidate]
    Candidate --> Replay[Adapter-owned physical evaluation]
```

## Switch examples

Run from a repository checkout; `--config` selects the example and its workspace:

```bash
uv run -m examples.wm_calibration.run run \
  --config examples/wm_calibration/configs/g1.json --dry-run
uv run -m examples.wm_calibration.run run \
  --config examples/wm_calibration/configs/franka.json --dry-run
```

Dry runs print the selected-runtime commands without creating files or starting
child processes. To execute a stage, pass `--runtime-python` for the scientific
environment, supply the example's input paths, and remove `--dry-run`. `run`
reuses a frozen model (`check`, optional `import-data`, `prepare`, `identify`,
`evaluate`, `report`). Fresh collection and training are explicit stages:

```bash
PROFILE=examples/wm_calibration/configs/franka.json
WM_RUNTIME_PYTHON=/path/to/runtime/.venv/bin/python
for stage in check probe configs collect-target collect-wm train-wm prepare identify evaluate report; do
  uv run -m examples.wm_calibration.run "$stage" \
    --config "$PROFILE" --runtime-python "$WM_RUNTIME_PYTHON"
done
```

See the [G1 instructions](../examples/g1_wm_calibration/README.md) and
[Franka instructions](../examples/franka_wm_calibration/README.md) for assets
and environment requirements.

Both bundled profiles share the same numerical recipe:

| Setting | G1 and Franka |
| --- | --- |
| Physics and recording | 2 ms / 500 Hz |
| Controller | 20 ms / 50 Hz; ten fine steps per action |
| SysID | Ideal → 800 Adam updates; W32, B512, lr 0.01, seed 0 |
| WM training | W32, B2048, Adam 2e−4, 30,000 continuous updates (`fixed_steps: true`), eval 1,000 |
| WM execution | Single Adam state; constant learning rate; grad clip 1; floor scale 0.1; 4 prefetch workers |
| Evaluation | First 100 of 256 controls for open replay; three closed-loop rotations |

System-specific details live strictly in each example:

- **G1** (`examples/g1_wm_calibration`): floating-base 29-joint humanoid
  (`state_dim=71`, `action_dim=29`, `parameter_dim=326`). Subclasses
  `StateSpace` (`G1StateSpace`) for SE(3) root-invariant features, SO(3)
  increments, and a 61-channel onboard sensor loss (pelvis body gyro, joint
  positions, joint velocities) divided by 70.
- **Franka FR3** (`examples/franka_wm_calibration`): fixed-base 7-joint arm
  with welded fingers (`state_dim=14`, `action_dim=7`, `parameter_dim=77`).
  Uses `EuclideanStateSpace(14)` directly with all 14 encoder position/velocity
  channels supervised and onboard-observable, driven by frozen multisine
  targets and an internal joint PD controller (no external policy required).

## Configuration and provenance

A JSON profile declares `schema_version`, `adapter`, `system` (`name`,
`state_dim`, `action_dim`, `parameter_dim`, and optional `observation_channels`
/ `loss_denominator`), `timing`, `identification`, `world_model`, `paths`,
`runtime`, and optional example-owned `dataset`, `evaluation`, and
`adapter_options`. No robot-specific fields (such as joint counts or motion
clip lists) are required by the core schema.

Precedence is common defaults → adapter defaults → JSON values → explicit CLI
options. Paths in JSON resolve relative to the config file; explicit CLI paths
resolve from the caller's working directory while preserving virtualenv Python
symlinks.

## Add another system

1. Choose `EuclideanStateSpace(state_dim, error_floor=...)` for vector/fixed-base
   systems, or subclass `StateSpace` for Lie-group or partial-observation geometry.
2. Construct the model with `create_world_model(state_space, action_dim=..., parameter_dim=...)`.
3. Collect fine-step transitions via `collect_world_model_data(...)`, fit normalizers
   via `fit_world_model_normalizers(...)`, and train via `run_world_model_training(...)`.
4. Fit unknown parameters via `fit_world_model_parameters(case, out, profile=...)`
   using the default `dense_world_model_loss` (or a custom loss callback) and a
   `sample(fit, batch, window, rng)` callback.
5. Optionally expose a workflow adapter (`validate_profile`, `commands`, `execute`)
   and point a JSON file's `adapter` field to it—no registry edit is needed.

## Outcome and verification

Parameter identification runs inside the common `Tuning.run()` lifecycle.
Sensitivity and identifiability are explicitly recorded as `not_assessed`, so
the framework outcome remains `inconclusive` and no accepted asset is published
automatically. `theta_last.npy` is exported as the physical-evaluation
candidate.
