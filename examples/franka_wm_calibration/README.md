<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Franka world-model calibration

This example supplies a fixed-base Franka arm to the shared world-model
workflow. The pinned Newton asset family is called `franka_emika_panda`;
its supplied `urdf/fr3_franka_hand.urdf` is a **Franka Research 3 (FR3)**.
The seven arm joints move, both fingers are welded open at 0.04 m, and the
base, hand and finger inertias retain their nominal values.

## Quick start

Use the [shared scientific runtime](../wm_calibration/runtime.json), with
Newton, Warp, MuJoCo, Torch and PhysicsNeMo Robotics available. From the
repository root, select the Franka JSON through the same command as G1/GO2:

```bash
PROFILE=examples/wm_calibration/configs/franka.json
WM_RUNTIME_PYTHON=/path/to/runtime/.venv/bin/python
for stage in check probe configs collect-target collect-wm train-wm prepare identify evaluate report; do
  uv run -m examples.wm_calibration.run "$stage" \
    --config "$PROFILE" --runtime-python "$WM_RUNTIME_PYTHON" --device cuda:0
done
```

The default workspace is `workspace/franka-wm`. Supply `--workspace` to keep
another run separate. `--assets` may point to a local Newton Franka asset
directory or the FR3 URDF; otherwise Newton downloads its pinned asset.
The internal joint PD controller tracks deterministic multisine position
targets, so no pretrained controller checkpoint is required. Add `--dry-run`
to inspect commands without creating files or launching children.

The `run` stage reuses prepared recordings and a frozen model and executes
`check → prepare → identify → evaluate → report`; it does not collect or train.
With `--source-workspace`, `run` first imports a compatible Franka workspace.

## Configuration and physical parameters

[franka.json](../wm_calibration/configs/franka.json) uses the same numerical
training recipe as G1 and GO2:

| Setting | Value |
| --- | --- |
| Physics / recording | 2 ms / 500 Hz |
| Controls | 20 ms / 50 Hz, held for ten fine steps |
| WM | One fresh Adam, constant lr 2e-4, B2048/W32, exactly 30,000 updates |
| SysID | Ideal → 800 Adam updates, lr 0.01, B512/W32, seed 0 |
| Supervised observations | Encoder position7 [rad] and velocity7 [rad/s] |
| State / action / parameters | 14 / 7 / 77 |
| Evaluation | First 100 of 256 open-loop controls; three closed-loop rotations |

The normalized 77-parameter family includes seven link masses, 21 COM
coordinates, 21 principal inertias, and seven each of encoder offset,
armature, friction and damping. Principal axes stay fixed. Parameters are
clamped to [-1, 1]. Encoder state is `q_physical - offset`, and the physical
PD target is the absolute encoder command plus offset. Kp 80 and Kd 4 are
fixed. Neither fitting nor the command generator reads hidden target theta.

WM training uses 1,024 training and 64 development physical configurations,
four 10 s trajectories each. Five private target configurations each have
36 identification/development and four held-out 10 s trajectories. Whole
episodes are reserved for development; 288 disjoint W32 windows are frozen
before fitting. Evaluation commands never enter fit or development windows.
All state channels used for window initialization are encoder observables.

`adapter_options.smoke=true` permits explicitly reduced collection for
functional checks. Such artifacts retain `formal=false`; full tests use the
unmodified bundled profile and complete update/data budgets.

## Artifacts and results

`inputs/` stores ideal readback, frozen commands, supervised WM data and blind
target observations. Hidden target configurations live only under
`inputs/prepared/private/`; only collection and final true-parameter replay
open them. `weights/training/` retains the single WM stage, whose selected
checkpoint is copied to `weights/world_model.pt`. `manifests/` freezes
episode splits. `fits/robot_N/theta_last.npy` is the 800-update candidate.

`evaluations/` stores Ideal, identified-WM and true-parameter physical replay;
`reports/results.json` and `reports/index.html` expose scores and coverage.
Closed-loop replay runs the full held-out commands through the plant's joint
PD controller. Failed or short trajectories remain in the coverage record
and cannot produce full-horizon aggregate scores.

The shared `Tuning` lifecycle exports a parameter candidate. Sensitivity and
identifiability remain unassessed, so it does not publish an accepted asset.
No new full-budget Franka accuracy result is bundled with this example.
