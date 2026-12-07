<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# GO2 world-model calibration example

This example supplies GO2-specific data, state algebra, physical parameter
mapping, ParallelNeRD construction, velocity controller, and Newton
`SolverMuJoCo` replay to the shared world-model calibration workflow.

Select [configs/go2.json](../wm_calibration/configs/go2.json) through the
[common entry point](../wm_calibration/README.md):

```bash
uv run -m examples.wm_calibration.run run \
  --config examples/wm_calibration/configs/go2.json \
  --runtime-python /path/to/runtime/.venv/bin/python --device cuda:0
```

The retained-model `run` command expects prepared inputs, target recordings,
and `weights/world_model.pt` in `workspace/go2-wm`, or an explicit
`--source-workspace` to import a compatible workspace. `--model`, `--policy`,
`--assets`, and `--workspace` override file locations. Add `--dry-run` to
inspect the selected commands without writing files or starting a process.

For a fresh workspace, execute the following explicit stages with the same
configuration and runtime arguments:

```text
check → probe → configs → collect-target → collect-wm → train-wm
      → prepare → identify → evaluate → report
```

`probe` reads the Newton GO2 nominal asset. `configs` imports or binds the
asset's pretrained `mjw_go2.pt` policy and creates the planned parameter and
command profiles. `--assets` can point to a local Newton `unitree_go2` asset
directory; otherwise the Newton asset cache is used. The controller uses
fixed Kp 50, Kd 1, and action scale 0.25. The policy never receives target
parameters. The GO2 workflow does not activate the G1 Isaac Lab task overlay.
The selected scientific dependencies are recorded in the
[shared runtime manifest](../wm_calibration/runtime.json).

## Configuration

The bundled GO2 and G1 profiles have identical timing, identification,
world-model learning, and evaluation settings: 2 ms physics/recording,
20 ms controls, W32/B512/Adam0.01/800 updates from Ideal, and the same
continuous 30,000-update WM training recipe. Existing 5 ms / 200 Hz GO2 models or
recordings must be recollected and retrained for this profile; they are never
relabeled or resampled by the import stage.

WM training runs one continuous stage of exactly 30,000 updates with a single
Adam optimizer state, a constant learning rate of 2e−4, B2048/W32, evaluation
every 1,000 updates, and four prefetch workers. SysID runs exactly 800 updates.
Early stopping is disabled in both bundled profiles. Invalid losses/gradients
fail a fixed-budget stage.

GO2 intrinsic dimensions are:

| Quantity | Layout |
| --- | --- |
| Identified bodies | Base plus twelve actuated links; 13 total |
| Joints | FL, FR, RL, RR; hip, thigh, calf per leg |
| State | Root link p3, quaternion xyzw4, world v3, world omega3, encoder q12, dq12 |
| Parameters | 139 normalized values in [−1, 1] |
| Parameter groups | Mass13, COM39, inertia39, offset12, armature12, friction12, damping12 |
| Sensor loss | Body gyro3 + encoder q12 + dq12; normalized SSE divided by 36 |

The adapter preserves root COM-to-link velocity conversion and the encoder
offset convention when reading/writing the plant. Nominal friction/damping
coordinates are −1. The supervised WM training corpus contains 1,024 train
and 64 development configurations, with four 10 s command episodes per
configuration. Five target configurations each have 36 identification and
four held-out command trajectories. Fixed development windows and held-out
commands are excluded from fitting.

## Artifacts and assessment

Inputs and corpus metadata live under `inputs/`; the WM training stage under
`weights/training`, with its selected checkpoint copied to
`weights/world_model.pt`; fixed splits under `manifests/`;
800-update fits under `fits/robot_N/`; physical replay under `evaluations/`.
`reports/results.json` and `reports/index.html` record measured errors and coverage. The main candidate is
always `theta_last.npy`; the development-best checkpoint is diagnostic.

The main metric compares Ideal, identified WM, and true-parameter replay.
Open-loop replay scores the first 100 of 256 controller steps. Closed-loop
replay rotates the three groups across three independently executed scenes.
Short or failed comparisons retain their expected positions and cannot
produce a full-coverage score. No formal GO2 performance result is bundled
as a new measurement by this code extraction.

See [the shared architecture guide](../../docs/world-model-calibration.md)
for the generic adapter contract and experimental public Python API.
