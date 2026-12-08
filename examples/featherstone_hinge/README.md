<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Calibrate a Featherstone revolute joint

Fit the stiffness and damping of a position drive from joint angles. CMA-ES is the example default. For a smooth, deterministic fit with a suitable initial guess, select LM. Its default batched finite differences (FD) work with the ordinary forward simulator. This hinge also supports a Warp Tape for automatic differentiation (AD).

From the repository root, install the pinned Newton/Warp and CMA extras and run any of the following:

```bash
uv sync --locked --extra newton --extra cma
uv run --no-sync -m examples.featherstone_hinge
uv run --no-sync -m examples.featherstone_hinge --optimizer lm
uv run --no-sync -m examples.featherstone_hinge --optimizer lm --jacobian warp
uv run --no-sync -m examples.featherstone_hinge --compare
```

Set the number of step candidates on a single LM run with e.g. `--optimizer lm --damping-candidates 5`. The FD batch still contains three candidates. Changing the grid can change convergence: a two-point grid tries only its endpoints.

The default device is `cuda:0`. Use `--device cpu` for a CPU run. Each fit writes a fresh run under `--workspace`, including the per-batch objectives, exported asset and held-out validation. The comparison warms up the forward and backward kernels, then prints one JSON record per timed fit. The times cover synchronization, optimization, qualification, asset reload, validation and writing artifacts.

## Data and objective

[observations.npz](observations.npz) contains two noise-free trajectories from the same discrete `SolverFeatherstone` model used for fitting. The time step is 0.005 s. Each trajectory has 16 joint angles sampled every 0.04 s, ending at 0.64 s. The hinge has known axial inertia 0.05 kg·m² and no gravity, contact or passive joint damping.

| Drive parameter | Initial value | Bounds | Generating value |
|---|---:|---:|---:|
| Stiffness (N·m/rad) | 1.8 | 0.5–10 | 4.0 |
| Damping (N·m·s/rad) | 0.65 | 0.06–1.2 | 0.28 |

The training release starts at 0.55 rad with zero velocity and target zero. The held-out trajectory starts at −0.22 rad with velocity 0.45 rad/s and target 0.32 rad. For the training release, each feature is the angle error divided by `0.01 * sqrt(16)`. The sum of squared features reaches the stopping threshold of 1e-8 at an angle RMSE of 1e-6 rad. The held-out trajectory is used only after selecting the candidate.

The pinned Newton CI job runs both LM variants on the CPU, checks recovered gains, qualification,
training retests, held-out validation and asset reload, and compares the Warp residual Jacobian
with centered finite differences. Run the same checks with
`uv run --extra newton -m newton_calibration.tests -k test_featherstone_hinge --expect-skips ""`.
CI retains the calibration run records alongside the Newton runtime report.

## Comparing the methods

Both LM methods try four damping values from 1e-5 to 1e2 per update. FD evaluates the base and two probes together, using a step of 0.001 in normalized search coordinates. Warp AD evaluates one scored base and differentiates a separate forward rollout. Sixteen independent articulations each receive a reverse seed at a different sample time. One reverse pass returns the full 16 × 2 residual Jacobian. This construction uses memory proportional to the number of samples and keeps primal states for all 128 steps. A solver and parameter bindings with working adjoints are required.

CMA-ES uses a population of eight, initial normalized sigma 0.2 and seeds 11, 23, 42, 73 and 101. All methods use the same starting point, 800-candidate limit, train and holdout data, and four worlds per scored forward pass. Training-candidate counts exclude common qualification and validation work and the auxiliary AD rollouts.

On an RTX 5070 Ti Laptop GPU with Newton `d37f4d3d`, Warp 1.17.0 and cma 4.6.0, all seven fits recovered the drive gains and passed validation. CMA-ES entries below are medians across the five seeds. Each LM method was timed once after warm-up.

| Method | Scored candidates to 1e-6 rad | Full run (s) | Held-out angle RMSE (rad) |
|---|---:|---:|---:|
| LM, batched FD | 35 | 1.06 | 1.43e-7 |
| LM, Warp AD | 25 | 2.41 | 9.51e-8 |
| CMA-ES | 336 (328–400) | 5.38 | 6.10e-7 |

At intermediate training RMSE thresholds of 0.01 and 0.0001 rad, FD-LM used 21 and 28 candidates, Warp AD used 15 and 20, and CMA-ES used medians of 72 and 208. Both LM fits took five updates. FD-LM reached the same accuracy in less than half the wall time of AD-LM on this hinge. It avoids the 16-world taped forward and reverse pass at each update. This is why batched FD is the starting point **within LM** for this example. The comparison measures a smooth two-parameter model with matching synthetic observations.
