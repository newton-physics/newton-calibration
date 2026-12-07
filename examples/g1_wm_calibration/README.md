<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# G1 world-model system identification

Calibrate the G1's 326 normalized physical parameters through a frozen,
parameter-conditioned ParallelNeRD world model. This recipe includes nominal
parameter extraction, five target configurations, trajectory collection,
world-model training, parameter identification, and held-out physical replay.
The existing Newton Calibration package, CLI, and examples remain available.

G1 is one adapter for the shared
[`newton_calibration.world_model`](../../docs/world-model-calibration.md)
workflow. Use `python -m examples.wm_calibration.run` with
`--config examples/wm_calibration/configs/g1.json`; switching that file to
`go2.json` selects the GO2 example. Both profiles use the same timing and
training recipe. The older G1 entry point below remains available.

## Selected settings

Key defaults live in [arguments.py](arguments.py). The command line exposes the
timing, optimizer, batch, horizon, and world-model training parameters. Each
invocation saves its effective arguments under `workspace/g1-wm/invocations/`;
each fit also saves `effective_args.json` and content fingerprints.

| Setting | Value |
| --- | --- |
| Physics and recording interval | 0.002 s / 500 Hz |
| Controller interval | 0.02 s / 50 Hz; hold each command for 10 physics steps |
| SysID initialization | Ideal, including friction/damping coordinates at −1 |
| SysID optimizer | Adam, learning rate 0.01, betas 0.9/0.999, epsilon 1e−8 |
| SysID updates / batch / horizon | 800 / 512 / 32 physics steps (64 ms) |
| Sampling | Fixed 288 development windows; disjoint stratified fit windows; seed 0 |
| SysID target channels | Pelvis-frame gyro 3, joint positions 29, joint velocities 29 |
| Loss | Normalize with frozen WM scales; SSE over 61 channels divided by 70; sum 32 times, mean batch |
| Constraints | Clamp normalized parameters to [−1, 1] after each update |
| Main candidate | `theta_last.npy`, after all 800 updates |
| Physical evaluation | Four held-out clips; 2 s open-loop score; three full closed-loop rotations |

There is no SysID early stopping, parameter prior, gradient clipping, or added
observation noise. `theta_best.npy` is a monitoring artifact and does not replace
the last-update candidate. SysID never updates the world-model weights or
normalizers. Root position, orientation, and world linear velocity have no
direct target residual. The model still needs the complete 71-dimensional
initial simulator state; this is a sim-to-sim experiment using ideal noiseless
sensor proxies, rather than a complete onboard state-estimation pipeline.

## Runtime and inputs

Use Python 3.12 with the selected Isaac Lab G1/NeRD runtime. The small task
overlay and its original licenses are bundled in [runtime/](runtime/), with
source fingerprints and dependency versions in [runtime/manifest.json](runtime/manifest.json).
It is activated only in recipe subprocesses, without editing the installed
Isaac Lab tree.

The tested runtime uses Isaac Lab revision
`f0a09abada1d10b142522e8ebe1ba8b2fe2483f7`, Newton revision
`71eeba16a717d4dcf0b9dd7056a7b6f863054dc3`, PyTorch 2.11.0,
Warp 1.17.0, MuJoCo/MuJoCo-Warp 3.15.0, NVIDIA PhysicsNeMo 2.1.1, and
PhysicsNeMo Robotics 0.1.0.dev0. The PhysicsNeMo Robotics wheel fingerprint is
`b41217b5c5b76b74e88b86373dbd7938cc54a63117d867d60fc9d5b4be0feb3d`;
the `check` stage verifies the selected ParallelNeRD source files. Supply that
dependency in the runtime environment. The current public Isaac Lab commit
alone does not include the complete task overlay or the pretrained controller.

Keep this runtime separate from the upstream sliding-box `newton` extra, which
pins its own tested Newton revision. Collection and physical evaluation need a
CUDA GPU. Data checks and the loss/gradient fixture run on CPU.

Required external assets are:

```text
g1_tracking/
  g1_usd/g1_29dof/g1_29dof.usda       # retain the complete referenced USD tree
  g1_description/g1_29dof.xml        # and referenced meshes
  lafan1_g1/                         # the 40 original retargeted clips
policy.pt                           # pretrained proprioceptive NeRD controller
world_model.pt                      # selected frozen 2 ms WM, or train it below
```

The frozen reference model SHA-256 is
`5ce4b36ec7206cd07d274109b6b766129bd0622fc4e6736fcd0f8f811cae2ba3`.
Retained-data imports require that exact checkpoint when `--source-model` is
provided. Model weights, recordings, controller checkpoints, and generated
assets are external inputs or ignored workspace outputs.

## Quick start with the retained recordings

From the repository root:

```bash
uv sync --extra cma --extra dev
uv run --no-sync -m examples.g1_wm_calibration.run run \
  --workspace workspace/g1-wm \
  --runtime-python /path/to/g1-runtime/.venv/bin/python \
  --runtime-root /path/to/g1-runtime/IsaacLab \
  --source-workspace /path/to/recording-workspace \
  --source-model /path/to/world_model.pt \
  --device cuda:0
```

The source workspace layout is:

```text
output/ideal.json
output/probe_env.json
output/configs/configs.npz
output/data_2ms/real/{states,actions,index}.npy
output/real_robots/r{1,2,3,4}/configs.npz
output/real_robots/r{1,2,3,4}/data_2ms/{states,actions,index}.npy
data/g1_tracking/                    # optional automatic local asset link
checkpoints/nerd_s0/last.pt           # optional automatic controller import
```

Pass `--assets` and `--policy` if they are stored elsewhere. The import verifies
the retained recording hashes, links arrays locally when possible, and binds
the numerical windows from [evidence/windows/](evidence/windows/). It preserves
the extra 100-fine-step development exclusion intervals used by the selected
fit pool. These exclusions are data-split boundaries, with no additional
optimization stage.

The `run` command executes `check`, optional `import-data`, `prepare`,
`identify`, `evaluate`, and `report`. It reuses the supplied world model.
Individual stages use the same arguments. `--robots 0` runs a single robot;
its report is explicitly partial. `--dry-run` prints commands without creating
files or launching children. Completed fits and simulations are protected from
overwrite; use a separate workspace for another run.

## Collect data and train the world model

With the assets and controller available, use one workspace and runtime for
all stages. For example, define this shell helper:

```bash
g1() {
  uv run --no-sync -m examples.g1_wm_calibration.run "$@" \
    --workspace workspace/g1-wm-fresh \
    --runtime-python /path/to/g1-runtime/.venv/bin/python \
    --runtime-root /path/to/g1-runtime/IsaacLab \
    --assets /path/to/g1_tracking --policy /path/to/policy.pt --device cuda:0
}
g1 check
g1 probe
g1 configs
g1 collect-target
g1 collect-wm
g1 train-wm
g1 prepare
g1 identify
g1 evaluate
g1 report
```

Collection records every 2 ms transition without interpolation. The WM corpus
has exactly four shards `train_o0` through `train_o3`, each containing 1,088
trajectories: 1,024 training configurations and 64 development configurations.
The clip mapping is `(configuration_slot + offset) % 40`, one block per shard;
each configuration therefore contributes four clips. Missing or misassigned
shards are rejected. Allow approximately 179 GiB for the uncompressed corpus
plus one shard of temporary collection space. Target collection records all
40 clips for each of the five target configurations.

World-model training retains the selected network and two training stages:

| Stage | Batch / horizon | Learning rate | Evaluation / stopping |
| --- | --- | --- | --- |
| Baseline | 2048 / 32 | Adam 2e−4, constant | Exactly 27,000 updates; evaluate every 1,000 |
| Continuation | 2048 / 32 | Fresh Adam 3e−5; warmup 100; cosine to 10% | Exactly 3,000 updates; evaluate every 400 |

Both disable early stopping (`fixed_steps: true`) and require every requested
optimizer update to succeed. They use seed 0, gradient clipping at 1, the full 70-channel WM training loss,
and error-floor scale 0.1. Baseline prefetch uses four workers; continuation
uses one. Continuation restores the completed baseline's selected checkpoint,
normalizers, and error floors and verifies that the corpus is unchanged.
Its best checkpoint is copied to `weights/world_model.pt`. A fresh training run
produces its own recorded checksum; four-worker prefetch and simulator replay
do not guarantee the retained checkpoint's bytes.

## Outputs and evaluation

```text
workspace/g1-wm/
  inputs/                            # nominal metadata and controller
  configs/rN/configs.npz
  data/targets/rN/                    # receipt-bound dense recordings
  manifests/rN/{development,fit}.json
  weights/world_model.pt
  fits/rN/
    theta_last.npy                   # canonical 326-value float32 candidate
    theta_best.npy
    optimizer_last.pt
    history.json
    sampling.json                    # per-update rank and source-window hashes
    effective_args.json
    complete.json
    framework/                       # common Tuning lifecycle records
  evaluations/rN/rotationN/           # measured physical replay and coverage
  verification/                      # optional CPU consistency checks
  report.json
```

The four held-out clips are `walk1_subject1`, `run1_subject2`,
`dance2_subject1`, and `jumps1_subject1`. Open replay uses 188 nonoverlapping
256-control-step windows and scores their first 100 steps. Closed replay
scores all 48,459 held-out control steps per group and rotation. References
are selected every tenth stored row, while physics still advances ten times
per controller step. The scene contains Ideal, identified WM, and true-parameter
groups; their ordering rotates across three independent replays. Reports
verify their data, fitted candidate, controller, assets, motion inputs, group
order, and rotation. Truncated or failed replays cannot produce a full-coverage
closed-loop score. The aggregate averages rotation RMSE within each robot,
then averages the five robots equally.

[Reference measurements](evidence/reference.json) are 7.7663° → 2.6628° for
2 s open replay and 1.3102° → 0.5214° for closed replay, Ideal → identified WM.
They describe the retained run, not a new validation of this extraction. Its
comparison scene used 160 environments; this WM-only scene uses 120. This
layout difference can change physical replay numerics, so new scores are
measured and reported independently.

The case uses the existing `Tuning.run()` lifecycle through example-local
Asset, Optimizer, Evaluator, and Decision subclasses. Adam performs the fixed
800 internal updates and proposes the last candidate once. Repeatability
qualification is retained. Sensitivity and parameter identifiability are
explicitly `not_assessed`, so the framework outcome remains `inconclusive`
and no accepted release is published. The fit result is a verified candidate
for physical evaluation. `candidate_asset.json` records parameter values;
its lightweight calibration environment exists only inside the fitting
process. Use `theta_last.npy` with the physical evaluator in another process.

## Verification

```bash
uv run --no-sync -m newton_calibration.tests
uvx pre-commit run -a
```

With an imported model and prepared data, verify the real-checkpoint dense
loss, all 326 parameter gradients, frozen model weights, and invariance to
root position/linear-velocity target changes on CPU:

```bash
G1_WM_RUNTIME_OVERLAY=1 \
PYTHONPATH=examples/g1_wm_calibration/runtime:. \
uv run --no-project --python /path/to/g1-runtime/.venv/bin/python \
  python -m examples.g1_wm_calibration.verify --workspace workspace/g1-wm
```

This fixture performs no optimizer updates or physical simulation. The
optional Torch lifecycle test separately checks all 800 actual Adam updates
using a small synthetic objective.
