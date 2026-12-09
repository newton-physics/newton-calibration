<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# World-model calibration

The experimental `newton_calibration.world_model` module provides a robot-agnostic world-model system identification library:

- `StateSpace`, `EuclideanStateSpace`, and `FloatingBaseStateSpace`: generic state geometry and observation objectives (L2 or Huber) for fixed-base or floating-base articulated systems;
- `create_world_model`: parameter-conditioned `FlashNeRD` constructor (parallel multi-query sliding-window attention + SwiGLU `BackboneFlash`, optional differentiable ground-plane sphere contact probes, and FP64-accumulated running normalizers);
- `USDParameterSpec`, `extract_usd_spec`, `flatten_base_usd`, `export_perturbed_usd`, and `read_usd_physical`: generic USD parameter reading, realizable perturbation sampling, and standalone `.usd` export;
- `collect_world_model_data`, `fit_world_model_normalizers`, `world_model_evaluation_sets`, `evaluate_world_model`, and `run_world_model_training`: trajectory collection and `FlashNeRD` learning (noisy one-step L1 + `Muon/AdamW` + cosine annealing, single- or multi-GPU `torchrun`);
- `compute_loss_stride`, `dense_world_model_loss`, and `fit_world_model_parameters`: frozen-WM parameter identification with causal attention history warm-up, Huber residual scoring, optional inertial prior shrinkage, and automatic `data_dt / model_dt` loss striding inside `Tuning.run()`.

## Five-step USD workflow

`examples/wm_calibration/` implements a clean, five-script pipeline shared by both bundled examples (**Franka** and **G1**):

```text
examples/wm_calibration/
  error.yaml             # Shared physical parameter error bounds & sampling settings
  generate_cfgs.py       # 1. Base USD + error.yaml -> 5 real_cfgs/*.usd & 1024(+64) rand_cfgs/*.usd
  generate_datasets.py   # 2. Isaac Lab (Newton, 500 Hz physics) -> 50 Hz datasets/wm/ & datasets/sysid/r0..r4/
  train_wm.py            # 3. Train 50 Hz FlashNeRD (Muon + LossOneStep) -> models/<run>/world_model.pt
  sysID.py               # 4. Frozen FlashNeRD + Huber -> outputs/<out>.usd
  evaluate.py            # 5. Read outputs/<out>.usd -> Isaac Lab + Newton eval (4 trajectories) -> outputs/<out>.md
  franka/cfgs/sim_cfgs.yaml
  g1/cfgs/sim_cfgs.yaml
```

All concrete numerical parameters live in the shared `examples/wm_calibration/error.yaml` and per-robot `cfgs/sim_cfgs.yaml`, and can be overridden via CLI flags. See the [full step-by-step README](../examples/wm_calibration/README.md) for all CLI options, multi-GPU training, and smoke-test commands.

## Step-by-step commands (Franka example)

For G1, replace `franka` with `g1` after populating `examples/wm_calibration/g1/assets/` (already referenced by `examples/wm_calibration/g1/cfgs/sim_cfgs.yaml`):

```bash
# Step 1: generate standalone ideal, 5 real target, and 1024(+64) randomized WM USDs
python -m examples.wm_calibration.generate_cfgs \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --overwrite

# Step 2: simulate WM training and SysID target datasets in Isaac Lab + Newton (2 ms physics, 50 Hz recording)
python -m examples.wm_calibration.generate_datasets \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --split all \
  --device cuda:0

# Step 3: train the 50 Hz FlashNeRD world model (30,000 updates; or launch with torchrun --nproc_per_node=8)
python -m examples.wm_calibration.train_wm \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --name franka_50hz \
  --device cuda:0

# Step 4: identify target parameters with frozen FlashNeRD + Huber Adam
python -m examples.wm_calibration.sysID \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --model examples/wm_calibration/franka/models/franka_50hz \
  --target 0 \
  --output examples/wm_calibration/franka/outputs/franka_r0.usd \
  --device cuda:0

# Step 5: evaluate the calibrated USD in Isaac Lab + Newton physics
python -m examples.wm_calibration.evaluate \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --usd examples/wm_calibration/franka/outputs/franka_r0.usd \
  --target 0 \
  --output examples/wm_calibration/franka/outputs/franka_r0_eval.md \
  --device cuda:0
```

## Evaluation

`evaluate.py` reads physical parameters directly from the calibrated `.usd` output and evaluates open- and closed-loop tracking on the 4 held-out trajectories in Isaac Lab + Newton physics. Results are written as a Markdown report to `outputs/<name>.md` (with companion JSON at `outputs/<name>.json`).
