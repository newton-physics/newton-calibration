# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Persist reproducible Go2 plant readback, sampling, and short simulation gates."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .params import DIM, NB, NJ, sample_valid, triangle_ok
from .sim import ACTION_SCALE, CONTROL_DT, PHYSICS_DT, POSITION_KD, POSITION_KP, Go2Sim


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--physics-dt", type=float, default=PHYSICS_DT)
    p.add_argument("--control-dt", type=float, default=CONTROL_DT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path)
    a = p.parse_args(argv)
    s = Go2Sim(a.num_envs, a.device, physics_dt=a.physics_dt, control_dt=a.control_dt, asset_root=a.assets)
    samples = sample_valid(s.ideal, 1024, 1701)
    theta = samples[: a.num_envs]
    s.set_theta(theta)
    phys, scene, solver = s.ideal.physical(theta), s.scene_values(), s.solver_values()
    checks = {
        "status": "running",
        "parameter_dim": DIM,
        "body_count_identified": NB,
        "actuated_joints": NJ,
        "sample_count": len(samples),
        "sample_all_triangle_ok": bool(triangle_ok(s.ideal.physical(samples)["diag"]).all()),
        "sample_std_min": float(samples.std(0).min()),
        "scene_readback_maxabs": {
            k: float(np.max(np.abs(scene[k].cpu().numpy() - phys[k])))
            for k in ("mass", "com", "inertia", "offset", "armature", "friction", "damping")
        },
        "solver_readback_maxabs": {k: float(np.max(np.abs(solver[k] - phys[k]))) for k in solver},
        "pd_unchanged": bool((scene["kp"] == POSITION_KP).all() and (scene["kd"] == POSITION_KD).all()),
        "nominal_pd": {"kp": POSITION_KP, "kd": POSITION_KD},
    }
    assert checks["sample_all_triangle_ok"] and checks["sample_std_min"] > 0.1
    assert max(checks["scene_readback_maxabs"].values()) < 2e-6
    assert max(checks["solver_readback_maxabs"].values()) < 2e-6
    assert checks["pd_unchanged"]
    x = s.get_state()
    x[:, 3:7] = torch.tensor([0.2, -0.1, 0.3, 0.9], device=a.device)
    x[:, 3:7] /= x[:, 3:7].norm(dim=-1, keepdim=True)
    x[:, 7:13] = torch.tensor([0.2, -0.1, 0.04, 0.3, -0.2, 0.7], device=a.device)
    s.set_state(x)
    checks["rootlink_encoder_roundtrip_maxabs"] = float((s.get_state() - x).abs().max())
    checks["physical_encoder_offset_maxabs"] = float(
        (s.get_physical_state()[:, 13:25] - s.get_state()[:, 13:25] - s.offset).abs().max()
    )
    assert checks["rootlink_encoder_roundtrip_maxabs"] < 1e-6
    assert checks["physical_encoder_offset_maxabs"] < 2e-7
    # This derivative check independently verifies native COM versus link velocity.
    x[:, :3] = torch.tensor([0.0, 0.0, 1.2], device=a.device)
    x[:, 7:13] = torch.tensor([0.3, -0.2, 0.1, 1.0, 2.0, 3.0], device=a.device)
    s.set_state(x)
    s._apply_action(torch.zeros((a.num_envs, NJ), device=a.device))
    before = s.get_state()
    derivative_dt = 0.0001
    with wp.ScopedDevice(a.device):
        s.solver.step(s.state, s.next_state, s.control, None, derivative_dt)
        s.state, s.next_state = s.next_state, s.state
    after = s.get_state()
    derivative = (after[:, :3] - before[:, :3]) / derivative_dt
    checks["rootlink_velocity_finite_difference_maxabs"] = float(
        (derivative - 0.5 * (before[:, 7:10] + after[:, 7:10])).abs().max()
    )
    assert checks["rootlink_velocity_finite_difference_maxabs"] < 0.006
    s._apply_action(torch.full((a.num_envs, NJ), 2.0, device=a.device))
    targets = wp.to_torch(s.control.joint_target_q).view(a.num_envs, 19)[:, 7:]
    checks["unclipped_action_target_maxabs"] = float((targets - s.home - 2 * ACTION_SCALE - s.offset).abs().max())
    assert checks["unclipped_action_target_maxabs"] < 2e-7
    if a.num_envs > 1:
        before = s.get_state().clone()
        s.reset([0])
        checks["subset_reset_other_env_maxabs"] = float((s.get_state()[1:] - before[1:]).abs().max())
        assert checks["subset_reset_other_env_maxabs"] < 1e-7
    s.reset()
    raw = torch.zeros((a.num_envs, NJ), device=a.device)
    _, fine = s.step(raw, return_fine=True)
    checks["fine_shape"] = list(fine.shape)
    assert tuple(fine.shape) == (a.num_envs, s.substeps, 37)
    start = time.monotonic()
    for _ in range(a.frames):
        final = s.step(raw)
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    checks.update(
        frames=a.frames,
        elapsed_s=time.monotonic() - start,
        physics_dt=s.physics_dt,
        control_dt=s.control_dt,
        decimation=s.substeps,
        physics_steps=(a.frames + 1) * s.substeps,
        finite=bool(torch.isfinite(final).all()),
        failed=s.failed().cpu().tolist(),
        final_height=final[:, 2].cpu().tolist(),
        solver_overflow=s.solver_overflow().cpu().tolist(),
    )
    assert checks["finite"] and not any(checks["failed"]) and not any(checks["solver_overflow"])
    # Verify that the actuator limit is live, rather than metadata alone.
    s.reset()
    high = s.get_state()
    high[:, 2] = 1.0
    high[:, 13:25] += 1.0
    s.set_state(high)
    s.step_physics(-torch.ones_like(raw))
    if s.solver.use_mujoco_cpu:
        torque = s.solver.mj_data.qfrc_actuator.reshape(1, 18)[:, 6:]
    else:
        torque = s.solver.mjw_data.qfrc_actuator.numpy().reshape(a.num_envs, 18)[:, 6:]
    checks["torque_effort_excess_max"] = float(np.max(np.abs(torque) - s.ideal.effort))
    assert checks["torque_effort_excess_max"] < 2e-5
    s.reset()
    checks["status"] = "passed"
    s.save_metadata(a.out)
    (a.out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    s.close()
    return checks


if __name__ == "__main__":
    main()
