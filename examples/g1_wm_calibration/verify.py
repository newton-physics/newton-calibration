# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify dense loss and all parameter gradients with a frozen WM on CPU."""

# ruff: noqa: PLC0415 -- This check loads the optional scientific runtime on demand.

import argparse
from pathlib import Path

import numpy as np

from .artifacts import read_json, sha256_file, write_json


def verify(workspace: Path, *, model: Path | None = None, robot: int = 0, threads: int = 4) -> dict:
    """Compare the production loss with an explicit 32-time sensor-only sum."""
    import torch
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    from .data import DenseTrajectories, FitCandidates, development_windows, stratified
    from .model import load_world_model
    from .objective import dense_loss
    from .parameters import Ideal

    torch.set_num_threads(threads)
    workspace = workspace.resolve()
    checkpoint = model or workspace / "weights/world_model.pt"
    manifest = workspace / f"manifests/r{robot}/development.json"
    clips = read_json(manifest)["identification_clips"]
    dataset = DenseTrajectories(
        workspace / f"data/targets/r{robot}", workspace / f"configs/r{robot}/configs.npz", clips=clips
    )
    windows, _ = development_windows(dataset, 32, manifest)
    fitting = FitCandidates(dataset, 32, workspace / f"manifests/r{robot}/fit.json", windows)
    trajectories, starts = stratified(fitting, 4, 32, np.random.default_rng(0))
    frozen = load_world_model(checkpoint, "cpu")
    theta = torch.tensor(Ideal.load(workspace / "inputs/ideal.json").theta(), dtype=torch.float32, requires_grad=True)
    actual = dense_loss(frozen, fitting, trajectories, starts, theta, "cpu", window=32, grad=True)
    actual_gradient = theta.grad.clone()
    theta.grad = None
    batch = fitting.load_batch(trajectories, starts, W=32)
    reference = torch.from_numpy(batch.references)
    prediction = frozen.rollout(
        torch.from_numpy(batch.state0), torch.from_numpy(batch.fine_actions), theta.expand(4, -1)
    )
    scale = torch.maximum(frozen.out_norm.std(), frozen.error_floor)

    def explicit(target):
        terms = []
        for step in range(32):
            _, rotation, _, omega, q, dq = (value[:, step] for value in prediction)
            with torch.no_grad():
                _, reference_rotation, _, reference_omega, reference_q, reference_dq = unflatten_state(target[:, step])
                observed_gyro = (reference_rotation.transpose(-1, -2) @ reference_omega.unsqueeze(-1)).squeeze(-1)
            predicted_gyro = (rotation.transpose(-1, -2) @ omega.unsqueeze(-1)).squeeze(-1)
            residual = torch.cat((predicted_gyro - observed_gyro, q - reference_q, dq - reference_dq), -1)
            terms.append((residual / scale[9:70]).square().sum(-1) / 70)
        return torch.stack(terms, dim=1).sum(1).mean()

    expected = explicit(reference)
    expected.backward(retain_graph=True)
    expected_gradient = theta.grad.clone()
    theta.grad = None
    changed = reference.clone()
    changed[..., :3] += 123.0
    changed[..., 7:10] -= 456.0
    invariant = explicit(changed)
    invariant.backward()
    if not np.isclose(actual, float(expected.detach()), rtol=2e-6, atol=1e-6):
        raise AssertionError("Dense loss differs from the explicit sensor residual")
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(expected_gradient, theta.grad, rtol=0, atol=0)
    torch.testing.assert_close(invariant, expected, rtol=0, atol=0)
    if not torch.isfinite(actual_gradient).all() or actual_gradient.norm() <= 0:
        raise AssertionError("Parameter gradients must be finite and nonzero")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in frozen.parameters()):
        raise AssertionError("The world model must remain frozen")
    result = {
        "status": "PASS",
        "scope": "CPU loss/gradient fixture; no optimizer updates or physical replay",
        "model_sha256": sha256_file(checkpoint),
        "robot": robot,
        "batch": 4,
        "window": 32,
        "loss": actual,
        "explicit_loss": float(expected.detach()),
        "maximum_gradient_difference": float((actual_gradient - expected_gradient).abs().max()),
        "root_position_linear_velocity_target_invariance": True,
        "world_model_frozen": True,
    }
    write_json(workspace / f"verification/loss-r{robot}.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    """Run the small real-checkpoint CPU verification fixture."""
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("workspace/g1-wm"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--robot", type=int, default=0, choices=range(5))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    print(json.dumps(verify(args.workspace, model=args.model, robot=args.robot, threads=args.threads), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
