# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check Go2 timing, disjoint splits, and sensor objective on CPU."""

# Optional runtimes load only at execution boundaries.
# ruff: noqa: PLC0415

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.go2_wm_calibration.data import CorpusWriter, Trajectories, sha256_file, timing_metadata
from examples.go2_wm_calibration.fit import FrozenSplit, freeze_splits, stratified
from examples.go2_wm_calibration.workflow import _require_timing, commands, runtime_environment, validate_profile


def _profile():
    return json.loads((Path(__file__).parents[2] / "examples/wm_calibration/configs/go2.json").read_text())


def _corpus(root):
    writer = CorpusWriter(root, kind="target", protocol={"fixture": True})
    directory = root / "episodes"
    directory.mkdir()
    for index in range(40):
        name, heldout, steps = f"episode_{index:02d}", index >= 36, 400
        states = np.zeros((steps + 1, 37), dtype=np.float32)
        states[:, 6] = 1
        arrays = {
            "states": states,
            "actions": np.zeros((steps, 12), np.float32),
            "commands": np.zeros((steps // 10, 3), np.float32),
        }
        paths = {key: directory / f"{name}.{key}.npy" for key in arrays}
        for key, array in arrays.items():
            np.save(paths[key], array, allow_pickle=False)
        writer.add_episode(
            {
                "episode_id": name,
                "robot_id": "0",
                "config_id": "target_0",
                "steps": steps,
                "physics_steps": steps,
                "failed": False,
                "split": "heldout" if heldout else "identification",
                "command_id": f"heldout_{index - 36}" if heldout else f"id_{index:02d}",
                **{key: str(path.relative_to(root)) for key, path in paths.items()},
                "sha256": {key: sha256_file(path) for key, path in paths.items()},
                **timing_metadata(),
            }
        )
    writer.finish(expected_episodes=40)
    return Trajectories(root, robot_ids=["0"], verify_files=True)


class TestGo2DataContract(unittest.TestCase):
    def test_profile_rejects_200hz_and_wrong_morphology(self):
        """Reject legacy rates and incompatible robot dimensions."""
        profile = _profile()
        validate_profile(profile)
        changed = copy.deepcopy(profile)
        changed["timing"]["physics_dt"] = 0.005
        with self.assertRaisesRegex(ValueError, "0.002"):
            validate_profile(changed)
        with self.assertRaisesRegex(ValueError, "200 Hz"):
            _require_timing(SimpleNamespace(physics_dt=0.005, control_dt=0.02), profile)
        changed = copy.deepcopy(profile)
        changed["robot"]["parameter_dim"] = 326
        with self.assertRaisesRegex(ValueError, "theta139"):
            validate_profile(changed)

    def test_frozen_288_windows_exclude_shared_states_and_heldout(self):
        """Keep 288 development windows disjoint from fit states and heldout commands."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observed = _corpus(root / "data")
            self.assertEqual(observed.control_stride, 10)
            self.assertIsNone(observed.theta)
            manifest = root / "split.json"
            freeze_splits(observed, manifest, heldout_command_ids=[f"heldout_{i}" for i in range(4)])
            fitting = FrozenSplit(observed, manifest, 32)
            self.assertEqual(fitting.development.shape, (288, 2))
            trajectories, compressed = stratified(fitting, 512, 32, np.random.default_rng(0))
            starts = fitting.map_starts(trajectories, compressed, 32)
            for trajectory, start in zip(trajectories, starts, strict=True):
                self.assertFalse(observed.episodes[trajectory]["command_id"].startswith("heldout"))
                dev = fitting.development[fitting.development[:, 0] == trajectory, 1]
                self.assertFalse(np.any((start <= dev + 32) & (start + 32 >= dev)))
            states, actions, _ = observed.gather(trajectories, starts, 32)
            self.assertEqual(states.shape, (512, 33, 37))
            self.assertEqual(actions.shape, (512, 32, 12))
            with self.assertRaisesRegex(ValueError, "Only WM"):
                Trajectories(root / "data", load_theta=True)

    def test_commands_and_environment_are_side_effect_free(self):
        """Build commands while excluding the G1 startup overlay."""
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "absent"
            profile = _profile()
            args = SimpleNamespace(
                workspace=destination,
                runtime_python=Path("/usr/bin/python3"),
                config=Path("go2.json"),
                stage="identify",
                dry_run=True,
                robot_profile=profile,
                _profile_cli_options=set(),
            )
            self.assertIn("examples.go2_wm_calibration.workflow", commands("identify", args, profile)[0])
            self.assertFalse(destination.exists())
            overlay = str(Path(__file__).parents[2] / "examples/g1_wm_calibration/runtime")
            with patch.dict("os.environ", {"G1_WM_RUNTIME_OVERLAY": "1", "PYTHONPATH": overlay}):
                environment = runtime_environment()
            self.assertNotIn("G1_WM_RUNTIME_OVERLAY", environment)
            self.assertNotIn(overlay, environment["PYTHONPATH"].split(":"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "the sensor objective requires optional torch")
class TestGo2SensorObjective(unittest.TestCase):
    def test_sensor_loss_uses_body_gyro_and_denominator36(self):
        """Differentiate gyro and joint channels using denominator36."""
        import torch

        from examples.go2_wm_calibration.objectives import sensor_observable_errors

        p = torch.zeros((2, 3, 3))
        rotation = torch.eye(3).expand(2, 3, 3, 3).clone()
        omega = torch.ones((2, 3, 3), requires_grad=True)
        q = torch.ones((2, 3, 12), requires_grad=True)
        dq = torch.ones((2, 3, 12), requires_grad=True)
        errors = sensor_observable_errors(
            (p, rotation, p, omega, q, dq),
            gyro_obs=torch.zeros_like(omega),
            q_obs=torch.zeros_like(q),
            dq_obs=torch.zeros_like(dq),
            output_std=torch.ones(36),
            error_floor=torch.zeros(36),
        )
        self.assertTrue(torch.allclose(errors, torch.full((2, 3), 27 / 36)))
        errors.sum().backward()
        self.assertTrue(torch.allclose(omega.grad, torch.full_like(omega, 2 / 36)))
        self.assertTrue(torch.allclose(q.grad, torch.full_like(q, 2 / 36)))

    def test_shared_lifecycle_runs_800_updates_for_theta139(self):
        """Use the common lifecycle to export Go2's final update from Ideal."""
        import torch

        from newton_calibration.world_model import fit_world_model_parameters

        calls = []

        def loss(model, data, trajectories, starts, theta, device, *, window=32, grad=False, chunk=512):
            value = (theta - 1).square().mean() if grad else theta.square().mean()
            if grad:
                calls.append(len(trajectories))
                value.backward()
            return float(value.detach())

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"synthetic frozen model")
            model = torch.nn.Linear(1, 1)
            model.theta_dim, model.physics_dt, model.control_dt = 139, 0.002, 0.02
            model.out_norm = SimpleNamespace(var=torch.ones(36))
            case = {
                "model": model,
                "data": object(),
                "fit": object(),
                "windows": np.zeros((288, 2), dtype=np.int64),
                "initial": np.zeros(139, np.float32),
                "paths": {"model": checkpoint},
                "data_identity": {"fixture": "observed only"},
                "dense_loss": loss,
                "sample": lambda fit, batch, window, rng: (np.zeros(batch, np.int64), rng.integers(0, 9, batch)),
                "map_starts": lambda fit, trajectories, starts, window: starts,
            }
            receipt = fit_world_model_parameters(
                case, root / "fit", settings=_profile()["identification"], device="cpu", robot_profile=_profile()
            )
            self.assertEqual(calls, [512] * 801)
            self.assertEqual(receipt["optimizer_updates"], 800)
            self.assertEqual(receipt["sensor_channels"], 27)
            self.assertEqual(receipt["loss_mean_denominator"], 36)
            self.assertEqual(receipt["main_evaluation_theta"], "theta_last.npy")
            self.assertEqual(receipt["best_iteration"], 0)
            last = np.load(root / "fit/theta_last.npy", allow_pickle=False)
            best = np.load(root / "fit/theta_best.npy", allow_pickle=False)
            self.assertEqual(last.shape, (139,))
            self.assertFalse(np.array_equal(last, best))
            self.assertFalse(receipt["candidate_accepted"])

    @unittest.skipUnless(importlib.util.find_spec("physicsnemo_robotics"), "requires optional ParallelNeRD")
    def test_real_checkpoint_roundtrip_retains_go2_shapes_and_gradient(self):
        """Round-trip a real ParallelNeRD checkpoint and differentiate theta139."""
        import torch

        from examples.go2_wm_calibration.wm import ParamWorldModel, load_world_model
        from examples.go2_wm_calibration.workflow import dense_loss

        model = ParamWorldModel(amp_dtype=None)
        with torch.no_grad():
            model.net.head_output.weight.normal_(std=1e-4)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            torch.save({"morphology": "go2", "model_config": model.model_config(), "model": model.state_dict()}, path)
            restored = load_world_model(path, "cpu", physics_dt=0.002, control_dt=0.02)
            for parameter in restored.parameters():
                parameter.requires_grad_(False)

            class Observed:
                def gather(self, trajectories, starts, window):
                    states = np.zeros((len(trajectories), window + 1, 37), np.float32)
                    states[:, :, 6] = 1
                    return states, np.zeros((len(trajectories), window, 12), np.float32), np.zeros(len(trajectories))

            theta = torch.zeros(139, requires_grad=True)
            value = dense_loss(restored, Observed(), np.array([0]), np.array([0]), theta, "cpu", window=2, grad=True)
            self.assertTrue(np.isfinite(value))
            self.assertEqual(theta.grad.shape, (139,))
            self.assertTrue(bool(torch.isfinite(theta.grad).all()))
            self.assertGreater(float(theta.grad.abs().max()), 0)
            self.assertEqual(restored.out_norm.var.numel(), 36)

    def test_checkpoint_rejects_wrong_rate_before_network_construction(self):
        """Reject a 200 Hz checkpoint before importing the optional network provider."""
        import torch

        from examples.go2_wm_calibration.wm import load_world_model

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.pt"
            torch.save({"morphology": "go2", "model_config": {"physics_dt": 0.005, "control_dt": 0.02}}, path)
            with self.assertRaisesRegex(ValueError, "sampling rate"):
                load_world_model(path, "cpu", physics_dt=0.002, control_dt=0.02)


if __name__ == "__main__":
    unittest.main()
