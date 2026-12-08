# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- Import optional Torch adapters only in skipped tests.

"""Verify Franka transition learning, encoder loss and checkpoint bindings."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional Torch")
class TestFrankaWorldModelLearning(unittest.TestCase):
    @staticmethod
    def _profile():
        return {
            "system": {"name": "franka"},
            "adapter": "examples.franka_wm_calibration.workflow",
            "config_path": "profiles/franka.json",
            "config_sha256": "a" * 64,
            "profile_sha256": "b" * 64,
            "timing": {"physics_dt": 0.002, "control_dt": 0.02},
            "world_model": {
                "floor_scale": 0.1,
                "training": {
                    "max_updates": 30000,
                    "batch": 2048,
                    "window": 32,
                    "lr": 2e-4,
                    "fixed_steps": True,
                    "eval_every": 1000,
                },
            },
        }

    def test_encoder_loss_uses_all_fourteen_channels_and_detaches_targets(self):
        """Normalize every observable and differentiate only the predictions."""
        import torch

        from examples.franka_wm_calibration.wm import FRANKA_STATE_SPACE

        q = torch.ones(2, 3, 7, requires_grad=True)
        dq = torch.full((2, 3, 7), 2.0, requires_grad=True)
        pred = torch.cat((q, dq), dim=-1)
        ref = torch.zeros_like(pred, requires_grad=True)
        errors = FRANKA_STATE_SPACE.observation_errors(
            pred, ref, output_std=torch.ones(14), error_floor=torch.zeros(14)
        )
        self.assertTrue(torch.allclose(errors, torch.full((2, 3), 2.5)))
        errors.sum().backward()
        self.assertTrue(torch.allclose(q.grad, torch.full_like(q, 2 / 14)))
        self.assertTrue(torch.allclose(dq.grad, torch.full_like(dq, 4 / 14)))
        self.assertIsNone(ref.grad)

    def test_normalizers_fit_forward_increments_and_resolve_actual_configuration_ids(self):
        """Fit next-minus-current increments using noncontiguous configuration IDs."""
        import torch

        from examples.franka_wm_calibration.data import timing_metadata
        from examples.franka_wm_calibration.training import fit_norms

        class SimpleNorm:
            def __init__(self, dim):
                self.mean = torch.zeros(dim)
                self.count = 0

            def update(self, x):
                x = x.reshape(-1, x.shape[-1]).float()
                n = len(x)
                total = self.count + n
                self.mean = (self.mean * self.count + x.sum(0)) / total
                self.count = total

        class Data:
            physics_dt, control_dt = 0.002, 0.02
            timing = timing_metadata(physics_dt, control_dt)
            theta = np.stack((np.full(77, 0.25, np.float32), np.full(77, 0.75, np.float32)))

            @staticmethod
            def sample(batch, window, rng):
                states = np.zeros((batch, 2, 14), np.float32)
                states[:, 1] = np.arange(1, 15, dtype=np.float32) * 0.001
                return states, np.full((batch, 1, 7), 0.2, np.float32), np.full(batch, 42, np.int64)

            @staticmethod
            def theta_indices(configs):
                if not np.all(configs == 42):
                    raise AssertionError("Lost actual configuration IDs")
                return np.ones(len(configs), np.int64)

        model = SimpleNamespace(
            physics_dt=0.002,
            control_dt=0.02,
            in_norm=SimpleNorm(98),
            out_norm=SimpleNorm(14),
            inputs=lambda state, action, theta: torch.cat((state, action, theta), dim=-1),
        )
        fit_norms(model, Data(), "cpu", samples=7, chunk=3)
        self.assertTrue(torch.allclose(model.out_norm.mean, torch.arange(1, 15) * 0.001))
        self.assertTrue(torch.allclose(model.in_norm.mean[-77:], torch.full((77,), 0.75)))
        self.assertEqual(float(model.out_norm.count), 7)

    def test_formal_training_rejects_budget_changes_and_non_smoke_overrides(self):
        """Require explicit smoke mode for reduced-budget validation."""
        from examples.franka_wm_calibration.training import _settings

        with self.assertRaisesRegex(ValueError, "smoke"):
            _settings(self._profile(), smoke=False, overrides={"max_updates": 1}, seed=0)
        profile = self._profile()
        profile["world_model"]["training"]["max_updates"] = 1
        with self.assertRaisesRegex(ValueError, "30000"):
            _settings(profile, smoke=False, overrides=None, seed=0)
        settings = _settings(profile, smoke=True, overrides=None, seed=0)
        self.assertEqual(settings["lr_schedule"], "constant")
        self.assertEqual(settings["warmup_updates"], 0)
        profile["world_model"]["training"]["fixed_steps"] = False
        with self.assertRaisesRegex(ValueError, "fixed_steps"):
            _settings(profile, smoke=True, overrides=None, seed=0)

    def test_formal_training_rejects_a_smoke_or_failed_corpus(self):
        """Reject non-formal recordings before constructing or training the network."""
        from examples.franka_wm_calibration import training

        data = SimpleNamespace(
            timing={"physics_dt_s": 0.002, "control_dt_s": 0.02}, corpus_sha256="c" * 64, manifest={"formal": False}
        )
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(training, "Trajectories", return_value=data),
                patch.object(training, "ParamWorldModel") as model,
            ):
                with self.assertRaisesRegex(ValueError, "formal corpus"):
                    training.train(data=temporary, out=Path(temporary) / "training", profile=self._profile())
                model.assert_not_called()

    def test_checkpoint_rejects_other_robots_dimensions_and_sampling_before_construction(self):
        """Reject incompatible metadata before importing ParallelNeRD."""
        import torch

        from examples.franka_wm_calibration.wm import load_world_model

        config = {
            "morphology": "franka",
            "state_dim": 14,
            "action_dim": 7,
            "input_dim": 98,
            "output_dim": 14,
            "theta_dim": 77,
            "physics_dt": 0.002,
            "control_dt": 0.02,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            cases = (
                ({"version": 1, "morphology": "other", "model_config": config}, "Franka"),
                ({"version": 1, "morphology": "franka", "model_config": {**config, "theta_dim": 139}}, "dimensions"),
                ({"version": 1, "morphology": "franka", "model_config": {**config, "physics_dt": 0.005}}, "sampling"),
                ({"version": 1, "morphology": "franka", "model_config": config, "control_dt": 0.04}, "conflicting"),
            )
            for checkpoint, message in cases:
                with self.subTest(message=message):
                    torch.save(checkpoint, path)
                    with self.assertRaisesRegex(ValueError, message):
                        load_world_model(path)

    def test_smoke_training_completes_fixed_budget_and_writes_verifiable_receipts(self):
        """Run shared Adam learning and preserve immutable corpus bindings."""
        import torch

        from examples.franka_wm_calibration import training
        from examples.franka_wm_calibration.data import sha256_file, timing_metadata
        from examples.franka_wm_calibration.wm import ERROR_FLOOR

        verified = []

        class Data:
            physics_dt, control_dt = 0.002, 0.02
            timing = timing_metadata(physics_dt, control_dt)
            corpus_sha256, data_sha256 = "c" * 64, "d" * 64
            theta = np.zeros((2, 77), np.float32)

            def __init__(self, root, splits, *, load_theta, verify_files, preload=False):
                self.config_ids = np.array([10 if "train" in splits else 42], np.int64)

            def theta_indices(self, configs):
                return np.asarray([0 if config == 10 else 1 for config in configs], np.int64)

            def sample(self, batch, window, rng):
                return self.gather(np.zeros(batch, np.int64), np.zeros(batch, np.int64), window)

            def gather(self, trajectories, starts, window):
                states = np.broadcast_to(
                    np.arange(window + 1, dtype=np.float32)[None, :, None] * 0.01,
                    (len(starts), window + 1, 14),
                ).copy()
                actions = np.ones((len(starts), window, 7), np.float32)
                return states, actions, np.full(len(starts), self.config_ids[0], np.int64)

            @staticmethod
            def windows(horizon, *, stride):
                return np.array([[0, 0]], np.int64) if horizon <= 2 else np.empty((0, 2), np.int64)

            def verify_unchanged(self):
                verified.append(int(self.config_ids[0]))

        class SimpleNorm(torch.nn.Module):
            def __init__(self, dim, eps=1e-2):
                super().__init__()
                self.register_buffer("mean", torch.zeros(dim))
                self.register_buffer("var", torch.ones(dim))
                self.eps = eps

            def update(self, x):
                pass

            def std(self):
                return (self.var + self.eps**2).sqrt()

        class Model(torch.nn.Module):
            def __init__(self, *, theta_dim, floor_scale, physics_dt, control_dt):
                super().__init__()
                self.theta_dim, self.floor_scale = theta_dim, floor_scale
                self.physics_dt, self.control_dt = physics_dt, control_dt
                self.weight = torch.nn.Parameter(torch.tensor(0.0))
                self.in_norm, self.out_norm = SimpleNorm(98), SimpleNorm(14, eps=1e-4)
                self.register_buffer("error_floor", torch.tensor(ERROR_FLOOR) * floor_scale)

            def inputs(self, state, action, theta):
                return torch.cat((state, action, theta), dim=-1)

            def trainable_parameters(self):
                return self.parameters()

            def model_config(self):
                return {"system": "franka", "theta_dim": self.theta_dim, "state_dim": 14}

            def rollout(self, initial, actions, theta):
                increment = self.weight * actions[..., :1].cumsum(1)
                return initial[:, None] + increment

            def errors(self, prediction, target):
                std = torch.maximum(self.out_norm.std(), self.error_floor)
                return ((target - prediction) / std).square().mean(-1)

        overrides = {
            "max_updates": 3,
            "batch": 2,
            "window": 2,
            "eval_every": 1,
            "norm_samples": 4,
            "prefetch_workers": 1,
        }
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "training"
            with patch.object(training, "Trajectories", Data), patch.object(training, "ParamWorldModel", Model):
                with redirect_stdout(StringIO()):
                    receipt = training.train(
                        data=temporary, out=out, profile=self._profile(), smoke=True, overrides=overrides
                    )
            self.assertFalse(receipt["formal"])
            self.assertEqual(receipt["optimizer_updates"], 3)
            self.assertEqual(receipt["attempted_updates"], 3)
            self.assertEqual(receipt["skipped_total"], 0)
            self.assertFalse(receipt["early_stopping"])
            self.assertGreater(receipt["seconds_per_optimizer_update"], 0)
            self.assertEqual(verified, [10, 42])
            self.assertFalse((out / ".training.lock").exists())
            self.assertEqual(receipt["best_sha256"], sha256_file(out / "best.pt"))
            self.assertEqual(receipt["run_sha256"], sha256_file(out / "run.json"))
            self.assertEqual(receipt["log_sha256"], sha256_file(out / "log.json"))
            history = json.loads((out / "log.json").read_text())
            self.assertEqual([entry["learning_rate"] for entry in history], [2e-4] * 3)
            checkpoint = torch.load(out / "best.pt", weights_only=True)
            self.assertEqual(checkpoint["morphology"], "franka")
            self.assertEqual(checkpoint["data_corpus_sha256"], "c" * 64)
            self.assertGreater(float(checkpoint["model"]["weight"]), 0)
            self.assertEqual(json.loads((out / "complete.json").read_text())["status"], "complete")

    @unittest.skipUnless(importlib.util.find_spec("physicsnemo_robotics"), "requires optional ParallelNeRD")
    def test_real_parallel_nerd_checkpoint_roundtrip_retains_theta77_gradients(self):
        """Round-trip real Franka network weights and differentiate the physical parameters."""
        import torch

        from examples.franka_wm_calibration.wm import ParamWorldModel, load_world_model

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model = ParamWorldModel(amp_dtype=None)
            with torch.no_grad():
                model.net.head_output.weight.normal_(std=1e-4)
            self.assertEqual(model.input_dim, 98)
            self.assertEqual(model.out_norm.var.shape, (14,))
            initial, actions = torch.zeros(2, 14), torch.zeros(2, 2, 7)
            theta = torch.zeros(2, 77)
            expected = model.rollout(initial, actions, theta)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "model.pt"
                torch.save(
                    {
                        "version": 1,
                        "morphology": "franka",
                        "model_config": model.model_config(),
                        "model": model.state_dict(),
                    },
                    path,
                )
                restored = load_world_model(path, physics_dt=0.002, control_dt=0.02)
                restored.requires_grad_(False)
                theta = theta.requires_grad_()
                actual = restored.rollout(initial, actions, theta)
                self.assertEqual(tuple(actual.shape), (2, 2, 14))
                self.assertTrue(torch.equal(actual, expected))
                restored.errors(actual, torch.zeros(2, 2, 14)).sum().backward()
                self.assertEqual(theta.grad.shape, (2, 77))
                self.assertTrue(bool(torch.isfinite(theta.grad).all()))
                self.assertGreater(float(theta.grad.abs().max()), 0)
        finally:
            torch.set_num_threads(previous_threads)
