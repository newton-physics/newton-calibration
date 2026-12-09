# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise generic world-model state spaces, auto loss striding, and SysID fitting."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from newton_calibration.world_model import (
    EuclideanStateSpace,
    FloatingBaseStateSpace,
    compute_loss_stride,
    create_world_model,
    dense_world_model_loss,
    fit_world_model_parameters,
    run_world_model_training,
)


class TestWorldModelImportsAndStride(unittest.TestCase):
    def test_import_does_not_load_torch_usd_backends_or_examples(self):
        """Import the public optional API without loading Torch, USD, or any example."""
        script = """
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'pxr', 'newton', 'warp', 'isaaclab', 'physicsnemo_robotics', 'examples'}:
            raise AssertionError('Unexpected dependency: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from newton_calibration.world_model import (
    EuclideanStateSpace,
    FloatingBaseStateSpace,
    StateSpace,
    USDParameterSpec,
    compute_loss_stride,
    create_world_model,
    dense_world_model_loss,
    fit_world_model_parameters,
)
assert issubclass(EuclideanStateSpace, StateSpace)
assert issubclass(FloatingBaseStateSpace, StateSpace)
assert compute_loss_stride(0.002, 0.01) == 5
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_compute_loss_stride_handles_integer_ratios_and_rejects_invalid(self):
        """Compute exact integer dt multiples and reject non-integer or invalid rates."""
        self.assertEqual(compute_loss_stride(0.002, 0.002), 1)
        self.assertEqual(compute_loss_stride(0.002, 0.01), 5)
        self.assertEqual(compute_loss_stride(0.002, 0.02), 10)
        for bad in ((0.002, 0.003), (0.01, 0.002), (0.0, 0.02), (-0.002, 0.02), (True, 0.02)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute_loss_stride(*bad)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch execution")
class TestWorldModelStateSpacesAndSysID(unittest.TestCase):
    def test_floating_base_state_space_roundtrip_and_sensor_only_gradient(self):
        """Invert SE(3) increments and keep sensor-only loss invariant to root pos/vel targets."""
        import torch

        space = FloatingBaseStateSpace(num_joints=4, sensor_only=True)
        self.assertEqual((space.state_dim, space.increment_dim, space.observation_channels), (21, 20, 11))

        s0 = torch.zeros(3, 21, dtype=torch.float64)
        s0[:, 6] = 1.0  # identity xyzw quaternion
        s0[:, 2] = 0.8
        s0[:, 13:] = torch.linspace(-0.2, 0.2, 8, dtype=torch.float64)

        delta = torch.linspace(-0.05, 0.05, 60, dtype=torch.float64).reshape(3, 20)
        state0 = space.unflatten(s0)
        state1 = space.apply_difference(state0, delta)
        recovered = space.state_difference(state0, state1)
        torch.testing.assert_close(recovered, delta, rtol=1e-5, atol=1e-6)

        # Verify sensor-only loss ignores target root position and world linear velocity.
        ref = torch.zeros(2, 3, 21, dtype=torch.float32)
        ref[..., 6] = 1.0
        pred_flat = torch.full((2, 3, 21), 0.1, dtype=torch.float32, requires_grad=True)
        pred_state = space.unflatten(pred_flat)
        std = torch.ones(20)
        floor = torch.zeros(20)
        loss1 = space.observation_errors(pred_state, ref, output_std=std, error_floor=floor).sum()
        ref_shifted = ref.clone()
        ref_shifted[..., :3] += 100.0
        ref_shifted[..., 7:10] -= 200.0
        loss2 = space.observation_errors(pred_state, ref_shifted, output_std=std, error_floor=floor).sum()
        torch.testing.assert_close(loss1, loss2, rtol=0, atol=0)
        loss1.backward()
        self.assertTrue(bool(torch.isfinite(pred_flat.grad).all()))

    def test_strided_dense_loss_and_generic_sysid_fit(self):
        """Evaluate strided loss every loss_stride WM steps and fit through Tuning.run()."""
        import torch

        space = EuclideanStateSpace(2, error_floor=(0.1, 0.2), observation_indices=(0,), loss_denominator=2)

        class ToyWorldModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.state_space = space
                self.theta_dim = 3
                self.physics_dt = 0.002
                self.control_dt = 0.02
                self.register_buffer("out_std", torch.ones(2))
                self.register_buffer("error_floor", torch.tensor(space.error_floor))
                self.out_norm = type("Norm", (), {"var": torch.ones(2), "std": lambda _s: self.out_std})()

            def rollout(self, initial, actions, theta):
                delta = theta[:, :2].unsqueeze(1) * 0.5 + actions
                return initial.unsqueeze(1) + delta.cumsum(dim=1)

            def observation_errors(self, prediction, reference):
                return space.observation_errors(
                    prediction, reference, output_std=self.out_std, error_floor=self.error_floor
                )

        class StridedData:
            def __init__(self, stride: int):
                self.stride = stride

            def gather(self, trajectories, starts, window):
                n = len(trajectories)
                n_obs = window // self.stride
                states = np.zeros((n, n_obs + 1, 2), dtype=np.float32)
                states[:, 1:, 0] = np.arange(1, n_obs + 1, dtype=np.float32) * 0.1 * self.stride
                actions = np.zeros((n, window, 1), dtype=np.float32)
                return states, actions, np.zeros(n, dtype=np.int64)

        def sample(_fit, batch, _window, rng):
            return np.zeros(batch, dtype=np.int64), rng.integers(0, 4, size=batch, dtype=np.int64)

        model = ToyWorldModel()
        data_s5 = StridedData(stride=5)
        theta_probe = torch.zeros(3, requires_grad=True)
        # imagine_steps=10 with loss_stride=5 evaluates at WM steps 5 and 10 (2 observation steps).
        val_strided = dense_world_model_loss(
            model, data_s5, np.array([0, 0]), np.array([0, 1]), theta_probe, "cpu", window=10, loss_stride=5, grad=True
        )
        # At theta=0, pred=0; ref at step 5 is 0.5 and step 10 is 1.0 -> ((0.5^2 + 1.0^2) / 2) = 0.625.
        self.assertAlmostEqual(val_strided, 0.625, places=6)
        self.assertIsNotNone(theta_probe.grad)
        self.assertGreater(float(theta_probe.grad[0].abs()), 0.0)

        profile = {
            "schema_version": 1,
            "system": {
                "name": "generic_oscillator",
                "state_dim": 2,
                "action_dim": 1,
                "parameter_dim": 3,
                "observation_channels": 1,
                "loss_denominator": 2,
            },
            "timing": {"physics_dt": 0.002, "control_dt": 0.02},
            "dataset": {"development_windows": 2},
            "identification": {"steps": 3, "batch_size": 2, "window": 10, "loss_stride": 5, "eval_every": 1},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"generic-fixture-checkpoint")
            case = {
                "model": model,
                "data": data_s5,
                "fit": data_s5,
                "windows": np.asarray([[0, 0], [0, 1]], dtype=np.int64),
                "initial": np.zeros(3, dtype=np.float32),
                "paths": {"model": checkpoint},
                "data_identity": {"observations": "fixture-recording"},
                "sample": sample,
                "sensor_observations_only": True,
                "uses_privileged_window_initial_state": False,
                "reference_steps": [5, 10],
            }
            receipt = fit_world_model_parameters(case, root / "fit", device="cpu", profile=profile)
            self.assertEqual(receipt["system"], "generic_oscillator")
            self.assertEqual(receipt["optimizer_updates"], 3)
            self.assertTrue(receipt["is_end_to_end_sensor_only"])
            self.assertEqual(receipt["training"]["loss_stride"], 5)
            self.assertEqual(receipt["training"]["prior_weight"], 1.0)
            self.assertEqual(receipt["prior"], "none")
            self.assertEqual(np.load(root / "fit/theta_last.npy").shape, (3,))

            # Verify Huber loss + inertial prior mask + gradient clipping inside fit_world_model_parameters.
            huber_profile = {
                **profile,
                "identification": {
                    **profile["identification"],
                    "loss_type": "huber",
                    "huber_delta": 1.5,
                    "grad_clip_norm": 5.0,
                    "prior_weight": 0.05,
                },
            }
            huber_case = {**case, "prior_mask": np.array([1.0, 1.0, 0.0], dtype=np.float32)}
            huber_receipt = fit_world_model_parameters(
                huber_case, root / "fit_huber", device="cpu", profile=huber_profile
            )
            self.assertTrue(huber_receipt["gradient_clipping"])
            self.assertEqual(huber_receipt["prior"], "l2_to_initial")
            self.assertEqual(huber_receipt["training"]["loss_type"], "huber")

    def test_flashnerd_window_matches_streaming_step_and_trains_with_muon(self):
        """Match windowed causal attention to single-frame streaming steps and run one-step Muon training."""
        import torch

        torch.manual_seed(0)
        space = FloatingBaseStateSpace(num_joints=2, sensor_only=True)
        contact_kin = {
            "ground_normal": [0.0, 0.0, 1.0],
            "ground_offset": 0.0,
            "touch_distance": 0.02,
            "chains": [
                {
                    "body": "foot",
                    "types": ["revolute", "revolute"],
                    "q_idx": [0, 1],
                    "qd_idx": [0, 1],
                    "parent_p": [[0.0, 0.0, -0.1], [0.0, 0.0, -0.2]],
                    "parent_q": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
                    "child_p": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    "child_q": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
                    "axis": [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                    "points": [[-0.05, 0.02, -0.03], [0.10, -0.02, -0.03]],
                    "radii": [0.005, 0.005],
                }
            ],
        }
        model = create_world_model(
            space,
            action_dim=2,
            parameter_dim=4,
            amp_dtype=None,
            physics_dt=0.02,
            control_dt=0.02,
            temporal_attention_spans=(3, 2),
            head_count=2,
            head_dim=8,
            ffn_dim=16,
            readout_hidden_dim=16,
            contact_kinematics=contact_kin,
        )
        # Assign non-zero readout weights so window vs streaming attention outputs are non-trivial.
        with torch.no_grad():
            for param in model.parameters():
                if param.ndim >= 1:
                    param.uniform_(-0.05, 0.05)

        b, t = 3, 6
        flat = torch.randn(b, t + 1, space.state_dim) * 0.1
        flat[..., 6] = 1.0
        flat[..., 3:7] /= flat[..., 3:7].norm(dim=-1, keepdim=True)
        acts = torch.randn(b, t, 2) * 0.1
        theta = torch.randn(b, 4) * 0.2

        model.eval()
        win_pred = model.forward_window(space.unflatten(flat[:, :-1]), acts, theta)
        hist = model.history(b)
        step_preds = []
        for idx in range(t):
            inc = model.predict_increment(space.unflatten(flat[:, idx]), acts[:, idx], theta, history=hist)
            step_preds.append((inc - model.out_norm.mean) / model.out_norm.std())
        stream_pred = torch.stack(step_preds, dim=1)
        torch.testing.assert_close(win_pred, stream_pred, rtol=1e-5, atol=1e-5)

        # Verify one-step noisy L1 + Muon training loop executes cleanly on CPU.
        class MiniCorpus:
            @staticmethod
            def sample(batch, window, rng):
                s = rng.standard_normal((batch, window + 1, space.state_dim)).astype(np.float32) * 0.05
                s[..., 6] = 1.0
                a = rng.standard_normal((batch, window, 2)).astype(np.float32) * 0.05
                return s, a, rng.integers(2, size=batch, dtype=np.int64)

        theta_table = torch.tensor([[0.1, -0.1, 0.2, 0.0], [-0.2, 0.1, 0.0, 0.3]], dtype=torch.float32)
        res = run_world_model_training(
            model,
            MiniCorpus(),
            theta_for_configs=lambda c: theta_table[c],
            evaluate=lambda: {"loss": 0.5},
            save_checkpoint=lambda *_: None,
            record_history=lambda *_: None,
            settings={
                "batch": 4,
                "window": 6,
                "seed": 0,
                "prefetch_workers": 1,
                "max_updates": 3,
                "training_mode": "one_step",
                "optimizer": "muon",
                "lr": 1e-3,
                "weight_decay": 0.01,
                "lr_schedule": "cosine",
                "min_lr_ratio": 0.0,
                "noise": 0.1,
                "error_kind": "absolute",
                "eval_every": 3,
                "fixed_steps": True,
                "patience": 2,
                "min_improvement": 0.01,
            },
            device="cpu",
        )
        self.assertEqual(res["completed_updates"], 3)
