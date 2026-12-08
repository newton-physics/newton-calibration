# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise system-agnostic world-model calibration without robot examples."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from newton_calibration.world_model import (
    EuclideanStateSpace,
    dense_world_model_loss,
    fit_world_model_parameters,
)


class TestWorldModelImports(unittest.TestCase):
    def test_import_does_not_load_torch_backends_or_examples(self):
        """Import the public optional API without any example or heavy dependency."""
        script = """
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'newton', 'warp', 'isaaclab', 'physicsnemo_robotics', 'examples'}:
            raise AssertionError('Unexpected dependency: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from newton_calibration.world_model import (
    EuclideanStateSpace,
    StateSpace,
    create_world_model,
    dense_world_model_loss,
    fit_world_model_parameters,
)
assert callable(fit_world_model_parameters)
assert callable(create_world_model)
assert callable(dense_world_model_loss)
assert issubclass(EuclideanStateSpace, StateSpace)
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch execution")
class TestWorldModelAdapter(unittest.TestCase):
    def test_arbitrary_dynamical_system_needs_no_robot_fields_or_custom_loss(self):
        """Fit an arbitrary 2-state Euclidean system using only generic core APIs."""
        import torch

        space = EuclideanStateSpace(2, error_floor=(0.1, 0.2), observation_indices=(0,), loss_denominator=2)

        class ToyWorldModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.state_space = space
                self.theta_dim = 3
                self.physics_dt = 0.01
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

        class ToyData:
            @staticmethod
            def gather(trajectories, starts, window):
                n = len(trajectories)
                states = np.zeros((n, window + 1, 2), dtype=np.float32)
                states[:, 1:, 0] = np.arange(1, window + 1, dtype=np.float32) * 0.2
                actions = np.zeros((n, window, 1), dtype=np.float32)
                return states, actions, np.zeros(n, dtype=np.int64)

        def sample(_fit, batch, _window, rng):
            return np.zeros(batch, dtype=np.int64), rng.integers(0, 4, size=batch, dtype=np.int64)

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
            "timing": {"physics_dt": 0.01, "control_dt": 0.02},
            "dataset": {"development_windows": 2},
            "identification": {"steps": 3, "batch_size": 2, "window": 2, "eval_every": 1},
        }
        verified = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"generic-fixture-checkpoint")
            data = ToyData()
            model = ToyWorldModel()
            # Exercise the default dense_world_model_loss directly as well.
            probe_theta = torch.zeros(3, requires_grad=True)
            loss_val = dense_world_model_loss(
                model, data, np.array([0, 0]), np.array([0, 1]), probe_theta, "cpu", window=2, grad=True
            )
            self.assertGreater(loss_val, 0.0)
            self.assertIsNotNone(probe_theta.grad)

            case = {
                "model": model,
                "data": data,
                "fit": data,
                "windows": np.asarray([[0, 0], [0, 1]], dtype=np.int64),
                "initial": np.zeros(3, dtype=np.float32),
                "paths": {"model": checkpoint},
                "data_identity": {"observations": "fixture-recording"},
                "sample": sample,
                "sensor_observations_only": True,
                "uses_privileged_window_initial_state": False,
                "reference_steps": [1, 2],
                "verify_unchanged": lambda: verified.append(True),
            }
            receipt = fit_world_model_parameters(case, root / "fit", device="cpu", profile=profile)
            self.assertEqual(receipt["system"], "generic_oscillator")
            self.assertEqual(receipt["dimensions"], {"state_dim": 2, "action_dim": 1, "parameter_dim": 3})
            self.assertEqual(receipt["loss_mean_denominator"], 2)
            self.assertEqual(receipt["optimizer_updates"], 3)
            self.assertEqual(receipt["framework_acceptance"], "inconclusive")
            self.assertFalse(receipt["candidate_accepted"])
            self.assertFalse(receipt["uses_privileged_window_initial_state"])
            self.assertTrue(receipt["loss_uses_sensor_observables_only"])
            self.assertTrue(receipt["is_end_to_end_sensor_only"])
            self.assertTrue(receipt["all_window_steps_supervised"])
            self.assertEqual(verified, [True])
            self.assertEqual(np.load(root / "fit/theta_last.npy").shape, (3,))
            effective = json.loads((root / "fit/effective_args.json").read_text())
            self.assertEqual(effective["profile"]["system"]["state_dim"], 2)
