# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise robot-independent world-model calibration without robot examples."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from newton_calibration.world_model import fit_world_model_parameters


class TestWorldModelImports(unittest.TestCase):
    def test_import_does_not_load_torch_backends_or_examples(self):
        """Import the public optional API without any robot or heavy dependency."""
        script = """
import importlib.abc
import sys
class BlockRobots(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'newton', 'warp', 'isaaclab', 'physicsnemo_robotics', 'examples'}:
            raise AssertionError('Unexpected dependency: ' + fullname)
sys.meta_path.insert(0, BlockRobots())
from newton_calibration.world_model import fit_world_model_parameters
assert callable(fit_world_model_parameters)
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch execution")
class TestWorldModelAdapter(unittest.TestCase):
    def test_fixed_base_third_object_needs_no_robot_registry_changes(self):
        """Fit a two-state object through callbacks without G1 or GO2 assumptions."""
        import torch

        def sample(fit, batch, window, rng):
            return np.zeros(batch, dtype=np.int64), rng.integers(0, 4, size=batch, dtype=np.int64)

        def map_starts(fit, trajectories, starts, window):
            return starts + 20

        def loss(model, data, trajectories, starts, theta, device, *, window, grad=False):
            value = (theta - torch.tensor([0.2, 0.3, 0.4], device=device)).square().mean()
            if grad:
                value.backward()
            return float(value.detach())

        profile = {
            "schema_version": 1,
            "robot": {
                "name": "fixed_base_example",
                "joint_count": 1,
                "state_dim": 2,
                "parameter_dim": 3,
                "sensor_channels": [1, 1],
                "loss_denominator": 1,
            },
            "timing": {"physics_dt": 0.01, "control_dt": 0.02},
            "dataset": {"development_windows": 2},
            "identification": {"steps": 3, "batch_size": 2, "window": 2, "eval_every": 1},
        }
        verified = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"adapter-owned fixture checkpoint")
            case = {
                "model": torch.nn.Linear(1, 1),
                "data": object(),
                "fit": object(),
                "windows": np.asarray([[0, 0], [0, 1]], dtype=np.int64),
                "initial": np.zeros(3, dtype=np.float32),
                "paths": {"model": checkpoint},
                "data_identity": {"observations": "fixture-recording"},
                "dense_loss": loss,
                "sample": sample,
                "map_starts": map_starts,
                "verify_unchanged": lambda: verified.append(True),
            }
            receipt = fit_world_model_parameters(
                case,
                root / "fit",
                device="cpu",
                robot_profile=profile,
            )
            self.assertEqual(receipt["robot"], "fixed_base_example")
            self.assertEqual(receipt["dimensions"]["parameter_dim"], 3)
            self.assertEqual(receipt["loss_mean_denominator"], 1)
            self.assertEqual(receipt["optimizer_updates"], 3)
            self.assertEqual(receipt["framework_acceptance"], "inconclusive")
            self.assertFalse(receipt["candidate_accepted"])
            self.assertFalse(receipt["uses_privileged_window_initial_state"])
            self.assertEqual(verified, [True])
            self.assertEqual(np.load(root / "fit/theta_last.npy").shape, (3,))
            effective = json.loads((root / "fit/effective_args.json").read_text())
            self.assertEqual(effective["robot_profile"]["robot"]["state_dim"], 2)
