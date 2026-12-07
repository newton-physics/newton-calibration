# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Small CPU checks for Go2 sensor math and target-data separation."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
else:
    torch = None

from examples.go2_wm_calibration.data import CorpusWriter, EpisodeWriter, Trajectories, timing_metadata
from examples.go2_wm_calibration.evaluation import GROUPS, _batch_plans
from examples.go2_wm_calibration.fit import FrozenSplit, freeze_splits
from examples.go2_wm_calibration.workflow import dense_loss


class TestGo2Contracts(unittest.TestCase):
    """Check backend contracts without constructing Newton or ParallelNeRD."""

    @unittest.skipUnless(torch is not None, "optional Torch numerical check")
    def test_sensor_loss_and_gradient(self):
        """Retain the 36 denominator and differentiate only sensor residuals."""
        from examples.go2_wm_calibration.state import unflatten_state  # noqa: PLC0415

        class Dataset:
            def gather(self, trajectories, starts, window):
                states = np.zeros((len(trajectories), window + 1, 37), dtype=np.float32)
                states[:, :, 6] = 1.0
                states[:, 0, 0] = 3.0
                return states, np.zeros((len(trajectories), window, 12), np.float32), np.zeros(len(trajectories))

        class Model:
            class Normalizer:
                def std(self):
                    return torch.ones(36)

            out_norm, error_floor = Normalizer(), torch.zeros(36)

            def rollout(self, initial, actions, theta):
                self.initial = initial.clone()
                p, rotation, velocity, omega, q, dq = unflatten_state(initial)
                count = actions.shape[1]
                repeated = tuple(
                    value[:, None].expand(-1, count, *value.shape[1:])
                    for value in (p, rotation, velocity, omega, q, dq)
                )
                p, rotation, velocity, omega, q, dq = repeated
                sensor = theta[:, :1, None]
                return p + theta[:, 1:2, None], rotation, velocity, omega + sensor, q + sensor, dq + sensor

        model = Model()
        theta = torch.zeros(139, requires_grad=True)
        with torch.no_grad():
            theta[0] = 2.0
        loss = dense_loss(
            model, Dataset(), np.array([0, 0]), np.array([0, 1]), theta, "cpu", window=3, grad=True, chunk=1
        )
        self.assertAlmostEqual(loss, 9.0)
        # Float32 reductions can differ from the analytic scalar by one ULP.
        self.assertAlmostEqual(float(theta.grad[0]), 9.0, delta=2e-6)
        self.assertEqual(float(theta.grad[1]), 0.0)
        self.assertEqual(float(model.initial[0, 0]), 3.0)

    def test_frozen_split_and_private_theta(self):
        """Freeze disjoint windows and reject target parameter supervision."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = CorpusWriter(root, kind="target", protocol={}, physics_dt=0.005, control_dt=0.02)
            state = np.zeros(37, dtype=np.float32)
            state[6] = 1.0
            for command in ("id_00", "id_01", "heldout_0", "heldout_1", "heldout_2", "heldout_3"):
                record = {
                    "command_id": command,
                    "config_id": "target_r0",
                    "robot_id": "0",
                    "seed": 0,
                    "split": "heldout" if command.startswith("heldout") else "identification",
                }
                writer = EpisodeWriter(root, command, 400, record, physics_dt=0.005, control_dt=0.02)
                writer.start(state)
                for step in range(400):
                    writer.append(state, np.zeros(12, np.float32), np.zeros(3, np.float32) if step % 4 == 0 else None)
                corpus.add_episode(writer.finish())
            corpus.finish(expected_episodes=6)
            dataset = Trajectories(root, robot_ids=[0], verify_files=True)
            with self.assertRaisesRegex(ValueError, "Only WM"):
                Trajectories(root, load_theta=True)
            heldout = [f"heldout_{index}" for index in range(4)]
            freeze_splits(dataset, root / "split.json", heldout_command_ids=heldout, W=32, dev_count=8, seed=7)
            frozen = FrozenSplit(dataset, root / "split.json", 32)
            self.assertEqual(len(frozen.development), 8)
            for trajectory, start in frozen.development:
                self.assertFalse(dataset.episodes[trajectory]["command_id"].startswith("heldout"))
                for fit_start in frozen.map_starts(np.array([trajectory]), np.array([0]), 32):
                    self.assertTrue(fit_start + 32 < start or start + 32 < fit_start)
            self.assertTrue(
                all(
                    frozen.counts[index] == 0
                    for index, episode in enumerate(dataset.episodes)
                    if episode["split"] == "heldout"
                )
            )
            frozen.verify_unchanged()

    def test_physical_three_group_rotations(self):
        """Rotate exactly three groups through distinct simulator slots."""
        self.assertEqual(GROUPS, ("ideal", "wm", "truth"))
        specification = {"rotations": ["0", "1", "2"], "open_rotations": ["0"]}
        plans = [{"rotation_id": str(index), "robot_id": "0"} for index in range(3)]
        batches = _batch_plans(plans, specification, "closed", 512)
        self.assertEqual(
            [batch["group_order"] for batch in batches],
            [["ideal", "wm", "truth"], ["wm", "truth", "ideal"], ["truth", "ideal", "wm"]],
        )
        self.assertEqual(timing_metadata(0.005, 0.02)["command_stride"], 4)


if __name__ == "__main__":
    unittest.main()
