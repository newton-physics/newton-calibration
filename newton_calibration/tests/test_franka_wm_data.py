# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check frozen Franka commands, blind target storage and fine-step alignment."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.franka_wm_calibration.collection import collect
from examples.franka_wm_calibration.data import Trajectories, sampling_timing
from examples.franka_wm_calibration.params import JOINTS, NB, NJ, Ideal
from examples.franka_wm_calibration.protocol import load_protocol, prepare
from examples.franka_wm_calibration.sim import HOME


def _ideal():
    return Ideal(
        mass=np.ones(NB),
        com=np.zeros((NB, 3)),
        diag=np.full((NB, 3), 0.1),
        quat=np.tile([1.0, 0.0, 0.0, 0.0], (NB, 1)),
        armature=np.full(NJ, 0.1),
        effort=np.full(NJ, 100.0),
        kd=np.full(NJ, 4.0),
        joints=list(JOINTS),
    )


class _Sim:
    ideal = _ideal()
    fail_after = None

    def __init__(self, num_envs, **kwargs):
        self.num_envs = num_envs
        self.state = np.zeros((num_envs, 14), dtype=np.float32)
        self.controls = 0

    def set_theta(self, theta):
        self.theta = np.array(theta)

    def reset(self):
        self.state[:] = 0
        self.state[:, :7] = HOME
        self.controls = 0

    def get_state(self):
        return self.state.copy()

    def step(self, actions, *, return_fine):
        fine = []
        for _ in range(10):
            self.state[:, :7] += actions * 0.002
            self.state[:, 7:] = actions
            fine.append(self.state.copy())
        self.controls += 1
        return self.state.copy(), np.stack(fine, axis=1)

    def failed(self):
        failed = np.zeros(self.num_envs, dtype=bool)
        if self.fail_after is not None and self.controls >= self.fail_after:
            failed[0] = True
        return failed


class TestFrankaWMData(unittest.TestCase):
    """Exercise the adapter with the real shared collector and a small fake plant."""

    def setUp(self):
        """Prepare a tiny frozen protocol with two disjoint WM configurations."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        prepare(
            _ideal(),
            self.prepared,
            smoke=True,
            options={
                "wm_train_configs": 1,
                "wm_dev_configs": 1,
                "wm_episodes_per_config": 1,
                "target_configs": 1,
                "target_fit_episodes": 2,
                "target_heldout_episodes": 1,
                "duration_s": 0.06,
            },
        )

    def _collect(self, kind, *, fail_after=None):
        with patch("examples.franka_wm_calibration.sim.FrankaSim", _Sim), patch.object(_Sim, "fail_after", fail_after):
            return collect(
                protocol=self.prepared,
                ideal=_ideal(),
                kind=kind,
                out=self.root / kind,
                num_envs=2,
                smoke=True,
            )

    def test_wm_fine_steps_supervision_and_boundaries(self):
        """Keep held actions aligned to all ten physics states without crossing episodes."""
        result = self._collect("wm")
        self.assertFalse(result["formal"])
        self.assertFalse(any(trace["truncated"] for trace in result["collection_traces"]))
        data = Trajectories(self.root / "wm", load_theta=True, verify_files=True)
        self.assertEqual(data.theta.shape, (2, 77))
        np.testing.assert_array_equal(data.starts(10), [21, 21])
        states, actions, configs = data.gather([0, 1], [7, 20], 10)
        self.assertEqual(states.shape, (2, 11, 14))
        self.assertEqual(actions.shape, (2, 10, 7))
        self.assertTrue(states.flags.c_contiguous and actions.flags.c_contiguous)
        np.testing.assert_allclose(np.diff(states[:, :, :7], axis=1), actions * 0.002, atol=2e-7)
        np.testing.assert_array_equal(data.theta_indices(configs), [0, 1])
        batch = data.load_batch([0], [0], W=10)
        self.assertEqual(batch.references.shape, (1, 10, 14))
        self.assertEqual(batch.reference_steps, tuple(range(1, 11)))
        train = Trajectories(self.root / "wm", splits=["train"])
        dev = Trajectories(self.root / "wm", splits=["wm_dev"])
        self.assertFalse(set(train.config_ids) & set(dev.config_ids))
        with self.assertRaises(ValueError):
            data.gather([0], [21], 10)
        data.verify_unchanged()
        arrays = np.load(self.root / "wm" / data.episodes[0]["actions"], mmap_mode="r+")
        arrays[0, 0] += 0.01
        arrays.flush()
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            data.verify_unchanged()

    def test_target_blindness_and_heldout_split(self):
        """Reject target theta access and retain explicit fitting/held-out episode membership."""
        self._collect("target")
        root = self.root / "target"
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertNotIn("parameter_supervision", manifest)
        self.assertFalse(list(root.glob("*.npz")))
        self.assertFalse((root / "theta_supervision.npy").exists())
        with self.assertRaisesRegex(ValueError, "Only WM"):
            Trajectories(root, load_theta=True)
        self.assertEqual(len(Trajectories(root, splits=["fit"], robot_ids=["0"]).episodes), 2)
        self.assertEqual(len(Trajectories(root, splits=["heldout"]).episodes), 1)

    def test_frozen_commands_verified_before_physics(self):
        """Detect command changes before constructing the physics backend."""
        command = self.prepared / "commands" / "wm_000.npy"
        array = np.load(command, mmap_mode="r+")
        array[0, 0] += 0.1
        array.flush()
        with patch("examples.franka_wm_calibration.sim.FrankaSim") as simulator:
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                collect(protocol=self.prepared, ideal=_ideal(), kind="wm", out=self.root / "bad")
            simulator.assert_not_called()

    def test_early_failure_keeps_valid_prefix(self):
        """Terminate failed episodes at the fine-step prefix and mark the corpus non-formal."""
        result = self._collect("wm", fail_after=1)
        self.assertEqual(result["failed_episodes"], 1)
        data = Trajectories(self.root / "wm", verify_files=True)
        self.assertEqual(data.episodes[0]["steps"], 10)
        self.assertTrue(data.episodes[0]["failed"])
        self.assertEqual(data.episodes[1]["steps"], 30)
        self.assertFalse(result["formal"])

    def test_protocol_timing_and_private_input_boundary(self):
        """Validate declared rates while leaving target truth unread by public verification."""
        _, protocol = load_protocol(self.prepared)
        self.assertEqual(protocol["control_steps"], 3)
        self.assertEqual(protocol["physics_steps"], 30)
        (self.prepared / "private" / "target_configs.npz").unlink()
        load_protocol(self.prepared)
        self.assertEqual(sampling_timing(), (0.002, 0.02, 10))
        with self.assertRaises(ValueError):
            sampling_timing(0.003, 0.02)

    def test_preloaded_trajectories_match_mmap_bitwise_and_detect_disk_tampering(self):
        """Keep in-memory preloaded sampling bitwise identical while preserving disk integrity checks."""
        self._collect("wm")
        streamed = Trajectories(self.root / "wm", load_theta=True, verify_files=True, preload=False)
        preloaded = Trajectories(self.root / "wm", load_theta=True, verify_files=True, preload=True)
        for sample_seed in (0, 7):
            s0, a0, c0 = streamed.sample(16, 10, np.random.default_rng(sample_seed))
            s1, a1, c1 = preloaded.sample(16, 10, np.random.default_rng(sample_seed))
            np.testing.assert_array_equal(s1, s0)
            np.testing.assert_array_equal(a1, a0)
            np.testing.assert_array_equal(c1, c0)
        self.assertFalse(preloaded._cache)
        preloaded.verify_unchanged()
        arrays = np.load(self.root / "wm" / preloaded.episodes[0]["states"], mmap_mode="r+")
        arrays[0, 0] += 0.25
        arrays.flush()
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            preloaded.verify_unchanged()
