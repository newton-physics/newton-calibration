# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check Franka parameter/state numerics and optional real Newton readback.

Set FRANKA_WM_BACKEND_TESTS=1 to construct the pinned Newton/MuJoCo CPU plant.
Those integration checks may download the upstream FR3 asset on first use.
"""

# ruff: noqa: PLC0415 -- Keep the simulation and Torch dependencies optional.

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.franka_wm_calibration.params import (
    BLOCKS,
    DIM,
    JOINTS,
    NB,
    NJ,
    Ideal,
    block,
    physical_torch,
    sample_valid,
    triangle_ok,
)


def _ideal():
    return Ideal(
        mass=np.linspace(0.5, 3, NB),
        com=np.arange(NB * 3).reshape(NB, 3) * 0.001,
        diag=np.tile([0.02, 0.03, 0.04], (NB, 1)),
        quat=np.tile([1.0, 0.0, 0.0, 0.0], (NB, 1)),
        armature=np.full(NJ, 0.1),
        effort=np.array([87.0] * 4 + [12.0] * 3),
        kd=np.full(NJ, 4.0),
        joints=list(JOINTS),
    )


class TestFrankaParameterNumerics(unittest.TestCase):
    def test_layout_roundtrip_and_nominal_mapping(self):
        """Preserve all 77 coordinates and physical nominal properties."""
        ideal = _ideal()
        self.assertEqual(DIM, 77)
        self.assertEqual(sum(size for _, size in BLOCKS.values()), DIM)
        self.assertEqual([start for start, _ in BLOCKS.values()], [0, 7, 28, 49, 56, 63, 70])
        nominal = ideal.physical(ideal.theta())
        for name in ("mass", "com", "diag", "armature"):
            np.testing.assert_allclose(nominal[name][0], getattr(ideal, name))
        for name in ("offset", "friction", "damping"):
            np.testing.assert_array_equal(nominal[name], 0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ideal.json"
            ideal.save(path)
            restored = Ideal.load(path)
        np.testing.assert_array_equal(restored.diag, ideal.diag)
        np.testing.assert_array_equal(restored.physical(ideal.theta())["inertia"], nominal["inertia"])

    def test_samples_keep_every_block_stochastic_and_realizable(self):
        """Condition principal inertia draws while retaining all parameter blocks."""
        ideal = _ideal()
        samples = sample_valid(ideal, 128, seed=5)
        self.assertEqual(samples.shape, (128, DIM))
        self.assertTrue(np.all(np.std(samples, axis=0) > 0.1))
        self.assertTrue(triangle_ok(ideal.physical(samples)["diag"]).all())
        np.testing.assert_array_equal(samples, sample_valid(ideal, 128, seed=5))
        with self.assertRaisesRegex(ValueError, "within"):
            ideal.physical(np.full(DIM, 1.01))
        bad = ideal.theta()
        bad[0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            ideal.physical(bad)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional Torch")
    def test_numpy_torch_mapping_and_gradient_agree(self):
        """Match physical arrays and propagate gradients through every block."""
        import torch

        ideal = _ideal()
        values = sample_valid(ideal, 6, seed=11).reshape(2, 3, DIM)
        parameter = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        actual, expected = physical_torch(ideal, parameter), ideal.physical(values)
        for name, value in actual.items():
            np.testing.assert_allclose(value.detach().numpy(), expected[name], atol=1e-12)
        sum(
            actual[name].sum() for name in ("mass", "com", "diag", "offset", "armature", "friction", "damping")
        ).backward()
        self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
        self.assertTrue(bool((parameter.grad.abs() > 0).all()))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional Torch")
    def test_state_increments_and_position_residuals(self):
        """Invert state increments and retain ordinary bounded-joint differences."""
        import torch

        from examples.franka_wm_calibration.state import (
            apply_difference,
            flatten_state,
            invariant_features,
            state_difference,
            unflatten_state,
        )

        before = torch.arange(28, dtype=torch.float64).reshape(2, 14) / 10
        difference = torch.linspace(-0.2, 0.2, 28, dtype=torch.float64).reshape(2, 14)
        state = unflatten_state(before)
        after = apply_difference(state, difference)
        torch.testing.assert_close(state_difference(after, state), difference)
        torch.testing.assert_close(flatten_state(after), before + difference)
        torch.testing.assert_close(invariant_features(state), before)
        with self.assertRaisesRegex(ValueError, "flat14"):
            unflatten_state(torch.zeros(13))


@unittest.skipUnless(os.environ.get("FRANKA_WM_BACKEND_TESTS") == "1", "opt-in real Newton/MuJoCo backend check")
class TestFrankaNewtonBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Construct one native CPU MuJoCo plant from the pinned FR3 asset."""
        from examples.franka_wm_calibration.sim import FrankaSim

        cls.sim = FrankaSim(capture_graph=False, device="cpu")

    @classmethod
    def tearDownClass(cls):
        """Release backend resources after the physical checks."""
        cls.sim.close()

    def setUp(self):
        """Restore nominal physical parameters and encoder state."""
        self.sim.set_theta(self.sim.ideal.theta())
        self.sim.reset()

    def test_physical_readback_and_fixed_fingers(self):
        """Write all parameter families into live Newton and MuJoCo arrays."""
        sim = self.sim
        self.assertEqual((sim.model.joint_coord_count, sim.model.joint_dof_count), (NJ, NJ))
        before = sim.get_state().numpy()
        nominal = sim.scene_values()
        theta = sample_valid(sim.ideal, 1, seed=42)
        sim.set_theta(theta)
        expected = sim.ideal.physical(theta)
        for source in (sim.scene_values(), sim.solver_values()):
            for name in ("mass", "com", "inertia", "armature", "friction", "damping"):
                actual = source[name]
                actual = actual.numpy() if hasattr(actual, "numpy") else actual
                np.testing.assert_allclose(actual, expected[name], rtol=3e-5, atol=3e-7, err_msg=name)
        np.testing.assert_allclose(sim.get_state().numpy(), before, atol=2e-7)
        np.testing.assert_allclose(
            sim.get_physical_state().numpy()[:, :NJ], before[:, :NJ] + expected["offset"], atol=2e-7
        )
        for name in ("kp", "kd", "effort"):
            np.testing.assert_array_equal(sim.scene_values()[name].numpy(), nominal[name].numpy())
        physical = sim.get_physical_state().numpy()
        self.assertTrue(np.isfinite(physical).all())
        metadata = sim.metadata()
        self.assertEqual(metadata["robot_model"], "Franka Research 3 (FR3)")
        self.assertEqual(len(metadata["asset_sha256"]), 64)
        self.assertEqual(len(metadata["asset_revision"]), 40)
        self.assertEqual(len(metadata["asset_transform"]["fixed_fingers"]), 2)

    def test_encoder_reset_fine_hold_and_input_rejection(self):
        """Match ten held fine steps and reject malformed or nonfinite inputs."""
        from examples.franka_wm_calibration.sim import HOME

        sim = self.sim
        initial = sim.reset(seed=8, perturb=True).numpy()
        action = HOME + np.array([0.1, 0.1, -0.1, 0.1, 0.05, -0.05, 0.1], dtype=np.float32)
        final, fine = sim.step(action, return_fine=True)
        self.assertEqual(tuple(fine.shape), (1, 10, 14))
        np.testing.assert_array_equal(final.numpy(), fine[:, -1].numpy())
        sim.set_state(initial)
        manual = np.stack([sim.step_physics(action).numpy() for _ in range(10)], axis=1)
        np.testing.assert_allclose(fine.numpy(), manual, rtol=1e-6, atol=1e-6)
        self.assertFalse(bool(sim.failed().any()))
        with self.assertRaisesRegex(ValueError, "finite"):
            sim.set_state(np.full(14, np.nan))
        with self.assertRaisesRegex(ValueError, "finite"):
            sim.step(np.full(7, np.inf))
        with self.assertRaisesRegex(ValueError, "duplicated"):
            sim.set_state(initial, [0, 0])
        invalid = sim.ideal.theta()
        block(invalid, "inertia").reshape(NB, 3)[-1] = [-1, -1, 1]
        with self.assertRaisesRegex(ValueError, "non-realizable"):
            sim.set_theta(invalid)

    def test_batched_world_parameter_isolation(self):
        """Keep the second world's rollout unchanged when editing the first."""
        from examples.franka_wm_calibration.sim import HOME, FrankaSim

        sim = FrankaSim(2, device="cpu", capture_graph=False, use_mujoco_cpu=False)
        try:
            theta = sample_valid(sim.ideal, 2, seed=45)
            sim.set_theta(theta)
            initial = sim.reset().numpy()
            before = sim.step(HOME).numpy()
            sim.set_state(initial)
            sim.set_theta(sample_valid(sim.ideal, 1, seed=46), env_ids=[0])
            after = sim.step(HOME).numpy()
            np.testing.assert_array_equal(before[1], after[1])
            self.assertGreater(np.max(np.abs(before[0] - after[0])), 1e-6)
            self.assertTrue(np.isfinite(after).all())
            self.assertFalse(bool(sim.failed().any()))
            np.testing.assert_array_equal(sim.solver_overflow().numpy(), [0, 0])
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
