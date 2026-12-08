# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify Franka physical replay metrics, strict coverage and blind-fit binding."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.franka_wm_calibration import evaluation
from examples.franka_wm_calibration.data import atomic_json, sha256_file
from examples.franka_wm_calibration.params import JOINTS, Ideal, block, triangle_ok


class TestFrankaReplayEvaluation(unittest.TestCase):
    @staticmethod
    def _episodes():
        return [
            {
                "robot": str(robot),
                "episode_id": f"heldout_{robot}",
                "complete": True,
                "states": np.zeros((5, 14), np.float32),
                "actions": np.zeros((4, 7), np.float32),
            }
            for robot in range(2)
        ]

    @staticmethod
    def _theta():
        return {
            group: {str(robot): np.full(77, math.radians(value), np.float32) for robot in range(2)}
            for group, value in (("ideal", 1), ("wm", 2), ("truth", 0))
        }

    @staticmethod
    def _factory(scenes, *, fail_wm=False, throw=False):
        class Plant:
            def __init__(self, theta):
                self.theta, self.step_count = theta, 0
                scenes.append(theta[:, 0].copy())

            def set_state(self, initial):
                self.initial = initial.copy()

            def step(self, action):
                self.step_count += 1
                if throw and self.step_count == 2:
                    raise RuntimeError("Synthetic solver failure")
                return np.concatenate(
                    (np.repeat(self.theta[:, :1], 7, axis=1), np.repeat(2 * self.theta[:, :1], 7, axis=1)), axis=1
                )

            def failed(self):
                return (
                    (self.theta[:, 0] > 0.03) & (self.step_count >= 2) if fail_wm else np.zeros(len(self.theta), bool)
                )

            def close(self):
                self.closed = True

        return Plant

    def test_replay_metrics_use_float64_all_joints_and_complete_rotated_scenes(self):
        """Score all seven joints and rotate the three plant groups across fresh scenes."""
        scenes, raw = [], []
        report = evaluation.evaluate_rollouts(
            self._episodes(),
            self._theta(),
            self._factory(scenes),
            window_control_steps=2,
            score_control_steps=1,
            rotations=3,
            raw_writer=lambda mode, rotation, values: raw.append(values),
        )
        self.assertTrue(report["complete"])
        self.assertEqual(len(scenes), 6)
        self.assertAlmostEqual(float(scenes[0][0]), math.radians(1))
        self.assertAlmostEqual(float(scenes[1][0]), math.radians(2))
        self.assertEqual(float(scenes[2][0]), 0)
        self.assertEqual(report["coverage"]["open"]["expected_rollouts"], 36)
        self.assertEqual(report["coverage"]["closed"]["expected_rollouts"], 18)
        for group, expected in (("ideal", 1), ("wm", 2), ("truth", 0)):
            for mode in ("open", "closed"):
                metric = report["groups"][group][mode]
                self.assertAlmostEqual(metric["joint_pos_rmse_deg"], expected, places=6)
                self.assertAlmostEqual(metric["joint_vel_rmse_rad_s"], math.radians(2 * expected))
                self.assertEqual(metric["expected_control_steps"], metric["executed_control_steps"])
        self.assertEqual(report["groups"]["ideal"]["open"]["scored_joint_samples"], 84)
        self.assertEqual(report["groups"]["ideal"]["closed"]["scored_joint_samples"], 168)
        self.assertEqual(raw[0]["prediction"].dtype, np.float64)

    def test_failure_after_scored_prefix_invalidates_the_complete_horizon_mean(self):
        """Retain full execution counts and null means when a later control step fails."""
        report = evaluation.evaluate_rollouts(
            self._episodes(),
            self._theta(),
            self._factory([], fail_wm=True),
            window_control_steps=2,
            score_control_steps=1,
        )
        self.assertFalse(report["complete"])
        for mode in ("open", "closed"):
            metric = report["groups"]["wm"][mode]
            self.assertIsNone(metric["joint_pos_rmse_deg"])
            self.assertIsNone(metric["joint_vel_rmse_rad_s"])
            self.assertEqual(metric["expected_control_steps"], metric["executed_control_steps"])
            self.assertEqual(metric["failed_rollouts"], metric["expected_rollouts"])
            self.assertTrue(report["groups"]["truth"][mode]["complete"])

    def test_solver_error_retains_failed_coverage_without_averaging_a_shorter_prefix(self):
        """Flag every interrupted rollout and preserve null complete-horizon metrics."""
        report = evaluation.evaluate_rollouts(
            self._episodes(),
            self._theta(),
            self._factory([], throw=True),
            window_control_steps=2,
            score_control_steps=1,
        )
        self.assertFalse(report["complete"])
        for group in evaluation.GROUPS:
            for metric in report["groups"][group].values():
                self.assertIsNone(metric["joint_pos_rmse_deg"])
                self.assertLess(metric["executed_control_steps"], metric["expected_control_steps"])

    def test_incomplete_reference_invalidates_group_means_instead_of_selecting_easy_episodes(self):
        """Keep the expected held-out episode population when one recording is incomplete."""
        episodes = self._episodes()
        episodes[1]["complete"] = False
        report = evaluation.evaluate_rollouts(
            episodes, self._theta(), self._factory([]), window_control_steps=2, score_control_steps=1
        )
        self.assertFalse(report["complete"])
        for group in evaluation.GROUPS:
            self.assertIsNone(report["groups"][group]["open"]["joint_pos_rmse_deg"])
            self.assertTrue(report["robots"]["0"]["groups"][group]["open"]["complete"])
            self.assertFalse(report["robots"]["1"]["groups"][group]["open"]["complete"])

    def test_unrealizable_fitted_inertia_fails_only_its_plant_and_never_scores_a_placeholder(self):
        """Preserve valid plant scores when one unchanged fitted inertia violates a triangle inequality."""
        ideal = Ideal(
            mass=np.ones(7),
            com=np.zeros((7, 3)),
            diag=np.tile([1.0, 1.0, 1.99], (7, 1)),
            quat=np.tile([1.0, 0.0, 0.0, 0.0], (7, 1)),
            armature=np.full(7, 0.1),
            effort=np.ones(7),
            kd=np.ones(7),
            joints=list(JOINTS),
        )
        theta = {group: {str(robot): ideal.theta() for robot in range(2)} for group in evaluation.GROUPS}
        block(theta["wm"]["1"], "inertia").reshape(7, 3)[0] = (-1, -1, 1)
        original = theta["wm"]["1"].copy()
        invalid = evaluation.invalid_physical_parameters(ideal, theta)
        self.assertEqual(set(invalid), {("wm", "1")})
        self.assertIn("principal inertia", invalid[("wm", "1")])
        scenes, raw = [], []
        factory = self._factory(scenes)

        def valid_factory(values):
            self.assertTrue(triangle_ok(ideal.physical(values)["diag"]).all())
            return factory(values)

        report = evaluation.evaluate_rollouts(
            self._episodes(),
            theta,
            valid_factory,
            window_control_steps=2,
            score_control_steps=1,
            invalid_parameters=invalid,
            placeholder_theta=ideal.theta(),
            raw_writer=lambda mode, rotation, values: raw.append(values),
        )
        self.assertFalse(report["complete"])
        self.assertTrue(np.array_equal(theta["wm"]["1"], original))
        self.assertEqual(report["invalid_parameters"][0]["robot"], "1")
        for mode in ("open", "closed"):
            self.assertIsNone(report["groups"]["wm"][mode]["joint_pos_rmse_deg"])
            self.assertTrue(report["groups"]["ideal"][mode]["complete"])
            self.assertTrue(report["groups"]["truth"][mode]["complete"])
            self.assertTrue(report["robots"]["0"]["groups"]["wm"][mode]["complete"])
            self.assertEqual(report["robots"]["1"]["groups"]["wm"][mode]["executed_control_steps"], 0)
        for packet in raw:
            mask = packet["invalid_parameters"]
            self.assertTrue(mask.any())
            self.assertTrue(np.isnan(packet["prediction"][mask]).all())
            self.assertTrue((packet["nominal_placeholder_control_steps"][mask] > 0).all())


class TestFrankaEvaluationBindings(unittest.TestCase):
    def test_fit_verification_requires_bound_last_update_and_unchanged_artifacts(self):
        """Verify candidate, corpus, model and optimizer budget before accepting a fit."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model.pt").write_bytes(b"frozen_model")
            (root / "ideal.json").write_bytes(b"ideal")
            fit = root / "fits/robot_0"
            fit.mkdir(parents=True)
            np.save(fit / "theta_last.npy", np.zeros(77, np.float32))
            observed = SimpleNamespace(
                corpus_sha256="c" * 64,
                table_sha256="d" * 64,
                episodes=[{"episode_id": "fit"}, {"episode_id": "heldout"}],
                physics_dt=0.002,
                control_dt=0.02,
                verify_unchanged=lambda: None,
            )
            profile = {"identification": {"steps": 2}, "timing": {"physics_dt": 0.002, "control_dt": 0.02}}
            receipt = {
                "status": "complete",
                "method": "wm",
                "system": "franka",
                "system_config": {"system": "franka"},
                "optimizer_updates": 2,
                "last_iteration": 2,
                "skipped_non_finite": 0,
                "training": profile["identification"],
                "main_evaluation_theta": "theta_last.npy",
                "world_model_frozen": True,
                "world_model_retrained": False,
                "model_sha256": sha256_file(root / "model.pt"),
                "timing": profile["timing"],
                "dimensions": {"state_dim": 14, "action_dim": 7, "parameter_dim": 77},
                "data_sha256": evaluation._identity(observed),
                "input_sha256": {
                    "model": sha256_file(root / "model.pt"),
                    "ideal": sha256_file(root / "ideal.json"),
                    "data_manifest": "c" * 64,
                },
                "artifact_sha256": {"theta_last.npy": sha256_file(fit / "theta_last.npy")},
            }
            paths = {"fits": root / "fits", "model": root / "model.pt", "ideal": root / "ideal.json", "target": root}
            atomic_json(fit / "complete.json", receipt)
            with patch.object(evaluation, "Trajectories", return_value=observed):
                candidates, hashes, model_hash = evaluation._load_fits(paths, ["0"], profile)
                self.assertEqual(candidates["0"].shape, (77,))
                self.assertEqual(hashes["0"]["theta_last_sha256"], sha256_file(fit / "theta_last.npy"))
                self.assertEqual(model_hash, sha256_file(root / "model.pt"))
                receipt["main_evaluation_theta"] = "theta_best.npy"
                atomic_json(fit / "complete.json", receipt)
                with self.assertRaisesRegex(ValueError, "last_update"):
                    evaluation._load_fits(paths, ["0"], profile)
                receipt["main_evaluation_theta"] = "theta_last.npy"
                atomic_json(fit / "complete.json", receipt)
                np.save(fit / "theta_last.npy", np.ones(77, np.float32))
                with self.assertRaisesRegex(ValueError, "theta_hash"):
                    evaluation._load_fits(paths, ["0"], profile)

    def test_invalid_fit_prevents_opening_private_truth(self):
        """Validate every public fit binding before the private table can be read."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ideal = root / "ideal.json"
            ideal.write_text(json.dumps({"ideal": True}))
            profile = {
                "system": {"name": "franka"},
                "timing": {"physics_dt": 0.002, "control_dt": 0.02},
                "dataset": {"targets": [0]},
                "adapter_options": {"smoke": True},
            }
            paths = {"evaluations": root / "evaluation", "ideal": ideal, "protocol": root / "protocol.json"}
            with (
                patch.object(
                    evaluation, "load_protocol", return_value=(root, {"ideal": {"sha256": sha256_file(ideal)}})
                ),
                patch.object(evaluation, "_load_episodes", return_value=([], None)),
                patch.object(evaluation, "_load_fits", side_effect=ValueError("Invalid completed fit")),
                patch.object(evaluation, "_load_truth") as load_truth,
            ):
                with self.assertRaisesRegex(ValueError, "Invalid completed fit"):
                    evaluation.run_evaluation(paths, robot_ids=[0], profile=profile)
                load_truth.assert_not_called()
