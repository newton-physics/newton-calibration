# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reject incomplete or substituted scientific inputs to the G1 recipe."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.g1_wm_calibration.artifacts import sha256_file, write_json
from examples.g1_wm_calibration.report import _evaluation, summarize
from examples.g1_wm_calibration.simulation.evaluate import HELDOUT_CONTROL_STEPS, group_names
from examples.g1_wm_calibration.wm_training import _completed_baseline, _training_shards


class TestWMTrainingInputs(unittest.TestCase):
    def test_four_configuration_clip_mappings_are_required(self):
        """Reject missing shards, substituted offsets, and incomplete configuration sets."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configs = root / "configs.npz"
            split = np.asarray(["train"] * 1024 + ["test"] * 64)
            np.savez(configs, split=split)
            for offset in range(4):
                directory = root / f"train_o{offset}"
                directory.mkdir()
                for name in ("states.npy", "actions.npy", "configs.npz", "complete.json"):
                    (directory / name).touch()
                index = np.zeros((1088, 6), dtype=np.int64)
                index[:, 0] = np.arange(1088)
                index[:, 1] = (np.arange(1088) + offset) % 40
                index[:, 2] = np.arange(1088) * 261
                index[:, 3] = 261
                index[:, 5] = offset
                np.save(directory / "index.npy", index)
            self.assertEqual(len(_training_shards(root, configs)), 4)
            with self.assertRaisesRegex(ValueError, "exactly train_o0"):
                _training_shards([root / "train_o0"], configs)
            index = np.load(root / "train_o2/index.npy")
            index[0, 1] += 1
            np.save(root / "train_o2/index.npy", index)
            with self.assertRaisesRegex(ValueError, "configuration/clip mapping"):
                _training_shards(root, configs)
            index[0, 1] -= 1
            np.save(root / "train_o2/index.npy", index)
            (root / "train_o3/states.npy").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "four complete"):
                _training_shards(root, configs)
            np.savez(configs, split=split[:-1])
            with self.assertRaisesRegex(ValueError, "1024 training and 64"):
                _training_shards(root, configs)

    def test_continuation_requires_a_completed_unchanged_baseline(self):
        """Reject an aborted parent and any changed checkpoint or metadata."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"model")
            with self.assertRaises(FileNotFoundError):
                _completed_baseline(checkpoint, "corpus")
            write_json(root / "run.json", {})
            write_json(root / "log.json", [])
            receipt = {
                "kind": "g1_wm_training",
                "status": "complete",
                "stage": "baseline",
                "corpus_sha256": "corpus",
                "best_sha256": sha256_file(checkpoint),
                "run_sha256": sha256_file(root / "run.json"),
                "log_sha256": sha256_file(root / "log.json"),
            }
            write_json(root / "complete.json", receipt)
            self.assertEqual(_completed_baseline(checkpoint, "corpus"), receipt)
            checkpoint.write_bytes(b"another model")
            with self.assertRaisesRegex(ValueError, "verified best"):
                _completed_baseline(checkpoint, "corpus")


class TestWMReportIdentity(unittest.TestCase):
    def test_complete_replays_aggregate_and_changed_controller_is_rejected(self):
        """Score all three distinct replays and bind their controller and coverage."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root / "inputs/probe.json", {"fixture": True})
            fit = root / "fits/r0"
            fit.mkdir(parents=True)
            np.save(fit / "theta_last.npy", np.zeros(326, dtype=np.float32))
            theta_sha = sha256_file(fit / "theta_last.npy")
            recording = {"configs": "config", "shards": []}
            write_json(
                fit / "complete.json",
                {
                    "artifact_sha256": {"theta_last.npy": theta_sha},
                    "data_sha256": recording,
                    "input_sha256": {"ideal": "ideal"},
                    "model_sha256": "model",
                    "optimizer_updates": 800,
                    "training_seconds": 1,
                    "total_training_loop_seconds": 2,
                },
            )
            common = {
                "theta_sha256": theta_sha,
                "data_sha256": recording,
                "ideal_sha256": "ideal",
                "probe_sha256": sha256_file(root / "inputs/probe.json"),
                "reference_grid_dt": 0.02,
                "reference_stride": 10,
                "open_selection_control_steps": 100,
                "actual_timing": {"physics_dt": 0.002, "control_dt": 0.02, "control_stride": 10, "solver_substeps": 1},
                "runtime_inputs_sha256": dict.fromkeys(("controller", "usd", "mjcf", "motions"), "a" * 64),
                "validation_target_coverage": {
                    name: {"reference_control_steps": steps, "target_failed": False}
                    for name, steps in HELDOUT_CONTROL_STEPS.items()
                },
            }
            groups = {
                "all_steps": {"joint_pos_deg": 0.0},
                "full_coverage_eligible": True,
                "reference_control_steps": 48459,
                "compared_control_steps": 48459,
                "failed_validation_clips": 0,
                "validation_clip_steps": {
                    name: {
                        "reference_control_steps": steps,
                        "predicted_control_steps": steps,
                        "compared_control_steps": steps,
                        "failed": False,
                    }
                    for name, steps in HELDOUT_CONTROL_STEPS.items()
                },
            }
            for rotation in range(3):
                directory = root / f"evaluations/r0/rotation{rotation}"
                value = {
                    **common,
                    "mode": "closed",
                    "rotation": rotation,
                    "groups": group_names(rotation),
                    **dict.fromkeys(group_names(rotation), groups),
                }
                write_json(directory / "dyn_closed.json", value)
                write_json(
                    directory / "closed.complete.json",
                    {
                        "status": "complete",
                        "theta_sha256": theta_sha,
                        "data_sha256": recording,
                        "result_sha256": sha256_file(directory / "dyn_closed.json"),
                    },
                )
            directory = root / "evaluations/r0/rotation0"
            truth = np.zeros((188, 256, 71), dtype=np.float32)
            truth[..., 6] = 1
            np.savez_compressed(
                directory / "open_loop.npz",
                truth=truth,
                pred=np.tile(truth, (3, 1, 1)),
                names=np.asarray(group_names(0)),
            )
            write_json(
                directory / "dyn_open.json",
                {
                    **common,
                    "mode": "open",
                    "rotation": 0,
                    "groups": group_names(0),
                    "windows": 188,
                    "open_window_control_steps": 256,
                    **{name: {"score_steps": {"joint_pos_deg": 0.0}} for name in group_names(0)},
                },
            )
            write_json(
                directory / "open.complete.json",
                {
                    "status": "complete",
                    "theta_sha256": theta_sha,
                    "data_sha256": recording,
                    "result_sha256": sha256_file(directory / "dyn_open.json"),
                    "raw_npz_sha256": sha256_file(directory / "open_loop.npz"),
                },
            )
            result = summarize(root, [0])
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["robots"]["0"]["groups"]["wm"]["closed_joint_pos_deg"], 0)
            changed = root / "evaluations/r0/rotation2"
            value = json.loads((changed / "dyn_closed.json").read_text())
            value["runtime_inputs_sha256"]["controller"] = "b" * 64
            write_json(changed / "dyn_closed.json", value)
            marker = json.loads((changed / "closed.complete.json").read_text())
            marker["result_sha256"] = sha256_file(changed / "dyn_closed.json")
            write_json(changed / "closed.complete.json", marker)
            with self.assertRaisesRegex(ValueError, "controller, assets, or motions changed"):
                summarize(root, [0])

    def test_repeated_rotation_and_other_recording_are_rejected(self):
        """Reject a copied rotation or a replay from another robot before scoring."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result = {
                "theta_sha256": "theta",
                "groups": ["ideal", "wm", "truth"],
                "mode": "closed",
                "rotation": 0,
                "data_sha256": {"states": "recording"},
                "ideal_sha256": "ideal",
                "probe_sha256": "probe",
            }
            fit = {"data_sha256": {"states": "recording"}, "input_sha256": {"ideal": "ideal"}}
            write_json(directory / "dyn_closed.json", result)
            marker = {
                "status": "complete",
                "theta_sha256": "theta",
                "data_sha256": fit["data_sha256"],
                "result_sha256": sha256_file(directory / "dyn_closed.json"),
            }
            write_json(directory / "closed.complete.json", marker)
            options = {"fit": fit, "probe_sha256": "probe", "score_control_steps": 100, "window_control_steps": 256}
            with self.assertRaisesRegex(ValueError, "rotation"):
                _evaluation(directory, "closed", "theta", rotation=1, **options)
            result["data_sha256"] = {"states": "another recording"}
            write_json(directory / "dyn_closed.json", result)
            marker["result_sha256"] = sha256_file(directory / "dyn_closed.json")
            write_json(directory / "closed.complete.json", marker)
            with self.assertRaisesRegex(ValueError, "data, Ideal"):
                _evaluation(directory, "closed", "theta", rotation=0, **options)


if __name__ == "__main__":
    unittest.main()
