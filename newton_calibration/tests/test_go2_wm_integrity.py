# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Protect frozen Go2 inputs, private targets, and fit provenance on CPU."""

# Optional runtimes load only at execution boundaries.
# ruff: noqa: PLC0415

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.go2_wm_calibration.data import Trajectories, canonical_sha256, sha256_file
from examples.go2_wm_calibration.fit import FrozenSplit, freeze_splits
from examples.go2_wm_calibration.params import JOINTS, Ideal, sample_valid
from examples.go2_wm_calibration.prepare import prepare
from examples.wm_calibration.config import load_profile, profile_identity
from newton_calibration.tests.test_go2_wm_backend import _corpus


def _profile():
    return load_profile(Path(__file__).parents[2] / "examples/wm_calibration/configs/go2.json")


def _prepared(root, *, profile=None):
    ideal = Ideal(
        mass=np.ones(13),
        com=np.zeros((13, 3)),
        diag=np.ones((13, 3)),
        quat=np.tile([1.0, 0.0, 0.0, 0.0], (13, 1)),
        armature=np.ones(12),
        effort=np.full(12, 20.0),
        kd=np.ones(12),
        joints=list(JOINTS),
    )
    ideal_path, policy_path = root / "ideal.json", root / "policy.pt"
    ideal.save(ideal_path)
    policy_path.write_bytes(b"frozen policy fixture")
    policy_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": sha256_file(policy_path),
                "ideal_sha256": sha256_file(ideal_path),
                "source_asset_sha256": "a" * 64,
                "action_scale": 0.25,
                "raw_action_clip": 100.0,
                "kp": [50.0] * 12,
                "kd": [1.0] * 12,
                "policy_receives_theta": False,
            }
        )
    )
    destination = root / "prepared"
    with contextlib.redirect_stdout(io.StringIO()):
        prepare(
            SimpleNamespace(
                out=destination,
                ideal=ideal_path,
                policy=policy_path,
                seed=17,
                wm_shards=1,
                pilot=True,
                robot_profile=profile,
            )
        )
    return destination, ideal


class TestGo2PrivateTargetIntegrity(unittest.TestCase):
    def test_keep_target_entropy_private_and_reproducible(self):
        """Draw private targets independently and retain their private reproduction seed."""
        private_seed = 2**120 + 4294967311
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("examples.go2_wm_calibration.prepare.secrets.randbits", return_value=private_seed) as entropy,
        ):
            root, ideal = _prepared(Path(temporary))
            entropy.assert_called_once_with(128)
            protocol = json.loads((root / "protocol.json").read_text())
            self.assertNotIn("target_seed", protocol["parameter_family"])
            self.assertEqual(protocol["world_model"]["training"]["max_updates"], 30000)
            self.assertIs(protocol["world_model"]["training"]["fixed_steps"], True)
            self.assertNotIn("baseline", protocol["world_model"])
            self.assertNotIn("continuation", protocol["world_model"])
            for path in root.rglob("*.json"):
                if "private" not in path.relative_to(root).parts:
                    self.assertNotIn(str(private_seed), path.read_text())
            with np.load(root / "private/target_configs.npz", allow_pickle=False) as archive:
                seed = int(archive["sampler_seed"])
                target = archive["theta"].copy()
            self.assertGreater(seed.bit_length(), 64)
            np.testing.assert_array_equal(target, sample_valid(ideal, 1, seed).astype(np.float32))
            self.assertFalse(np.array_equal(target, sample_valid(ideal, 1, 18).astype(np.float32)))

    def test_publish_only_effective_canonical_identification_settings(self):
        """Freeze a requested 200-update protocol without stale 800-update aliases."""
        profile = _profile()
        profile["identification"]["steps"] = 200
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = _prepared(Path(temporary), profile=profile)
            protocol = json.loads((root / "protocol.json").read_text())
            settings = protocol["identification"]
            self.assertEqual(settings["steps"], 200)
            self.assertEqual(settings["batch_size"], 512)
            self.assertEqual(settings["learning_rate"], 0.01)
            for name in ("updates", "batch", "lr"):
                self.assertNotIn(name, settings)


class TestGo2FrozenSplitIntegrity(unittest.TestCase):
    def test_reject_rehashed_imported_substitute_heldout_set(self):
        """Reject a self-consistent split that excludes identification commands instead."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observed = _corpus(root / "corpus")
            manifest_path = root / "corpus/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            expected = [f"heldout_{i}" for i in range(4)]
            manifest["protocol"] = {
                "experiment": {
                    "identification": {"heldout_command_ids": expected},
                    "evaluation": {"heldout_trajectory_ids": expected},
                }
            }
            manifest["protocol_sha256"] = canonical_sha256(manifest["protocol"])
            manifest_path.write_text(json.dumps(manifest))
            observed = Trajectories(root / "corpus", robot_ids=["0"], verify_files=True)
            substitutes = [f"id_{i:02d}" for i in range(4)]
            with patch("examples.go2_wm_calibration.fit.heldout_commands", return_value=substitutes):
                freeze_splits(observed, root / "malicious.json", heldout_command_ids=substitutes)
            with self.assertRaisesRegex(ValueError, "frozen corpus protocol"):
                FrozenSplit(observed, root / "malicious.json", 32)


@unittest.skipUnless(importlib.util.find_spec("torch"), "checkpoint and collector checks require optional torch")
class TestGo2ArtifactIntegrity(unittest.TestCase):
    def test_train_uses_one_continuous_stage(self):
        """Invoke training once with the full selected profile and publish its checkpoint."""
        from examples.go2_wm_calibration.workflow import _train

        profile = _profile()
        receipt = {"status": "complete", "optimizer_updates": 30000}
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("examples.go2_wm_calibration.training.train", return_value=receipt) as train,
            patch("examples.go2_wm_calibration.workflow._copy_identical") as publish,
        ):
            root = Path(temporary)
            args = SimpleNamespace(workspace=root, policy=None, model=None, assets=None, device="cpu")
            self.assertEqual(_train(args, profile), {"training": receipt})
            train.assert_called_once_with(
                data=root / "inputs/wm_data",
                out=root / "weights/training",
                profile=profile,
                device="cpu",
            )
            self.assertIs(train.call_args.kwargs["profile"], profile)
            self.assertNotIn("init_checkpoint", train.call_args.kwargs)
            publish.assert_called_once_with(root / "weights/training/best.pt", root / "weights/world_model.pt")

    def test_reuse_checks_run_hash_fixed_budget_and_checkpoint_binding(self):
        """Reject edited training records, incomplete updates, and changed checkpoints."""
        from examples.go2_wm_calibration.workflow import _train

        profile = _profile()
        settings = profile["world_model"]["training"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "inputs/wm_data/manifest.json"
            corpus.parent.mkdir(parents=True)
            corpus.write_text("frozen corpus fixture")
            directory = root / "weights/training"
            directory.mkdir(parents=True)
            checkpoint = directory / "best.pt"
            checkpoint.write_bytes(b"selected trained model")
            run_path = directory / "run.json"
            run_path.write_text(json.dumps({"settings": settings}))
            receipt = {
                "status": "complete",
                "best_sha256": sha256_file(checkpoint),
                "run_sha256": sha256_file(run_path),
                "data_corpus_sha256": sha256_file(corpus),
                "fixed_steps": True,
                "early_stopping": False,
                **dict.fromkeys(
                    ("requested_updates", "completed_updates", "optimizer_updates"), settings["max_updates"]
                ),
            }
            completion_path = directory / "complete.json"
            completion_path.write_text(json.dumps(receipt))
            args = SimpleNamespace(workspace=root, policy=None, model=None, assets=None, device="cpu")
            with (
                patch("examples.go2_wm_calibration.training.train") as train,
                patch("examples.go2_wm_calibration.wm.load_world_model", return_value=SimpleNamespace(floor_scale=0.1)),
            ):
                self.assertEqual(_train(args, profile), {"training": receipt})
                train.assert_not_called()
                original = run_path.read_bytes()
                run_path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "run.*binding"):
                    _train(args, profile)
                run_path.write_bytes(original)
                for name in ("requested_updates", "completed_updates", "optimizer_updates"):
                    incomplete = {**receipt, name: settings["max_updates"] - 1}
                    completion_path.write_text(json.dumps(incomplete))
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, "fixed update count"):
                        _train(args, profile)
                completion_path.write_text(json.dumps(receipt))
                checkpoint.write_bytes(b"different selected model")
                with self.assertRaisesRegex(ValueError, "completion/checkpoint binding"):
                    _train(args, profile)

    def test_standalone_evaluation_uses_prepared_profile_data_identity(self):
        """Accept a completed profiled fit without a separate robot_profile argument."""
        from examples.go2_wm_calibration.evaluation import run_evaluation

        profile = _profile()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, ideal = _prepared(root, profile=profile)
            observed = _corpus(root / "corpus")
            manifest_path = root / "corpus/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for row in manifest["episodes"]:
                row["seed"] = 0
            manifest_path.write_text(json.dumps(manifest))
            observed = Trajectories(root / "corpus", robot_ids=["0"], verify_files=True)
            fit = root / "fit"
            fit.mkdir()
            np.save(fit / "theta_last.npy", ideal.theta().astype(np.float32), allow_pickle=False)
            receipt = {
                "status": "complete",
                "method": "wm",
                "world_model_frozen": True,
                "world_model_retrained": False,
                "main_evaluation_theta": "theta_last.npy",
                "optimizer_updates": profile["identification"]["steps"],
                "training": profile["identification"],
                "robot_config": profile_identity(profile),
                "data_sha256": {
                    "robot_id": "0",
                    "corpus_sha256": observed.corpus_sha256,
                    "table_sha256": observed.table_sha256,
                    "protocol_sha256": observed.protocol_sha256,
                    "episode_ids": [row["episode_id"] for row in observed.episodes],
                },
                "input_sha256": {"ideal": sha256_file(prepared / "artifacts/ideal.json")},
                "model_sha256": "e" * 64,
                "timing": profile["timing"],
                "artifact_sha256": {"theta_last.npy": sha256_file(fit / "theta_last.npy")},
            }
            (fit / "complete.json").write_text(json.dumps(receipt))
            with patch(
                "examples.go2_wm_calibration.evaluation.evaluate",
                return_value={
                    "complete": False,
                    "formal": False,
                    "timings_s": {},
                },
            ) as evaluate:
                report = run_evaluation(
                    protocol=prepared / "protocol.json",
                    corpus=root / "corpus",
                    ideal=prepared / "artifacts/ideal.json",
                    private_configs=prepared / "private/target_configs.npz",
                    fits={"0": fit},
                    out=root / "evaluation",
                    policy=prepared / "artifacts/policy.pt",
                    mode="open",
                )
            self.assertFalse(report["complete"])
            evaluate.assert_called_once()

    def test_reject_checkpoint_before_network_construction(self):
        """Reject missing, contradictory, foreign, and historical checkpoint timing early."""
        import torch

        from examples.go2_wm_calibration.wm import load_world_model

        cases = [
            {"morphology": "go2", "model_config": {}},
            {"morphology": "g1", "model_config": {"physics_dt": 0.002, "control_dt": 0.02}},
            {"morphology": "go2", "model_config": {"physics_dt": 0.005, "control_dt": 0.02}},
            {"morphology": "go2", "model_config": {"physics_dt": 0.002, "control_dt": 0.02}, "physics_dt_s": 0.005},
            {"morphology": "go2", "model_config": {"physics_dt": 0.002, "physics_dt_s": 0.005, "control_dt": 0.02}},
        ]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("examples.go2_wm_calibration.wm.ParamWorldModel") as constructor,
        ):
            path = Path(temporary) / "model.pt"
            for checkpoint in cases:
                with self.subTest(checkpoint=checkpoint):
                    torch.save(checkpoint, path)
                    with self.assertRaises(ValueError):
                        load_world_model(path)
            constructor.assert_not_called()

    def test_reject_modified_prepared_artifacts_before_simulation(self):
        """Verify command, plan, config, and index bytes against frozen bindings."""
        from examples.go2_wm_calibration.collection import verify_prepared_inputs

        with tempfile.TemporaryDirectory() as temporary:
            root, _ = _prepared(Path(temporary))
            arguments = (
                root / "protocol.json",
                root / "plans/targets.json",
                root / "private/target_configs.npz",
                root / "artifacts/policy.pt",
            )
            kwargs = {"kind": "target", "physics_dt": 0.002, "control_dt": 0.02}
            verify_prepared_inputs(*arguments, **kwargs)
            robot_arguments = (arguments[0], root / "plans/target_r0.json", *arguments[2:])
            self.assertEqual(len(verify_prepared_inputs(*robot_arguments, **kwargs)[1]), 40)
            wm_arguments = (
                arguments[0],
                root / "plans/wm_shard_0.json",
                root / "configs/wm_configs.npz",
                arguments[3],
            )
            self.assertEqual(len(verify_prepared_inputs(*wm_arguments, **{**kwargs, "kind": "wm"})[1]), 6)
            for path in (
                root / "commands/id_00.npy",
                root / "plans/targets.json",
                root / "private/target_configs.npz",
                root / "commands/index.json",
            ):
                with self.subTest(path=path.name):
                    original = path.read_bytes()
                    path.write_bytes(original + b"corruption")
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        verify_prepared_inputs(*arguments, **kwargs)
                    path.write_bytes(original)

    def test_reject_command_change_after_loading_before_first_step(self):
        """Check command snapshots again before the collector initializes a rollout."""
        from examples.go2_wm_calibration.collection import collect_plan, load_plan

        with tempfile.TemporaryDirectory() as temporary:
            root, _ = _prepared(Path(temporary))
            plans = load_plan(root / "plans/target_r0.json")
            plans[0]["commands"][0, 0] = 0.123
            sim = SimpleNamespace(physics_dt=0.002, control_dt=0.02)
            with self.assertRaisesRegex(ValueError, "command array changed"):
                collect_plan(sim, object(), plans, None, [], root / "corpus", kind="target", protocol={})
            self.assertFalse((root / "corpus").exists())
            plans = load_plan(root / "plans/target_r0.json")
            command_path = root / "commands/id_00.npy"
            command_path.write_bytes(command_path.read_bytes() + b"changed after loading")
            with self.assertRaisesRegex(ValueError, "command changed before collection"):
                collect_plan(sim, object(), plans, None, [], root / "corpus", kind="target", protocol={})
            self.assertFalse((root / "corpus").exists())

    def test_bind_all_reference_steps_and_cli_200_update_receipt(self):
        """Complete the CLI-selected 200 updates and record every supervised fine step."""
        import torch

        from examples.go2_wm_calibration.workflow import calibration_inputs
        from examples.wm_calibration.run import parse_args
        from newton_calibration.world_model import fit_world_model_parameters

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args, profile = parse_args(
                [
                    "identify",
                    "--config",
                    _profile()["config_path"],
                    "--workspace",
                    str(root),
                    "--steps",
                    "200",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(args.steps, 200)
            prepared, _ = _prepared(root)
            observed = _corpus(root / "corpus")
            freeze_splits(observed, root / "split.json", heldout_command_ids=[f"heldout_{i}" for i in range(4)])
            checkpoint = root / "fixture.pt"
            checkpoint.write_bytes(b"frozen model fixture")
            model = torch.nn.Linear(1, 1)
            model.physics_dt, model.control_dt, model.theta_dim, model.floor_scale = 0.002, 0.02, 139, 0.1
            model.out_norm = SimpleNamespace(var=torch.ones(36))
            with patch("examples.go2_wm_calibration.wm.load_world_model", return_value=model):
                case = calibration_inputs(
                    root / "corpus",
                    prepared / "artifacts/ideal.json",
                    checkpoint,
                    root / "split.json",
                    0,
                    "cpu",
                    profile["identification"],
                    profile,
                )
            self.assertEqual(case["reference_steps"], list(range(1, 33)))
            self.assertIsNone(case["data"].theta)

            def loss(model, data, trajectories, starts, theta, device, *, window, grad=False):
                value = (theta - 0.5).square().mean()
                if grad:
                    value.backward()
                return float(value.detach())

            case["dense_loss"] = loss
            receipt = fit_world_model_parameters(case, root / "fit", device="cpu", robot_profile=profile)
            self.assertEqual(receipt["optimizer_updates"], 200)
            self.assertEqual(receipt["training"]["steps"], 200)
            self.assertTrue(receipt["all_32_steps_supervised"])
            self.assertEqual(receipt["supervised_reference_steps"], list(range(1, 33)))
            self.assertEqual(receipt["robot_config"]["profile_sha256"], profile["profile_sha256"])


class TestGo2EvaluationFitIntegrity(unittest.TestCase):
    def test_standalone_cli_forwards_saved_effective_profile(self):
        """Forward an explicitly saved effective profile to standalone evaluation."""
        from examples.go2_wm_calibration.evaluation_cli import main

        profile = _profile()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile_path = root / "effective_profile.json"
            profile_path.write_text(json.dumps(profile))
            arguments = ["--robot-profile", str(profile_path)]
            for name in ("protocol", "corpus", "ideal", "private-configs", "fits", "policy", "out"):
                arguments.extend(("--" + name, str(root / name)))
            with (
                patch(
                    "examples.go2_wm_calibration.evaluation_cli.run_evaluation",
                    return_value={
                        "complete": False,
                        "timings_s": {},
                    },
                ) as evaluate,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main(arguments)
            self.assertEqual(evaluate.call_args.kwargs["robot_profile"], profile)

    def test_verify_dynamic_updates_training_and_effective_profile(self):
        """Accept 200 actual updates and reject changed fit settings or profile identities."""
        from examples.go2_wm_calibration.evaluation import _load_fits

        profile = _profile()
        profile["identification"]["steps"] = 200
        protocol = {
            "formal": False,
            "physics_dt_s": 0.002,
            "control_dt_s": 0.02,
            "robot_profile": profile_identity(profile),
            "identification": profile["identification"],
            "evaluation": {
                "robot_ids": ["0"],
                "rotations": ["0"],
                "heldout_trajectory_ids": [f"heldout_{i}" for i in range(4)],
                "trajectory_controls": {f"heldout_{i}": 300 for i in range(4)},
                "open_window_controls": 256,
                "open_window_stride_controls": 256,
                "open_primary_controls": 100,
                "horizon_controls": [1, 100, 256],
                "failure_rule": {"min_root_height_m": 0.16, "max_tilt_deg": 75.0, "sustain_s": 0.2},
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / "theta_last.npy", np.zeros(139, np.float32), allow_pickle=False)
            receipt = {
                "status": "complete",
                "method": "wm",
                "world_model_frozen": True,
                "world_model_retrained": False,
                "main_evaluation_theta": "theta_last.npy",
                "optimizer_updates": 200,
                "training": profile["identification"],
                "robot_config": profile_identity(profile),
                "data_sha256": {
                    "robot_id": "0",
                    "corpus_sha256": "c" * 64,
                    "table_sha256": "1" * 64,
                    "protocol_sha256": "2" * 64,
                    "episode_ids": ["observed_0"],
                },
                "input_sha256": {"ideal": "d" * 64},
                "model_sha256": "e" * 64,
                "artifact_sha256": {"theta_last.npy": sha256_file(root / "theta_last.npy")},
                "timing": profile["timing"],
            }

            def load(value):
                (root / "complete.json").write_text(json.dumps(value))
                return _load_fits(
                    {"0": root},
                    ["0"],
                    protocol,
                    corpus_sha256="c" * 64,
                    ideal_sha256="d" * 64,
                    model_artifact={"sha256": "e" * 64},
                    data_identities={"0": receipt["data_sha256"]},
                )

            self.assertEqual(load(receipt)[0]["0"].shape, (139,))
            for section, name, value in (
                ("training", "learning_rate", 0.02),
                ("robot_config", "profile_sha256", "f" * 64),
                ("data_sha256", "episode_ids", ["partial_observed_0"]),
            ):
                changed = copy.deepcopy(receipt)
                changed[section][name] = value
                failure = {"robot_config": "robot_profile", "data_sha256": "observed_data_view"}.get(section, section)
                with self.subTest(section=section), self.assertRaisesRegex(ValueError, failure):
                    load(changed)
            changed = copy.deepcopy(receipt)
            changed["optimizer_updates"] = 800
            with self.assertRaisesRegex(ValueError, "updates"):
                load(changed)


if __name__ == "__main__":
    unittest.main()
