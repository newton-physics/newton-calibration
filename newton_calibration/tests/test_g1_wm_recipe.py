# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check portable G1 recipe boundaries without Torch or a simulation runtime."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.g1_wm_calibration import arguments, data, run
from examples.g1_wm_calibration.artifacts import read_json, sha256_file, write_json
from examples.g1_wm_calibration.simulation import collect, evaluate
from examples.g1_wm_calibration.simulation import session as simulation_session


def _write_dataset(root: Path, *, trajectories: int = 1, length: int = 41) -> Path:
    """Create receipt-bound native-rate trajectories with known row coordinates."""
    root.mkdir()
    np.savez(root / "configs.npz", theta=np.zeros((1, 326)), split=np.array(["real"]))
    states = np.zeros((trajectories * length, 71), dtype=np.float32)
    states[:, 0] = np.arange(len(states))
    states[:, 6] = 1
    actions = np.zeros((len(states), 29), dtype=np.float32)
    index = np.empty((trajectories, 6), dtype=np.int64)
    for clip in range(trajectories):
        first = clip * length
        actions[first : first + length - 1] = np.repeat(np.arange((length - 1) // 10, dtype=np.float32), 10)[:, None]
        index[clip] = (0, clip, first, length, 0, 0)
    np.save(root / "states.npy", states)
    np.save(root / "actions.npy", actions)
    np.save(root / "index.npy", index)
    _refresh_receipt(root)
    return root


def _refresh_receipt(root: Path, **overrides) -> None:
    """Bind the current fixture bytes to a complete producer record."""
    receipt = {
        "kind": "g1_wm_dense500_collection",
        "schema_version": 1,
        "status": "complete",
        "timing": data.DenseTiming().to_dict(),
        "file_sha256": {
            name: sha256_file(root / name) for name in ("states.npy", "actions.npy", "index.npy", "configs.npz")
        },
    }
    receipt.update(overrides)
    write_json(root / "complete.json", receipt)


class TestG1WMRecipe(unittest.TestCase):
    def test_observed_view_never_reads_target_parameter_values(self):
        """Read identification windows without opening the theta member of configs."""
        original_load = np.load

        class ObservedConfigurations:
            def __init__(self, archive):
                self.archive = archive

            def __enter__(self):
                self.archive.__enter__()
                return self

            def __exit__(self, *args):
                return self.archive.__exit__(*args)

            def __getitem__(self, key):
                if key == "theta":
                    raise AssertionError("Identification attempted to read private target parameters")
                return self.archive[key]

        def load(path, *args, **kwargs):
            result = original_load(path, *args, **kwargs)
            return ObservedConfigurations(result) if Path(path).suffix == ".npz" else result

        with tempfile.TemporaryDirectory() as temporary:
            root = _write_dataset(Path(temporary) / "data")
            with patch.object(data.np, "load", side_effect=load):
                observed = data.DenseTrajectories(root, load_theta=False)
                self.assertIsNone(observed.theta)
                batch = observed.load_batch(np.array([0]), np.array([0]), W=32)
                self.assertEqual(batch.references.shape, (1, 32, 71))

    def test_cli_defaults_and_fixed_native_rate(self):
        """Retain current optimization settings and reject incompatible observation rates."""
        parser = arguments.create_parser()
        args = parser.parse_args(["identify"])
        arguments.validate_args(args, parser)
        self.assertEqual((args.steps, args.batch_size, args.window), (800, 512, 32))
        self.assertEqual((args.learning_rate, args.adam_betas, args.adam_epsilon), (0.01, [0.9, 0.999], 1e-8))
        self.assertEqual((args.seed, args.eval_every), (0, 25))
        self.assertEqual((args.wm_baseline_updates, args.wm_continuation_updates), (27000, 3000))
        for stage in ("baseline", "continuation"):
            self.assertIs(arguments.world_model_settings(args, stage)["fixed_steps"], True)
        self.assertEqual((args.window_control_steps, args.score_control_steps, args.rotations), (256, 100, 3))
        for options in (
            ["--physics-dt", "0.005"],
            ["--control-dt", "0.01"],
            ["--steps", "0"],
            ["--score-control-steps", "257"],
            ["--robots", "0", "0"],
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments.validate_args(parser.parse_args(["identify", *options]), parser)

    def test_runtime_interpreter_symlink_and_relative_paths_survive_cwd_change(self):
        """Preserve virtualenv Python while rebasing internal paths before changing cwd."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project, runtime = root / "project", root / "runtime"
            project.mkdir()
            runtime.mkdir()
            interpreter = project / ".venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            try:
                interpreter.symlink_to(sys.executable)
            except OSError:
                self.skipTest("The filesystem does not permit interpreter symlinks")
            with chdir(project):
                args = arguments.create_parser().parse_args(
                    [
                        "prepare",
                        "--workspace",
                        "result",
                        "--runtime-python",
                        ".venv/bin/python",
                        "--runtime-root",
                        "../runtime",
                        "--assets",
                        "assets",
                        "--policy",
                        "policy.pt",
                        "--model",
                        "model.pt",
                        "--source-workspace",
                        "source",
                        "--source-model",
                        "source.pt",
                        "--source-manifests",
                        "plans",
                    ]
                )
                command = run.stage_commands(args, "prepare")[0]
                expected = {
                    name: value.expanduser().resolve()
                    for name, value in vars(args).items()
                    if isinstance(value, Path) and name != "runtime_python"
                }
                physical = run.stage_commands(args, "probe")[0]
            self.assertEqual(command[0], str(interpreter))
            self.assertNotEqual(command[0], str(interpreter.resolve()))
            self.assertEqual(physical[0], str(interpreter))
            with chdir(runtime):
                forwarded = arguments.create_parser().parse_args(command[3:])
            self.assertEqual(forwarded.runtime_python, interpreter)
            for name, path in expected.items():
                with self.subTest(option=name):
                    self.assertEqual(getattr(forwarded, name), path)

    def test_dry_run_does_not_create_outputs_or_launch_children(self):
        """Render the complete command plan without writing files or starting processes."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = io.StringIO()
            with (
                patch.object(run.subprocess, "Popen", side_effect=AssertionError("Unexpected child process")),
                redirect_stdout(output),
            ):
                status = run.main(
                    [
                        "run",
                        "--workspace",
                        str(root / "result"),
                        "--runtime-root",
                        str(root / "runtime"),
                        "--source-workspace",
                        str(root / "source"),
                        "--robots",
                        "0",
                        "--dry-run",
                    ]
                )
            self.assertEqual(status, 0)
            self.assertEqual(list(root.iterdir()), [])
            summary = json.loads(output.getvalue().splitlines()[-1])
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["stages"], ["check", "import-data", "prepare", "identify", "evaluate", "report"])

    def test_dense_loader_retains_endpoint_and_rejects_invalid_evidence(self):
        """Include the final 2 ms endpoint and reject corrupted or temporally invalid data."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            valid = _write_dataset(root / "valid")
            source = data.DenseTrajectories(valid)
            batch = source.load_batch(np.array([0]), np.array([8]), 32)
            np.testing.assert_array_equal(batch.state0[:, 0], [8])
            np.testing.assert_array_equal(batch.references[0, :, 0], np.arange(9, 41))
            np.testing.assert_array_equal(batch.fine_actions[0, :, 0], np.arange(8, 40) // 10)
            np.testing.assert_array_equal(batch.observation_start_phase, [8])
            self.assertEqual(batch.reference_steps, tuple(range(1, 33)))
            with self.assertRaises(IndexError):
                source.load_batch(np.array([0]), np.array([9]), 32)
            for problem in (
                "state_nan",
                "action_nan",
                "unheld_action",
                "terminal_action",
                "timing",
                "missing_timing",
                "bytes",
            ):
                with self.subTest(problem=problem):
                    broken = _write_dataset(root / problem)
                    if problem in ("state_nan", "action_nan", "unheld_action", "terminal_action", "bytes"):
                        name = "states.npy" if problem in ("state_nan", "bytes") else "actions.npy"
                        values = np.load(broken / name)
                        row = -1 if problem == "terminal_action" else 1
                        values[row, 0] = np.nan if problem.endswith("nan") else 9
                        np.save(broken / name, values)
                        if problem != "bytes":
                            _refresh_receipt(broken)
                    elif problem == "timing":
                        wrong = data.DenseTiming().to_dict()
                        wrong["recording_dt"] = 0.02
                        _refresh_receipt(broken, timing=wrong)
                    else:
                        _refresh_receipt(broken, timing={})
                    with self.assertRaises(ValueError):
                        data.DenseTrajectories(broken)

    def test_manifest_import_preserves_extra_inclusive_100_step_footprint(self):
        """Retain imported windows and the additional reserved development endpoint."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = data.DenseTrajectories(_write_dataset(root / "source", trajectories=36, length=1601))
            windows = [[trajectory, start] for trajectory in range(36) for start in range(0, 1600, 200)]
            old_dev = {
                "version": 1,
                "window": 32,
                "windows": windows,
                "windows_physics": [
                    {
                        "role": "development",
                        "p6_trajectory_row": 0,
                        "start_row": 0,
                        "horizon_control_steps": 10,
                    }
                ],
            }
            old_fit = {
                "version": 1,
                "window": 32,
                "start_intervals": [[0, 101, 168]],
                "reserved_development_footprints": [[trajectory, start, start + 32] for trajectory, start in windows],
            }
            write_json(root / "old_dev.json", old_dev)
            write_json(root / "old_fit.json", old_fit)
            data.prepare_manifests(
                source, root / "plans", development_manifest=root / "old_dev.json", fit_manifest=root / "old_fit.json"
            )
            development = read_json(root / "plans/development.json")
            fitting = read_json(root / "plans/fit.json")
            self.assertEqual(development["windows"], windows)
            self.assertEqual(fitting["start_intervals"], old_fit["start_intervals"])
            self.assertIn([0, 0, 100], fitting["reserved_development_footprints"])
            candidates = data.FitCandidates(source, 32, fitting, np.asarray(windows))
            np.testing.assert_array_equal(candidates.map_starts(np.array([0, 0]), np.array([0, 66])), [101, 167])
            touching = copy.deepcopy(fitting)
            touching["start_intervals"] = [[0, 100, 101]]
            with self.assertRaisesRegex(ValueError, "inclusive"):
                data.FitCandidates(source, 32, touching, np.asarray(windows))

    def test_fine_collection_preserves_chunk_boundaries_and_terminal_rows(self):
        """Keep every state and held action across bounded transpose chunks and early ends."""
        steps, environments = 69, 3
        states = np.arange((steps * 10 + 1) * environments * 71, dtype=np.float32).reshape(-1, environments, 71)
        actions = np.arange(steps * environments * 29, dtype=np.float32).reshape(steps, environments, 29)
        lengths = np.array([1, 35, steps])
        record = {
            "states": states,
            "actions": actions,
            "length": lengths,
            "failed": np.array([True, False, False]),
            "clip": np.array([0, 1, 2]),
            "substeps": 10,
            "seconds": 1.0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collect.write_shard_fine(root, record, np.array([5, 6, 7]), 2)
            flat_states, flat_actions, index = (
                np.load(root / f"{name}.npy") for name in ("states", "actions", "index")
            )
            np.testing.assert_array_equal(index, [[5, 0, 0, 11, 1, 2], [6, 1, 11, 351, 0, 2], [7, 2, 362, 691, 0, 2]])
            for environment, length in enumerate(lengths):
                first, count = index[environment, 2:4]
                np.testing.assert_array_equal(
                    flat_states[first : first + count], states[: 10 * length + 1, environment]
                )
                np.testing.assert_array_equal(
                    flat_actions[first : first + count - 1], np.repeat(actions[:length, environment], 10, axis=0)
                )
                np.testing.assert_array_equal(flat_actions[first + count - 1], np.zeros(29))
            args = SimpleNamespace(
                out=root, splits=["train", "test"], offset=None, offsets=["0", "1", "2", "3"], target_usd=None
            )
            self.assertEqual(
                [path.name for path, _offset in collect.collection_shards(args)], [f"train_o{i}" for i in range(4)]
            )

    def test_closed_loop_scores_pre_action_states_and_requires_full_positive_overlap(self):
        """Score aligned pre-action states and mark truncation or failure ineligible."""
        truth = np.zeros((4, 71), dtype=np.float32)
        truth[:, 6] = 1
        truth[:, 0] = np.arange(4)
        reference = {0: (truth, np.zeros((4, 29), dtype=np.float32))}
        record = {"states": truth[:-1, None].copy(), "length": np.array([3]), "failed": np.array([False])}
        full = evaluate.closed_group_metrics(record, reference, [0], ["clip"], 0)
        self.assertEqual(full["all_steps"]["root_pos_m"], 0)
        self.assertTrue(full["full_coverage_eligible"])
        record["states"][:, 0, 0] += 1
        shifted = evaluate.closed_group_metrics(record, reference, [0], ["clip"], 0)
        self.assertEqual(shifted["all_steps"]["root_pos_m"], 1)
        record["length"][0] = 2
        short = evaluate.closed_group_metrics(record, reference, [0], ["clip"], 0)
        self.assertEqual(short["compared_control_steps"], 2)
        self.assertFalse(short["full_coverage_eligible"])
        record["length"][0], record["failed"][0] = 3, True
        self.assertFalse(evaluate.closed_group_metrics(record, reference, [0], ["clip"], 0)["full_coverage_eligible"])
        record["length"][0] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            evaluate.closed_group_metrics(record, reference, [0], ["clip"], 0)

    def test_physical_evaluation_requires_all_heldout_targets_and_fixed_group_rotations(self):
        """Reject incomplete target coverage and retain predetermined P7 group ordering."""
        coverage = {
            name: {"reference_control_steps": steps, "target_failed": False}
            for name, steps in evaluate.HELDOUT_CONTROL_STEPS.items()
        }
        evaluate.require_target_coverage(coverage)
        for problem in ("missing", "zero", "failed"):
            bad = copy.deepcopy(coverage)
            name = next(iter(bad))
            if problem == "missing":
                del bad[name]
            else:
                bad[name]["reference_control_steps" if problem == "zero" else "target_failed"] = (
                    0 if problem == "zero" else True
                )
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                evaluate.require_target_coverage(bad)
        self.assertEqual(
            [evaluate.group_names(rotation) for rotation in range(3)],
            [["ideal", "wm", "truth"], ["wm", "truth", "ideal"], ["truth", "ideal", "wm"]],
        )
        reference = {0: (np.zeros((514, 71)), np.zeros((514, 29)))}
        self.assertEqual(evaluate.open_windows(reference, [0], 256), [(0, 0), (0, 256)])
        with self.assertRaises(ValueError):
            evaluate.open_windows({0: (np.zeros((256, 71)), None)}, [0], 256)
        native = SimpleNamespace(
            command_manager=SimpleNamespace(
                get_term=lambda _name: SimpleNamespace(motion=SimpleNamespace(names=["a", "b"]))
            )
        )
        simulation_session.require_motion_order(native, ["a", "b"])
        with self.assertRaises(ValueError):
            simulation_session.require_motion_order(native, ["b", "a"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            asset, motions = root / "asset", root / "motions"
            asset.mkdir()
            motions.mkdir()
            paths = SimpleNamespace(
                checkpoint=root / "policy.pt", usd=asset / "g1.usda", mjcf=root / "g1.xml", motions=motions
            )
            for path in (paths.checkpoint, paths.usd, paths.mjcf, motions / "clip.csv", asset / "physics.usda"):
                path.write_bytes(b"initial content\n")
            before, manifest = simulation_session.runtime_input_manifest(paths)
            self.assertEqual(set(before), {"controller", "usd", "mjcf", "motions", "asset_tree"})
            self.assertEqual(set(manifest["motions"]), {"clip.csv"})
            (motions / "clip.csv").write_bytes(b"changed motion\n")
            changed_motion, _manifest = simulation_session.runtime_input_manifest(paths)
            self.assertNotEqual(before["motions"], changed_motion["motions"])
            self.assertEqual(before["asset_tree"], changed_motion["asset_tree"])
            (asset / "physics.usda").write_bytes(b"changed physics\n")
            changed_asset, _manifest = simulation_session.runtime_input_manifest(paths)
            self.assertNotEqual(before["asset_tree"], changed_asset["asset_tree"])
            self.assertEqual(before["usd"], changed_asset["usd"])
            theta = root / "theta_last.npy"
            np.save(theta, np.zeros(326))
            fit_args = SimpleNamespace(theta=theta)
            self.assertIsNone(evaluate._fit_provenance(fit_args, {"source": "target"}))
            write_json(
                root / "complete.json",
                {
                    "status": "complete",
                    "artifact_sha256": {theta.name: sha256_file(theta)},
                    "data_sha256": {"source": "target"},
                    "model_sha256": "frozen model",
                },
            )
            self.assertEqual(evaluate._fit_provenance(fit_args, {"source": "target"})["model_sha256"], "frozen model")
            np.save(theta, np.ones(326))
            with self.assertRaises(ValueError):
                evaluate._fit_provenance(fit_args, {"source": "target"})


if __name__ == "__main__":
    unittest.main()
