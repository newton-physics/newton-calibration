# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise profile selection, generic adapter dispatch, and command provenance."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import chdir, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from examples.g1_wm_calibration import arguments, calibration, stages, wm_training
from examples.g1_wm_calibration import run as g1_run
from examples.go2_wm_calibration import workflow
from examples.wm_calibration import config, run


@contextmanager
def _temporary_module(module):
    """Restore only the synthetic adapter entry, preserving other new imports."""
    missing = object()
    previous = sys.modules.get(module.__name__, missing)
    sys.modules[module.__name__] = module
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop(module.__name__, None)
        else:
            sys.modules[module.__name__] = previous


_REPOSITORY = Path(__file__).resolve().parents[2]
_CONFIGS = _REPOSITORY / "examples/wm_calibration/configs"


def _profile_file(root: Path, **overrides) -> Path:
    """Write a small configuration inheriting the GO2 adapter's defaults."""
    path = root / "robot.json"
    path.write_text(json.dumps({"adapter": "examples.go2_wm_calibration.workflow", **overrides}))
    return path


class TestWMRobotConfigs(unittest.TestCase):
    def test_examples_share_all_timing_training_and_evaluation_defaults(self):
        """Retain identical numerical recipes while selecting intrinsic robot dimensions."""
        g1 = config.load_profile(_CONFIGS / "g1.json")
        go2 = config.load_profile(_CONFIGS / "go2.json")
        for key in ("timing", "identification", "world_model", "evaluation", "runtime"):
            self.assertEqual(g1[key], go2[key], key)
        self.assertEqual(g1["timing"], {"physics_dt": 0.002, "control_dt": 0.02})
        self.assertEqual(g1["identification"], arguments.IDENTIFICATION)
        self.assertEqual(g1["world_model"]["baseline"], arguments.WM_BASELINE)
        self.assertEqual(g1["world_model"]["continuation"], arguments.WM_CONTINUATION)
        self.assertEqual(g1["identification"]["steps"], 800)
        self.assertEqual(
            [g1["world_model"][stage]["max_updates"] for stage in ("baseline", "continuation")], [27000, 3000]
        )
        self.assertTrue(all(g1["world_model"][stage]["fixed_steps"] for stage in ("baseline", "continuation")))
        self.assertEqual(g1["world_model"]["floor_scale"], 0.1)
        self.assertEqual(g1["evaluation"], arguments.EVALUATION)
        for profile, dimensions, channels in ((g1, (29, 71, 326), [61, 70]), (go2, (12, 37, 139), [27, 36])):
            robot = profile["robot"]
            self.assertEqual(tuple(robot[key] for key in ("joint_count", "state_dim", "parameter_dim")), dimensions)
            self.assertEqual(robot["sensor_channels"], channels)
            self.assertEqual(robot["loss_denominator"], channels[1])
            self.assertEqual(profile["dataset"]["robots"], list(range(5)))
        self.assertNotEqual(g1["paths"]["workspace"], go2["paths"]["workspace"])

    def test_json_defaults_cli_precedence_and_path_origins(self):
        """Resolve JSON paths at their source and explicit CLI paths at the caller."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configs, caller, runtime = root / "configs", root / "caller", root / "runtime"
            for directory in (configs, caller, runtime):
                directory.mkdir()
            source = _profile_file(
                configs,
                identification={"steps": 91},
                paths={"workspace": "results", "assets": "assets", "model": "model.pt"},
            )
            with chdir(caller):
                args, profile = run.parse_args(
                    ["identify", "--config", str(source), "--steps", "7", "--policy", "policy.pt"]
                )
                command = run.stage_commands(args, "identify")[0]
            self.assertEqual(args.steps, 7)
            self.assertEqual(args.batch_size, 512)
            self.assertEqual(args.workspace, configs / "results")
            self.assertEqual(args.assets, configs / "assets")
            self.assertEqual(profile["paths"]["policy"], str(caller / "policy.pt"))
            with chdir(runtime):
                forwarded, forwarded_profile = run.parse_args(command[3:])
            self.assertEqual(forwarded.policy, caller / "policy.pt")
            self.assertEqual(forwarded_profile, profile)
            self.assertEqual(profile["config_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_adapters_reject_mislabeled_robot_dimensions_and_rates(self):
        """Reject incompatible intrinsic layouts, five-millisecond data, and bad fields."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for overrides in (
                {"adapter": "../../module"},
                {"adapter": "json"},
                {"robot": {"name": "other"}},
                {"robot": {"parameter_dim": 326}},
                {"robot": {"sensor_channels": [61, 70]}},
                {"timing": {"physics_dt": 0.005}},
                {"paths": {"unknown": "value"}},
                {"identification": {"adam_betas": [0.9, 1]}},
                {"identification": {"learning_rate": float("nan")}},
                {"world_model": {"baseline": {"prefetch_workers": -1}}},
                {"unknown": True},
            ):
                with self.subTest(overrides=overrides):
                    with self.assertRaises((ValueError, ImportError)):
                        config.load_profile(_profile_file(root, **overrides))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_args(["identify", "--config", str(_CONFIGS / "go2.json"), "--physics-dt", "0.005"])

    def test_partial_profiles_inherit_fixed_training_budgets(self):
        """Apply the shared fixed budgets when JSON only selects an adapter."""
        with tempfile.TemporaryDirectory() as temporary:
            source = _profile_file(Path(temporary))
            args, profile = run.parse_args(["train-wm", "--config", str(source)])
            self.assertEqual((args.wm_baseline_updates, args.wm_continuation_updates), (27000, 3000))
            self.assertEqual(profile["identification"]["steps"], 800)
            for stage in ("baseline", "continuation"):
                self.assertIs(profile["world_model"][stage]["fixed_steps"], True)

    def test_world_model_fixed_step_flags_require_boolean_values(self):
        """Allow explicit compatibility mode and reject numeric or string flags."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for stage in ("baseline", "continuation"):
                for value in (True, False):
                    with self.subTest(stage=stage, value=value):
                        profile = config.load_profile(_profile_file(root, world_model={stage: {"fixed_steps": value}}))
                        self.assertIs(profile["world_model"][stage]["fixed_steps"], value)
                for value in (0, 1, "true", None):
                    with self.subTest(stage=stage, value=value), self.assertRaisesRegex(ValueError, "fixed_steps"):
                        config.load_profile(_profile_file(root, world_model={stage: {"fixed_steps": value}}))

    def test_world_model_prefetch_workers_are_positive(self):
        """Reject worker counts unsupported by the training prefetcher."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for stage in ("baseline", "continuation"):
                profile = config.load_profile(_profile_file(root, world_model={stage: {"prefetch_workers": 1}}))
                self.assertEqual(profile["world_model"][stage]["prefetch_workers"], 1)
                for value in (0, -1, 1.5, True):
                    with self.subTest(stage=stage, value=value), self.assertRaisesRegex(ValueError, "prefetch_workers"):
                        config.load_profile(_profile_file(root, world_model={stage: {"prefetch_workers": value}}))

    def test_world_model_improvement_threshold_is_a_fraction(self):
        """Accept zero improvement tolerance and reject fractions at or above one."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for stage in ("baseline", "continuation"):
                for value in (0, 0.99):
                    with self.subTest(stage=stage, value=value):
                        profile = config.load_profile(
                            _profile_file(root, world_model={stage: {"min_improvement": value}})
                        )
                        self.assertEqual(profile["world_model"][stage]["min_improvement"], value)
                for value in (-0.1, 1, 2, float("nan"), float("inf"), True):
                    with self.subTest(stage=stage, value=value), self.assertRaisesRegex(ValueError, "min_improvement"):
                        config.load_profile(_profile_file(root, world_model={stage: {"min_improvement": value}}))

    def test_continuation_warmup_precedes_final_update(self):
        """Require continuation warmup to end before the fixed update budget."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for value in (0, 2):
                profile = config.load_profile(
                    _profile_file(root, world_model={"continuation": {"max_updates": 3, "warmup_updates": value}})
                )
                self.assertEqual(profile["world_model"]["continuation"]["warmup_updates"], value)
            for value in (3, 4):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "warmup_updates"):
                    config.load_profile(
                        _profile_file(root, world_model={"continuation": {"max_updates": 3, "warmup_updates": value}})
                    )
            source = _profile_file(root)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_args(["train-wm", "--config", str(source), "--wm-continuation-updates", "100"])

    def test_continuation_learning_rate_ratio_includes_both_endpoints(self):
        """Allow the complete closed interval for continuation learning-rate ratios."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for value in (0, 0.1, 1):
                profile = config.load_profile(
                    _profile_file(root, world_model={"continuation": {"min_lr_ratio": value}})
                )
                self.assertEqual(profile["world_model"]["continuation"]["min_lr_ratio"], value)
            for value in (-0.1, 1.1, float("nan"), float("inf"), True):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "min_lr_ratio"):
                    config.load_profile(_profile_file(root, world_model={"continuation": {"min_lr_ratio": value}}))

    def test_stage_specific_training_settings_survive_child_forwarding(self):
        """Preserve every per-stage setting and apply explicit shared CLI overrides."""
        with tempfile.TemporaryDirectory() as temporary:
            source = _profile_file(
                Path(temporary),
                world_model={
                    "continuation": {
                        "batch": 123,
                        "patience": 6,
                        "warmup_updates": 17,
                        "prefetch_workers": 2,
                        "seed": 3,
                    },
                    "baseline": {"eval_every": 9},
                },
            )
            args, profile = run.parse_args(["train-wm", "--config", str(source)])
            command = run.stage_commands(args, "train-wm")[0]
            forwarded, forwarded_profile = run.parse_args(command[3:])
            self.assertEqual(forwarded_profile, profile)
            settings = arguments.world_model_settings(forwarded, "continuation")
            self.assertEqual(
                {key: settings[key] for key in ("batch", "patience", "warmup_updates", "prefetch_workers", "seed")},
                {"batch": 123, "patience": 6, "warmup_updates": 17, "prefetch_workers": 2, "seed": 3},
            )
            self.assertEqual(arguments.world_model_settings(forwarded, "baseline")["eval_every"], 9)
            overridden, _ = run.parse_args(
                ["train-wm", "--config", str(source), "--wm-batch-size", "31", "--seed", "5"]
            )
            for stage in ("baseline", "continuation"):
                self.assertEqual(arguments.world_model_settings(overridden, stage)["batch"], 31)
                self.assertEqual(arguments.world_model_settings(overridden, stage)["seed"], 5)

    def test_interpreter_symlink_is_preserved_for_both_examples(self):
        """Keep the virtualenv executable spelling in profiles and subprocess commands."""
        with tempfile.TemporaryDirectory() as temporary:
            interpreter = Path(temporary) / "python"
            interpreter.symlink_to(sys.executable)
            for robot in ("g1", "go2"):
                args, profile = run.parse_args(
                    ["probe", "--config", str(_CONFIGS / f"{robot}.json"), "--runtime-python", str(interpreter)]
                )
                self.assertEqual(run.stage_commands(args, "probe")[0][0], str(interpreter))
                self.assertEqual(profile["paths"]["runtime_python"], str(interpreter))

    def test_examples_dispatch_every_stage_and_keep_retained_run_semantics(self):
        """Select each example backend without implicitly launching fresh training."""
        stages = (
            "check",
            "import-data",
            "probe",
            "configs",
            "collect-target",
            "collect-wm",
            "train-wm",
            "prepare",
            "identify",
            "evaluate",
            "report",
        )
        for robot in ("g1", "go2"):
            args, profile = run.parse_args(["run", "--config", str(_CONFIGS / f"{robot}.json")])
            self.assertEqual(run.stage_plan(args), ["check", "prepare", "identify", "evaluate", "report"])
            args.source_workspace = Path("source")
            self.assertEqual(
                run.stage_plan(args), ["check", "import-data", "prepare", "identify", "evaluate", "report"]
            )
            adapter = config.load_adapter(profile["adapter"])
            with patch.object(adapter, "commands", return_value=[["runtime", "stage"]]) as commands:
                for stage in stages:
                    self.assertEqual(run.stage_commands(args, stage), [["runtime", "stage"]])
                    commands.assert_called_with(stage, args, profile)
        args, _ = run.parse_args(["probe", "--config", str(_CONFIGS / "g1.json")])
        command = run.stage_commands(args, "probe")[0]
        self.assertEqual(command[2], "examples.g1_wm_calibration.simulation.probe")
        self.assertEqual(command[command.index("--physics-dt") + 1], "0.002")
        self.assertEqual(len(run.stage_commands(args, "collect-target")), 5)
        self.assertEqual(len(run.stage_commands(args, "evaluate")), 20)
        args, _ = run.parse_args(["probe", "--config", str(_CONFIGS / "go2.json")])
        self.assertEqual(run.stage_commands(args, "probe")[0][2], "examples.go2_wm_calibration.workflow")

    def test_new_adapter_needs_no_registry_or_floating_base_layout(self):
        """Dispatch an independent toy adapter with arbitrary fixed-base dimensions."""
        module = types.ModuleType("toy_robot_adapter")
        module.validate_profile = Mock()
        module.commands = Mock(
            side_effect=lambda stage, args, profile: [[str(args.runtime_python), "-m", "toy_robot_adapter", stage]]
        )
        module.execute = Mock()
        module.default_profile = lambda: {
            "robot": {
                "name": "arm",
                "joint_count": 3,
                "state_dim": 6,
                "parameter_dim": 8,
                "sensor_channels": [3, 6],
                "loss_denominator": 6,
            },
            "timing": {"physics_dt": 0.001, "control_dt": 0.003},
            "dataset": {"count": 2, "robots": [4, 7]},
            "evaluation": {"rotations": 1},
        }
        with tempfile.TemporaryDirectory() as temporary, _temporary_module(module):
            source = _profile_file(Path(temporary), adapter=module.__name__, paths={"workspace": "result"})
            args, profile = run.parse_args(["identify", "--config", str(source), "--robots", "7"])
            self.assertEqual(profile["robot"]["state_dim"], 6)
            self.assertEqual(args.robots, [7])
            self.assertEqual(args.rotations, 1)
            self.assertEqual(run.stage_commands(args, "identify")[0][2], module.__name__)
            run.execute_stage(args, "identify")
            module.execute.assert_called_once_with("identify", args, profile)
            module.validate_profile.assert_called()

    def test_legacy_go2_delegation_and_dry_run_have_no_side_effects(self):
        """Route the legacy entry through GO2 without creating output or children."""
        with tempfile.TemporaryDirectory() as temporary:
            output = io.StringIO()
            with patch("subprocess.Popen", side_effect=AssertionError("Unexpected child")), redirect_stdout(output):
                status = g1_run.main(
                    [
                        "run",
                        "--config",
                        str(_CONFIGS / "go2.json"),
                        "--workspace",
                        str(Path(temporary) / "result"),
                        "--dry-run",
                    ]
                )
            self.assertEqual(status, 0)
            self.assertEqual(list(Path(temporary).iterdir()), [])
            summary = json.loads(output.getvalue().splitlines()[-1])
            self.assertEqual(summary["robot"]["name"], "go2")
            self.assertEqual(summary["stages"], ["check", "prepare", "identify", "evaluate", "report"])
            self.assertNotIn("g1_wm_calibration.simulation", output.getvalue())

    def test_execution_records_source_and_effective_configuration(self):
        """Retain the selected source hash, full effective settings, and CLI overrides."""
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "result"
            with patch.object(run, "execute_stage") as execute:
                run.main(
                    ["identify", "--config", str(_CONFIGS / "go2.json"), "--workspace", str(workspace), "--steps", "3"]
                )
            execute.assert_called_once()
            profile = json.loads((workspace / "effective_profile.json").read_text())
            invocation = json.loads(next((workspace / "invocations").glob("*.json")).read_text())
            self.assertEqual(profile["identification"]["steps"], 3)
            self.assertEqual(invocation["robot_profile"], config.profile_identity(profile))
            self.assertEqual(invocation["effective_profile"], profile)
            original = config.load_profile(_CONFIGS / "go2.json")
            self.assertNotEqual(original["profile_sha256"], profile["profile_sha256"])

    def test_help_and_planning_do_not_import_optional_scientific_runtimes(self):
        """Load neither Torch nor Newton for help and example command planning."""
        environment = {**os.environ, "PYTHONPATH": str(_REPOSITORY)}
        guard = """
import builtins
import runpy
import sys
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'newton', 'warp', 'isaaclab'}:
        raise AssertionError('Unexpected runtime import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
sys.argv = ['examples.wm_calibration.run', *sys.argv[1:]]
runpy.run_module('examples.wm_calibration.run', run_name='__main__')
"""
        for options in (
            ["--help"],
            ["identify", "--config", str(_CONFIGS / "go2.json"), "--dry-run"],
            ["identify", "--config", str(_CONFIGS / "g1.json"), "--dry-run"],
        ):
            result = subprocess.run(
                [sys.executable, "-c", guard, *options],
                cwd=_REPOSITORY,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_parser_reuse_keeps_unconfigured_g1_defaults(self):
        """Keep the original G1 CLI defaults after parsing a selected adapter profile."""
        parser = arguments.create_parser()
        parser.parse_args(["identify", "--config", str(_CONFIGS / "go2.json"), "--steps", "3"])
        args = parser.parse_args(["identify"])
        self.assertEqual(arguments.identification_settings(args), copy.deepcopy(arguments.IDENTIFICATION))
        self.assertEqual(args.workspace, Path("workspace/g1-wm"))
        self.assertFalse(hasattr(args, "robot_profile"))

    def test_go2_runtime_uses_clean_environment_and_selected_python(self):
        """Launch GO2 with its selected runtime and remove the G1 task overlay."""
        overlay = _REPOSITORY / "examples/g1_wm_calibration/runtime"
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(
                os.environ, {"G1_WM_RUNTIME_OVERLAY": "1", "PYTHONPATH": os.pathsep.join((str(overlay), "other"))}
            ),
        ):
            workspace = Path(temporary) / "workspace"
            runtime = Path(temporary) / "runtime"
            runtime.mkdir()
            args, profile = run.parse_args(
                [
                    "identify",
                    "--config",
                    str(_CONFIGS / "go2.json"),
                    "--workspace",
                    str(workspace),
                    "--runtime-root",
                    str(runtime),
                ]
            )
            child = Mock()
            child.wait.return_value = 0
            with (
                patch.object(workflow.subprocess, "Popen", return_value=child) as launch,
                redirect_stdout(io.StringIO()),
            ):
                run.execute_stage(args, "identify", profile)
            command = launch.call_args.args[0]
            options = launch.call_args.kwargs
            self.assertEqual(command[0], str(args.runtime_python.absolute()))
            self.assertEqual(options["cwd"], runtime)
            self.assertNotIn("G1_WM_RUNTIME_OVERLAY", options["env"])
            self.assertNotIn(str(overlay), options["env"]["PYTHONPATH"].split(os.pathsep))
            receipt = json.loads(next((workspace / "logs").glob("*.json")).read_text())
            self.assertEqual(receipt["robot_profile"], config.profile_identity(profile))

    def test_g1_training_and_identification_receive_complete_profile(self):
        """Pass per-stage settings, floor scale, and source identity to G1 execution."""
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "g1.json"
            source.write_text(
                json.dumps(
                    {
                        "adapter": "examples.g1_wm_calibration.adapter",
                        "paths": {"workspace": "result"},
                        "world_model": {"floor_scale": 0.2, "continuation": {"prefetch_workers": 2, "patience": 7}},
                    }
                )
            )
            args, profile = run.parse_args(["train-wm", "--config", str(source), "--robots", "0"])
            with (
                patch.object(wm_training, "train_world_model", return_value={}) as train,
                patch.object(stages, "_copy_identical"),
            ):
                stages.train_wm(args)
            self.assertEqual(train.call_count, 2)
            continuation = train.call_args.kwargs
            self.assertEqual(continuation["settings"], profile["world_model"]["continuation"])
            self.assertEqual(continuation["floor_scale"], 0.2)
            self.assertEqual(continuation["robot_profile"], profile)
            with patch.object(calibration, "identify", return_value={}) as fit:
                stages.identify(args)
            self.assertEqual(fit.call_args.kwargs["robot_profile"], profile)
            self.assertEqual(fit.call_args.kwargs["settings"], profile["identification"])


if __name__ == "__main__":
    unittest.main()
