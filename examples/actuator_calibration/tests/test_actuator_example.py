# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the actuator example: configuration, data alignment, batching and objective scaling.

These tests do not import Newton or Warp and do not simulate.
"""

import copy
import importlib.util
import json
import math
import types
import unittest
from pathlib import Path

import numpy as np

from examples.actuator_calibration import config as actuator_config
from examples.actuator_calibration.asset import _GroupedWorlds, _RecordingGroup, _Worlds, recording_key
from examples.actuator_calibration.config import (
    build_case,
    joint_values,
    load_config,
    make_search,
    make_template,
    make_validator,
    parse_config,
    precision_tolerance,
)
from examples.actuator_calibration.data import experiment
from examples.actuator_calibration.run import DEFAULT_CONFIG
from newton_calibration import Evaluator, Evidence, Trace
from newton_calibration._src.data import Episode
from newton_calibration.tests.unittest_utils import TempPathTestCase

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_PXR = importlib.util.find_spec("pxr") is not None
HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None


def _dataset(**fields):
    """A valid DatasetConfig with ``fields`` replaced."""
    from examples.actuator_calibration.schema import DatasetConfig  # noqa: PLC0415 (optional actuator extra)

    defaults = {"provider": "huggingface", "repo_id": "org/data", "revision": "0" * 40, "dt": 0.02}
    return DatasetConfig(**{**defaults, "train": [], "validation": [], **fields})


class _EchoPopulation:
    """Records assignments; each world returns its stiffness as a constant trace."""

    size = 4

    def __init__(self):
        self.assigned = []

    def assign(self, parameter_values):
        self.assigned.append([dict(v) for v in parameter_values])
        return [dict(v) for v in parameter_values]

    def run(self, times, *, deadline, inputs=None, record_positions=True):
        self.record_positions = record_positions
        return [Trace(np.asarray(times), np.full((len(times), 1), v["j.stiffness"])) for v in self.assigned[-1]]


class _RecordingPopulation(_EchoPopulation):
    """World w returns 10 * stiffness + its recording's command over that recording's times."""

    def __init__(self, size):
        super().__init__()
        self.size, self.passes = size, 0

    def run_recordings(self, recordings, world_recording, *, deadline, record_positions=True):
        self.passes += 1
        self.record_positions = record_positions
        traces = []
        for values, index in zip(self.assigned[-1], world_recording, strict=True):
            times, inputs = recordings[index]
            level = 10 * values["j.stiffness"] + float(inputs["command_q"][0, 0])
            traces.append(Trace(np.asarray(times), np.full((len(times), 1), level)))
        return traces


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed")
class TestActuatorConfiguration(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        self.so101 = load_config(DEFAULT_CONFIG)

    def test_so101_case_has_independent_parameters_per_joint(self):
        """Give every SO-101 joint its own five actuator parameters."""
        case = build_case(self.so101)
        self.assertEqual(case.joints, ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"))
        self.assertEqual(len(case.parameters.names), 30)
        self.assertIn("Elbow.stiffness", case.parameters.names)
        definitions = {d.name: d for d in case.parameters.definitions}
        self.assertEqual(definitions["Elbow.stiffness"].transform, "log")
        self.assertEqual(definitions["Elbow.dry_friction"].transform, "linear")
        self.assertEqual(case.fixed_parameters["Jaw.effort_limit"], 3.35)
        self.assertEqual(make_validator(case).channel_names, case.joints)
        self.assertEqual(case.fixed_parameters["Jaw.velocity_limit"], 30.0)
        self.assertEqual(case.fixed_parameters["Jaw.delay_steps"], 0.0)
        self.assertEqual(case.buffer_steps, 10)
        values = joint_values(case.parameters.as_dict(case.parameters.baseline), case.joints)
        self.assertEqual(
            values["Pitch"],
            {"stiffness": 40.0, "damping": 2.0, "dry_friction": 0.25, "viscous_friction": 0.75, "armature": 0.05},
        )

    def test_equal_bounds_become_fixed_and_delay_is_in_control_steps(self):
        """Fix parameters with equal bounds and convert delays to control steps."""
        config = copy.deepcopy(self.raw)
        group = config["joint_groups"][0]
        group["parameters"]["armature"] = {"bounds": [0.02, 0.02], "baseline": 0.02}
        group["delay_ms"] = 40
        case = build_case(parse_config(config))
        self.assertEqual(len(case.parameters.names), 24)
        self.assertEqual(case.fixed_parameters["Elbow.armature"], 0.02)
        self.assertEqual(case.fixed_parameters["Elbow.delay_steps"], 2.0)

    def test_invalid_configurations_are_rejected(self):
        """Reject inconsistent schemas, rates, joints, bounds and unknown keys."""
        armature = ("joint_groups", 0, "parameters", "armature")

        def at(config, path):
            for key in path:
                config = config[key]
            return config

        cases = [
            (lambda c: c.update(schema="actuator-calibration/2"), "actuator-calibration/1"),
            (lambda c: c["simulation"].update(physics_freq=275), "integer multiple"),
            (lambda c: c["refinements"][0]["numeric_settings"].update(physics_freq=275), "integer multiple"),
            (lambda c: c["dataset"].update(dt=0.01), "control timestep"),
            (lambda c: c["joint_groups"].append(copy.deepcopy(c["joint_groups"][0])), "more than once"),
            (lambda c: at(c, armature).update(bounds=[-1, 1]), r"joint_groups\.0\.parameters\.armature\.bounds\.0"),
            (lambda c: at(c, armature).update(bounds=[0.1, 0.0]), "lower <= upper"),
            (lambda c: at(c, armature).update(baseline=0.5), "within the bounds"),
            (lambda c: at(c, armature).update(transform="log"), "positive lower bound"),
            (lambda c: at(c, armature[:-1]).pop("armature"), r"parameters\.armature\s+Field required"),
            (lambda c: at(c, armature[:-1]).update(backlash={}), "Extra inputs are not permitted"),
            (lambda c: c["dataset"].update(train="data/train.parquet"), r"dataset\.train"),
            (lambda c: c["asset"].update(usd_sha256="0"), r"asset\.usd_sha256"),
            (lambda c: c["dataset"].pop("revision"), "repo_id and revision"),
        ]
        for change, message in cases:
            with self.subTest(message=message):
                config = copy.deepcopy(self.raw)
                change(config)
                with self.assertRaisesRegex(ValueError, message):
                    parse_config(config)

    def test_json_schema_file_matches_the_models(self):
        """Keep the committed JSON Schema in sync with the configuration models."""
        from examples.actuator_calibration.schema import SCHEMA_PATH, json_schema  # noqa: PLC0415

        self.assertEqual(
            SCHEMA_PATH.read_text(encoding="utf-8"),
            json_schema(),
            "regenerate with: python -m examples.actuator_calibration.schema",
        )
        self.assertEqual((DEFAULT_CONFIG.parent / self.raw["$schema"]).resolve(), SCHEMA_PATH.resolve())

    def test_template_declares_refinements_and_pointwise_tolerance(self):
        """Declare refinements and express the pointwise tolerance in feature units."""
        case = build_case(self.so101)
        template = make_template(case, ["a", "b"], scored_samples=6000)
        template.freeze()
        self.assertEqual(template.numeric_settings["physics_freq"], 250)
        self.assertEqual(template.discretization["control_freq"], 50)
        refined = template.refined(template.refinements[0])
        self.assertEqual(refined.numeric_settings["physics_freq"], 500)
        self.assertEqual(template.experiment_settings["a"], {"seed": 0, "buffer_steps": 10})
        self.assertTrue(math.isclose(template.precision_tolerance * math.sqrt(6000 * 6), 0.02))
        self.assertEqual(precision_tolerance(case, 6000), template.precision_tolerance)

    def test_search_budget_covers_every_phase(self):
        """Budget rollouts for every lifecycle phase of the search."""
        case = build_case(self.so101)
        optimizer, decision = make_search(case, train_count=6, validation_count=8)
        self.assertEqual((optimizer.batch_size, optimizer.sigma), (256, 0.125))
        self.assertEqual((decision.max_generations, decision.max_trials), (200, 51200))
        templates = 3
        per_replay = 1 + 3 * templates + 6 * 30 + 51200 + templates
        self.assertEqual(decision.max_rollouts, 6 * per_replay + 8)
        self.assertEqual(decision.relative_improvement_tolerance, 0.001)


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed")
class TestActuatorDrivesAndCode(TempPathTestCase):
    def setUp(self):
        super().setUp()
        self.raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    def test_drive_table_matches_the_configuration_models(self):
        """Declare every joint_pd quantity once, in the drive table and the configuration models."""
        from examples.actuator_calibration.drives import calibratable_quantities, fixed_quantities  # noqa: PLC0415
        from examples.actuator_calibration.schema import JointGroup, JointPDParameters  # noqa: PLC0415

        self.assertEqual(set(calibratable_quantities("joint_pd")), set(JointPDParameters.model_fields))
        self.assertLessEqual(set(fixed_quantities("joint_pd")), set(JointGroup.model_fields))

    def test_drive_defaults_to_joint_pd_and_unknown_drives_are_rejected(self):
        """Default a group's drive to joint_pd and reject drive models that do not exist."""
        config = copy.deepcopy(self.raw)
        config["joint_groups"][0].pop("drive")
        self.assertEqual(parse_config(config).joint_groups[0].drive, "joint_pd")
        config["joint_groups"][0]["drive"] = "joint_pid"
        with self.assertRaisesRegex(ValueError, r"joint_groups\.0\.drive"):
            parse_config(config)

    def test_configuration_without_dataset_records_no_buffer(self):
        """Accept a configuration without a dataset; its Template records no recording buffer."""
        config = copy.deepcopy(self.raw)
        config.pop("dataset")
        case = build_case(parse_config(config))
        self.assertIsNone(case.buffer_steps)
        template = make_template(case, ["a"], scored_samples=100)
        self.assertEqual(template.experiment_settings["a"], {"seed": 0})

    def test_make_tuning_accepts_code_built_configuration_and_evidence(self):
        """Build a Tuning from a configuration object and caller-supplied experiments."""
        from examples.actuator_calibration.case import make_tuning, scored_samples  # noqa: PLC0415
        from examples.actuator_calibration.schema import ActuatorConfig  # noqa: PLC0415

        config = copy.deepcopy(self.raw)
        config.pop("dataset")
        config["asset"] = {"fixed_base": True}
        config = ActuatorConfig.model_validate(config)
        usd = self.tmp_path / "robot.usda"
        usd.write_text("#usda 1.0\n")
        rng = np.random.default_rng(0)
        joints = 6

        def recording(name, length):
            command = rng.normal(size=(length, joints))
            return experiment(name, command, command + 0.01, dt=0.02, buffer_steps=5, group=name)

        evidence = Evidence([recording("a", 40), recording("b", 30)], [recording("c", 20)])
        self.assertEqual([scored_samples(e) for e in evidence.train_data], [34, 24])
        self.assertEqual([scored_samples(e) for e in evidence.train_data], [e.weight for e in evidence.train_data])
        tuning = make_tuning(config, usd, self.tmp_path / "run", evidence=evidence)
        self.assertIs(tuning.evidence, evidence)
        self.assertEqual(tuning.asset.usd_path, usd.absolute())
        expected = build_case(config).config.pointwise_precision_tolerance_rad / math.sqrt(58 * joints)
        self.assertTrue(math.isclose(tuning.template.precision_tolerance, expected))
        with self.assertRaisesRegex(ValueError, "no dataset"):
            make_tuning(config, usd, self.tmp_path / "other")
        with self.assertRaisesRegex(ValueError, "pass a USD path"):
            make_tuning(config, workspace=self.tmp_path / "other", evidence=evidence)


class TestActuatorData(TempPathTestCase):
    def test_recording_becomes_shifted_masked_experiment(self):
        """Shift the reference one interval and mask the settling buffer."""
        command = np.arange(12, dtype=np.float64).reshape(6, 2)
        measured = command + 0.5
        exp = experiment("rec", command, measured, dt=0.02, buffer_steps=2, group="file").normalized()
        np.testing.assert_array_equal(exp.reference, measured[1:])
        np.testing.assert_allclose(exp.times, [0.02, 0.04, 0.06, 0.08, 0.1])
        self.assertEqual(exp.mask[:2].sum(), 0)
        self.assertTrue(exp.mask[2:].all())
        self.assertEqual((exp.weight, exp.group), (3.0, "file"))
        np.testing.assert_array_equal(exp.inputs["command_q"], command)
        np.testing.assert_array_equal(exp.inputs["initial_q"], measured[0])
        with self.assertRaisesRegex(ValueError, "no scored samples"):
            experiment("short", command, measured, dt=0.02, buffer_steps=5)

    def test_weighted_objective_equals_pooled_position_mse(self):
        """Scored-sample weights reproduce the pooled MSE over all recordings."""
        rng = np.random.default_rng(3)
        lengths, buffer, joints, worlds = (40, 25, 61), 4, 3, 5
        experiments, pooled_sum, pooled_count = [], np.zeros(worlds), 0
        predictions = {}
        for k, length in enumerate(lengths):
            command = rng.normal(size=(length, joints))
            measured = rng.normal(size=(length, joints))
            exp = experiment(f"r{k}", command, measured, dt=0.02, buffer_steps=buffer)
            experiments.append(exp)
            simulated = measured[1:][None] + rng.normal(scale=0.1, size=(worlds, length - 1, joints))
            predictions[exp.id] = simulated
            pooled_sum += np.square(simulated[:, buffer:] - measured[1 + buffer :]).sum(axis=(1, 2))
            pooled_count += (length - 1 - buffer) * joints
        evidence = Evidence(experiments)
        evidence.prepare()
        episodes = [
            Episode(f"t{w}", e.id, 0, "completed", Trace(e.times, predictions[e.id][w]))
            for w in range(worlds)
            for e in evidence.train_data
        ]
        losses, *_ = Evaluator().score_batch(episodes, tuple(f"t{w}" for w in range(worlds)), evidence.train_data)
        np.testing.assert_allclose(losses, pooled_sum / pooled_count, rtol=1e-12)

    @unittest.skipUnless(HAS_PANDAS, "pandas is not installed")
    def test_resampling_uses_the_overlap_of_the_selected_fields(self):
        """Resample the selected fields, or every field, over the time range they share."""

        import pandas as pd  # noqa: PLC0415 (optional actuator extra)

        from examples.actuator_calibration.data import resample  # noqa: PLC0415

        rows = []
        # Field b starts later and ends earlier: the grid spans only the overlap of all fields.
        for t, value in ((0, 0.0), (10, 1.0), (20, 2.0), (30, 3.0)):
            rows.append((t, "exp", "j/command_q", value))
        for t, value in ((5, 10.0), (25, 30.0)):
            rows.append((t, "exp", "j/actual_q", value))
        frame = pd.DataFrame(rows, columns=["time_ns", "experiment", "field", "value"])
        result = resample(frame, 5e-9, {"j": "Joint"})
        times, values = result["exp"]
        np.testing.assert_array_equal(times, [5, 10, 15, 20, 25])
        np.testing.assert_allclose(values["Joint/command_q"], [0.5, 1.0, 1.5, 2.0, 2.5])
        np.testing.assert_allclose(values["Joint/actual_q"], [10, 15, 20, 25, 30])
        # An unrelated, shorter field narrows the grid only when every field is used.
        status = pd.DataFrame([(15, "exp", "j/temperature", 40.0), (20, "exp", "j/temperature", 41.0)])
        status.columns = frame.columns
        with_status = pd.concat([frame, status], ignore_index=True)
        times, _ = resample(with_status, 5e-9, {"j": "Joint"})["exp"]
        np.testing.assert_array_equal(times, [15, 20])
        selected = ["Joint/command_q", "Joint/actual_q"]
        times, values = resample(with_status, 5e-9, {"j": "Joint"}, selected)["exp"]
        np.testing.assert_array_equal(times, [5, 10, 15, 20, 25])
        self.assertEqual(sorted(values), sorted(selected))
        with self.assertRaisesRegex(ValueError, r"missing fields \['Joint/actual_q'\]"):
            resample(frame[frame["field"] != "j/actual_q"], 5e-9, {"j": "Joint"}, selected)
        with self.assertRaisesRegex(ValueError, "whole number"):
            resample(frame, 1e-10)
        duplicated = pd.concat([frame, frame.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            resample(duplicated, 5e-9)
        self.assertTrue(actuator_config.SIMULATION_KEYS)  # module imports without Newton

    @unittest.skipUnless(HAS_PANDAS and HAS_PYARROW, "pandas and pyarrow are not installed")
    def test_trajectories_require_command_and_measurement_fields(self):
        """Require commanded and measured positions for every joint."""

        import pandas as pd  # noqa: PLC0415 (optional actuator extra)

        from examples.actuator_calibration.data import trajectories  # noqa: PLC0415

        frame = pd.DataFrame(
            [(t, "e", "a/command_q", 1.0) for t in (0, 10)]
            + [(t, "e", "a/actual_q", 2.0) for t in (0, 10)]
            # Unrelated fields neither shorten the recording nor need to overlap it.
            + [(10, "e", "a/temperature", 40.0), (30, "e", "b/temperature", 41.0)],
            columns=["time_ns", "experiment", "field", "value"],
        )
        path = self.tmp_path / "rec.parquet"
        frame.to_parquet(path)
        [(name, command, measured)] = trajectories(path, ["a"], 1e-8)
        self.assertEqual(name, "e")
        self.assertEqual(command.shape, (2, 1))
        self.assertEqual(measured.shape, (2, 1))
        with self.assertRaisesRegex(ValueError, "missing fields"):
            trajectories(path, ["b"], 1e-8)

    @unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed")
    def test_robot_usd_comes_from_the_dataset_or_a_local_file_with_the_same_hash(self):
        """Fetch the robot USD from the dataset or a local file, checking a declared hash."""

        from examples.actuator_calibration.data import resolve_asset  # noqa: PLC0415
        from examples.actuator_calibration.schema import AssetConfig  # noqa: PLC0415
        from newton_calibration.sources import file_sha256  # noqa: PLC0415

        source = self.tmp_path / "robot_assets" / "robot.usda"
        source.parent.mkdir()
        source.write_text("#usda 1.0\n")
        dataset = _dataset()
        pinned = AssetConfig(path="robot_assets/robot.usda", usd_sha256=file_sha256(source))
        self.assertEqual(resolve_asset(pinned, dataset, data_root=self.tmp_path), source.absolute())
        self.assertEqual(resolve_asset(pinned, dataset, source), source.absolute())
        other = self.tmp_path / "other.usda"
        other.write_text("#usda 1.0\n# changed\n")
        with self.assertRaisesRegex(ValueError, "differs"):
            resolve_asset(pinned, dataset, other)
        with self.assertRaisesRegex(ValueError, "names no dataset asset"):
            resolve_asset(AssetConfig(usd_sha256=file_sha256(source)), dataset)
        # Without a declared hash, the configured or substituted file is used as is.
        unpinned = AssetConfig(path="robot_assets/robot.usda")
        self.assertEqual(resolve_asset(unpinned, dataset, data_root=self.tmp_path), source.absolute())
        self.assertEqual(resolve_asset(unpinned, dataset, other), other.absolute())

    @unittest.skipUnless(HAS_PANDAS and HAS_PYARROW and HAS_PYDANTIC, "pandas, pyarrow and pydantic are not installed")
    def test_recordings_without_declared_hashes_record_the_hash_of_each_file_read(self):
        """Accept listed or unhashed recordings and record the sha256 of every file read."""

        import pandas as pd  # noqa: PLC0415 (optional actuator extra)

        from examples.actuator_calibration.data import load_evidence  # noqa: PLC0415
        from newton_calibration.sources import file_sha256  # noqa: PLC0415

        paths = {}
        for name, offset in (("train.parquet", 0.0), ("heldout.parquet", 1.0)):
            frame = pd.DataFrame(
                [(t, name, "a/command_q", offset) for t in (0, 10, 20)]
                + [(t, name, "a/actual_q", offset + 0.5) for t in (0, 10, 20)],
                columns=["time_ns", "experiment", "field", "value"],
            )
            paths[name] = self.tmp_path / "data" / name
            paths[name].parent.mkdir(exist_ok=True)
            frame.to_parquet(paths[name])
        digests = {f"data/{name}": file_sha256(path) for name, path in paths.items()}
        layouts = {
            "listed": {"train": ["data/train.parquet"], "validation": ["data/heldout.parquet"]},
            "unhashed": {"train": {"data/train.parquet": None}, "validation": {"data/heldout.parquet": None}},
            "mixed": {
                "train": ["data/train.parquet"],
                "validation": {"data/heldout.parquet": digests["data/heldout.parquet"]},
            },
        }
        for layout, files in layouts.items():
            with self.subTest(layout=layout):
                config = types.SimpleNamespace(dataset=_dataset(dt=1e-8, **files))
                case = types.SimpleNamespace(config=config, joints=("a",), buffer_steps=0)
                evidence = load_evidence(case, data_root=self.tmp_path)
                self.assertEqual([e.id for e in evidence.train_data], ["train.parquet"])
                self.assertEqual([e.id for e in evidence.validation_data], ["heldout.parquet"])
                self.assertEqual(evidence.sources["files"], digests)


class TestActuatorBatching(unittest.TestCase):
    def test_partial_chunk_pads_unused_worlds_and_returns_only_its_members(self):
        """Pad unused worlds in a partial chunk and return only its members."""
        population = _EchoPopulation()
        values = [{"j.stiffness": 1.0}, {"j.stiffness": 2.0}]
        worlds = _Worlds(population, values, inputs={"command_q": np.zeros(3)})
        self.assertEqual([v["j.stiffness"] for v in population.assigned[-1]], [1.0, 2.0, 2.0, 2.0])
        self.assertEqual(list(worlds.applied_parameters), values)
        traces = worlds.run(np.array([0.1, 0.2]), seed=0, deadline=None)
        self.assertEqual([float(t.values[0, 0]) for t in traces], [1.0, 2.0])
        self.assertFalse(population.record_positions)
        _Worlds(population, values[:1], inputs=None).run(np.array([0.1]), seed=0, deadline=None)
        self.assertTrue(population.record_positions)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            _Worlds(population, values * 3, inputs=None)

    def test_recordings_of_a_chunk_replay_together_once(self):
        """Replay every grouped recording in one pass and serve each recording from it."""
        population = _RecordingPopulation(size=2 * 3)
        recordings = {
            f"r{r}": (
                0.1 * np.arange(1, steps + 1),
                {"command_q": np.full((steps + 1, 1), r), "initial_q": np.zeros(1)},
            )
            for r, steps in enumerate((2, 4))
        }
        group = _RecordingGroup(population, recordings, chunk=3)
        values = [{"j.stiffness": 1.0}, {"j.stiffness": 2.0}]
        environments = {name: _GroupedWorlds(group, values, name) for name in recordings}
        self.assertEqual(
            [v["j.stiffness"] for v in population.assigned[-1]],
            [1.0, 2.0, 2.0, 1.0, 2.0, 2.0],
        )
        for name, (times, _) in recordings.items():
            traces = environments[name].run(times, seed=0, deadline=None)
            self.assertEqual(len(traces), 2)
            for trace, expected in zip(traces, values, strict=True):
                np.testing.assert_array_equal(trace.times, times)
                self.assertEqual(float(trace.values[0, 0]), 10 * expected["j.stiffness"] + int(name[1]))
        self.assertEqual(population.passes, 1)
        self.assertFalse(population.record_positions)
        single = _GroupedWorlds(group, values[:1], "r1")
        single.run(recordings["r1"][0], seed=0, deadline=None)
        self.assertTrue(population.record_positions)
        with self.assertRaisesRegex(ValueError, "control grid"):
            environments["r0"].run(np.array([0.2, 0.4]), seed=0, deadline=None)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            _GroupedWorlds(group, values * 2, "r0")
        self.assertEqual(recording_key(recordings["r0"][1]), recording_key(dict(recordings["r0"][1])))
        self.assertNotEqual(recording_key(recordings["r0"][1]), recording_key(recordings["r1"][1]))

    def test_grouped_recordings_must_bind_identical_parameters(self):
        """Reject a chunk whose recordings' worlds read back different parameters."""

        class _Drifting(_RecordingPopulation):
            def assign(self, parameter_values):
                applied = super().assign(parameter_values)
                applied[-1]["j.stiffness"] += 1e-6
                return applied

        recordings = {
            f"r{r}": (np.array([0.1]), {"command_q": np.full((2, 1), r), "initial_q": np.zeros(1)}) for r in range(2)
        }
        group = _RecordingGroup(_Drifting(size=2 * 2), recordings, chunk=2)
        with self.assertRaisesRegex(RuntimeError, "recording 1 worlds"):
            _GroupedWorlds(group, [{"j.stiffness": 1.0}, {"j.stiffness": 2.0}], "r0")


@unittest.skipUnless(HAS_PXR, "usd-core is not installed")
class TestIdentifiedLayer(TempPathTestCase):
    def test_identified_layer_authors_usd_units_and_relocates(self):
        """Author identified values in USD units and relocate the layer on release."""

        from pxr import Sdf, Usd, UsdPhysics  # noqa: PLC0415

        from examples.actuator_calibration.usd_layer import (  # noqa: PLC0415 (needs OpenUSD)
            relocate_layer,
            sublayer_source,
            write_identified_layer,
        )

        source = self.tmp_path / "robot" / "robot.usda"
        source.parent.mkdir()
        stage = Usd.Stage.CreateNew(str(source))
        root = stage.DefinePrim("/robot", "Xform")
        stage.SetDefaultPrim(root)
        UsdPhysics.RevoluteJoint.Define(stage, "/robot/elbow")
        stage.GetRootLayer().Save()

        parameters = {
            "elbow": {
                "stiffness": 10.0,
                "damping": 0.5,
                "armature": 0.01,
                "dry_friction": 0.2,
                "viscous_friction": 0.3,
            }
        }
        clamps = {"elbow": {"effort_limit": 3.0, "velocity_limit": 2.0}}
        layer = write_identified_layer(source, self.tmp_path / "run" / "candidate.usda", parameters, clamps, "{}")
        self.assertEqual(sublayer_source(layer), source.absolute())
        written = Sdf.Layer.FindOrOpen(str(layer))
        self.assertFalse(Path(written.subLayerPaths[0]).is_absolute())

        identified = Usd.Stage.Open(str(layer))
        joint = identified.GetPrimAtPath("/robot/elbow")
        drive = UsdPhysics.DriveAPI.Get(joint, "angular")
        per_degree = math.pi / 180
        self.assertAlmostEqual(drive.GetStiffnessAttr().Get(), 10.0 * per_degree, places=6)
        self.assertAlmostEqual(drive.GetDampingAttr().Get(), 0.5 * per_degree, places=6)
        self.assertAlmostEqual(drive.GetMaxForceAttr().Get(), 3.0, places=6)
        self.assertTrue(math.isclose(joint.GetAttribute("newton:velocityLimit").Get(), 2.0 / per_degree, rel_tol=1e-6))
        self.assertAlmostEqual(joint.GetAttribute("newton:damping").Get(), 0.3 * per_degree, places=6)

        released = relocate_layer(layer, self.tmp_path / "run" / "release" / "asset.usda")
        self.assertEqual(sublayer_source(released), source.absolute())
        relocated = Usd.Stage.Open(str(released))
        reopened = relocated.GetPrimAtPath("/robot/elbow")
        self.assertEqual(
            UsdPhysics.DriveAPI.Get(reopened, "angular").GetStiffnessAttr().Get(),
            drive.GetStiffnessAttr().Get(),
        )

        with self.assertRaisesRegex(ValueError, "exactly match"):
            write_identified_layer(source, self.tmp_path / "bad.usda", parameters, {}, "{}")

    def test_export_authors_quantities_fixed_by_equal_bounds(self):
        """Export quantities fixed by equal bounds together with the calibrated ones."""

        from pxr import Usd, UsdPhysics  # noqa: PLC0415

        from examples.actuator_calibration.asset import ArticulationAsset  # noqa: PLC0415 (needs OpenUSD)

        source = self.tmp_path / "robot.usda"
        stage = Usd.Stage.CreateNew(str(source))
        stage.SetDefaultPrim(stage.DefinePrim("/robot", "Xform"))
        UsdPhysics.RevoluteJoint.Define(stage, "/robot/elbow")
        stage.GetRootLayer().Save()

        config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        group = config["joint_groups"][0]
        group["names"] = ["elbow"]
        for quantity in ("dry_friction", "viscous_friction", "armature"):
            spec = group["parameters"][quantity]
            spec["bounds"] = [spec["baseline"], spec["baseline"]]
        case = build_case(parse_config(config))
        self.assertEqual(case.parameters.names, ("elbow.stiffness", "elbow.damping"))
        asset = ArticulationAsset(
            case.parameters.as_dict(case.parameters.baseline),
            usd_path=source,
            joints=case.joints,
            fixed_parameters=case.fixed_parameters,
        )
        layer = asset.export({"elbow.stiffness": 12.0, "elbow.damping": 0.5}, self.tmp_path / "run" / "candidate")
        identified = Usd.Stage.Open(str(layer))
        joint = identified.GetPrimAtPath("/robot/elbow")
        per_degree = math.pi / 180
        self.assertAlmostEqual(
            UsdPhysics.DriveAPI.Get(joint, "angular").GetStiffnessAttr().Get(), 12.0 * per_degree, places=6
        )
        self.assertAlmostEqual(joint.GetAttribute("newton:damping").Get(), 0.75 * per_degree, places=6)


if __name__ == "__main__":
    unittest.main()
