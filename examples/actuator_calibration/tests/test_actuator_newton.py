# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""End-to-end actuator calibration in Newton on a short window of the pinned SO-101 data.

Runs the complete Tuning lifecycle on a CUDA device: the Newton population, sensitivity
and identifiability, a short CMA-ES search, the identified USD layer export and reload
through Newton's importer, the training retest, held-out validation, the numerical retest
and the release. The configuration is ``configs/so101.json`` with a smaller search, fixed
friction and armature, and the first seconds of one training and one held-out recording.

The test needs Newton with OpenUSD import and the MuJoCo solver, a CUDA device, and the
pinned dataset files, which the first run downloads into the Hugging Face cache. It is
skipped otherwise, so the CPU suite does not run it.
"""

import importlib.util
import json
import math
import unittest

from newton_calibration import Evidence
from newton_calibration.tests.unittest_utils import TempPathTestCase

REQUIRED_MODULES = ("newton", "warp", "mujoco_warp", "pxr", "pandas", "pyarrow", "pydantic")
MISSING = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]

TRAIN = "data/so101_arm_50motion/so101-sysid-50motion-train-multisine.parquet"
VALIDATION = "data/so101_arm_50motion/so101-sysid-50motion-heldout-coupled-joints.parquet"
WINDOW_S = 8.0
"""Leading part of each recording that is replayed; the multisine moves every joint within it."""


def _cuda_device():
    if MISSING:
        return None
    import warp as wp  # noqa: PLC0415

    return "cuda:0" if wp.get_cuda_device_count() > 0 else None


DEVICE = _cuda_device()


def _small_config():
    """``configs/so101.json`` reduced to a short GPU check of the whole lifecycle."""
    from examples.actuator_calibration.run import DEFAULT_CONFIG  # noqa: PLC0415

    data = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    dataset = data["dataset"]
    dataset["train"] = {TRAIN: dataset["train"][TRAIN]}
    dataset["validation"] = {VALIDATION: dataset["validation"][VALIDATION]}
    # Fit the PD gains only: twelve parameters keep the local response full rank on a few seconds of data.
    parameters = data["joint_groups"][0]["parameters"]
    for quantity in ("dry_friction", "viscous_friction", "armature"):
        baseline = parameters[quantity]["baseline"]
        parameters[quantity]["bounds"] = [baseline, baseline]
    data["search"].update({"world_count": 16, "max_generations": 8, "patience": None, "max_seconds": 600})
    return data


def _windowed_evidence(case):
    """The configured recordings, cut to their first ``WINDOW_S`` seconds."""
    from examples.actuator_calibration.data import experiment, file_source, trajectories  # noqa: PLC0415

    dataset = case.config.dataset
    source = file_source(dataset)
    steps = round(WINDOW_S / dataset.dt) + 1
    splits = {}
    for split in ("train", "validation"):
        files = dataset.files(split)
        splits[split] = [
            experiment(
                experiment_id,
                command[:steps],
                measured[:steps],
                dt=dataset.dt,
                buffer_steps=case.buffer_steps,
                group=relative,
            )
            for relative, path in source.fetch_all(files).items()
            for experiment_id, command, measured in trajectories(
                path, case.joints, dataset.dt, dataset.joint_name_mapping
            )
        ]
    sources = {"repo_id": dataset.repo_id, "revision": dataset.revision, "window_s": WINDOW_S}
    return Evidence(splits["train"], splits["validation"], sources=sources)


@unittest.skipIf(MISSING, f"missing {', '.join(MISSING)}")
@unittest.skipIf(DEVICE is None, "needs a CUDA device")
class TestActuatorCalibrationInNewton(TempPathTestCase):
    def test_short_calibration_exports_reloads_and_validates_the_identified_layer(self):
        """Calibrate in Newton, then retest and validate the reloaded USD layer and release it."""
        from examples.actuator_calibration.case import make_tuning  # noqa: PLC0415
        from examples.actuator_calibration.config import build_case, parse_config  # noqa: PLC0415
        from examples.actuator_calibration.newton_population import single_world_parameters  # noqa: PLC0415

        case = build_case(parse_config(_small_config()))
        self.assertEqual(len(case.parameters.names), 12)
        evidence = _windowed_evidence(case)
        tuning = make_tuning(case, workspace=self.tmp_path / "workspace", evidence=evidence, device=DEVICE)
        result = tuning.run()

        state = tuning.state
        self.assertEqual(state.errors, [], state.errors)
        self.assertEqual(result.acceptance, "accepted", state.validation_report)
        self.assertTrue(state.analysis_reports["identifiability"]["conclusive"])
        self.assertTrue(state.analysis_reports["numerical"]["passed"])

        # The search improves on the baseline of the source USD with the configured baselines.
        baseline = float(tuning._baseline.objectives[0])
        self.assertLess(state.best_candidate["objective"], baseline)

        # The released layer, read through Newton's importer, holds the selected and fixed values.
        self.assertEqual(result.asset_path, result.run_directory / "release" / "asset.usda")
        read = single_world_parameters(result.asset_path, case.joints, fixed_base=True)
        for name, value in {**result.parameters, **case.fixed_parameters}.items():
            if name.endswith(".delay_steps"):
                continue
            self.assertTrue(math.isclose(read[name], value, rel_tol=1e-6, abs_tol=1e-9), (name, read[name], value))

        # The candidate round-tripped through the exported layer, which passed validation and the numerical retest.
        roundtrip = state.analysis_reports["export_roundtrip"]
        self.assertEqual(roundtrip["reloaded"].keys(), result.parameters.keys())
        self.assertTrue(state.validation_report["passed"])
        self.assertTrue(all(check["passed"] for check in state.validation_report["numerical_retest"]))
        # Every report carries the position error of each joint.
        for report in (state.analysis_reports["training_retest"], state.validation_report):
            for experiment in report["experiments"]:
                self.assertEqual([c["channel"] for c in experiment["channels"]], list(case.joints))
                self.assertTrue(all(c["rmse"] <= c["max_abs_error"] for c in experiment["channels"]))
        for artifact in ("candidate_asset.usda", "comparison.usda", "result.json"):
            self.assertTrue((result.run_directory / artifact).is_file(), artifact)


if __name__ == "__main__":
    unittest.main()
