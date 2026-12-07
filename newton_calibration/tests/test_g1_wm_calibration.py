# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the fixed WM experiment's integration with the common lifecycle."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.g1_wm_calibration import calibration as recipe
from newton_calibration import RunState

implementation = importlib.import_module("newton_calibration._src.world_model")


class _Fit:
    def map_starts(self, trajectories, starts, window):
        return np.asarray(starts) + 100


def _sample(data, batch_size, window, rng):
    return np.zeros(batch_size, dtype=np.int64), rng.integers(0, 50, size=batch_size, dtype=np.int64)


class TestWMCalibrationPolicy(unittest.TestCase):
    def test_optimizer_constructor_remains_json_serializable(self):
        """Keep heavy runtime objects outside the optimizer's preparation identity."""
        optimizer = implementation._WMAdam("context", "output", implementation._settings(None))
        snapshot = json.loads(json.dumps(vars(optimizer), allow_nan=False))
        self.assertEqual(snapshot["settings"]["steps"], 800)
        self.assertEqual(snapshot["batch_size"], 1)
        self.assertNotIn("theta", snapshot)

    def test_fixed_protocol_does_not_rewrite_analysis_or_bypass_errors(self):
        """Authorize fixed training while retaining inconclusive analysis and fatal stops."""
        state = RunState()
        state.analysis_reports = {"identifiability": {"conclusive": False, "status": "not_assessed"}}
        state.best_candidate = {"objective": 0}
        decision = implementation._WMDecision(max_trials=1, target=0)
        request = {"purpose": "train", "count": 1, "episodes_per_trial": 1}
        self.assertEqual(decision.next_action(state.view(), request).action, "continue")
        self.assertFalse(state.analysis_reports["identifiability"]["conclusive"])
        self.assertEqual(state.best_candidate["objective"], 0)
        state.fatal_error = "gradient failure"
        self.assertEqual(decision.next_action(state.view(), request).reason, "execution_error")
        state.fatal_error = None
        state.optimizer_snapshot = {"diagnostics": {"exhausted": True}}
        self.assertEqual(decision.next_action(state.view(), request).reason, "candidate_space_exhausted")

    def test_invalid_settings_are_rejected(self):
        """Reject invalid or unknown optimizer settings before preparing work."""
        for overrides in ({"steps": 0}, {"steps": True}, {"seed": -1}, {"adam_betas": [0.9, 1]}, {"unknown": 1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                implementation._settings(overrides)


@unittest.skipUnless(importlib.util.find_spec("torch"), "the WM integration requires optional torch")
class TestWMCalibrationLifecycle(unittest.TestCase):
    def test_identify_runs_800_updates_and_exports_last_instead_of_best(self):
        """Run all updates and round-trip the last candidate despite a better initializer."""
        import torch

        gradient_calls = []

        def loss(model, data, trajectories, starts, theta, device, *, window=32, grad=False, chunk=512):
            self.assertEqual(theta.dtype, torch.float32)
            self.assertEqual(window, 32)
            if grad:
                gradient_calls.append(len(trajectories))
                value = (theta - 1).square().mean()
                value.backward()
            else:
                value = theta.square().mean()
            return float(value.detach())

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {name: root / name for name in ("configs", "ideal", "development", "fit", "model")}
            for path in paths.values():
                path.write_text("{}\n")
            clips = json.loads((Path(recipe.__file__).parent / "evidence/windows/r0/development.json").read_text())[
                "identification_clips"
            ]
            paths["development"].write_text(json.dumps({"identification_clips": clips}))
            dataset = SimpleNamespace(table=np.zeros((36, 6), dtype=np.int64), data_sha256={"states": "source-hash"})
            dataset.table[:, 2] = clips
            windows = np.column_stack(
                (np.repeat(np.arange(36, dtype=np.int64), 8), np.tile(np.arange(8, dtype=np.int64) * 200, 36))
            )
            model = torch.nn.Linear(1, 1)
            with (
                patch.object(recipe, "_dense_loss", side_effect=loss),
                patch("examples.g1_wm_calibration.data.DenseTrajectories", return_value=dataset),
                patch("examples.g1_wm_calibration.data.development_windows", return_value=(windows, {})),
                patch("examples.g1_wm_calibration.data.FitCandidates", return_value=_Fit()),
                patch("examples.g1_wm_calibration.data.stratified", side_effect=_sample),
                patch(
                    "examples.g1_wm_calibration.parameters.Ideal.load",
                    return_value=SimpleNamespace(theta=lambda: np.zeros(326, dtype=np.float32)),
                ),
                patch("examples.g1_wm_calibration.model.load_world_model", return_value=model),
            ):
                output = root / "output"
                receipt = recipe.identify(
                    root / "data",
                    paths["configs"],
                    paths["ideal"],
                    paths["development"],
                    paths["fit"],
                    output,
                    model=paths["model"],
                    device="cpu",
                )
            self.assertEqual(gradient_calls, [512] * 801)
            self.assertEqual(receipt["optimizer_updates"], 800)
            self.assertEqual(receipt["best_iteration"], 0)
            self.assertEqual(receipt["framework_acceptance"], "inconclusive")
            self.assertFalse(receipt["candidate_accepted"])
            self.assertTrue(receipt["candidate_payload_verified"])
            self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
            self.assertFalse(implementation._CONTEXTS)
            last = np.load(output / "theta_last.npy", allow_pickle=False)
            best = np.load(output / "theta_best.npy", allow_pickle=False)
            self.assertTrue(np.all(last > 0.9))
            np.testing.assert_array_equal(best, np.zeros(326, dtype=np.float32))
            self.assertEqual(receipt["main_evaluation_theta"], "theta_last.npy")
            self.assertEqual(
                (output / "candidate_asset.json").read_bytes(), (output / "candidate_asset_reloaded.json").read_bytes()
            )
            exported = json.loads((output / "candidate_asset.json").read_text())
            np.testing.assert_array_equal(np.asarray(list(exported["parameters"].values()), dtype=np.float32), last)
            adam = torch.load(output / "optimizer_last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(adam["state"][0]["step"].item(), 800)
            history = json.loads((output / "history.json").read_text())
            self.assertEqual([row["iteration"] for row in history if "eval_loss" in row], list(range(0, 801, 25)))
            samples = json.loads((output / "sampling.json").read_text())["samples"]
            self.assertEqual(len(samples), 800)
            rng = np.random.default_rng(0)
            for row in samples:
                trajectories, starts = _sample(None, 512, 32, rng)
                expected = hashlib.sha256(np.column_stack((trajectories, starts)).astype("<i8").tobytes()).hexdigest()
                self.assertEqual(row["batch_sha256"], expected)
            run_state = json.loads((Path(receipt["framework_run_directory"]) / "run_state.json").read_text())
            self.assertIsNone(run_state["fatal_error"])
            self.assertEqual(run_state["errors"], [])
            self.assertEqual(run_state["analysis_reports"]["sensitivity"]["status"], "not_assessed")
            self.assertEqual(run_state["analysis_reports"]["identifiability"]["status"], "not_assessed")
            self.assertEqual(run_state["analysis_reports"]["numerical"]["mode"], "repeatability")
            self.assertFalse((Path(receipt["framework_run_directory"]) / "release").exists())
            self.assertFalse((Path(receipt["framework_run_directory"]) / "candidate_asset.json").exists())


if __name__ == "__main__":
    unittest.main()
