# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise fixed-base Franka dispatch and episode split integrity."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.franka_wm_calibration.fit import FrozenSplit, freeze_split, sample
from examples.wm_calibration.config import load_profile
from examples.wm_calibration.run import parse_args, stage_commands

_REPOSITORY = Path(__file__).resolve().parents[2]
_CONFIG = _REPOSITORY / "examples/wm_calibration/configs/franka.json"


class TestFrankaWorkflow(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch runtime")
    def test_changed_nominal_plant_is_rejected_before_model_loading(self):
        """Prevent an altered Ideal file from changing identified parameter meanings."""
        from examples.franka_wm_calibration.fit import calibration_inputs  # noqa: PLC0415

        observed = SimpleNamespace(manifest={"kind": "target", "protocol": {"ideal_sha256": "a" * 64}})
        with tempfile.TemporaryDirectory() as temporary:
            ideal = Path(temporary) / "altered_ideal.json"
            ideal.write_text('{"mass": [1.1]}')
            with patch("examples.franka_wm_calibration.data.Trajectories", return_value=observed):
                with self.assertRaisesRegex(ValueError, "Ideal differs"):
                    calibration_inputs(
                        temporary, ideal, "unused.pt", "unused.json", 0, "cpu", {"window": 32}, load_profile(_CONFIG)
                    )

    def test_fixed_base_profile_uses_shared_numerical_recipe(self):
        """Select state14 while preserving the common 30000/800 update budgets."""
        profile = load_profile(_CONFIG)
        g1 = load_profile(_CONFIG.with_name("g1.json"))
        self.assertEqual(profile["world_model"], g1["world_model"])
        self.assertEqual(profile["identification"], g1["identification"])
        self.assertEqual(profile["system"]["state_dim"], 14)
        self.assertEqual(profile["system"]["action_dim"], 7)
        self.assertEqual(profile["system"]["parameter_dim"], 77)
        self.assertEqual(profile["system"]["observation_channels"], 14)
        self.assertEqual(profile["system"]["loss_denominator"], 14)

    def test_dry_run_keeps_runtime_optional_and_writes_nothing(self):
        """Plan every stage without importing Torch, Warp or Newton."""
        code = """
import sys
from examples.wm_calibration.run import main
for stage in ['check','probe','configs','collect-target','collect-wm','train-wm','prepare','identify','evaluate','report']:
    assert main([stage,'--config',sys.argv[1],'--workspace',sys.argv[2],'--dry-run'])==0
assert not any(name in sys.modules for name in ['torch','warp','newton'])
"""
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "unused"
            result = subprocess.run(
                [sys.executable, "-c", code, str(_CONFIG), str(destination)],
                cwd=_REPOSITORY,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(destination.exists())

    def test_real_and_planned_commands_select_franka_adapter(self):
        """Forward runtime and profile overrides through the registry-free CLI."""
        args, profile = parse_args(["train-wm", "--config", str(_CONFIG), "--wm-updates", "30000"])
        (command,) = stage_commands(args, "train-wm", profile)
        self.assertIn("examples.franka_wm_calibration.workflow", command)
        self.assertIn(str(_CONFIG), command)
        self.assertEqual(args.wm_updates, 30000)
        self.assertEqual(profile["identification"]["steps"], 800)


class TestFrankaEpisodeSplit(unittest.TestCase):
    @staticmethod
    def _data():
        episodes = [{"episode_id": f"episode{i}", "split": "fit" if i < 8 else "heldout"} for i in range(10)]
        return SimpleNamespace(
            corpus_sha256="a" * 64,
            table_sha256="b" * 64,
            physics_dt=0.002,
            control_dt=0.02,
            episodes=episodes,
            starts=lambda window: np.full(10, 500 - window + 1, dtype=np.int64),
        )

    def test_sampling_excludes_complete_development_and_heldout_episodes(self):
        """Keep every fit state footprint outside both reserved episode sets."""
        with tempfile.TemporaryDirectory() as temporary:
            data, path = self._data(), Path(temporary) / "split.json"
            manifest = freeze_split(data, path, window=32, development_count=20)
            frozen = FrozenSplit(data, path, 32)
            trajectories, starts = sample(frozen, 1024, 32, np.random.default_rng(3))
            self.assertTrue(set(trajectories) <= set(manifest["fit_episodes"]))
            self.assertFalse(set(trajectories) & set(manifest["development_episodes"] + manifest["heldout_episodes"]))
            np.testing.assert_array_equal(frozen.map_starts(trajectories, starts, 32), starts)

    def test_tampered_overlap_is_rejected(self):
        """Reject a frozen split that places a held-out episode in the fit pool."""
        with tempfile.TemporaryDirectory() as temporary:
            data, path = self._data(), Path(temporary) / "split.json"
            manifest = freeze_split(data, path, window=32, development_count=20)
            manifest["fit_episodes"].append(manifest["heldout_episodes"][0])
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "overlap"):
                FrozenSplit(data, path, 32)
