# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- Import optional Torch adapters only in skipped tests.

"""Verify shared learning numerics without a robot or simulation backend."""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from newton_calibration._src import world_model_learning as implementation
from newton_calibration.world_model import (
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
    world_model_learning_rate,
)


class TestWorldModelLearningPlan(unittest.TestCase):
    def test_evaluation_seed_consumes_all_canonical_horizons_in_order(self):
        """Preserve the seeded 32-step selection after the 8, 1 and 256-step draws."""

        class Data:
            def windows(self, horizon, *, stride):
                self_stride = max(horizon, 50)
                if stride != self_stride:
                    raise AssertionError("Changed evaluation stride")
                return np.column_stack((np.arange(20000), np.full(20000, horizon)))

        data = Data()
        sets = world_model_evaluation_sets(data, 32)
        self.assertEqual(list(sets), [8, 1, 256, 32])
        rng = np.random.default_rng(12345)
        for horizon, count in {8: 16384, 1: 16384, 256: 1024, 32: 1024}.items():
            expected = data.windows(horizon, stride=max(horizon, 50))[rng.choice(20000, count, replace=False)]
            actual = sets[horizon]
            np.testing.assert_array_equal(actual[0], expected[:, 0])
            np.testing.assert_array_equal(actual[1], expected[:, 1])
        self.assertEqual(len(sets[32][0]), 1024)

    def test_schedules_count_attempts_and_retain_the_cosine_floor(self):
        """Keep baseline constant and continuation warmup/cosine multipliers."""
        settings = {
            "max_updates": 3200,
            "warmup_updates": 100,
            "lr_schedule": "cosine",
            "min_lr_ratio": 0.1,
        }
        self.assertEqual(world_model_learning_rate(1, settings), 0.01)
        self.assertEqual(world_model_learning_rate(100, settings), 1.0)
        self.assertEqual(world_model_learning_rate(3200, settings), 0.1)
        self.assertEqual(world_model_learning_rate(1650, settings), 0.55)
        settings.update(lr_schedule="constant", warmup_updates=0)
        self.assertEqual(world_model_learning_rate(1, settings), 1.0)
        with self.assertRaises(ValueError):
            world_model_learning_rate(0, settings)

    def test_profile_and_g1_cli_training_settings_are_compatible_with_scheduler(self):
        """Accept profile and G1 CLI training settings without hidden schedule keys."""
        from examples.g1_wm_calibration import arguments as g1_arguments
        from examples.g1_wm_calibration import wm_training as g1_wm_training
        from newton_calibration.world_model import load_profile

        profile = load_profile(Path(__file__).parents[2] / "examples/wm_calibration/configs/g1.json")
        self.assertEqual(world_model_learning_rate(1, profile["world_model"]["training"]), 1.0)
        args = g1_arguments.create_parser().parse_args(
            ["train-wm", "--config", str(Path(__file__).parents[2] / "examples/wm_calibration/configs/g1.json")]
        )
        effective = g1_wm_training._settings(g1_arguments.world_model_settings(args))
        self.assertEqual(world_model_learning_rate(1, effective), 1.0)
        self.assertEqual(world_model_learning_rate(effective["max_updates"], effective), 1.0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch execution")
class TestWorldModelLearning(unittest.TestCase):
    @staticmethod
    def _settings(**overrides):
        return {
            "batch": 3,
            "window": 2,
            "seed": 0,
            "prefetch_workers": 1,
            "max_updates": 4,
            "lr": 2e-4,
            "warmup_updates": 0,
            "lr_schedule": "constant",
            "min_lr_ratio": 0.1,
            "eval_every": 1,
            "patience": 5,
            "min_improvement": 0.01,
            **overrides,
        }

    @staticmethod
    def _data():
        class Data:
            @staticmethod
            def sample(batch, window, rng):
                states = rng.standard_normal((batch, window + 1, 2)).astype(np.float32)
                actions = rng.standard_normal((batch, window, 1)).astype(np.float32)
                return states, actions, rng.integers(2, size=batch, dtype=np.int64)

        return Data()

    @staticmethod
    def _model(dtype):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.2, -0.3], dtype=dtype))

            def trainable_parameters(self):
                return self.parameters()

            def rollout(self, initial, actions, theta):
                return initial.to(dtype)[:, None] + actions.to(dtype).cumsum(1) * self.weight + theta.to(dtype)[:, None]

            @staticmethod
            def errors(prediction, target):
                return (prediction - target.to(prediction.dtype)).square().mean(-1)

        return Model()

    def test_training_matches_original_g1_adam_and_worker_rng_bitwise(self):
        """Match the original seeded single-worker arithmetic in float32 and bfloat16."""
        import torch

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                settings, data = self._settings(), self._data()
                reference, actual = self._model(dtype), self._model(dtype)
                theta = torch.tensor([[0.1], [-0.1]], dtype=dtype)
                # A worker retains one RNG, seeded once from the parent generator.
                worker_seed = np.random.default_rng(0).integers(1 << 31, size=1)[0]
                rng = np.random.default_rng(worker_seed)
                optimizer = torch.optim.Adam(list(reference.parameters()), lr=settings["lr"])
                expected_losses, expected_best, best_weights = [], math.inf, None
                for _ in range(settings["max_updates"]):
                    states, actions, configs = data.sample(settings["batch"], settings["window"], rng)
                    states, actions = torch.from_numpy(states), torch.from_numpy(actions)
                    prediction = reference.rollout(states[:, 0], actions, theta[torch.from_numpy(configs)])
                    loss = reference.errors(prediction, states[:, 1:]).sum(1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(reference.parameters()), 1.0)
                    optimizer.step()
                    expected_losses.append(float(loss.detach()))
                    metric = float(reference.weight.detach().float().square().sum())
                    if metric < expected_best:
                        expected_best, best_weights = metric, reference.weight.detach().clone()
                saved = []
                result = run_world_model_training(
                    actual,
                    data,
                    theta_for_configs=lambda configs, theta=theta: theta[configs],
                    evaluate=lambda actual=actual: {"loss": float(actual.weight.detach().float().square().sum())},
                    save_checkpoint=lambda metrics, update, skipped, saved=saved, actual=actual: saved.append(
                        actual.weight.detach().clone()
                    ),
                    record_history=lambda log, entry: None,
                    settings=settings,
                    device="cpu",
                )
                self.assertTrue(torch.equal(actual.weight, reference.weight))
                self.assertTrue(torch.equal(saved[-1], best_weights))
                self.assertEqual([entry["train_loss"] for entry in result["log"]], expected_losses)
                self.assertEqual(result["best_development_loss"], expected_best)
                self.assertEqual(result["completed_updates"], 4)

    def test_continuation_retains_parent_and_stops_after_insignificant_improvements(self):
        """Retain the unchanged parent while counting patience independently of best saves."""
        import torch

        model, saved, initial, history = self._model(torch.float32), [], [], []
        metrics = iter([1.0, 1.2, 0.995])
        result = run_world_model_training(
            model,
            self._data(),
            theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
            evaluate=lambda: {"loss": next(metrics)},
            save_checkpoint=lambda metrics, update, skipped: saved.append((metrics["loss"], update)),
            record_history=lambda log, entry: history.append(entry["update"]),
            settings=self._settings(patience=2),
            device="cpu",
            initial_evaluation=True,
            on_initial=lambda metrics: initial.append(metrics["loss"]),
        )
        self.assertEqual(initial, [1.0])
        self.assertEqual(saved, [(1.0, 0), (0.995, 2)])
        self.assertEqual(history, [1, 2])
        self.assertEqual(result["stop_reason"], "patience")
        self.assertEqual(result["attempted_updates"], 2)

    def test_nonfinite_steps_consume_attempts_without_changing_weights(self):
        """Count skipped attempts against the schedule and retain finite model parameters."""
        import torch

        model = self._model(torch.float32)
        original = model.weight.detach().clone()
        model.errors = lambda prediction, target: prediction.sum(-1) * float("nan")
        result = run_world_model_training(
            model,
            self._data(),
            theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
            evaluate=lambda: {"loss": 1.0},
            save_checkpoint=lambda *args: None,
            record_history=lambda log, entry: None,
            settings=self._settings(max_updates=3, warmup_updates=2, lr_schedule="cosine"),
            device="cpu",
        )
        self.assertTrue(torch.equal(original, model.weight))
        self.assertEqual((result["attempted_updates"], result["completed_updates"], result["skipped_total"]), (3, 0, 3))
        self.assertEqual([entry["lr_multiplier"] for entry in result["log"]], [0.5, 1.0, 0.1])

    def test_fixed_steps_ignore_patience_and_complete_every_requested_update(self):
        """Run the complete successful-step budget despite flat development loss."""
        import torch

        saved = []
        result = run_world_model_training(
            self._model(torch.float32),
            self._data(),
            theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
            evaluate=lambda: {"loss": 1.0},
            save_checkpoint=lambda metrics, update, skipped: saved.append(update),
            record_history=lambda log, entry: None,
            settings=self._settings(fixed_steps=True, patience=1),
            device="cpu",
        )
        self.assertEqual(saved, [1])
        self.assertEqual(result["stop_reason"], "update_budget")
        self.assertEqual(result["requested_updates"], 4)
        self.assertEqual(result["attempted_updates"], 4)
        self.assertEqual(result["optimizer_updates"], 4)
        self.assertEqual(result["completed_updates"], 4)
        self.assertEqual(result["skipped_total"], 0)
        self.assertTrue(result["fixed_steps"])
        self.assertFalse(result["early_stopping"])

    def test_fixed_steps_fail_immediately_on_nonfinite_loss_or_gradient(self):
        """Fail before publishing success when any requested optimizer step is invalid."""
        import torch

        for invalid in ("loss", "gradient"):
            with self.subTest(invalid=invalid):
                model, saved, history = self._model(torch.float32), [], []
                original = model.weight.detach().clone()
                if invalid == "loss":
                    model.errors = lambda prediction, target: prediction.sum(-1) * float("nan")
                else:
                    model.weight.register_hook(lambda gradient: gradient * float("nan"))
                with self.assertRaisesRegex(FloatingPointError, "attempted update 1 of 4.*gradient_norm=.*fixed_steps"):
                    run_world_model_training(
                        model,
                        self._data(),
                        theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
                        evaluate=lambda: {"loss": 1.0},
                        save_checkpoint=lambda *args, saved=saved: saved.append(True),
                        record_history=lambda log, entry, history=history: history.append(entry),
                        settings=self._settings(fixed_steps=True),
                        device="cpu",
                    )
                self.assertEqual(saved, [])
                self.assertEqual(history, [])
                self.assertTrue(torch.equal(model.weight, original))

    def test_optional_skipped_step_writes_valid_json_and_next_finite_step_runs(self):
        """Serialize an invalid batch as null and recover on the next finite update."""
        import torch

        from examples.g1_wm_calibration.artifacts import write_json

        model = self._model(torch.float32)
        errors, calls = model.errors, []

        def occasionally_invalid(prediction, target):
            calls.append(True)
            return prediction.sum(-1) * float("nan") if len(calls) == 1 else errors(prediction, target)

        model.errors = occasionally_invalid
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "log.json"
            result = run_world_model_training(
                model,
                self._data(),
                theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
                evaluate=lambda: {"loss": 1.0},
                save_checkpoint=lambda *args: None,
                record_history=lambda log, entry: write_json(path, log),
                settings=self._settings(max_updates=2),
                device="cpu",
            )
            log = json.loads(path.read_text())
        self.assertEqual(result["attempted_updates"], 2)
        self.assertEqual(result["optimizer_updates"], 1)
        self.assertEqual(result["skipped_total"], 1)
        self.assertIsNone(log[0]["train_loss"])
        self.assertTrue(log[0]["skipped"])
        self.assertTrue(math.isfinite(log[1]["train_loss"]))
        self.assertFalse(log[1]["skipped"])

    def test_prefetch_workers_close_when_evaluation_raises(self):
        """Stop and join all prefetch workers when a callback fails."""
        import torch

        feeds, original = [], implementation._Prefetch

        def capture(*args, **kwargs):
            feed = original(*args, **kwargs)
            feeds.append(feed)
            return feed

        def failing_evaluation():
            raise RuntimeError("fixture evaluation failure")

        with patch.object(implementation, "_Prefetch", side_effect=capture):
            with self.assertRaisesRegex(RuntimeError, "fixture evaluation failure"):
                run_world_model_training(
                    self._model(torch.float32),
                    self._data(),
                    theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
                    evaluate=failing_evaluation,
                    save_checkpoint=lambda *args: None,
                    record_history=lambda log, entry: None,
                    settings=self._settings(),
                    device="cpu",
                )
        self.assertEqual(len(feeds), 1)
        self.assertTrue(all(not thread.is_alive() for thread in feeds[0].threads))

    def test_normalizer_sampling_uses_four_million_transitions_and_seed_one(self):
        """Keep the independent normalizer seed and original chunk boundaries."""
        import torch

        samples, inputs, outputs = [], [], []

        def sample(batch, window, rng):
            samples.append((batch, window, int(rng.integers(1 << 30))))
            return np.zeros((1, 2, 1), np.float32), np.ones((1, 1, 1), np.float32), np.zeros(1, np.int64)

        model = SimpleNamespace(
            in_norm=SimpleNamespace(update=inputs.append),
            out_norm=SimpleNamespace(update=outputs.append),
            inputs=lambda state, action, theta: state + action + theta,
        )
        fit_world_model_normalizers(
            model,
            SimpleNamespace(sample=sample),
            theta_for_configs=lambda configs: torch.ones(1, 1),
            unflatten_state=lambda state: state,
            state_difference=lambda first, second: second - first,
            device="cpu",
        )
        self.assertEqual([(batch, window) for batch, window, _ in samples], [(100_000, 1)] * 40)
        rng = np.random.default_rng(1)
        self.assertEqual([draw for _, _, draw in samples], [int(rng.integers(1 << 30)) for _ in range(40)])
        self.assertTrue(all(torch.equal(value, torch.full((1, 1), 2.0)) for value in inputs))
        self.assertTrue(all(torch.equal(value, torch.zeros(1, 1)) for value in outputs))

    def test_evaluation_preserves_time_sum_and_endpoint_metrics(self):
        """Use the summed training horizon and distinct mean/end squared errors."""
        import torch

        batch_sizes = []

        def gather(trajectories, starts, horizon):
            batch_sizes.append(len(trajectories))
            return (
                np.zeros((len(trajectories), horizon + 1, 1), np.float32),
                np.tile(np.arange(1, horizon + 1, dtype=np.float32)[None, :, None], (len(trajectories), 1, 1)),
                np.zeros(len(trajectories), np.int64),
            )

        model = SimpleNamespace(
            rollout=lambda initial, actions, theta: actions,
            errors=lambda prediction, target: prediction.square().squeeze(-1),
        )
        sets = {2: (np.arange(4097), np.zeros(4097, np.int64), 2)}
        result = evaluate_world_model(
            model,
            SimpleNamespace(gather=gather),
            sets,
            theta_for_configs=lambda configs: torch.zeros(len(configs), 1),
            rmse_parts=lambda prediction, target: {"state": prediction.square().squeeze(-1)},
            device="cpu",
            window=2,
        )
        self.assertEqual(batch_sizes, [4096, 1])
        self.assertEqual(result, {"loss": 5.0, "state@2": math.sqrt(2.5), "state_end@2": 2.0})

    def test_both_example_trainers_complete_one_continuous_adam_run(self):
        """Keep one Adam instance per adapter through the entire requested budget."""
        import torch

        from examples.franka_wm_calibration import training as franka
        from examples.g1_wm_calibration import wm_training as g1
        from newton_calibration.world_model import load_profile

        timing = {
            "physics_dt_s": 0.002,
            "control_dt_s": 0.02,
            "action_stride": 1,
            "command_stride": 10,
        }

        class Data:
            def __init__(self, franka_data=False, split=0):
                self.theta = np.zeros((3, 1), np.float32)
                self.theta_by_config, self.config_keys = {0: 0, 1: 1, 2: 2}, ["train", "dev"]
                self.config_ids = np.asarray([0, 1] if split == 0 else [2], dtype=np.int64)
                self.manifest = {"formal": False}
                self.physics_dt, self.control_dt = 0.002, 0.02
                self.timing = timing if franka_data else SimpleNamespace(to_dict=lambda: timing)
                self.table = np.asarray([[0, split]])
                self.data_sha256, self.corpus_sha256, self.protocol_sha256 = {}, "toy-corpus", "toy-protocol"

            sample = staticmethod(TestWorldModelLearning._data().sample)

            @staticmethod
            def windows(horizon, *, stride):
                return np.asarray([[0, 0], [0, 1]])

            @staticmethod
            def gather(trajectories, starts, horizon):
                return (
                    np.zeros((len(trajectories), horizon + 1, 2), np.float32),
                    np.ones((len(trajectories), horizon, 1), np.float32),
                    np.zeros(len(trajectories), np.int64),
                )

            @staticmethod
            def theta_indices(configs):
                return np.zeros(len(configs), dtype=np.int64)

            @staticmethod
            def verify_unchanged():
                return None

        def model_factory(**kwargs):
            model = self._model(torch.float32)
            model.floor_scale = 0.1
            model.physics_dt, model.control_dt = 0.002, 0.02
            model.model_config = lambda: {"floor_scale": 0.1, "fixture": True}
            return model

        def squared_parts(prediction, target):
            return {"state": (prediction - target).square().mean(-1)}

        fake_g1_model = SimpleNamespace(
            PARAMETER_COUNT=2,
            ParamWorldModel=model_factory,
            rmse_parts=squared_parts,
        )

        @contextmanager
        def g1_model_module():
            name = "examples.g1_wm_calibration.model"
            previous = sys.modules.get(name)
            sys.modules[name] = fake_g1_model
            try:
                yield
            finally:
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                g1_model_module(),
                redirect_stdout(StringIO()),
                patch.object(g1, "_training_shards", return_value=[]),
                patch.object(g1, "DenseTrajectories", side_effect=lambda *args, **kwargs: Data()),
                patch.object(g1, "_fit_norms") as normalizers,
                patch.object(torch.optim, "Adam", wraps=torch.optim.Adam) as optimizer,
            ):
                trained = g1.train_world_model(
                    "toy",
                    "configs",
                    root / "g1-training",
                    device="cpu",
                    settings=self._settings(norm_samples=3, fixed_steps=True),
                )
            self.assertEqual(normalizers.call_count, 1)
            self.assertEqual(optimizer.call_count, 1)
            self.assertEqual(trained["completed_updates"], 4)

            profile = load_profile(Path(__file__).parents[2] / "examples/wm_calibration/configs/franka.json")
            with (
                patch.object(
                    franka, "Trajectories", side_effect=lambda *args, **kwargs: Data(True, int(args[1] != ("train",)))
                ),
                patch.object(franka, "ParamWorldModel", side_effect=model_factory),
                patch.object(franka, "assert_model_timing"),
                patch.object(franka, "fit_norms") as normalizers,
                patch.object(torch.optim, "Adam", wraps=torch.optim.Adam) as optimizer,
                patch.object(franka, "rmse_parts", side_effect=squared_parts),
                patch.object(franka, "source_identity", return_value={"fixture": True}),
                patch.object(franka, "runtime_signature", return_value={"device": "cpu"}),
                redirect_stdout(StringIO()),
            ):
                franka_overrides = {
                    key: value
                    for key, value in self._settings(norm_samples=3, fixed_steps=True).items()
                    if key not in ("lr_schedule", "warmup_updates")
                }
                trained = franka.train(
                    data="toy",
                    out=root / "franka-training",
                    profile=profile,
                    smoke=True,
                    overrides=franka_overrides,
                )
            self.assertEqual(normalizers.call_count, 1)
            self.assertEqual(optimizer.call_count, 1)
            self.assertEqual(normalizers.call_args.kwargs["seed"], 1)
            self.assertEqual(trained["completed_updates"], 4)
            for name in ("g1", "franka"):
                run = json.loads((root / f"{name}-training/run.json").read_text())
                self.assertEqual(run["settings"]["norm_seed"], 1)
                self.assertEqual(run["settings"]["eval_seed"], 12345)
                self.assertEqual(run["settings"]["eval_batch"], 4096)
                self.assertEqual(run["requested_updates"], 4)
                self.assertEqual(run["optimizer_updates"], 4)
                self.assertEqual(run["completed_updates"], 4)
                self.assertEqual(run["attempted_updates"], 4)
                self.assertTrue(run["fixed_steps"])
                self.assertFalse(run["early_stopping"])
                self.assertEqual(run["settings"]["lr_schedule"], "constant")
                self.assertEqual(run["settings"]["warmup_updates"], 0)
                self.assertFalse((root / f"{name}-training/.training.lock").exists())
