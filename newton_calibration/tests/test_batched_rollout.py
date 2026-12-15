# SPDX-FileCopyrightText: Copyright (c) 2026 Lightwheel
# SPDX-License-Identifier: Apache-2.0

"""The batched Rollout path: one BatchEnvironment per experiment, repeat and chunk of trials."""

import unittest
from dataclasses import replace
from itertools import product
from threading import Barrier, get_ident
from unittest import mock

import numpy as np

from newton_calibration import Asset, BatchEnvironment, Rollout, SimulationError, Trace
from newton_calibration.examples import (
    BatchedOscillatorAsset,
    OscillatorBatchEnvironment,
    OscillatorEnvironment,
    make_tuning,
)
from newton_calibration.tests.unittest_utils import TempPathTestCase


class _BatchOnlyOscillator(Asset):
    def create_batch_environment(self, template, parameter_values, experiment_settings):
        return OscillatorBatchEnvironment(parameter_values, template.numeric_settings["dt"], experiment_settings)


def _rollout_inputs(tmp_path, **kwargs):
    tuning = make_tuning("oscillator", tmp_path, optimizer="grid", **kwargs)
    tuning.template.freeze()
    grid = np.array(list(product(np.linspace(0, 1, 3), repeat=2)))
    values = tuning.parameters.decode(grid)
    trials = [(f"t{i}", tuning.parameters.as_dict(v)) for i, v in enumerate(values)]
    trials.insert(2, ("bad", None))
    return tuning, trials, tuning.evidence.train_data


def _episodes(tuning, trials, experiments):
    return tuning.rollout.execute_batch(tuning.template, tuning.asset, trials, experiments)


class TestBatchedRollout(TempPathTestCase):
    def test_one_member_batch(self):
        """Use the same factory and result shape for a single candidate."""
        tuning, _, experiments = _rollout_inputs(self.tmp_path)
        asset = _BatchOnlyOscillator(tuning.asset.baseline_parameters)
        exp = experiments[0]
        batch = tuning.template.instantiate_batch(asset, [asset.baseline_parameters], exp)
        try:
            self.assertIsInstance(batch, BatchEnvironment)
            self.assertEqual(
                list(batch.applied_parameters), [{**tuning.template.fixed_parameters, **asset.baseline_parameters}]
            )
            (trace,) = batch.run(exp.times, seed=17, deadline=None)
            self.assertIsInstance(trace, Trace)
        finally:
            batch.close()

    def test_empty_batch(self):
        """Reject empty direct requests and skip chunks without valid trials."""
        tuning, _, experiments = _rollout_inputs(self.tmp_path)
        with self.assertRaisesRegex(ValueError, "at least one candidate"):
            tuning.template.instantiate_batch(tuning.asset, [], experiments[0])
        with mock.patch.object(tuning.asset, "create_batch_environment") as factory:
            episodes = _episodes(tuning, [("bad", None)], experiments[:1])
            factory.assert_not_called()
        self.assertEqual([e.status for e in episodes], ["invalid_parameters"])

    def test_asset_requires_batch_factory(self):
        """Reject assets that cannot create a batch at construction time."""
        with self.assertRaisesRegex(TypeError, "create_batch_environment"):
            Asset({})

    def test_invalid_workers(self):
        """Reject nonpositive or noninteger worker counts."""
        for workers in (0, -1, 2.5, True):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "workers"):
                OscillatorEnvironment([{}], 0.01, {}, workers=workers)

    def test_threaded_backend_runs_independent_members(self):
        """Run two CPU workers per three-member chunk and isolate physical failures."""
        tuning, trials, experiments = _rollout_inputs(self.tmp_path, workers=2, worlds=3)
        live = [t for t in trials if t[1] is not None][:4]
        exp = replace(experiments[0], repeats=2)
        barrier = Barrier(2, timeout=5)
        calls = []
        original = OscillatorEnvironment.run_member

        def run_member(env, index, times, *, seed, deadline):
            calls.append((len(env.applied_parameters), index, seed, get_ident()))
            if len(env.applied_parameters) == 3 and index < 2:
                barrier.wait()
            if index == 1:
                raise SimulationError("member diverged")
            return original(env, index, times, seed=seed, deadline=deadline)

        with mock.patch.object(OscillatorEnvironment, "run_member", run_member):
            episodes = _episodes(tuning, live, [exp])
        self.assertEqual([e.key for e in episodes], [(tid, exp.id, repeat) for tid, _ in live for repeat in range(2)])
        self.assertEqual(
            [e.status for e in episodes], ["completed"] * 2 + ["numerical_failure"] * 2 + ["completed"] * 4
        )
        for seed in (1, 2):
            self.assertEqual(sorted(n for n, _, s, _ in calls if s == seed), [1, 3, 3, 3])
            self.assertEqual(len({tid for n, _, s, tid in calls if s == seed and n == 3}), 2)
            self.assertEqual([tid for n, _, s, tid in calls if s == seed and n == 1], [get_ident()])

    def test_threaded_batch_cleanup_on_error(self):
        """Propagate timeouts and implementation errors and close each failed batch."""
        tuning, trials, experiments = _rollout_inputs(self.tmp_path, workers=2)
        for error, status in [(TimeoutError(), "timeout"), (ValueError(), "execution_error")]:
            with (
                self.subTest(status=status),
                mock.patch.object(OscillatorEnvironment, "run_member", side_effect=error),
                mock.patch.object(OscillatorEnvironment, "close") as close,
            ):
                episodes = _episodes(tuning, trials[:2], experiments[:1])
                self.assertEqual([e.status for e in episodes], [status] * 2)
                close.assert_called_once_with()

    def test_batched_matches_threaded(self):
        """Compare vectorized and threaded batches, including invalid candidates."""
        threaded, trials, experiments = _rollout_inputs(self.tmp_path / "threaded", workers=3)
        batched, _, _ = _rollout_inputs(self.tmp_path / "batched")
        batched.asset = _BatchOnlyOscillator(batched.asset.baseline_parameters)
        a = _episodes(threaded, trials, experiments)
        b = _episodes(batched, iter(trials), iter(experiments))
        self.assertEqual([e.key for e in a], [e.key for e in b])
        self.assertEqual([e.status for e in a], [e.status for e in b])
        for x, y in zip(a, b, strict=True):
            self.assertEqual(x.applied_parameters, y.applied_parameters)
            if x.status == "completed":
                np.testing.assert_allclose(x.trace.values, y.trace.values, rtol=0, atol=0)
                np.testing.assert_allclose(x.trace.times, y.trace.times, rtol=0, atol=0)
        self.assertEqual(
            [e.status for e in b if e.trial_id == "bad"],
            ["invalid_parameters"] * len(experiments),
        )

    def test_worlds_splits_a_generation_without_changing_results(self):
        """Chunking a generation into several batch environments does not change any episode."""
        whole, trials, experiments = _rollout_inputs(self.tmp_path / "whole")
        chunked, _, _ = _rollout_inputs(self.tmp_path / "chunked", worlds=4)
        self.assertEqual(chunked.rollout.worlds, 4)
        a, b = _episodes(whole, trials, experiments), _episodes(chunked, trials, experiments)
        for x, y in zip(a, b, strict=True):
            self.assertEqual((x.key, x.status), (y.key, y.status))
            if x.status == "completed":
                np.testing.assert_allclose(x.trace.values, y.trace.values, rtol=0, atol=0)

    def test_failing_member_fails_alone(self):
        """A SimulationError in one member's slot marks only that episode as a numerical failure."""

        class OneBadMember(OscillatorBatchEnvironment):
            def run(self, times, *, seed, deadline):
                results = super().run(times, seed=seed, deadline=deadline)
                results[1] = SimulationError("member diverged")
                return results

        class OneBadAsset(BatchedOscillatorAsset):
            def create_batch_environment(self, template, parameter_values, experiment_settings):
                return OneBadMember(parameter_values, template.numeric_settings["dt"], experiment_settings)

        tuning, trials, experiments = _rollout_inputs(self.tmp_path)
        tuning.asset = OneBadAsset(tuning.asset.baseline_parameters)
        live = [t for t in trials if t[1] is not None]
        episodes = _episodes(tuning, live, experiments[:1])
        self.assertEqual(
            [e.status for e in episodes],
            ["completed", "numerical_failure"] + ["completed"] * (len(live) - 2),
        )
        self.assertEqual(episodes[1].error, "member diverged")
        self.assertIsNone(episodes[1].trace)

    def test_readback_mismatch_fails_the_chunk(self):
        """A wrong readback in one member fails every episode of its chunk, and the run fails."""

        class WrongReadback(OscillatorBatchEnvironment):
            def __init__(self, parameters, dt, settings):
                super().__init__(parameters, dt, settings)
                self.applied_parameters[0] = {**self.applied_parameters[0], "stiffness": 999.0}

        class WrongAsset(BatchedOscillatorAsset):
            def create_batch_environment(self, template, parameter_values, experiment_settings):
                return WrongReadback(parameter_values, template.numeric_settings["dt"], experiment_settings)

        tuning, trials, experiments = _rollout_inputs(self.tmp_path / "chunk")
        tuning.asset = WrongAsset(tuning.asset.baseline_parameters)
        live = [t for t in trials if t[1] is not None]
        episodes = _episodes(tuning, live, experiments[:1])
        self.assertEqual({e.status for e in episodes}, {"execution_error"})
        for e in episodes:
            self.assertIn("readback", e.error)

        run = make_tuning("oscillator", self.tmp_path / "run", optimizer="grid")
        run.asset = WrongAsset(run.asset.baseline_parameters)
        result = run.run()
        self.assertEqual(result.acceptance, "run_failed")

    def test_batched_oscillator_run_is_accepted(self):
        """The full lifecycle accepts the batched oscillator and matches the CPU run."""
        single = make_tuning("oscillator", self.tmp_path / "single", optimizer="grid", workers=1)
        batched = make_tuning("oscillator", self.tmp_path / "batched", optimizer="grid", worlds=16)
        a, b = single.run(), batched.run()
        self.assertEqual(b.acceptance, "accepted", batched.state.errors)
        self.assertEqual(a.parameters, b.parameters)
        for x, y in zip(single.state.batch_history, batched.state.batch_history, strict=True):
            self.assertEqual(x["trial_ids"], y["trial_ids"])
            np.testing.assert_allclose(x["objectives"], y["objectives"], rtol=0, atol=0)

    def test_rollout_rejects_bad_worlds(self):
        """worlds must be None or a positive integer."""
        for worlds in (0, -1, 2.5, True):
            with self.subTest(worlds=worlds), self.assertRaises(ValueError):
                Rollout(worlds=worlds)

    def test_invalid_batch_result_is_an_execution_error(self):
        """Reject invalid results for the whole chunk."""
        tuning, trials, experiments = _rollout_inputs(self.tmp_path)
        live = [trial for trial in trials if trial[1] is not None]
        with mock.patch.object(
            OscillatorBatchEnvironment,
            "run",
            lambda self, *args, **kwargs: [None] * len(self.applied_parameters),
        ):
            episodes = _episodes(tuning, live, experiments[:1])
        self.assertTrue(episodes)
        for e in episodes:
            self.assertEqual(e.status, "execution_error")
            self.assertIsNone(e.trace)


if __name__ == "__main__":
    unittest.main(verbosity=2)
