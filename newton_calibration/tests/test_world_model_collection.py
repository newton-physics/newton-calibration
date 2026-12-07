# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check shared data generation independently of robot and simulator packages."""

# Optional runtimes load only at execution boundaries.
# ruff: noqa: PLC0415

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from newton_calibration.world_model import collect_world_model_data


class TestWorldModelCollection(unittest.TestCase):
    def test_collect_third_object_with_held_actions_and_unequal_terminals(self):
        """Collect a two-state object without a robot registry or Torch."""
        state = np.zeros((2, 2), dtype=np.float64)
        stored = [[row.copy()] for row in state]
        held, active_seen = [[], []], []

        def step(index, active):
            active_seen.append(active.tolist())
            action = np.full((2, 1), index + 1, dtype=np.int16)
            fine = []
            for _ in range(3):
                state[:] += action
                fine.append(state.copy())
            return {"states": np.stack(fine), "actions": action, "done": np.array([True, index == 2])}

        def write(index, packet, active, terminal, finite):
            self.assertTrue(finite.all())
            for env in np.flatnonzero(active):
                stored[env].extend(packet["states"][:, env].copy())
                held[env].extend([packet["actions"][env, 0]] * 3)

        receipt = collect_world_model_data(
            step, write, physics_dt=0.01, control_dt=0.03, max_control_steps=10, num_envs=2
        )
        self.assertEqual(active_seen, [[True, True], [False, True], [False, True]])
        self.assertEqual(receipt["control_steps"], 3)
        self.assertEqual(receipt["physics_steps_per_env"], 9)
        self.assertEqual(receipt["length"], [1, 3])
        self.assertFalse(receipt["truncated"])
        self.assertTrue(receipt["formal"])
        np.testing.assert_array_equal(np.asarray(stored[0])[:, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(np.diff(np.asarray(stored[1])[:, 0]), held[1])
        self.assertEqual(held[1], [1, 1, 1, 2, 2, 2, 3, 3, 3])

    def test_report_cap_as_truncated_and_finalize_writer_at_boundary(self):
        """Keep a simulation cap distinct from an episode termination."""
        written = []

        def step(index, active):
            return {"states": np.zeros((2, 1, 2)), "actions": np.zeros((1, 1)), "done": np.array([False])}

        receipt = collect_world_model_data(
            step,
            lambda index, packet, active, terminal, finite: written.append(terminal.tolist()),
            physics_dt=0.01,
            control_dt=0.02,
            max_control_steps=2,
            num_envs=1,
        )
        self.assertEqual(written, [[False], [True]])
        self.assertEqual(receipt["length"], [2])
        self.assertTrue(receipt["truncated"])
        self.assertFalse(receipt["formal"])
        empty = collect_world_model_data(
            lambda *_: self.fail("A zero cap must not step"),
            lambda *_: self.fail("A zero cap must not write"),
            physics_dt=0.01,
            control_dt=0.02,
            max_control_steps=0,
            num_envs=1,
        )
        self.assertTrue(empty["truncated"])
        self.assertEqual(empty["control_steps"], 0)

    def test_finalize_nonfinite_prefix_without_extending_failed_slot(self):
        """Expose only valid pairs before a nonfinite physics state."""
        stored, terminals = [[], []], []

        def step(index, active):
            states = np.full((3, 2, 2), index, dtype=np.float32)
            states[1, 0, 0] = np.nan
            return {"states": states, "actions": np.ones((2, 1)), "done": np.array([False, index == 1])}

        def write(index, packet, active, terminal, finite):
            terminals.append(terminal.tolist())
            for env in np.flatnonzero(active):
                for substep in range(3):
                    if not finite[substep, env]:
                        break
                    stored[env].append(packet["states"][substep, env].copy())

        receipt = collect_world_model_data(
            step,
            write,
            physics_dt=0.01,
            control_dt=0.03,
            max_control_steps=4,
            num_envs=2,
        )
        self.assertEqual(terminals, [[True, False], [False, True]])
        self.assertEqual(list(map(len, stored)), [1, 6])
        self.assertEqual(receipt["failed"], [True, False])
        self.assertEqual(receipt["length"], [1, 2])
        self.assertEqual(receipt["physics_length"], [1, 6])
        self.assertTrue(receipt["formal"])

    def test_reject_bad_timing_and_packet_shapes(self):
        """Reject invalid generation packets before persisting them."""
        valid = {"states": np.zeros((2, 1, 2)), "actions": np.zeros((1, 1)), "done": np.array([True])}
        defaults = {"physics_dt": 0.01, "control_dt": 0.02, "max_control_steps": 1, "num_envs": 1}
        for changes in ({"control_dt": 0.025}, {"physics_dt": 0}, {"max_control_steps": -1}, {"num_envs": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                collect_world_model_data(
                    lambda *_: valid, lambda *_: self.fail("Unexpected write"), **(defaults | changes)
                )
        for changes in (
            {"states": np.zeros((1, 1, 2))},
            {"actions": np.zeros((2, 1))},
            {"done": np.array([1])},
        ):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                collect_world_model_data(
                    lambda *_, changes=changes: valid | changes, lambda *_: self.fail("Unexpected write"), **defaults
                )

    def test_ignore_padded_slots_and_nonfinite_actions(self):
        """Exclude padding and terminate a nonfinite held action without writing pairs."""
        finite_seen = []
        receipt = collect_world_model_data(
            lambda *_: {
                "states": np.ones((2, 2, 3)),
                "actions": np.full((2, 1), np.inf),
                "done": np.zeros(2, dtype=bool),
            },
            lambda index, packet, active, terminal, finite: finite_seen.append((active.tolist(), finite.tolist())),
            physics_dt=0.01,
            control_dt=0.02,
            max_control_steps=4,
            num_envs=2,
            finished=np.array([False, True]),
        )
        self.assertEqual(finite_seen, [([True, False], [[False, False], [False, False]])])
        self.assertEqual(receipt["length"], [1, 0])
        self.assertEqual(receipt["physics_length"], [0, 0])
        self.assertEqual(receipt["failed"], [True, False])
        self.assertTrue(receipt["formal"])

    def test_keep_failure_flag_separate_from_episode_termination(self):
        """Allow an adapter to mark a failure before its actual terminal control."""
        receipt = collect_world_model_data(
            lambda index, active: {
                "states": np.zeros((1, 1, 1)),
                "actions": np.zeros((1, 1)),
                "done": np.array([index == 1]),
                "failed": np.array([index == 0]),
            },
            lambda *_: None,
            physics_dt=0.01,
            control_dt=0.01,
            max_control_steps=3,
            num_envs=1,
        )
        self.assertEqual(receipt["length"], [2])
        self.assertEqual(receipt["failed"], [True])
        self.assertTrue(receipt["formal"])

    def test_reject_state_dimensions_changing_between_steps(self):
        """Keep state and action layouts fixed throughout collection."""
        with self.assertRaisesRegex(ValueError, "dimensions changed"):
            collect_world_model_data(
                lambda index, active: {
                    "states": np.zeros((2, 1, index + 1)),
                    "actions": np.zeros((1, 1)),
                    "done": np.array([False]),
                },
                lambda *_: None,
                physics_dt=0.01,
                control_dt=0.02,
                max_control_steps=2,
                num_envs=1,
            )


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch adapters")
class TestWorldModelCollectionAdapters(unittest.TestCase):
    def test_go2_adapter_uses_shared_generation_and_preserves_terminal_fine_state(self):
        """Write complete 2 ms prefixes and held actions through the Go2 adapter."""
        import torch

        from examples.go2_wm_calibration import collection

        class Sim:
            physics_dt, control_dt, num_envs, torch_device = 0.002, 0.02, 2, "cpu"

            def __init__(self):
                self.state = torch.zeros((2, 37))
                self.state[:, 6] = 1
                self.controls = 0

            def set_theta(self, theta):
                pass

            def reset(self, **kwargs):
                pass

            def get_state(self):
                return self.state

            def step(self, action, *, return_fine=False):
                fine = self.state[:, None].repeat(1, 10, 1)
                fine[:, :, 0] = self.controls * 10 + torch.arange(1, 11)
                self.controls += 1
                self.state.copy_(fine[:, -1])
                return self.state, fine

            def failed(self):
                return torch.tensor([self.controls == 1, False])

        class Policy:
            def act(self, state, commands, *, step, previous_action):
                return torch.full((2, 12), step + 1, dtype=torch.float32)

        plans = [
            {
                "metadata": {
                    "episode_id": f"episode_{index}",
                    "config_id": 0,
                    "split": "train",
                    "command_id": f"command_{index}",
                    "seed": index,
                    "physics_steps": 20,
                    "burnin_controls": 0,
                },
                "commands": np.array([[index, 0, 0], [index + 1, 0, 0]], dtype=np.float32),
            }
            for index in range(2)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(collection, "collect_world_model_data", wraps=collect_world_model_data) as shared:
                collection.collect_plan(Sim(), Policy(), plans, np.zeros((1, 1)), [0], root, kind="target", protocol={})
            shared.assert_called_once()
            records = json.loads((root / "manifest.json").read_text())["episodes"]
            self.assertEqual([row["steps"] for row in records], [10, 20])
            self.assertEqual([row["failed"] for row in records], [True, False])
            for index, record in enumerate(records):
                steps = record["steps"]
                states = np.load(root / record["states"], allow_pickle=False)
                actions = np.load(root / record["actions"], allow_pickle=False)
                np.testing.assert_array_equal(states[: steps + 1, 0], np.arange(steps + 1))
                np.testing.assert_array_equal(actions[:steps, 0], np.repeat(np.arange(1, steps // 10 + 1), 10))
                np.testing.assert_array_equal(
                    np.load(root / record["commands"], allow_pickle=False)[: steps // 10],
                    plans[index]["commands"][: steps // 10],
                )

    def test_g1_adapter_preserves_reset_callback_and_policy_order(self):
        """Keep G1 reset ordering and every terminal physics state in shared collection."""
        import torch

        from examples.g1_wm_calibration.simulation import rollout

        events, capture = [], SimpleNamespace(latest={"s": torch.zeros((2, 71))})
        robot_data = SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=torch.zeros((2, 7))),
            root_link_vel_w=SimpleNamespace(torch=torch.zeros((2, 6))),
            joint_pos=SimpleNamespace(torch=torch.zeros((2, 29))),
            joint_vel=SimpleNamespace(torch=torch.zeros((2, 29))),
        )

        class Scene(dict):
            def update(self, dt):
                events.append("physics")
                robot_data.root_link_pose_w.torch[:, 0] += 1

        command = SimpleNamespace(
            cfg=SimpleNamespace(),
            origins=torch.zeros((2, 3)),
            motion=SimpleNamespace(names=["short", "long"], clip_len=torch.tensor([1, 2])),
        )
        scene = Scene(robot=SimpleNamespace(data=robot_data))
        original_update = scene.update
        native = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda _: command),
            recorder_manager=SimpleNamespace(get_term=lambda _: capture),
            num_envs=2,
            device="cpu",
            physics_dt=0.002,
            step_dt=0.02,
            cfg=SimpleNamespace(decimation=10, sim=SimpleNamespace(physics=SimpleNamespace(num_substeps=1))),
            scene=scene,
        )

        class Env:
            def reset(self):
                events.append("reset")
                self.controls = 0
                robot_data.root_link_pose_w.torch.zero_()
                return {"policy": None, "goal": None}, {}

            def step(self, action):
                events.append("step")
                for _ in range(10):
                    scene.update(0.002)
                self.controls += 1
                capture.latest.update(
                    a=action.clone(),
                    done=torch.tensor([self.controls >= 1, self.controls >= 2]),
                    term=torch.tensor([False, False]),
                )
                return {"policy": None, "goal": None}, None, None, None, None

        def policy(obs, goal):
            events.append("policy")
            return torch.full((2, 29), events.count("policy"), dtype=torch.float32)

        with patch.object(rollout, "collect_world_model_data", wraps=collect_world_model_data) as shared:
            result = rollout.play_fine(Env(), native, policy)
        shared.assert_called_once()
        self.assertEqual(events[:2], ["reset", "step"])
        self.assertEqual(events[12:15], ["reset", "policy", "step"])
        self.assertEqual(events.count("policy"), 2)
        self.assertEqual(events.count("physics"), 30)
        self.assertEqual(scene.update, original_update)
        self.assertEqual(result["length"].tolist(), [1, 2])
        self.assertEqual(result["physics_step_trace"]["total_callback_count"], 20)
        self.assertTrue(result["collection_trace"]["formal"])
        np.testing.assert_array_equal(result["states"][:, 0, 0], np.arange(21))
        np.testing.assert_array_equal(result["actions"][:, 0, 0], [1, 2])
