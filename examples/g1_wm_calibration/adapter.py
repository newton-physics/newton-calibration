# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Adapt the G1 example to the robot-independent world-model workflow."""

import json
import math
from pathlib import Path


def default_profile() -> dict:
    """Read the example-owned G1 configuration without loading the runtime."""
    path = Path(__file__).parents[1] / "wm_calibration/configs/g1.json"
    return json.loads(path.read_text())


def validate_profile(profile: dict) -> None:
    """Enforce the retained G1 model, recording, and split contracts."""
    robot = profile["robot"]
    expected = {
        "name": "g1",
        "joint_count": 29,
        "state_dim": 71,
        "parameter_dim": 326,
        "sensor_channels": [61, 70],
        "loss_denominator": 70,
    }
    if any(robot.get(key) != value for key, value in expected.items()):
        raise ValueError("The G1 example requires its 29-joint, state71, theta326, sensor61/70 layout")
    for key, expected_value in (("physics_dt", 0.002), ("control_dt", 0.02)):
        if not math.isclose(profile["timing"][key], expected_value, rel_tol=0, abs_tol=1e-12):
            raise ValueError("The selected G1 example requires 2 ms observations and 20 ms controls")
    heldout = ["walk1_subject1", "run1_subject2", "dance2_subject1", "jumps1_subject1"]
    dataset = profile["dataset"]
    if dataset.get("count") != 5 or dataset.get("robots") != list(range(5)):
        raise ValueError("The retained G1 example requires its five target configurations")
    if profile["evaluation"]["rotations"] != 3:
        raise ValueError("The G1 example requires three independent physical evaluation rotations")
    if dataset.get("development_windows") != 288 or dataset.get("heldout_clips") != heldout:
        raise ValueError("The G1 example requires its fixed development windows and held-out clips")
    if dataset.get("train_offsets") != [0, 1, 2, 3]:
        raise ValueError("The G1 example collects four world-model offsets")


def commands(stage: str, args, profile: dict) -> list[list[str]]:
    """Build the existing G1 commands with the selected effective profile."""
    from .run import stage_commands  # noqa: PLC0415

    validate_profile(profile)
    return stage_commands(args, stage)


def runtime_environment(args=None, profile=None) -> dict[str, str]:
    """Activate the example-owned Isaac Lab task overlay in G1 subprocesses."""
    from .run import runtime_environment as environment  # noqa: PLC0415

    return environment()


def execute(stage: str, args, profile: dict):
    """Launch a G1 stage in the configured runtime and retain its stage log."""
    from .run import execute_stage  # noqa: PLC0415

    validate_profile(profile)
    return execute_stage(args, stage)
