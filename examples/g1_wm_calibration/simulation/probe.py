# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Probe bodies, inertias, joints, clips, and timing of the supplied G1 task."""

from __future__ import annotations

from pathlib import Path

from ..artifacts import write_json
from ._artifacts import require_empty
from .session import create_parser as _runtime_parser
from .session import parse_runtime_args, session, simulator_timing_evidence
from .timing import PhysicsTiming


def values(obj, name):
    try:
        value = getattr(obj, name, None)
    except Exception as error:
        return f"unavailable: {type(error).__name__}"
    if value is None:
        return None
    tensor = value.torch if hasattr(value, "torch") else value
    try:
        return tensor[0].detach().cpu().tolist()
    except Exception as error:
        return f"{type(tensor)}: {error}"


def create_parser():
    parser = _runtime_parser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None):
    args = parse_runtime_args(create_parser(), argv)
    timing = PhysicsTiming(args.physics_dt, args.control_dt)
    require_empty([args.out])
    with session(args, num_envs=2) as (_env, native, checkpoint, _env_cfg):
        robot = native.scene["robot"]
        data = robot.data
        command = native.command_manager.get_term("motion")
        keys = sorted(
            name
            for name in dir(data)
            if any(
                part in name
                for part in ("mass", "inertia", "com", "armature", "friction", "damping", "stiffness", "effort")
            )
            and "tendon" not in name
        )
        info = {
            "task": checkpoint["task"],
            "iteration": checkpoint.get("iteration"),
            "checkpoint_keys": sorted(checkpoint),
            "num_bodies": robot.num_bodies,
            "body_names": list(robot.body_names),
            "joint_names": list(robot.joint_names),
            "data_keys": keys,
            "xi_dim": int(command.xi.shape[1]),
            "xi_env0": command.xi[0].tolist(),
            "state_dim": int(command.mdp.state_dim),
            "obs_dim": int(command.mdp.obs_dim),
            "clips": list(command.motion.names),
            "clip_len": command.motion.clip_len.tolist(),
            "step_dt": native.step_dt,
            "physics_dt": native.physics_dt,
            "timing": timing.to_dict(),
            "actual_timing": simulator_timing_evidence(native, timing),
        }
        if info["state_dim"] != 71 or len(info["joint_names"]) != 29 or len(info["clips"]) != 40:
            raise ValueError("Expected 71-state, 29-action G1 tracking task with 40 motion clips")
        for name in keys:
            if name.startswith(("default_", "body_", "joint_")) and not name.endswith(("_w", "_acc")):
                info[name] = values(data, name)
        model = command.physics.get_model()
        for name in (
            "body_mass",
            "body_com",
            "body_inertia",
            "joint_armature",
            "joint_friction",
            "joint_damping",
            "joint_target_ke",
            "joint_target_kd",
            "joint_effort_limit",
        ):
            try:
                value = command.robot_view.get_attribute(name, model)
                info[f"view:{name}"] = {"shape": list(value.shape), "env0": value.numpy()[0].tolist()}
            except Exception as error:
                info[f"view:{name}"] = str(error)
        write_json(args.out, info)
    print("PROBE_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
