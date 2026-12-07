# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Create the supplied NeRD checkpoint's custom Isaac Lab tracking task.

The runtime must provide the G1 tracking task, transition recorder, NeRD
controller, and Newton backend used by the checkpoint. Asset paths are explicit;
the example never imports code from another calibration workspace.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path

from .timing import PhysicsTiming


def create_parser(description: str) -> argparse.ArgumentParser:
    """Build stage arguments without importing the optional simulation runtime."""
    parser = argparse.ArgumentParser(description=description, conflict_handler="resolve")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Native proprioceptive NeRD checkpoint.")
    parser.add_argument("--usd", type=Path, required=True, help="Nominal G1 29-DoF USD asset.")
    parser.add_argument("--mjcf", type=Path, required=True, help="G1 29-DoF kinematics MJCF.")
    parser.add_argument("--motions", type=Path, required=True, help="LAFAN1 G1 motion directory.")
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    return parser


def parse_runtime_args(parser: argparse.ArgumentParser, argv: list[str] | None = None):
    """Add the installed task's playback/launcher options, then parse its presets."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        from isaaclab.app import add_launcher_args  # noqa: PLC0415
        from isaaclab_rl.entrypoints.common import add_common_play_args  # noqa: PLC0415
        from isaaclab_tasks.utils import setup_preset_cli  # noqa: PLC0415
    except ImportError as error:
        if "--help" in argv or "-h" in argv:
            return parser.parse_args(argv)
        raise RuntimeError(
            "Run this stage with the custom Isaac Lab / NeRD runtime Python and runtime root."
        ) from error
    add_common_play_args(
        parser, agent_default="supermimic_cfg_entry_point", agent_help="SuperMimic agent configuration."
    )
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser, argv)
    if overrides:
        parser.error(f"Unexpected overrides: {overrides}")
    return args


def runtime_input_manifest(args) -> tuple[dict, dict]:
    """Fingerprint controller, kinematics, full USD asset, and actual motion files."""
    from ..artifacts import sha256_file  # noqa: PLC0415

    motion_files = {
        path.relative_to(args.motions).as_posix(): sha256_file(path)
        for path in sorted((*args.motions.rglob("*.csv"), *args.motions.rglob("*.npy")))
    }
    if not motion_files:
        raise ValueError("The motion directory contains no CSV or NumPy motion inputs")
    asset_files = {
        path.relative_to(args.usd.parent).as_posix(): sha256_file(path)
        for path in sorted(args.usd.parent.rglob("*"))
        if path.is_file()
    }

    def manifest_sha256(files):
        return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    return {
        "controller": sha256_file(args.checkpoint),
        "usd": sha256_file(args.usd),
        "mjcf": sha256_file(args.mjcf),
        "motions": manifest_sha256(motion_files),
        "asset_tree": manifest_sha256(asset_files),
    }, {"motions": motion_files, "asset_tree": asset_files}


def require_motion_order(native, expected: list[str]) -> None:
    """Bind environment slots to the exact clip order used by the data and probe."""
    actual = list(native.command_manager.get_term("motion").motion.names)
    if actual != expected:
        raise ValueError("Instantiated runtime motion names/order differ from the source probe")


def simulator_timing_evidence(native, timing: PhysicsTiming) -> dict:
    """Verify backend accessors and one solver step per recorded physics step."""
    if (
        not math.isclose(float(native.physics_dt), timing.physics_dt, rel_tol=0, abs_tol=1e-9)
        or not math.isclose(float(native.step_dt), timing.control_dt, rel_tol=0, abs_tol=1e-9)
        or native.cfg.decimation != timing.control_stride
        or native.cfg.sim.physics.num_substeps != 1
    ):
        raise ValueError("Instantiated simulator timing differs from the requested physics/control dt")
    manager = getattr(getattr(native, "sim", None), "backend_manager", None)
    backend = {}
    for name in ("get_solver_dt", "get_physics_dt"):
        getter = getattr(manager, name, None)
        if callable(getter):
            value = float(getter())
            backend[name] = value
            if not math.isclose(value, timing.physics_dt, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Backend {name}={value} differs from requested physics_dt={timing.physics_dt}")
    handles = getattr(native, "_physics_handles_decimation", None)
    if handles is None and callable(getattr(manager, "handles_decimation", None)):
        handles = bool(manager.handles_decimation())
    return {
        "physics_dt": float(native.physics_dt),
        "control_dt": float(native.step_dt),
        "control_stride": int(native.cfg.decimation),
        "solver_substeps": int(native.cfg.sim.physics.num_substeps),
        "backend_manager_available": manager is not None,
        "backend_getters": backend,
        "physics_handles_decimation": None if handles is None else bool(handles),
    }


@contextlib.contextmanager
def session(args, num_envs: int, *, usd_path: Path | str | None = None, armature_from_usd: bool = False):
    """Yield environment, native task, checkpoint, and configuration in play mode.

    Keep the checkpoint's 20 ms controller period, split into ten 2 ms Newton
    steps with one solver substep each. The task's evaluation mode disables
    observation noise and retains nominal controller gains.
    """
    import torch  # noqa: PLC0415
    from isaaclab.app import launch_simulation  # noqa: PLC0415
    from isaaclab.utils import update_from_dict  # noqa: PLC0415
    from isaaclab_rl.entrypoints.common import (  # noqa: PLC0415
        apply_env_overrides,
        create_isaaclab_env,
        scoped_torch_backend_flags,
    )
    from isaaclab_tasks.contrib.g1_tracking.g1_tracking_env_cfg import TransitionRecorderCfg  # noqa: PLC0415
    from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

    timing = PhysicsTiming(args.physics_dt, args.control_dt)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = checkpoint["task"]
    env_cfg, _ = resolve_task_config(task, None, overrides=[])
    env_cfg.recorders.transition = TransitionRecorderCfg()
    update_from_dict(env_cfg, checkpoint["env_cfg"])
    args.num_envs = num_envs
    apply_env_overrides(args, env_cfg)
    env_cfg.scene.robot.spawn.usd_path = str(usd_path or args.usd)
    env_cfg.commands.motion.kinematics_path = str(args.mjcf)
    env_cfg.commands.motion.motion_dir = str(args.motions)
    if armature_from_usd:
        env_cfg.scene.robot.actuators["joints"].armature = None
    if args.seed is not None:
        env_cfg.seed = args.seed
    original_control_dt = env_cfg.sim.dt * env_cfg.decimation
    if not math.isclose(original_control_dt, timing.control_dt, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Checkpoint controller period {original_control_dt} differs from {timing.control_dt}")
    env_cfg.decimation = timing.control_stride
    env_cfg.sim.dt = timing.physics_dt
    env_cfg.sim.render_interval = timing.control_stride
    env_cfg.sim.physics.num_substeps = 1
    env_cfg.play_mode()
    torch.manual_seed(env_cfg.seed)
    with (
        scoped_torch_backend_flags(
            cuda_matmul_allow_tf32=False, cudnn_allow_tf32=True, cudnn_deterministic=False, cudnn_benchmark=False
        ),
        launch_simulation(env_cfg, args),
    ):
        env = create_isaaclab_env(task, env_cfg, args, convert_marl_to_single_agent=False)
        try:
            native = env.unwrapped
            native._g1_sysid_timing_evidence = simulator_timing_evidence(native, timing)
            yield env, native, checkpoint, env_cfg
        finally:
            env.close()


def load_policy(checkpoint: dict, native_env, env_cfg):
    """Restore the checkpoint's proprioceptive NeRD controller in evaluation mode."""
    import torch  # noqa: PLC0415
    from isaaclab_rl.supermimic.networks import Policy  # noqa: PLC0415

    if "vwm" in checkpoint or any(key.startswith("image.") for key in checkpoint["pi"]):
        raise RuntimeError("This example accepts the proprioceptive NeRD controller only")
    command = native_env.command_manager.get_term("motion")
    agent = checkpoint["agent_cfg"]
    dtype = torch.bfloat16 if agent["amp"] == "bf16" else None
    goal_mode = agent.get("actor_goal_mode", "task")
    goal_frames = (
        agent.get("actor_goal_frames", 10) if goal_mode == "reference" else env_cfg.commands.motion.goal_frames
    )
    goal_dim = (
        command.motion.reference_goal_dim if goal_mode == "reference" else command.motion.goal_dim
    ) * goal_frames
    policy = Policy(command.mdp.obs_dim, goal_dim, hist=env_cfg.observations.policy.history_length, amp_dtype=dtype).to(
        native_env.device
    )
    policy.load_state_dict(checkpoint["pi"])
    policy.actor_goal_mode, policy.actor_goal_frames, policy.encoder_input = goal_mode, goal_frames, "depth"
    return policy.eval()
