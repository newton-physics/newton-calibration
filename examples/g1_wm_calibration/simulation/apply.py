# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Write configs into a running scene, one config per environment."""

from __future__ import annotations

import numpy as np
import torch


def scene_values(native_env, body_index: list[int]) -> dict[str, torch.Tensor]:
    """What the simulation holds now, per environment: the 30 bodies' mass, CoM, 3x3 inertia; the joints'
    armature, Coulomb friction, viscous damping, PD gains; and the context's joint offsets."""
    robot = native_env.scene["robot"]
    command = native_env.command_manager.get_term("motion")
    d = robot.data
    t = lambda x: (x.torch if hasattr(x, "torch") else x).clone()  # noqa: E731
    return {
        "mass": t(d.body_mass)[:, body_index],
        "com": t(d.body_com_pos_b)[:, body_index],
        "inertia": t(d.body_inertia)[:, body_index].reshape(native_env.num_envs, len(body_index), 9),
        "armature": t(d.joint_armature),
        "friction": t(d.joint_friction_coeff),
        "damping": t(d.joint_viscous_friction_coeff),
        "kp": t(d.joint_stiffness),
        "kd": t(d.joint_damping),
        "offset": command.xi[:, 1:30].clone(),
    }


def apply_configs(native_env, phys: dict[str, np.ndarray], body_index: list[int], env_ids=None) -> None:
    """Write physical values (arrays with one row per environment in ``env_ids``) into the scene.

    The joint offsets go into the motion command's context xi[1:30], which the action adds to the joint targets
    and the observation subtracts from the joint positions.
    """
    robot = native_env.scene["robot"]
    command = native_env.command_manager.get_term("motion")
    device = native_env.device
    if env_ids is None:
        env_ids = torch.arange(native_env.num_envs, device=device)
    env_ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
    n = len(env_ids)
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    bodies = torch.as_tensor(body_index, device=device, dtype=torch.long)
    robot.set_masses_index(masses=f32(phys["mass"]).reshape(n, -1), body_ids=bodies, env_ids=env_ids)
    robot.set_coms_index(coms=f32(phys["com"]).reshape(n, -1, 3), body_ids=bodies, env_ids=env_ids)
    robot.set_inertias_index(inertias=f32(phys["inertia"]).reshape(n, -1, 9), body_ids=bodies, env_ids=env_ids)
    robot.write_joint_armature_to_sim_index(armature=f32(phys["armature"]).reshape(n, -1), env_ids=env_ids)
    robot.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=f32(phys["friction"]).reshape(n, -1), env_ids=env_ids
    )
    robot.write_joint_viscous_friction_coefficient_to_sim_index(
        joint_viscous_friction_coeff=f32(phys["damping"]).reshape(n, -1), env_ids=env_ids
    )
    command.xi[env_ids, 1:30] = f32(phys["offset"]).reshape(n, -1)


def rows(c: np.lib.npyio.NpzFile, index: np.ndarray) -> dict[str, np.ndarray]:
    """The physical values of configs ``index`` from configs.npz."""
    return {k: c[k][index] for k in ("mass", "com", "inertia", "armature", "friction", "damping", "offset")}
