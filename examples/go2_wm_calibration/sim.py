# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Pure Newton / SolverMuJoCo vectorized flat-ground Go2 plant.

Canonical state37 = [root-link xyz, quaternion xyzw, root-link world velocity,
world angular velocity, encoder joint q12, joint dq12]. Newton's FREE-joint
linear velocity is COM velocity; get_state/set_state explicitly translate it.
Raw actions are held for one control interval (ten 2 ms steps by default).
"""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp

from .geometry import quat_rotate, quat_rotate_inverse, yaw_quaternion
from .params import BODIES, DIM, JOINTS, NJ, Ideal, triangle_ok

PHYSICS_DT = 0.002
CONTROL_DT = 0.020
SUBSTEPS = 10
HOME_POSITION = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], np.float32)
HOME = HOME_POSITION
POSITION_KP, POSITION_KD, ACTION_SCALE = 50.0, 1.0, 0.25
BASE_HEIGHT = 0.40
GROUND_FRICTION = 0.8
CONTACTS_PER_ENV, CONSTRAINTS_PER_ENV = 256, 512
FAILURE_RULES = {
    "nonfinite_state": True,
    "min_base_height_m": 0.12,
    "max_base_height_m": 0.8,
    "min_up_dot_world_z": 0.35,
    "solver_overflow": True,
}


def _ordered(method):
    """Order Torch views and Newton kernels without device-wide synchronization."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._stream_context():
            return method(self, *args, **kwargs)

    return wrapped


def _single_world(asset_root=None):
    newton.use_coord_layout_targets = True
    if asset_root is None:
        asset = Path(newton.utils.download_asset("unitree_go2")) / "usd" / "go2.usda"
    else:
        root = Path(asset_root)
        candidates = (root, root / "usd/go2.usda", root / "unitree_go2/usd/go2.usda")
        asset = next((path for path in candidates if path.is_file()), None)
        if asset is None:
            raise FileNotFoundError(f"No Go2 USD asset under {root}")
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.default_joint_cfg = newton.ModelBuilder.JointDofConfig(armature=0.1, limit_ke=100.0, limit_kd=1.0)
    b.default_shape_cfg.ke, b.default_shape_cfg.kd = 5e4, 5e2
    b.default_shape_cfg.kf, b.default_shape_cfg.mu = 1e3, GROUND_FRICTION
    b.add_usd(
        str(asset),
        xform=wp.transform(wp.vec3(0.0, 0.0, BASE_HEIGHT)),
        collapse_fixed_joints=False,
        enable_self_collisions=False,
        joint_ordering="dfs",
        load_visual_shapes=False,
    )
    b.approximate_meshes("convex_hull")
    if (b.joint_coord_count, b.joint_dof_count) != (19, 18):
        raise RuntimeError("Go2 asset coordinate layout changed")
    names = [str(s).split("/")[-1] for s in b.body_label]
    indices = [names.index(s) for s in BODIES]
    joint_names = [
        str(s).split("/")[-1]
        for s, k in zip(b.joint_label, b.joint_type, strict=False)
        if k == newton.JointType.REVOLUTE
    ]
    if tuple(joint_names) != JOINTS:
        raise RuntimeError(f"Go2 asset joint order changed: {joint_names}")
    b.joint_q[:3], b.joint_q[3:7], b.joint_q[7:] = [0.0, 0.0, BASE_HEIGHT], [0.0, 0.0, 0.0, 1.0], HOME.tolist()
    for j in range(NJ):
        d = 6 + j
        b.joint_target_ke[d], b.joint_target_kd[d] = POSITION_KP, POSITION_KD
        b.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
        b.joint_target_q[7 + j], b.joint_armature[d] = float(HOME[j]), 0.1
        b.joint_friction[d], b.joint_damping[d] = 0.0, 0.0
    # Explicitly fix all collision materials, including imported robot shapes.
    b.shape_material_mu[:] = [GROUND_FRICTION] * b.shape_count
    ground_cfg = newton.ModelBuilder.ShapeConfig()
    ground_cfg.mu, ground_cfg.ke, ground_cfg.kd, ground_cfg.kf = GROUND_FRICTION, 5e4, 5e2, 1e3
    b.add_ground_plane(cfg=ground_cfg)
    return b, indices, asset


def _ideal_from_model(model, indices):
    from scipy.spatial.transform import Rotation

    inertia = model.body_inertia.numpy()[indices].astype(np.float64)
    diag, axes = np.linalg.eigh(inertia)
    # Eigensolvers may return a left-handed basis; inertia is unchanged by this flip.
    axes[:, :, 0] *= np.where(np.linalg.det(axes) < 0, -1.0, 1.0)[:, None]
    xyzw = Rotation.from_matrix(axes).as_quat()
    quat = xyzw[:, [3, 0, 1, 2]]
    return Ideal(
        model.body_mass.numpy()[indices].astype(np.float64),
        model.body_com.numpy()[indices].astype(np.float64),
        diag,
        quat,
        model.joint_armature.numpy().reshape(-1, 18)[0, 6:].astype(np.float64),
        model.joint_effort_limit.numpy().reshape(-1, 18)[0, 6:].astype(np.float64),
        np.full(NJ, POSITION_KD),
        list(JOINTS),
    )


class Go2Sim:
    def __init__(
        self,
        num_envs=1,
        device="cpu",
        theta=None,
        metadata_dir=None,
        *,
        capture_graph=True,
        use_mujoco_cpu=None,
        physics_dt=PHYSICS_DT,
        control_dt=CONTROL_DT,
        asset_root=None,
    ):
        if int(num_envs) != num_envs or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        physics_dt, control_dt = float(physics_dt), float(control_dt)
        if not np.isfinite([physics_dt, control_dt]).all() or min(physics_dt, control_dt) <= 0:
            raise ValueError("physics_dt and control_dt must be finite and positive")
        substeps = int(round(control_dt / physics_dt))
        if substeps < 1 or not np.isclose(control_dt, substeps * physics_dt, rtol=1e-9, atol=1e-12):
            raise ValueError("control_dt must be a positive integer multiple of physics_dt")
        self.num_envs, self.device = int(num_envs), str(device)
        self.torch_device = torch.device(self.device)
        self.physics_dt, self.control_dt, self.substeps = physics_dt, control_dt, substeps
        self.decimation = substeps
        self.dt = control_dt
        self.action_dim, self.state_dim = NJ, 37
        self._graphs = {}
        self.capture_graph = capture_graph and self.device.startswith("cuda")
        with wp.ScopedDevice(self.device):
            blueprint, self.body_index, asset = _single_world(asset_root)
            self.bodies_per_env, self.shapes_per_env = blueprint.body_count, blueprint.shape_count
            b = newton.ModelBuilder(up_axis=newton.Axis.Z)
            newton.solvers.SolverMuJoCo.register_custom_attributes(b)
            b.replicate(blueprint, self.num_envs)
            self.model = b.finalize(device=self.device)
            self.model.set_gravity((0.0, 0.0, -9.81))
            self.ideal = _ideal_from_model(self.model, self.body_index)
            if use_mujoco_cpu is None:
                use_mujoco_cpu = self.device == "cpu" and self.num_envs == 1
            if use_mujoco_cpu and self.num_envs != 1:
                raise ValueError("native MuJoCo CPU mode is restricted to one env; use Warp CPU for batched isolation")
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                separate_worlds=not use_mujoco_cpu,
                use_mujoco_cpu=use_mujoco_cpu,
                use_mujoco_contacts=True,
                solver="newton",
                ls_iterations=10,
                nconmax=CONTACTS_PER_ENV,
                njmax=CONSTRAINTS_PER_ENV,
            )
            self.state, self.next_state = self.model.state(), self.model.state()
            self.control = self.model.control()
            self.contacts = None  # SolverMuJoCo computes contacts internally.
        self.home = torch.as_tensor(HOME, device=self.torch_device)
        self.kp = torch.full((NJ,), POSITION_KP, device=self.torch_device)
        self.kd = torch.full((NJ,), POSITION_KD, device=self.torch_device)
        self.effort = torch.as_tensor(self.ideal.effort, dtype=torch.float32, device=self.torch_device)
        self.offset = torch.zeros((self.num_envs, NJ), device=self.torch_device)
        self.theta = torch.as_tensor(
            np.tile(self.ideal.theta(), (self.num_envs, 1)), dtype=torch.float32, device=self.torch_device
        )
        self.last_action = torch.zeros((self.num_envs, NJ), device=self.torch_device)
        self.reset_origins = torch.zeros((self.num_envs, 3), device=self.torch_device)
        self.physics_steps = torch.zeros(self.num_envs, dtype=torch.int64, device=self.torch_device)
        self.asset_path = str(asset)
        self.asset_sha256 = hashlib.sha256(asset.read_bytes()).hexdigest()
        self.asset_files_sha256 = {
            str(p.relative_to(asset.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(asset.parent.rglob("*"))
            if p.is_file()
        }
        if theta is not None:
            self.set_theta(theta)
        self.reset()
        if metadata_dir is not None:
            self.save_metadata(metadata_dir)

    @contextmanager
    def _stream_context(self):
        if not self.device.startswith("cuda"):
            yield
            return
        caller = torch.cuda.current_stream(self.torch_device)
        shared = wp.stream_to_torch(wp.get_stream(self.device))
        if caller.cuda_stream == shared.cuda_stream:
            yield
            return
        shared.wait_stream(caller)
        with torch.cuda.stream(shared):
            yield
        caller.wait_stream(shared)

    def _ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.torch_device)
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.torch_device).reshape(-1)
        if bool(((ids < 0) | (ids >= self.num_envs)).any()) or ids.unique().numel() != ids.numel():
            raise ValueError("invalid or duplicated env ids")
        return ids

    def _tensor(self, values, width, n):
        x = torch.as_tensor(values, dtype=torch.float32, device=self.torch_device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.shape == (1, width):
            x = x.expand(n, width)
        if tuple(x.shape) != (n, width) or not bool(torch.isfinite(x).all()):
            raise ValueError(f"expected finite ({n},{width}) values, got {tuple(x.shape)}")
        return x

    @_ordered
    def set_theta(self, theta, env_ids=None):
        ids = self._ids(env_ids)
        retained_state = self.get_state()[ids]
        th = self._tensor(theta, DIM, len(ids))
        phys = self.ideal.physical(th.detach().cpu().numpy())
        if not triangle_ok(phys["diag"]).all():
            raise ValueError("theta has non-realizable principal inertia")
        body_ids = ids[:, None] * self.bodies_per_env + torch.as_tensor(self.body_index, device=self.torch_device)
        self.theta[ids], self.offset[ids] = (
            th,
            torch.as_tensor(phys["offset"], dtype=torch.float32, device=self.torch_device),
        )
        with torch.no_grad():
            for key, field in (("mass", "body_mass"), ("com", "body_com"), ("inertia", "body_inertia")):
                wp.to_torch(getattr(self.model, field))[body_ids] = torch.as_tensor(
                    phys[key], dtype=torch.float32, device=self.torch_device
                )
            wp.to_torch(self.model.body_inv_mass)[body_ids] = 1 / torch.as_tensor(
                phys["mass"], dtype=torch.float32, device=self.torch_device
            )
            wp.to_torch(self.model.body_inv_inertia)[body_ids] = torch.linalg.inv(
                torch.as_tensor(phys["inertia"], dtype=torch.float32, device=self.torch_device)
            )
            for key, field in (
                ("armature", "joint_armature"),
                ("friction", "joint_friction"),
                ("damping", "joint_damping"),
            ):
                wp.to_torch(getattr(self.model, field)).view(self.num_envs, 18)[ids, 6:] = torch.as_tensor(
                    phys[key], dtype=torch.float32, device=self.torch_device
                )
        with wp.ScopedDevice(self.device):
            self.solver.notify_model_changed(
                newton.ModelFlags.BODY_INERTIAL_PROPERTIES
                | newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
                | newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            )
        self.set_state(retained_state, ids)
        return self.theta.clone()

    @_ordered
    def get_state(self):
        q = wp.to_torch(self.state.joint_q).view(self.num_envs, 19)
        qd = wp.to_torch(self.state.joint_qd).view(self.num_envs, 18)
        com = wp.to_torch(self.model.body_com).view(self.num_envs, self.bodies_per_env, 3)[:, 0]
        r = quat_rotate(q[:, 3:7], com)
        link_velocity = qd[:, :3] - torch.cross(qd[:, 3:6], r, dim=-1)
        return torch.cat((q[:, :7], link_velocity, qd[:, 3:6], q[:, 7:] - self.offset, qd[:, 6:]), -1).clone()

    @_ordered
    def get_physical_state(self):
        """Diagnostic state with physical q; all public rollout arrays use encoder q."""
        x = self.get_state()
        x[:, 13:25] += self.offset
        return x

    @_ordered
    def set_state(self, values, env_ids=None):
        ids = self._ids(env_ids)
        x = self._tensor(values, 37, len(ids)).clone()
        norm = x[:, 3:7].norm(dim=-1, keepdim=True)
        if bool((norm < 1e-8).any()):
            raise ValueError("zero state quaternion")
        x[:, 3:7] /= norm
        com = wp.to_torch(self.model.body_com).view(self.num_envs, self.bodies_per_env, 3)[ids, 0]
        r = quat_rotate(x[:, 3:7], com)
        q = torch.cat((x[:, :7], x[:, 13:25] + self.offset[ids]), -1)
        qd = torch.cat((x[:, 7:10] + torch.cross(x[:, 10:13], r, dim=-1), x[:, 10:13], x[:, 25:37]), -1)
        for state in (self.state, self.next_state):
            wp.to_torch(state.joint_q).view(self.num_envs, 19)[ids] = q
            wp.to_torch(state.joint_qd).view(self.num_envs, 18)[ids] = qd
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
        mask = torch.zeros(self.num_envs + 1, dtype=torch.bool, device=self.torch_device)
        mask[ids] = True
        self.solver.reset(self.state, world_mask=wp.from_torch(mask, dtype=wp.bool), flags=newton.StateFlags.NONE)
        if not self.solver.use_mujoco_cpu:
            wp.to_torch(self.solver.mjw_data.overflow)[ids] = 0
        return self.get_state()

    @_ordered
    def reset(self, env_ids=None, seed=None, perturb=False, state=None):
        ids = self._ids(env_ids)
        if state is not None:
            self.set_state(state, ids)
        else:
            x = torch.zeros((len(ids), 37), device=self.torch_device)
            x[:, 2], x[:, 6] = BASE_HEIGHT, 1.0
            x[:, 13:25] = self.home
            if perturb:
                gen = torch.Generator(device=self.torch_device).manual_seed(0 if seed is None else int(seed))
                x[:, 13:25] += 0.05 * (2 * torch.rand((len(ids), NJ), generator=gen, device=self.torch_device) - 1)
                x[:, 25:] = 0.05 * (2 * torch.rand((len(ids), NJ), generator=gen, device=self.torch_device) - 1)
                yaw = 0.08726646 * (2 * torch.rand(len(ids), generator=gen, device=self.torch_device) - 1)
                x[:, 3:7] = yaw_quaternion(yaw)
            self.set_state(x, ids)
        self.last_action[ids], self.physics_steps[ids] = 0.0, 0
        self.reset_origins[ids] = self.get_state()[ids, :3]
        return self.get_state()

    @_ordered
    def _apply_action(self, actions):
        a = self._tensor(actions, NJ, self.num_envs)
        self.last_action.copy_(a)
        controls = wp.to_torch(self.control.joint_target_q).view(self.num_envs, 19)
        controls[:, 7:] = self.home + ACTION_SCALE * a + self.offset

    def _physics(self):
        self.state.clear_forces()
        self.solver.step(self.state, self.next_state, self.control, self.contacts, self.physics_dt)
        self.state, self.next_state = self.next_state, self.state

    @_ordered
    def step_physics(self, actions):
        self._apply_action(actions)
        with wp.ScopedDevice(self.device):
            self._physics()
        self.physics_steps += 1
        return self.get_state()

    @_ordered
    def step(self, actions, substeps=None, *, return_fine=False):
        n = self.substeps if substeps is None else int(substeps)
        if n < 1 or (substeps is not None and n != substeps):
            raise ValueError("substeps must be a positive integer")
        self._apply_action(actions)
        fine = []
        with wp.ScopedDevice(self.device):
            # Even holds return the ping-pong buffers to their starting roles.
            if self.capture_graph and not return_fine and n == self.substeps and n % 2 == 0:
                key = self.state.joint_q.ptr
                if key not in self._graphs:
                    with wp.ScopedCapture(device=self.device) as capture:
                        for _ in range(n):
                            self._physics()
                    self._graphs[key] = capture.graph
                wp.capture_launch(self._graphs[key])
            else:
                for _ in range(n):
                    self._physics()
                    if return_fine:
                        fine.append(self.get_state())
        self.physics_steps += n
        final = self.get_state()
        return (final, torch.stack(fine, 1)) if return_fine else final

    def step_fine(self, actions):
        return self.step(actions, return_fine=True)

    @_ordered
    def failed(self):
        s = self.get_state()
        up = quat_rotate(s[:, 3:7], torch.tensor([0.0, 0.0, 1.0], device=self.torch_device).expand(self.num_envs, 3))
        return (
            ~torch.isfinite(s).all(-1)
            | (s[:, 2] < FAILURE_RULES["min_base_height_m"])
            | (s[:, 2] > FAILURE_RULES["max_base_height_m"])
            | (up[:, 2] < FAILURE_RULES["min_up_dot_world_z"])
            | (self.solver_overflow() != 0)
        )

    @_ordered
    def solver_overflow(self):
        if self.solver.use_mujoco_cpu:
            return torch.zeros(self.num_envs, dtype=torch.int32, device=self.torch_device)
        return wp.to_torch(self.solver.mjw_data.overflow).clone()

    @staticmethod
    def failure_rules():
        return dict(FAILURE_RULES)

    @_ordered
    def observations(self, commands, previous_action=None):
        s = self.get_state()
        commands = self._tensor(commands, 3, self.num_envs)
        prev = self.last_action if previous_action is None else self._tensor(previous_action, NJ, self.num_envs)
        gravity = torch.tensor([0.0, 0.0, -1.0], device=self.torch_device).expand(self.num_envs, 3)
        return torch.cat(
            (
                quat_rotate_inverse(s[:, 3:7], s[:, 7:10]),
                quat_rotate_inverse(s[:, 3:7], s[:, 10:13]),
                quat_rotate_inverse(s[:, 3:7], gravity),
                commands,
                s[:, 13:25] - self.home,
                s[:, 25:],
                prev,
            ),
            -1,
        )

    @_ordered
    def scene_values(self):
        ids = torch.as_tensor(self.body_index, device=self.torch_device)
        out = {
            k: wp.to_torch(getattr(self.model, v)).view(self.num_envs, self.bodies_per_env, *tail)[:, ids].clone()
            for k, v, tail in (
                ("mass", "body_mass", ()),
                ("com", "body_com", (3,)),
                ("inertia", "body_inertia", (3, 3)),
            )
        }
        out.update(
            {
                k: wp.to_torch(getattr(self.model, v)).view(self.num_envs, 18)[:, 6:].clone()
                for k, v in (
                    ("armature", "joint_armature"),
                    ("friction", "joint_friction"),
                    ("damping", "joint_damping"),
                    ("kp", "joint_target_ke"),
                    ("kd", "joint_target_kd"),
                    ("effort", "joint_effort_limit"),
                )
            }
        )
        out["offset"] = self.offset.clone()
        return out

    @_ordered
    def solver_values(self):
        """Read the live MuJoCo backend through its explicit Newton index map."""
        from .params import quat_matrix

        backend = self.solver.mjw_model
        mapping = self.solver.mjc_body_to_newton.numpy()
        positions = [
            np.asarray([int(np.flatnonzero(mapping[e] == e * self.bodies_per_env + i)[0]) for i in self.body_index])
            for e in range(self.num_envs)
        ]
        # Native MuJoCo CPU has one world, matching the supported N=1 mode.
        rows = np.arange(self.num_envs)[:, None]
        columns = np.asarray(positions)
        mass = backend.body_mass.numpy()[rows, columns]
        com = backend.body_ipos.numpy()[rows, columns]
        diag = backend.body_inertia.numpy()[rows, columns]
        rotation = quat_matrix(backend.body_iquat.numpy()[rows, columns])
        inertia = np.einsum("...ij,...j,...kj->...ik", rotation, diag, rotation)
        return {
            "mass": mass,
            "com": com,
            "inertia": inertia,
            "armature": backend.dof_armature.numpy().reshape(self.num_envs, 18)[:, 6:],
            "friction": backend.dof_frictionloss.numpy().reshape(self.num_envs, 18)[:, 6:],
            "damping": backend.dof_damping.numpy().reshape(self.num_envs, 18)[:, 6:],
        }

    @_ordered
    def metadata(self):
        return {
            "newton_version": newton.__version__,
            "warp_version": wp.__version__,
            "python_executable": sys.executable,
            "asset_path": self.asset_path,
            "asset_sha256": self.asset_sha256,
            "asset_files_sha256": self.asset_files_sha256,
            "num_envs": self.num_envs,
            "device": self.device,
            "physics_dt": self.physics_dt,
            "control_dt": self.control_dt,
            "substeps": self.substeps,
            "decimation": self.decimation,
            "parameter_dim": DIM,
            "bodies": list(BODIES),
            "body_indices_local": self.body_index,
            "all_body_labels": list(self.model.body_label[: self.bodies_per_env]),
            "joints": list(JOINTS),
            "body_count_per_env": self.bodies_per_env,
            "shape_count_per_env": self.shapes_per_env,
            "solver_capacity_per_env": {"nconmax": CONTACTS_PER_ENV, "njmax": CONSTRAINTS_PER_ENV},
            "torch_warp_stream_ordering": "Torch runs on Warp native stream; caller waits on exit",
            "flat_state": {
                "dim": 37,
                "layout": "root_link_p3,quat_xyzw4,root_link_world_v3,world_omega3,q_encoder12,dq12",
                "joint_position": "encoder q = physical joint q - offset; set_state adds offset",
                "native_free_linear_velocity": "root COM velocity in world frame",
                "conversion": "v_link=v_COM-omega_world cross R(q)*body_com",
            },
            "controller": {
                "type": "position_PD",
                "kp": POSITION_KP,
                "kd": POSITION_KD,
                "home": HOME.tolist(),
                "action_scale": ACTION_SCALE,
                "raw_clip": None,
                "effort": self.ideal.effort.tolist(),
                "source": "unitree_go2/rl_policies/go2.yaml and Newton example_robot_policy.py",
                "offset_convention": "q_encoder=q_physical-offset;target=home+scale*raw+offset",
            },
            "terrain": {
                "type": "fixed_flat_plane",
                "friction": GROUND_FRICTION,
                "ke": 5e4,
                "kd": 5e2,
                "kf": 1e3,
                "self_collisions": False,
            },
            "failure_rules": self.failure_rules(),
            "reset_origins": self.reset_origins.cpu().tolist(),
        }

    def save_metadata(self, directory):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.ideal.save(d / "ideal.json")
        (d / "layout.json").write_text(json.dumps(self.metadata(), indent=2) + "\n")

    def close(self):
        if self.device.startswith("cuda"):
            wp.synchronize_device(self.device)


def physics_replay(theta, initial_state, actions, *, device="cpu", physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
    """Replay physics-rate held raw actions; returns [env,time+1,37]."""
    x = torch.as_tensor(initial_state)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    sim = Go2Sim(len(x), device=device, theta=theta, capture_graph=False, physics_dt=physics_dt, control_dt=control_dt)
    sim.set_state(x)
    trajectory = [sim.get_state()]
    for t in range(actions.shape[1]):
        trajectory.append(sim.step_physics(actions[:, t]))
    result = torch.stack(trajectory, 1)
    sim.close()
    return result
