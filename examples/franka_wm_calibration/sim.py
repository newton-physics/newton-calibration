# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Optional simulation dependencies load at construction.

"""Newton / SolverMuJoCo fixed-base Franka FR3 plant.

State14 is [encoder q7 (rad), joint dq7 (rad/s)]. Actions are absolute encoder
joint targets [rad], held for ten 2 ms physics steps by default. The upstream
asset family is named ``franka_emika_panda`` but its supplied arm is an FR3.
Both fingers are welded open before importing, leaving exactly seven DOFs.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np

from .params import BODIES, DIM, JOINTS, NJ, Ideal, quat_matrix, triangle_ok

PHYSICS_DT, CONTROL_DT, SUBSTEPS = 0.002, 0.020, 10
HOME = np.array([0.0, -0.4, 0.0, -2.3, 0.0, 1.9, 0.7], dtype=np.float32)
JOINT_LOWER = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159], dtype=np.float32)
JOINT_UPPER = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159], dtype=np.float32)
POSITION_KP, POSITION_KD, ARMATURE = 80.0, 4.0, 0.1
FINGER_POSITION = 0.04
ASSET_FAMILY, ASSET_FILE = "franka_emika_panda", "urdf/fr3_franka_hand.urdf"
CONTACTS_PER_ENV, CONSTRAINTS_PER_ENV = 64, 128
FAILURE_RULES = {"nonfinite_state": True, "joint_limit_tolerance_rad": 0.1, "solver_overflow": True}

# Importing the recipe and its constants must not initialize Warp or CUDA.
newton = torch = wp = None


def _load_runtime():
    global newton, torch, wp  # noqa: PLW0603
    if newton is None:
        newton = importlib.import_module("newton")
        torch = importlib.import_module("torch")
        wp = importlib.import_module("warp")


def _ordered(method):
    """Order Torch views and Newton kernels on the same device stream."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._stream_context():
            return method(self, *args, **kwargs)

    return wrapped


def _fixed_finger_xml(asset):
    """Resolve mesh paths and weld the two prismatic joints open."""
    from scipy.spatial.transform import Rotation

    root = ET.fromstring(asset.read_text())
    expected = {"fr3_finger_joint1", "fr3_finger_joint2"}
    welded = set()
    for joint in root.findall("joint"):
        if joint.get("name") not in expected:
            continue
        if joint.get("type") != "prismatic":
            raise RuntimeError("Franka finger joint layout changed")
        origin, axis = joint.find("origin"), joint.find("axis")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        direction = Rotation.from_euler("xyz", rpy).apply(np.fromstring(axis.get("xyz"), sep=" "))
        origin.set("xyz", " ".join(format(v, ".17g") for v in xyz + FINGER_POSITION * direction))
        joint.set("type", "fixed")
        for child in list(joint):
            if child.tag in {"axis", "limit", "dynamics", "mimic", "safety_controller"}:
                joint.remove(child)
        welded.add(joint.get("name"))
    if welded != expected:
        raise RuntimeError("Franka finger joints are missing")
    # Visual geometry is irrelevant for this headless calibration plant.
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename", "")
        prefix = f"package://{ASSET_FAMILY}/"
        if filename.startswith(prefix):
            path = asset.parent.parent / filename.removeprefix(prefix)
        else:
            path = Path(filename)
            if not path.is_absolute():
                path = asset.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Franka collision mesh is missing: {path}")
        mesh.set("filename", str(path.resolve()))
    return ET.tostring(root, encoding="unicode")


def _single_world(asset_root=None):
    newton.use_coord_layout_targets = True
    if asset_root is None:
        asset = Path(newton.utils.download_asset(ASSET_FAMILY)) / ASSET_FILE
    else:
        root = Path(asset_root)
        candidates = (root, root / ASSET_FILE, root / ASSET_FAMILY / ASSET_FILE)
        asset = next((p for p in candidates if p.is_file()), None)
        if asset is None:
            raise FileNotFoundError(f"No Franka FR3 URDF asset under {root}")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(armature=ARMATURE)
    builder.add_urdf(
        _fixed_finger_xml(asset),
        floating=False,
        collapse_fixed_joints=False,
        enable_self_collisions=False,
        joint_damping_mode="passive",
        joint_ordering="dfs",
    )
    builder.approximate_meshes("convex_hull")
    if (builder.joint_coord_count, builder.joint_dof_count) != (NJ, NJ):
        raise RuntimeError("Franka asset must have exactly seven arm coordinates and DOFs")
    names = [str(label).rsplit("/", 1)[-1] for label in builder.body_label]
    indices = [names.index(name) for name in BODIES]
    joints = [
        str(label).rsplit("/", 1)[-1]
        for label, kind in zip(builder.joint_label, builder.joint_type, strict=True)
        if kind == newton.JointType.REVOLUTE
    ]
    if tuple(joints) != JOINTS:
        raise RuntimeError(f"Franka asset joint order changed: {joints}")
    if not np.allclose(builder.joint_limit_lower, JOINT_LOWER) or not np.allclose(
        builder.joint_limit_upper, JOINT_UPPER
    ):
        raise RuntimeError("Franka asset joint limits changed")
    builder.joint_q[:], builder.joint_target_q[:] = HOME.tolist(), HOME.tolist()
    for j in range(NJ):
        builder.joint_target_ke[j], builder.joint_target_kd[j] = POSITION_KP, POSITION_KD
        builder.joint_target_mode[j] = int(newton.JointTargetMode.POSITION)
        builder.joint_armature[j], builder.joint_friction[j], builder.joint_damping[j] = ARMATURE, 0.0, 0.0
    return builder, indices, asset


def _ideal_from_model(model, indices):
    from scipy.spatial.transform import Rotation

    inertia = model.body_inertia.numpy()[indices].astype(np.float64)
    diag, axes = np.linalg.eigh(inertia)
    axes[:, :, 0] *= np.where(np.linalg.det(axes) < 0, -1.0, 1.0)[:, None]
    quat = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    return Ideal(
        model.body_mass.numpy()[indices].astype(np.float64),
        model.body_com.numpy()[indices].astype(np.float64),
        diag,
        quat,
        model.joint_armature.numpy().reshape(-1, NJ)[0].astype(np.float64),
        model.joint_effort_limit.numpy().reshape(-1, NJ)[0].astype(np.float64),
        np.full(NJ, POSITION_KD),
        list(JOINTS),
    )


class FrankaSim:
    """Replicate the fixed-base seven-joint plant with independent parameters."""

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
        _load_runtime()
        self.num_envs, self.device = int(num_envs), str(device)
        self.torch_device = torch.device(self.device)
        self.physics_dt, self.control_dt, self.substeps = physics_dt, control_dt, substeps
        self.decimation, self.dt = substeps, control_dt
        self.action_dim, self.state_dim = NJ, 2 * NJ
        self.capture_graph = bool(capture_graph and self.device.startswith("cuda"))
        self._graphs = {}
        if use_mujoco_cpu is None:
            use_mujoco_cpu = self.device == "cpu" and self.num_envs == 1
        if use_mujoco_cpu and self.num_envs != 1:
            raise ValueError("native MuJoCo CPU mode supports one environment; use Warp for batched worlds")
        with wp.ScopedDevice(self.device):
            blueprint, self.body_index, asset = _single_world(asset_root)
            self.bodies_per_env, self.shapes_per_env = blueprint.body_count, blueprint.shape_count
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.replicate(blueprint, self.num_envs)
            self.model = builder.finalize(device=self.device)
            self.model.set_gravity((0.0, 0.0, -9.81))
            self.ideal = _ideal_from_model(self.model, self.body_index)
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
            self.control, self.contacts = self.model.control(), None
        self.home = torch.as_tensor(HOME, device=self.torch_device)
        self.lower = torch.as_tensor(JOINT_LOWER, device=self.torch_device)
        self.upper = torch.as_tensor(JOINT_UPPER, device=self.torch_device)
        self.kp = torch.full((NJ,), POSITION_KP, device=self.torch_device)
        self.kd = torch.full((NJ,), POSITION_KD, device=self.torch_device)
        self.effort = torch.as_tensor(self.ideal.effort, dtype=torch.float32, device=self.torch_device)
        self.offset = torch.zeros((self.num_envs, NJ), device=self.torch_device)
        self.theta = torch.as_tensor(
            np.tile(self.ideal.theta(), (self.num_envs, 1)), dtype=torch.float32, device=self.torch_device
        )
        self.last_action = self.home.expand(self.num_envs, NJ).clone()
        self.physics_steps = torch.zeros(self.num_envs, dtype=torch.int64, device=self.torch_device)
        self.asset_path = str(asset)
        self.asset_source = "newton_pinned_download" if asset_root is None else "supplied_asset_root"
        self.asset_sha256 = hashlib.sha256(asset.read_bytes()).hexdigest()
        self.asset_files_sha256 = {
            str(path.relative_to(asset.parent.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(asset.parent.parent.rglob("*"))
            if path.is_file()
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
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.torch_device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.shape == (1, width):
            tensor = tensor.expand(n, width)
        if tuple(tensor.shape) != (n, width) or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"expected finite ({n},{width}) values, got {tuple(tensor.shape)}")
        return tensor

    @_ordered
    def set_theta(self, theta, env_ids=None):
        """Write all seven physical parameter blocks and notify MuJoCo."""
        ids = self._ids(env_ids)
        retained = self.get_state()[ids]
        values = self._tensor(theta, DIM, len(ids))
        physical = self.ideal.physical(values.detach().cpu().numpy())
        if not triangle_ok(physical["diag"]).all():
            raise ValueError("theta has non-realizable principal inertia")
        body_ids = ids[:, None] * self.bodies_per_env + torch.as_tensor(self.body_index, device=self.torch_device)
        self.theta[ids] = values
        self.offset[ids] = torch.as_tensor(physical["offset"], dtype=torch.float32, device=self.torch_device)
        with torch.no_grad():
            for key, field in (("mass", "body_mass"), ("com", "body_com"), ("inertia", "body_inertia")):
                wp.to_torch(getattr(self.model, field))[body_ids] = torch.as_tensor(
                    physical[key], dtype=torch.float32, device=self.torch_device
                )
            wp.to_torch(self.model.body_inv_mass)[body_ids] = 1 / torch.as_tensor(
                physical["mass"], dtype=torch.float32, device=self.torch_device
            )
            wp.to_torch(self.model.body_inv_inertia)[body_ids] = torch.linalg.inv(
                torch.as_tensor(physical["inertia"], dtype=torch.float32, device=self.torch_device)
            )
            for key, field in (
                ("armature", "joint_armature"),
                ("friction", "joint_friction"),
                ("damping", "joint_damping"),
            ):
                wp.to_torch(getattr(self.model, field)).view(self.num_envs, NJ)[ids] = torch.as_tensor(
                    physical[key], dtype=torch.float32, device=self.torch_device
                )
        with wp.ScopedDevice(self.device):
            self.solver.notify_model_changed(
                newton.ModelFlags.BODY_INERTIAL_PROPERTIES
                | newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
                | newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            )
        self._graphs.clear()
        self.set_state(retained, ids)
        return self.theta.clone()

    @_ordered
    def get_state(self):
        q = wp.to_torch(self.state.joint_q).view(self.num_envs, NJ)
        dq = wp.to_torch(self.state.joint_qd).view(self.num_envs, NJ)
        return torch.cat((q - self.offset, dq), dim=-1).clone()

    @_ordered
    def get_physical_state(self):
        result = self.get_state()
        result[:, :NJ] += self.offset
        return result

    @_ordered
    def set_state(self, values, env_ids=None):
        ids = self._ids(env_ids)
        values = self._tensor(values, 2 * NJ, len(ids))
        for state in (self.state, self.next_state):
            wp.to_torch(state.joint_q).view(self.num_envs, NJ)[ids] = values[:, :NJ] + self.offset[ids]
            wp.to_torch(state.joint_qd).view(self.num_envs, NJ)[ids] = values[:, NJ:]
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
        if state is None:
            state = torch.zeros((len(ids), 2 * NJ), device=self.torch_device)
            state[:, :NJ] = self.home
            if perturb:
                generator = torch.Generator(device=self.torch_device).manual_seed(0 if seed is None else int(seed))
                state += 0.05 * (2 * torch.rand(state.shape, generator=generator, device=self.torch_device) - 1)
        self.set_state(state, ids)
        self.last_action[ids], self.physics_steps[ids] = self.home, 0
        wp.to_torch(self.control.joint_target_q).view(self.num_envs, NJ)[ids] = self.home + self.offset[ids]
        return self.get_state()

    @_ordered
    def _apply_action(self, actions):
        values = self._tensor(actions, NJ, self.num_envs)
        self.last_action.copy_(values)
        wp.to_torch(self.control.joint_target_q).view(self.num_envs, NJ)[:] = values + self.offset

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
    def step(self, actions, substeps=None, *, return_fine=False, capture_fine=None):
        """Hold absolute joint targets and optionally return [env,fine,14]."""
        if capture_fine is not None:
            return_fine = bool(capture_fine)
        n = self.substeps if substeps is None else int(substeps)
        if n < 1 or (substeps is not None and n != substeps):
            raise ValueError("substeps must be a positive integer")
        self._apply_action(actions)
        fine = []
        with wp.ScopedDevice(self.device):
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
        return (final, torch.stack(fine, dim=1)) if return_fine else final

    def step_fine(self, actions):
        return self.step(actions, return_fine=True)

    @_ordered
    def solver_overflow(self):
        if self.solver.use_mujoco_cpu:
            return torch.zeros(self.num_envs, dtype=torch.int32, device=self.torch_device)
        return wp.to_torch(self.solver.mjw_data.overflow).clone()

    @_ordered
    def failed(self):
        state = self.get_physical_state()
        tolerance = FAILURE_RULES["joint_limit_tolerance_rad"]
        return (
            ~torch.isfinite(state).all(dim=-1)
            | (state[:, :NJ] < self.lower - tolerance).any(dim=-1)
            | (state[:, :NJ] > self.upper + tolerance).any(dim=-1)
            | (self.solver_overflow() != 0)
        )

    @staticmethod
    def failure_rules():
        return dict(FAILURE_RULES)

    @_ordered
    def scene_values(self):
        ids = torch.as_tensor(self.body_index, device=self.torch_device)
        result = {
            key: wp.to_torch(getattr(self.model, field)).view(self.num_envs, self.bodies_per_env, *tail)[:, ids].clone()
            for key, field, tail in (
                ("mass", "body_mass", ()),
                ("com", "body_com", (3,)),
                ("inertia", "body_inertia", (3, 3)),
            )
        }
        result.update(
            {
                key: wp.to_torch(getattr(self.model, field)).view(self.num_envs, NJ).clone()
                for key, field in (
                    ("armature", "joint_armature"),
                    ("friction", "joint_friction"),
                    ("damping", "joint_damping"),
                    ("kp", "joint_target_ke"),
                    ("kd", "joint_target_kd"),
                    ("effort", "joint_effort_limit"),
                )
            }
        )
        result["offset"] = self.offset.clone()
        return result

    @_ordered
    def solver_values(self):
        """Read inertias and passive forces from the live MuJoCo model."""
        backend = self.solver.mjw_model
        mapping = self.solver.mjc_body_to_newton.numpy()
        columns = np.asarray(
            [
                [int(np.flatnonzero(mapping[e] == e * self.bodies_per_env + i)[0]) for i in self.body_index]
                for e in range(self.num_envs)
            ]
        )
        rows = np.arange(self.num_envs)[:, None]
        rotation = quat_matrix(backend.body_iquat.numpy()[rows, columns])
        return {
            "mass": backend.body_mass.numpy()[rows, columns],
            "com": backend.body_ipos.numpy()[rows, columns],
            "inertia": np.einsum(
                "...ij,...j,...kj->...ik", rotation, backend.body_inertia.numpy()[rows, columns], rotation
            ),
            "armature": backend.dof_armature.numpy().reshape(self.num_envs, NJ),
            "friction": backend.dof_frictionloss.numpy().reshape(self.num_envs, NJ),
            "damping": backend.dof_damping.numpy().reshape(self.num_envs, NJ),
        }

    def metadata(self):
        from newton._src.utils.download_assets import NEWTON_ASSETS_REF, NEWTON_ASSETS_URL

        return {
            "newton_version": newton.__version__,
            "warp_version": wp.__version__,
            "robot_model": "Franka Research 3 (FR3)",
            "asset_family": ASSET_FAMILY,
            "asset_source": self.asset_source,
            "asset_repository": NEWTON_ASSETS_URL,
            "asset_revision": NEWTON_ASSETS_REF if self.asset_source == "newton_pinned_download" else None,
            "newton_assets_default_revision": NEWTON_ASSETS_REF,
            "asset_file": ASSET_FILE,
            "asset_sha256": self.asset_sha256,
            "asset_files_sha256": self.asset_files_sha256,
            "asset_transform": {
                "fixed_base": True,
                "fixed_fingers": {"fr3_finger_joint1": FINGER_POSITION, "fr3_finger_joint2": FINGER_POSITION},
                "fixed_finger_position_units": "m",
                "collapse_fixed_joints": False,
                "visual_shapes": False,
                "collision_approximation": "convex_hull",
            },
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
            "joint_limits_rad": {"lower": JOINT_LOWER.tolist(), "upper": JOINT_UPPER.tolist()},
            "flat_state": {
                "dim": 2 * NJ,
                "layout": "q_encoder7,dq7",
                "units": ["rad"] * NJ + ["rad/s"] * NJ,
                "joint_position": "encoder q = physical joint q - offset; set_state adds offset",
            },
            "controller": {
                "type": "position_PD",
                "kp": POSITION_KP,
                "kd": POSITION_KD,
                "home": HOME.tolist(),
                "action": "absolute encoder joint target [rad]",
                "raw_clip": None,
                "effort": self.ideal.effort.tolist(),
                "offset_convention": "q_encoder=q_physical-offset;target=action+offset",
            },
            "terrain": {"type": "none", "self_collisions": False},
            "solver": {
                "type": "SolverMuJoCo",
                "use_mujoco_cpu": bool(self.solver.use_mujoco_cpu),
                "use_mujoco_contacts": True,
                "algorithm": "newton",
                "line_search_iterations": 10,
                "gravity_m_s2": [0.0, 0.0, -9.81],
            },
            "failure_rules": self.failure_rules(),
            "solver_capacity_per_env": {"nconmax": CONTACTS_PER_ENV, "njmax": CONSTRAINTS_PER_ENV},
        }

    def save_metadata(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.ideal.save(directory / "ideal.json")
        (directory / "layout.json").write_text(json.dumps(self.metadata(), indent=2) + "\n")

    def close(self):
        if self.device.startswith("cuda"):
            wp.synchronize_device(self.device)
