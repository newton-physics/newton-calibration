# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Portions derived from SuperMimic (MIT), Copyright (c) 2026 ETH Zurich, Chong Zhang.
# See docs/licenses/dependencies/supermimic-license.txt.

"""Native manager terms for reference tracking and physical transition capture."""

from __future__ import annotations

import torch
import warp as wp
from newton import ModelFlags

from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.managers import CommandTerm, RecorderTerm
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

from .kinematics import G1_JOINT_NAMES, G1Kinematics, mat_to_6d, so3_exp
from .motion import BIN_FRAMES, MotionLib
from .terrain import TerrainField
from .tracking import DEPTH_MAX, XI_DIM, TrackingObjective, object_features

OBJECT_CLASS = "object"
"""Semantic class of the single scene object, for ``depth_object_only`` without an object set."""
PARK_DISTANCE = 30.0
"""Distance [m] along x and y from the environment origin at which the objects not in play rest."""


class MotionCommand(CommandTerm):
    """Own reference sampling, physical context and the task's analytical objectives."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        if list(self.robot.joint_names) != G1_JOINT_NAMES:
            raise ValueError(f"The tracking asset must preserve the motion joint order: {self.robot.joint_names}")
        # A manipulated object is one rigid body whose reference trajectory accompanies every motion clip.
        # With ``object_keys`` every environment holds all the objects and the clip decides which one is in play; the
        # others wait far away.
        if cfg.object_keys:
            self.objects = [env.scene.rigid_objects[f"object_{key}"] for key in cfg.object_keys]
        else:
            self.objects = [env.scene.rigid_objects["object"]] if "object" in env.scene.rigid_objects.keys() else []
        self.object = self.objects[0] if self.objects else None
        if (self.object is None) != (cfg.object_dir is None):
            raise ValueError("A scene object and the motion command's object_dir must be configured together.")
        self.kin = G1Kinematics(cfg.kinematics_path, self.device)
        self.motion = MotionLib(
            cfg.motion_dir,
            self.kin,
            self.device,
            cfg.source_fps,
            object_dir=cfg.object_dir,
            goal_object=cfg.goal_object,
            goal_mode=cfg.goal_mode,
            object_keys=cfg.object_keys,
            segment_file=cfg.segment_file,
            velocity_tasks=cfg.velocity_tasks,
        )
        # Clips on terrain: one static mesh holds every clip's terrain at its own place, and an episode plays there.
        self.terrain = TerrainField(cfg.terrain_path, self.device, cfg.height_map_spacing) if cfg.terrain_path else None
        if self.terrain is not None and self.terrain.names != self.motion.names:
            raise ValueError("The terrain file must list the motion library's clips in its order.")
        self.clip_origin = torch.zeros(self.num_envs, 3, device=self.device)
        # Evaluation displaces each clip's object by the same draw in every run, so policies are compared alike.
        generator = torch.Generator().manual_seed(0)
        self.evaluation_offset = (2 * torch.rand(len(self.motion.names), 3, generator=generator) - 1).to(self.device)
        # A test may want one draw per environment instead, so a clip played in several of them meets several.
        self.environment_offset = (2 * torch.rand(self.num_envs, 3, generator=generator) - 1).to(self.device)
        self.command_override = None
        """Goal (envs, goal dim) that replaces the motion library's, for a test that issues its own commands."""
        self.mdp = TrackingObjective(
            self.kin,
            self.motion,
            self.robot.data.default_joint_pos.torch[0].clone(),
            cfg.objective,
            observe_object=cfg.observe_object,
            terrain=self.terrain,
            observe_height_map=cfg.observe_height_map,
        )
        self.physics = env.sim.backend_manager
        self.robot_view = self.robot.root_view
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]
        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.xi = torch.zeros(self.num_envs, XI_DIM, device=self.device)
        self.active_object = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._semantic_ids = None
        if cfg.object_keys:
            self.object_size = torch.tensor(cfg.object_sizes, device=self.device)
            # An object out of play waits far away in a pose in which its reference rests, so it stays put.
            parked = torch.zeros(len(self.objects), 7, device=self.device)
            parked[:, 0] = PARK_DISTANCE + 2.0 * torch.arange(len(self.objects), device=self.device)
            parked[:, 1] = PARK_DISTANCE
            parked[:, 2] = torch.tensor(cfg.object_rest_heights, device=self.device)
            parked[:, 6] = 1.0
            first = self.motion.clip_start
            for index in range(len(self.objects)):
                resting = first[(self.motion.clip_object == index) & self.motion.obj_rest[first]]
                if len(resting):
                    parked[index, 2] = self.motion.obj_p[resting[0], 2]
                    parked[index, 3:] = quat_from_matrix(self.motion.obj_R[resting[0]])
            self.parked_pose = parked
            self.object_placed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.start_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.start_bin = torch.zeros_like(self.start_frame)
        self._accounted_step = torch.zeros_like(self.start_frame)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.discounted_return = torch.zeros_like(self.episode_return)
        self.bin_return = torch.zeros(self.motion.num_bins, device=self.device)
        self.bin_weight = torch.full_like(self.bin_return, 1.0 / self.motion.num_bins)
        self._command = torch.zeros(self.num_envs, self.motion.goal_dim * cfg.goal_frames, device=self.device)
        self.metrics = {
            "return": torch.zeros_like(self.episode_return),
            "length": torch.zeros_like(self.episode_return),
        }

    @property
    def command(self):
        return self._command

    @property
    def frame(self):
        frame = self.start_frame + self._env.episode_length_buf
        if self.cfg.hold_last_frame:  # an episode that outlives its clip stays on the clip's last frame
            frame = torch.minimum(frame, self.motion.clip_end[self.motion.clip_id[self.start_frame]])
        return frame

    @property
    def origins(self):
        """Where each environment's episode is placed in the scene: its origin plus its clip's terrain."""
        return self._env.scene.env_origins + self.clip_origin

    def state(self):
        data = self.robot.data
        pose, velocity = data.root_link_pose_w.torch, data.root_link_vel_w.torch
        S = (
            pose[:, :3] - self.origins,
            matrix_from_quat(pose[:, 3:7]),
            velocity[:, :3],
            velocity[:, 3:],
            data.joint_pos.torch,
            data.joint_vel.torch,
        )
        if self.object is None:
            return S
        pose, velocity = self.object_pose_velocity()
        return (
            *S,
            pose[:, :3] - self.origins,
            matrix_from_quat(pose[:, 3:7]),
            velocity[:, :3],
            velocity[:, 3:],
        )

    def object_pose_velocity(self):
        """World pose (x, y, z, quaternion) and velocity of the object in play in every environment."""
        if len(self.objects) == 1:
            return self.object.data.root_link_pose_w.torch, self.object.data.root_link_vel_w.torch
        pose = torch.stack([item.data.root_link_pose_w.torch for item in self.objects])
        velocity = torch.stack([item.data.root_link_vel_w.torch for item in self.objects])
        return pose[self.active_object, self.env_ids], velocity[self.active_object, self.env_ids]

    def object_pixels(self, camera) -> torch.Tensor:
        """The pixels of ``camera`` that show the object in play, shape (envs, rows, columns), from the camera's
        semantic segmentation: each object of the set carries its key as its class."""
        image = camera.data.output["semantic_segmentation"].torch
        image = image.reshape(self.num_envs, *image.shape[-3:-1])
        if self._semantic_ids is None:
            labels = camera.data.info["semantic_segmentation"]["idToLabels"]
            ids = {value["class"]: int(key) for key, value in labels.items() if isinstance(value, dict)}
            keys = self.cfg.object_keys or [OBJECT_CLASS]
            self._semantic_ids = torch.tensor([ids[key] for key in keys], device=self.device)
        return image == self._semantic_ids[self.active_object].view(-1, 1, 1)

    def _account_reward(self, env_ids):
        steps = self._env.episode_length_buf[env_ids]
        pending = steps > self._accounted_step[env_ids]
        if not hasattr(self._env, "reward_buf"):
            return pending
        reward = torch.where(pending, self._env.reward_buf[env_ids], 0.0)
        self.episode_return[env_ids] += reward
        self.discounted_return[env_ids] += self.cfg.gamma ** (steps.float() - 1) * reward
        self._accounted_step[env_ids] = steps
        return pending

    def reset(self, env_ids=None):
        ids = self.env_ids if env_ids is None else self.env_ids[env_ids]
        pending = self._account_reward(ids)
        # Public reset after command.compute discards a partial episode without updating its bin twice.
        if hasattr(self._env, "reset_terminated") and not self.cfg.evaluation:
            boundary = pending & (self._env.reset_terminated[ids] | self._env.reset_time_outs[ids])
            ended = ids[boundary]
            if len(ended):
                steps = self._env.episode_length_buf[ended].float()
                bootstrap = torch.where(
                    self._env.reset_terminated[ended],
                    0.0,
                    self.cfg.gamma**steps * (self.episode_return[ended] / steps) / (1 - self.cfg.gamma),
                )
                returns = self.discounted_return[ended] + bootstrap
                sums, counts = torch.zeros_like(self.bin_return), torch.zeros_like(self.bin_return)
                sums.index_add_(0, self.start_bin[ended], returns)
                counts.index_add_(0, self.start_bin[ended], torch.ones_like(returns))
                self.bin_return.copy_(
                    torch.where(counts > 0, 0.8 * self.bin_return + 0.2 * sums / counts.clamp_min(1), self.bin_return)
                )
        scale = self.mdp.max_reward_rate * self._env.step_dt * self._env.reward_manager.get_term_cfg("tracking").weight
        self.metrics["return"][ids] = self.episode_return[ids] / (
            self._env.episode_length_buf[ids].clamp_min(1) * scale
        )
        self.metrics["length"][ids] = self._env.episode_length_buf[ids].float()
        return super().reset(ids)

    def _update_metrics(self):
        self._account_reward(self.env_ids)

    def _update_command(self):
        if self.command_override is not None:
            self._command.copy_(self.command_override)
        else:
            self._command.copy_(self.motion.goal(self.frame, self.cfg.goal_frames))

    def _resample_command(self, env_ids):
        ids = self.env_ids[env_ids]
        n, motion = len(ids), self.motion
        if self.cfg.evaluation:
            frames = motion.clip_start[(ids + self.cfg.evaluation_clip_offset) % len(motion.names)]
            bins = motion.frame_bin[frames]
        else:
            maximum_return = (
                self.mdp.max_reward_rate
                * self._env.step_dt
                * self._env.reward_manager.get_term_cfg("tracking").weight
                / (1 - self.cfg.gamma)
            )
            soft = torch.softmax(-25.0 * self.bin_return / maximum_return, 0)
            self.bin_weight.mul_(0.999).add_(0.001 * soft)
            probabilities = 0.5 / motion.num_bins + 0.4 * soft + 0.1 * self.bin_weight / self.bin_weight.sum()
            bins = torch.multinomial(probabilities, n, replacement=True)
            start = motion.bin_start[bins]
            end = torch.minimum(start + BIN_FRAMES, motion.clip_end[motion.bin_clip[bins]])
            frames = start + (torch.rand(n, device=self.device) * (end - start).float()).long()

        reference = [value.clone() for value in motion.ref_state(frames)]
        p, R, v, w, q, qd = reference[:6]
        if self.terrain is not None:
            clip = motion.clip_id[frames]
            self.clip_origin[ids] = self.terrain.origin[clip]
            self.xi[ids, 33] = clip.float()  # the world model and the critic find the terrain by the clip
        origins = self.origins[ids]
        if self.cfg.reset_noise and not self.cfg.evaluation:
            shift = torch.empty_like(p).uniform_(-1, 1) * p.new_tensor((0.05, 0.05, 0.01))
            rotation = so3_exp(torch.empty_like(p).uniform_(-1, 1) * p.new_tensor((0.1, 0.1, 0.2)))
            if self.object is not None:
                # The object follows the robot's pose perturbation rigidly, so a held object stays in the hands.
                op, oR = reference[6], reference[7]
                reference[6] = p + shift + (rotation @ (op - p).unsqueeze(-1)).squeeze(-1)
                reference[7] = rotation @ oR
            p += shift
            R = rotation @ R
            v += torch.empty_like(v).uniform_(-1, 1) * v.new_tensor((0.5, 0.5, 0.2))
            w += torch.empty_like(w).uniform_(-1, 1) * w.new_tensor((0.52, 0.52, 0.78))
            q += torch.empty_like(q).uniform_(-0.1, 0.1)
        if self.object is not None and max(self.cfg.object_offset_pos, self.cfg.object_offset_yaw) > 0:
            # Where the reference object lies at rest, put it somewhere else than the reference says.
            if self.cfg.evaluation:
                draw = self.environment_offset[ids] if self.cfg.offset_per_environment else self.evaluation_offset[
                    motion.clip_id[frames]
                ]
            else:
                draw = torch.empty(n, 3, device=self.device).uniform_(-1, 1)
            draw = draw * motion.obj_rest[frames].unsqueeze(-1)
            reference[6][:, :2] += draw[:, :2] * self.cfg.object_offset_pos
            turn = torch.zeros(n, 3, device=self.device)
            turn[:, 2] = draw[:, 2] * self.cfg.object_offset_yaw
            reference[7] = so3_exp(turn) @ reference[7]
        q = q.clamp(self.kin.q_lo, self.kin.q_hi)
        pose = torch.cat((p + origins, quat_from_matrix(R)), -1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=ids)
        self.robot.write_joint_state_to_sim_index(position=q, velocity=qd, env_ids=ids)
        self.robot.actuators.target_command.set_position_index(value=q, env_ids=ids)
        if self.object is not None:
            op, oR, ov, ow = reference[6:10]
            object_pose = torch.cat((op + origins, quat_from_matrix(oR)), -1)
            object_velocity = torch.cat((ov, ow), -1)
            if len(self.objects) == 1:
                self.object.write_root_link_pose_to_sim_index(root_pose=object_pose, env_ids=ids)
                self.object.write_root_link_velocity_to_sim_index(root_velocity=object_velocity, env_ids=ids)
            else:
                kind = motion.clip_object[motion.clip_id[frames]]
                # The object in play goes to its reference; one that leaves play, or was never placed, is parked.
                previous, placed = self.active_object[ids], self.object_placed[ids]
                for index, item in enumerate(self.objects):
                    here = kind == index
                    move = here | (previous == index) | ~placed
                    if not move.any():
                        continue
                    parked = self.parked_pose[index].expand(n, -1).clone()
                    parked[:, :3] += origins
                    pose = torch.where(here.unsqueeze(-1), object_pose, parked)[move]
                    velocity = torch.where(here.unsqueeze(-1), object_velocity, torch.zeros_like(object_velocity))[move]
                    item.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids[move])
                    item.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids[move])
                self.active_object[ids] = kind
                self.object_placed[ids] = True
                if self.cfg.context_object_size:
                    self.xi[ids, 33:36] = self.object_size[kind]
        self.start_frame[ids], self.start_bin[ids] = frames, bins
        self._accounted_step[ids] = 0
        self.episode_return[ids] = 0
        self.discounted_return[ids] = 0
        if not self.cfg.evaluation:
            self.xi[ids, 1:30] = torch.empty(n, 29, device=self.device).uniform_(-0.01, 0.01)
        # The native environment clears episode_length_buf after manager resets.
        self._command[ids] = (
            motion.goal(frames, self.cfg.goal_frames) if self.command_override is None else self.command_override[ids]
        )


class ContextJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motion = env.command_manager.get_term("motion")

    def process_actions(self, actions):
        super().process_actions(actions)
        self._processed_actions.add_(self.motion.xi[:, 1:30])


class ReferenceJointPositionAction(ContextJointPositionAction):
    """Joint targets as a residual on the reference motion's joint angles instead of the default pose."""

    def process_actions(self, actions):
        super().process_actions(actions)
        motion = self.motion.motion
        frame = self.motion.frame.clamp(max=motion.num_frames - 1)
        self._processed_actions.add_(motion.q[frame] - self.motion.mdp.default_q)


def spawn_hull(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the convex hull ``<file>:<key>`` of ``cfg.mesh``: arrays ``<key>_vertices`` and ``<key>_faces`` of an
    ``.npz`` file."""
    import numpy as np  # noqa: PLC0415

    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_mesh  # noqa: PLC0415

    path, key = cfg.mesh.rsplit(":", 1)
    data = np.load(path)
    mesh = sim_utils.MeshFileCfg.TriangleMeshCfg(vertices=data[f"{key}_vertices"], faces=data[f"{key}_faces"])
    return spawn_from_mesh(prim_path, cfg.replace(mesh=mesh), translation, orientation, **kwargs)


def randomize_context(env, env_ids):
    command = env.command_manager.get_term("motion")
    if command.cfg.evaluation:
        command.xi[:, 0] = 1.0
    else:
        command.xi[:, 0].uniform_(0.3, 1.2)
        command.xi[:, 30:33] = torch.empty(env.num_envs, 3, device=env.device).uniform_(-1, 1) * command.xi.new_tensor(
            (0.025, 0.05, 0.05)
        )
        default_com = command.robot.data.body_com_pos_b.torch[:, command.torso_id].clone()
        command.robot.set_coms_index(
            coms=(default_com + command.xi[:, 30:33]).unsqueeze(1), body_ids=[command.torso_id]
        )
    model = command.physics.get_model()
    shape = command.robot_view.get_attribute("shape_material_mu", model).shape
    values = command.xi[:, 0].reshape(env.num_envs, 1, 1).expand(shape).contiguous()
    command.robot_view.set_attribute("shape_material_mu", model, wp.from_torch(values))
    command.physics.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def joint_pos_rel(env):
    command = env.command_manager.get_term("motion")
    return command.robot.data.joint_pos.torch - command.mdp.default_q - command.xi[:, 1:30]


def relative_orientation(env):
    command = env.command_manager.get_term("motion")
    R = matrix_from_quat(command.robot.data.root_link_pose_w.torch[:, 3:7])
    if command.motion.goal_mode == "command":  # see TrackingObjective.obs
        return mat_to_6d(torch.eye(3, device=R.device)).expand(R.shape[0], -1)
    return mat_to_6d(R.transpose(-1, -2) @ command.motion.root_R[command.frame])


def height_map(env):
    """Ground height minus root height on the grid around the root, in its heading frame (a terrain task)."""
    command = env.command_manager.get_term("motion")
    S = command.state()
    frame = command.frame.clamp(max=command.motion.num_frames - 1)
    return command.terrain.height_map(S[0], S[1], command.motion.clip_id[frame])[0]


def terrain_depth_image(env):
    """Depth image of the terrain alone from the robot's camera, computed from the height raster."""
    command = env.command_manager.get_term("motion")
    frame = command.frame.clamp(max=command.motion.num_frames - 1)
    return command.mdp.terrain_depth(command.state(), frame)


def object_state_rel(env):
    """The object's offset, 6D rotation and velocities in the robot's heading frame, as the world model sees them."""
    return object_features(env.command_manager.get_term("motion").state())


def motion_phase(env):
    """Progress through the current clip in [0, 1] and the clip's one-hot identity, for policies that follow a
    phase instead of reference frames."""
    command = env.command_manager.get_term("motion")
    motion = command.motion
    frame = command.frame.clamp(max=motion.num_frames - 1)
    clip = motion.clip_id[frame]
    phase = (frame - motion.clip_start[clip]).float() / (motion.clip_len[clip] - 1).clamp(min=1)
    return torch.cat((phase.unsqueeze(-1), torch.nn.functional.one_hot(clip, len(motion.names)).float()), -1)


def depth_image(env):
    """Egocentric depth as a fraction of ``DEPTH_MAX``, shape (envs, rows, columns); rays without a hit read 1."""
    output = env.scene["depth_camera"].data.output["distance_to_image_plane"].torch
    depth = output.reshape(env.num_envs, *output.shape[-3:-1]).float()
    depth = torch.nan_to_num(depth, nan=DEPTH_MAX, posinf=DEPTH_MAX, neginf=DEPTH_MAX)
    depth = torch.where(depth <= 0.0, DEPTH_MAX, depth).clamp(max=DEPTH_MAX) / DEPTH_MAX
    command = env.command_manager.get_term("motion")
    if command.cfg.depth_blank:
        return torch.ones_like(depth)
    if command.cfg.depth_object_only:
        depth = torch.where(command.object_pixels(env.scene["depth_camera"]), depth, command.cfg.depth_fill)
    return depth


def tracking_reward(env):
    command = env.command_manager.get_term("motion")
    return command.mdp.reward(command.state(), command.frame, env.action_manager.action, env.action_manager.prev_action)


def tracking_failure(env):
    command = env.command_manager.get_term("motion")
    return command.mdp.termination(command.state(), command.frame)


def clip_end(env):
    command = env.command_manager.get_term("motion")
    return command.frame >= command.motion.clip_end[command.motion.clip_id[command.start_frame]]


class TransitionRecorder(RecorderTerm):
    """Publish actual pre/post tensors until the next step; optionally retain them as episodes.

    An exported episode's end is also a boundary, including explicit resets that happen after a
    transition was retained. Online consumers additionally check adjacent state/step continuity.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motion = env.command_manager.get_term("motion")
        self.robot = self.motion.robot
        state_dim = self.motion.mdp.state_dim
        self.latest = {
            "s": torch.empty(self.num_envs, state_dim, device=self.device),
            "s1": torch.empty(self.num_envs, state_dim, device=self.device),
            "a": torch.empty(self.num_envs, 29, device=self.device),
            "a_prev": torch.empty(self.num_envs, 29, device=self.device),
            "xi": torch.empty_like(self.motion.xi),
            "f": torch.empty(self.num_envs, dtype=torch.long, device=self.device),
            "ep_step": torch.empty(self.num_envs, dtype=torch.int32, device=self.device),
            "r": torch.empty(self.num_envs, device=self.device),
            "done": torch.empty(self.num_envs, dtype=torch.bool, device=self.device),
            "term": torch.empty(self.num_envs, dtype=torch.bool, device=self.device),
        }
        self._has_transition = False

    def _capture_state(self, target):
        data = self.robot.data
        target[:, :7].copy_(data.root_link_pose_w.torch)
        target[:, :3].sub_(self.motion.origins)
        target[:, 7:13].copy_(data.root_link_vel_w.torch)
        target[:, 13:42].copy_(data.joint_pos.torch)
        target[:, 42:71].copy_(data.joint_vel.torch)
        if self.motion.object is not None:
            pose, velocity = self.motion.object_pose_velocity()
            target[:, 71:78].copy_(pose)
            target[:, 71:74].sub_(self.motion.origins)
            target[:, 78:84].copy_(velocity)

    def record_pre_step(self):
        self._capture_state(self.latest["s"])
        self.latest["a"].copy_(self._env.action_manager.action)
        self.latest["a_prev"].copy_(self._env.action_manager.prev_action)
        self.latest["xi"].copy_(self.motion.xi)
        self.latest["f"].copy_(self.motion.frame)
        self.latest["ep_step"].copy_(self._env.episode_length_buf)
        self._has_transition = True
        return None, None

    def record_post_step(self):
        self._capture_state(self.latest["s1"])
        self.latest["r"].copy_(self._env.reward_buf)
        self.latest["done"].copy_(self._env.reset_buf)
        self.latest["term"].copy_(self._env.reset_terminated)
        return ("transition", self.latest) if self.cfg.record_to_episodes else (None, None)

    def record_pre_reset(self, env_ids):
        if self._has_transition:
            self.latest["done"][slice(None) if env_ids is None else env_ids] = True
        return None, None
