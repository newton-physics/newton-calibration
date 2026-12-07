# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Portions derived from SuperMimic (MIT), Copyright (c) 2026 ETH Zurich, Chong Zhang.
# See docs/licenses/dependencies/supermimic-license.txt.

"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities. A task with a manipulated object
appends ``(op, oR, ov, ow)``: the object's position, rotation matrix and world velocities.
"""

from __future__ import annotations

import math

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat

from .kinematics import G1Kinematics, mat_from_6d, mat_to_6d, rot_angle_sq, yaw_mat
from .motion import MotionLib

STATE_DIM = 71
"""Robot state channels: pelvis position, quaternion (x, y, z, w), world linear/angular velocity, joints."""
OBJECT_DIM = 3 + 4 + 3 + 3
"""Object state channels that follow the robot's: position, quaternion, world linear/angular velocity."""
OBS_DIM = 29 + 29 + 3 + 3 + 29 + 6
OBJECT_OBS_DIM = 3 + 6 + 3 + 3
"""Object observation: offset, 6D rotation and velocities in the robot's heading frame."""
XI_DIM = 36
"""Simulation context: friction scale, 29 joint offsets, torso centre-of-mass shift, and the manipulated object's
extents [m] (zero without an object set)."""
NUM_J = 29
DEPTH_SHAPE = (48, 64)
"""Rows and columns of the egocentric depth image."""
DEPTH_MAX = 3.0
"""Depth [m] beyond which the image is clipped."""

MAX_REWARD_RATE = 5.0
"""Sum of the tracking reward weights without an object; :attr:`TrackingObjective.max_reward_rate` adds the object's."""


def state_dim(with_object: bool) -> int:
    return STATE_DIM + OBJECT_DIM * bool(with_object)


def obs_dim(with_object: bool) -> int:
    return OBS_DIM + OBJECT_OBS_DIM * bool(with_object)


@configclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    # Object tracking terms, used when the motion library carries an object trajectory.
    object_pos_std: float = 0.2
    object_ori_std: float = 0.5
    object_vel_std: float = 0.5
    w_object_pos: float = 1.0
    w_object_ori: float = 0.5
    w_object_vel: float = 0.5
    # Optional object terms, off by default.
    hand_object_std: float = 0.1
    w_hand_object: float = 0.0
    """Weight of the wrist-to-object term: each wrist's offset to the object centre against the reference's."""
    hand_pos_std: float = 0.08
    w_hand_pos: float = 0.0
    """Weight of a tight kernel on the two wrists' positions against the reference (anchored like the bodies). It
    needs the robot's state only, so its gradient does not depend on how well the object is predicted."""
    object_pos_wide_std: float = 0.6
    w_object_pos_wide: float = 0.0
    """Weight of a second, wide kernel on the object position error; it keeps a gradient far from the reference."""


def unflatten_state(x: torch.Tensor):
    """``(p, R, v, w, q, qd)`` of a robot state, plus ``(op, oR, ov, ow)`` when the object channels follow."""
    S = (x[..., 0:3], matrix_from_quat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:42], x[..., 42:71])
    if x.shape[-1] == STATE_DIM:
        return S
    return (*S, x[..., 71:74], matrix_from_quat(x[..., 74:78]), x[..., 78:81], x[..., 81:84])


def object_features(S) -> torch.Tensor:
    """Object offset, 6D rotation and velocities in the robot's heading frame at the pelvis."""
    p, R, op, oR, ov, ow = S[0], S[1], S[6], S[7], S[8], S[9]
    Ht = yaw_mat(R).transpose(-1, -2)
    return torch.cat(
        (
            (Ht @ (op - p).unsqueeze(-1)).squeeze(-1),
            mat_to_6d(Ht @ oR),
            (Ht @ ov.unsqueeze(-1)).squeeze(-1),
            (Ht @ ow.unsqueeze(-1)).squeeze(-1),
        ),
        -1,
    )


def object_from_features(p, R, features):
    """Inverse of :func:`object_features`: the object ``(op, oR, ov, ow)`` from its offset, 6D rotation and
    velocities in the heading frame of a robot at position ``p`` with rotation ``R``."""
    H = yaw_mat(R)
    offset, rotation, velocity, spin = features.split((3, 6, 3, 3), -1)
    return (
        p + (H @ offset.unsqueeze(-1)).squeeze(-1),
        H @ mat_from_6d(rotation),
        (H @ velocity.unsqueeze(-1)).squeeze(-1),
        (H @ spin.unsqueeze(-1)).squeeze(-1),
    )


class TrackingObjective:
    def __init__(
        self,
        kin: G1Kinematics,
        motion: MotionLib,
        default_q: torch.Tensor,
        cfg: RewardCfg | None = None,
        observe_object: bool = True,
        terrain=None,
        observe_height_map: bool = False,
    ):
        self.kin, self.motion, self.cfg = kin, motion, cfg if cfg is not None else RewardCfg()
        self.terrain = terrain
        # A policy without a visual model may read the true height map around its root.
        self.observe_height_map = terrain is not None and observe_height_map
        """Height rasters of the clips' terrains (:class:`~.terrain.TerrainField`), or ``None`` on flat ground."""
        cfg = self.cfg
        self.default_q = default_q
        self.with_object = motion.has_object
        # A vision policy does not observe the object's state: the reward and the critic still use it.
        self.observe_object = self.with_object and observe_object
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        # Wrists among the tracked bodies, which is what the forward kinematics and the motion library return.
        tracked = [kin.body_names[i] for i in kin.tracked_idx]
        self.hand_ids = [tracked.index(name) for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")]

    @property
    def max_reward_rate(self) -> float:
        c = self.cfg
        object_weights = c.w_object_pos + c.w_object_ori + c.w_object_vel + c.w_hand_object + c.w_object_pos_wide
        return MAX_REWARD_RATE + c.w_hand_pos + (object_weights if self.with_object else 0.0)

    @property
    def state_dim(self) -> int:
        return state_dim(self.with_object)

    @property
    def obs_dim(self) -> int:
        return obs_dim(self.observe_object) + (self.terrain.dim if self.observe_height_map else 0)

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation, + the object)."""
        p, R, v, w, q, qd = S[:6]
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        if self.motion.goal_mode == "command":
            # A commanded policy is not told the reference: the channels stay, holding the identity.
            rel = mat_to_6d(torch.eye(3, device=q.device)).expand(*q.shape[:-1], -1)
        else:
            rel = mat_to_6d(Rt @ self.motion.root_R[f])
        o = torch.cat((q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel), -1)
        if self.observe_height_map:
            o = torch.cat((o, self.terrain.height_map(p, R, self.motion.clip_id[f])[0]), -1)
        return torch.cat((o, object_features(S)), -1) if len(S) > 6 and self.observe_object else o

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False):
        """Reward rate comparing S with reference frame f; the caller applies its step duration."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (
            (dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        )
        ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        if c.w_hand_pos:
            e_hand = ((ref_bp - bp)[..., self.hand_ids, :] ** 2).sum(-1).mean(-1)
            r_track = r_track + c.w_hand_pos * torch.exp(-e_hand / c.hand_pos_std**2)
        extra = {}
        if len(S) > 6:
            # The reference object is re-anchored to the robot's root like the bodies, so the terms reward carrying
            # the object where the human carried it relative to themselves.
            op, oR, ov = S[6], S[7], S[8]
            ref_op = anchor + (dR @ (m.obj_p[f] - rp).unsqueeze(-1)).squeeze(-1)
            e_op = ((ref_op - op) ** 2).sum(-1)
            e_oo = rot_angle_sq(dR @ m.obj_R[f], oR)
            e_ov = ((m.obj_v[f] - ov) ** 2).sum(-1)
            r_track = r_track + (
                c.w_object_pos * torch.exp(-e_op / c.object_pos_std**2)
                + c.w_object_ori * torch.exp(-e_oo / c.object_ori_std**2)
                + c.w_object_vel * torch.exp(-e_ov / c.object_vel_std**2)
            )
            if c.w_hand_object:
                # Each wrist's offset to the object centre, in the heading frame, against the reference's.
                Ht, rHt = yaw_mat(R).transpose(-1, -2), yaw_mat(rR).transpose(-1, -2)
                offset = op.unsqueeze(-2) - bp[..., self.hand_ids, :]
                ref_offset = m.obj_p[f].unsqueeze(-2) - m.body_p[f][..., self.hand_ids, :]
                e_ho = (Ht.unsqueeze(-3) @ offset.unsqueeze(-1) - rHt.unsqueeze(-3) @ ref_offset.unsqueeze(-1)).squeeze(-1)
                r_track = r_track + c.w_hand_object * torch.exp(-(e_ho**2).sum(-1).mean(-1) / c.hand_object_std**2)
            if c.w_object_pos_wide:
                r_track = r_track + c.w_object_pos_wide * torch.exp(-e_op / c.object_pos_wide_std**2)
            extra = {"e_object_pos": e_op, "e_object_ori": e_oo}
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim
        if terms:
            return r, {
                "track": r_track,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
                **extra,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (
            1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt)
        )
        return 1 - alive

    # ---------------- analytic depth image of the terrain ----------------
    CAMERA_OFFSET = (0.0576235, 0.01753, 0.42987)
    """The depth camera on the torso (see ``depth_camera_cfg``): position in the torso frame; pitched down by
    ``CAMERA_PITCH`` [rad]."""
    CAMERA_PITCH = 0.83072
    CAMERA_FOCAL = 0.5 / 0.94896
    """Focal length as a share of the image width: 87 degrees of horizontal field of view."""

    def terrain_depth(self, S, f, shape=DEPTH_SHAPE) -> torch.Tensor:
        """Depth image of the clip's terrain alone from the robot's camera, computed from the height raster (no
        renderer, so the same image exists in the simulator and in imagination), shape (B, rows, columns)."""
        p, R, v, w, q, qd = S[:6]
        positions, rotations = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)[:2]
        torso = self.kin.body_names.index("torso_link")
        c, s = math.cos(self.CAMERA_PITCH), math.sin(self.CAMERA_PITCH)
        pitch = p.new_tensor(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))
        rotation = rotations[:, torso] @ pitch
        position = positions[:, torso] + (rotations[:, torso] @ p.new_tensor(self.CAMERA_OFFSET).unsqueeze(-1)).squeeze(-1)
        return self.terrain.depth_image(self.motion.clip_id[f], position, rotation, shape, self.CAMERA_FOCAL * shape[1], DEPTH_MAX)
