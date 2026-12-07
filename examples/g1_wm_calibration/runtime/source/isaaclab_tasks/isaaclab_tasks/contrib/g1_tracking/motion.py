# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Portions derived from SuperMimic (MIT), Copyright (c) 2026 ETH Zurich, Chong Zhang.
# See docs/licenses/dependencies/supermimic-license.txt.

"""G1 reference motions resampled to 50 Hz, with bounded-memory FK construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from isaaclab.utils.math import matrix_from_quat

from .kinematics import G1Kinematics, mat_to_6d, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
GOAL_FRAME_DIM = 73
"""Goal channels per future frame: root offset, 6D rotation, local velocities, joint positions and velocities."""
OBJECT_GOAL_DIM = 3 + 6 + 3 + 3
COMMAND_DIM = 3
"""Velocity command of ``goal_mode="command"``: forward and leftward speed in the heading frame, yaw rate."""
"""Goal channels per future frame for the object: offset, 6D rotation and velocities in the reference heading frame."""


def _resample_frames(T_src: int, src_fps: float):
    """Source frame index and interpolation weight of every control-rate frame."""
    dur = (T_src - 1) / src_fps
    n = int(np.floor(dur / CONTROL_DT)) + 1
    if n < 2:
        raise ValueError("Motion is shorter than one control transition.")
    t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
    i0 = torch.clamp(t.floor().long(), max=T_src - 2)
    return i0, (t - i0.float()).clamp(0, 1)


def _slerp(q0: torch.Tensor, q1: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Batched shortest-arc SLERP; the native helper accepts a single interpolation pair."""
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    theta = torch.acos(dot.abs().clamp(max=1.0))
    sine = torch.sin(theta)
    w0 = torch.where(sine < 1e-6, 1 - weight, torch.sin((1 - weight) * theta) / (sine + 1e-12))
    w1 = torch.where(sine < 1e-6, weight, torch.sin(weight * theta) / (sine + 1e-12))
    return F.normalize(w0 * q0 + w1 * q1, dim=-1)


def resample_motion(raw: torch.Tensor, src_fps: float):
    """Resample metric/xyzw/radian G1 poses to the control rate using shortest-arc SLERP."""
    p, quat, j = raw[:, :3], raw[:, 3:7], raw[:, 7:36]
    i0, a = _resample_frames(raw.shape[0], src_fps)
    p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
    j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
    return p, _slerp(quat[i0], quat[i0 + 1], a[:, None]), j


def resample_pose(p: torch.Tensor, quat: torch.Tensor, src_fps: float):
    """Resample a metric/xyzw pose trajectory to the control rate."""
    i0, a = _resample_frames(p.shape[0], src_fps)
    return p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None], _slerp(quat[i0], quat[i0 + 1], a[:, None])


def _angular_velocity(R: torch.Tensor) -> torch.Tensor:
    """World angular velocity by central differences of rotations."""
    w = torch.zeros(R.shape[0], 3, dtype=R.dtype)
    w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
    w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
    w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
    return w


class MotionLib:
    def __init__(
        self,
        path: str,
        kin: G1Kinematics,
        device: str,
        src_fps: float = 30.0,
        object_dir: str | None = None,
        goal_object: bool = True,
        goal_mode: str = "reference",
        object_keys: list[str] | None = None,
        segment_file: str | None = None,
        velocity_tasks: list[str] | None = None,
    ):
        """``object_dir`` holds one ``<clip>.npz`` per motion with the object's ``pos`` (T, 3) and ``quat_xyzw`` (T, 4)
        at the motion's frame rate; the library then carries the object's reference trajectory as well, and the goal
        does too unless ``goal_object`` is false. With ``object_keys`` the clips use different objects: each file names
        its own as ``<source>_<object>``, which must be one of the keys, and ``clip_object`` holds its index.
        ``segment_file`` (JSON, ``clips: {name: {task: [start s, end s]}}`` with tasks in ``order``) keeps only the
        clips it lists and labels every frame with its task; ``goal_mode="command"`` then adds the task to its velocity command."""
        if not np.isfinite(src_fps) or src_fps <= 0:
            raise ValueError("Source frame rate must be finite and positive.")
        files = sorted((*Path(path).rglob("*.csv"), *Path(path).rglob("*.npy")))
        if not files:
            raise ValueError(f"No motion CSV/NumPy files found in {path}.")
        self.device = device
        segments = None
        if segment_file is not None:
            import json  # noqa: PLC0415

            with open(segment_file) as handle:
                segments = json.load(handle)
            files = [f for f in files if f.relative_to(path).with_suffix("").as_posix() in segments["clips"]]
            if not files:
                raise ValueError(f"No motion of {path} is listed in {segment_file}.")
        self.names = [f.relative_to(path).with_suffix("").as_posix() for f in files]
        if len(set(self.names)) != len(self.names):
            raise ValueError("Motion names must be unique across CSV and NumPy files.")
        self.has_object = object_dir is not None
        self.goal_object = self.has_object and goal_object
        self.goal_dim = GOAL_FRAME_DIM + OBJECT_GOAL_DIM * self.goal_object
        if goal_mode not in ("reference", "phase", "command"):
            raise ValueError("goal_mode is reference, phase or command.")
        # ``phase``: the goal names the clip and how far along it is, and nothing of the motion itself, so the
        # reference guides the policy through the reward alone.
        self.goal_mode = goal_mode
        if goal_mode == "phase":
            self.goal_dim = 1 + len(self.names)
        # ``command``: the goal is a velocity command and the task's one-hot, nothing of the reference motion.
        # Without a ``segment_file`` there are no tasks and the goal is the velocity command alone.
        self.num_tasks = len(segments["order"]) if segments is not None else 0
        if goal_mode == "command":
            self.goal_dim = COMMAND_DIM + self.num_tasks
        ps, qs, js, ops, oqs, kinds = [], [], [], [], [], []
        lens = []
        for f, name in zip(files, self.names, strict=True):
            raw = torch.tensor(
                np.load(f, allow_pickle=False) if f.suffix == ".npy" else np.loadtxt(f, delimiter=","),
                dtype=torch.float32,
            )
            if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] != 36:
                raise ValueError(f"Motion {f} must contain at least two 36-channel frames.")
            if not torch.isfinite(raw).all() or (raw[:, 3:7].norm(dim=-1) < 1e-6).any():
                raise ValueError(f"Motion {f} contains nonfinite values or invalid quaternions.")
            if src_fps == 1.0 / CONTROL_DT:
                p, quat, j = raw[:, :3], F.normalize(raw[:, 3:7], dim=-1), raw[:, 7:]
            else:
                p, quat, j = resample_motion(raw, src_fps)
            n = len(p)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
            if self.has_object:
                data = np.load(Path(object_dir) / f"{name}.npz", allow_pickle=False)
                op, oq = (torch.tensor(data[key], dtype=torch.float32) for key in ("pos", "quat_xyzw"))
                if op.shape != (raw.shape[0], 3) or oq.shape != (raw.shape[0], 4) or not torch.isfinite(op).all():
                    raise ValueError(f"Object trajectory {name} must match the motion's frames.")
                if src_fps == 1.0 / CONTROL_DT:
                    oq = F.normalize(oq, dim=-1)
                else:
                    op, oq = resample_pose(op, oq, src_fps)
                ops.append(op), oqs.append(oq)
                kinds.append(object_keys.index(f"{data['source']}_{data['object']}") if object_keys else 0)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(
            torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0
        ).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = matrix_from_quat(quat)
            v = torch.gradient(p, spacing=CONTROL_DT, dim=0)[0]
            qd = torch.gradient(j, spacing=CONTROL_DT, dim=0)[0]
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(_angular_velocity(R))
            jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        if self.has_object:
            obj_R = [matrix_from_quat(oq) for oq in oqs]
            self.obj_p, self.obj_R = cat(ops), cat(obj_R)
            self.obj_v = cat([torch.gradient(op, spacing=CONTROL_DT, dim=0)[0] for op in ops])
            self.obj_w = cat([_angular_velocity(R) for R in obj_R])
            # Frames at which the reference object lies still at its clip's lowest height: nobody is holding it.
            low = cat([op[:, 2] - op[:, 2].min() for op in ops])
            self.obj_rest = (low < 0.02) & (self.obj_v.norm(dim=-1) < 0.05)
            self.clip_object = torch.tensor(kinds, device=device)
        with torch.no_grad():
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(
                    self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e]
                )
                if s == 0:
                    self.body_p, self.body_R, self.body_v, self.body_w = (
                        value.new_empty((self.num_frames, *value.shape[1:])) for value in out
                    )
                for destination, value in zip((self.body_p, self.body_R, self.body_v, self.body_w), out, strict=True):
                    destination[s:e].copy_(value)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        if segments is not None:
            # Per frame: the task (index in ``order``) and the velocity command, the reference root's velocity in
            # its heading frame (x forward, y left) and yaw rate, a 0.5 s moving average within the clip. The first
            # third of a second repeats the value that follows it: clips may start with a jump of the root.
            tasks, commands = [], []
            window, lead = int(round(0.5 / CONTROL_DT)) | 1, int(round(1 / 3 / CONTROL_DT))
            for name, start, n in zip(self.names, self.clip_start.tolist(), lens, strict=True):
                t = torch.arange(n) * CONTROL_DT
                task = torch.full((n,), self.num_tasks - 1, dtype=torch.long)
                for index, key in reversed(list(enumerate(segments["order"]))):
                    begin, end = segments["clips"][name][key]
                    task[(t >= begin) & (t < end)] = index
                tasks.append(task)
                rows = slice(start, start + n)
                Ht = yaw_mat(self.root_R[rows]).transpose(-1, -2)
                local = (Ht @ self.root_v[rows].unsqueeze(-1)).squeeze(-1)
                raw = torch.cat((local[:, :2], self.root_w[rows][:, 2:3]), -1).cpu()
                padded = torch.cat((raw[:1].expand(window // 2, -1), raw, raw[-1:].expand(window // 2, -1)))
                smooth = padded.unfold(0, window, 1).mean(-1)
                smooth[: min(lead, n - 1)] = smooth[min(lead, n - 1)]
                commands.append(smooth)
            self.task = torch.cat(tasks).to(device)
            self.velocity_command = torch.cat(commands).to(device)
            if velocity_tasks is not None:
                # Only these tasks are given a velocity: in the others the command reads zero and the policy has
                # to find its own way (to the object, by sight).
                given = torch.tensor([key in velocity_tasks for key in segments["order"]], device=device)
                self.velocity_command = self.velocity_command * given[self.task].unsqueeze(-1)
        elif goal_mode == "command":
            # The reference root's velocity in its heading frame and yaw rate, averaged over the coming half
            # second of the clip.
            Ht = yaw_mat(self.root_R).transpose(-1, -2)
            planar = (Ht @ self.root_v.unsqueeze(-1)).squeeze(-1)
            rate = torch.cat((planar[:, :2], self.root_w[:, 2:3]), -1)
            total = torch.cat((torch.zeros_like(rate[:1]), rate.cumsum(0)))
            frames = torch.arange(self.num_frames, device=device)
            last = torch.minimum(frames + int(round(0.5 / CONTROL_DT)), self.clip_end[self.clip_id]) + 1
            self.velocity_command = (total[last] - total[frames]) / (last - frames).unsqueeze(-1)
        # 1 s bins
        bin_clip, bin_start, frame_bins = [], [], []
        frame_offset = 0
        for c in range(len(lens)):
            nb = (lens[c] - 2) // BIN_FRAMES + 1
            frame_bins.append((torch.arange(lens[c]) // BIN_FRAMES).clamp_max(nb - 1) + len(bin_start))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(frame_offset + b * BIN_FRAMES)
            frame_offset += lens[c]
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.cat(frame_bins).to(device)

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        if self.goal_mode == "command":
            if not self.num_tasks:
                return self.velocity_command[fut].reshape(f.shape[0], -1)
            return self.command_goal(self.velocity_command[fut], self.task[fut]).reshape(f.shape[0], -1)
        if self.goal_mode == "phase":
            clip = self.clip_id[fut]
            phase = (fut - self.clip_start[clip]).float() / (self.clip_len[clip] - 1).clamp(min=1)
            one_hot = torch.nn.functional.one_hot(clip, len(self.names)).float()
            return torch.cat((phase.unsqueeze(-1), one_hot), -1).reshape(f.shape[0], -1)
        # Beyond the recorded clip, the padded pose is held still rather than continuing at its endpoint velocity.
        recorded = (fut == f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)).unsqueeze(-1)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        rot = mat_to_6d(Ht @ self.root_R[fut])
        feats = torch.cat(
            (
                dp,
                rot,
                self.root_v_local[fut] * recorded,
                self.root_w_local[fut] * recorded,
                self.q[fut],
                self.qd[fut] * (0.1 * recorded),
            ),
            -1,
        )  # (B,K,73)
        if self.goal_object:
            # The object's future poses and velocities in the same heading frame as the root's.
            dop = (Ht @ (self.obj_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
            orot = mat_to_6d(Ht @ self.obj_R[fut])
            ov = (Ht @ self.obj_v[fut].unsqueeze(-1)).squeeze(-1) * recorded
            ow = (Ht @ self.obj_w[fut].unsqueeze(-1)).squeeze(-1) * recorded
            feats = torch.cat((feats, dop, orot, ov, ow), -1)  # (B,K,88)
        return feats.reshape(f.shape[0], -1)

    def command_goal(self, velocity: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        """The ``command`` goal of a velocity command (..., 3) and a task index (...)."""
        return torch.cat((velocity, torch.nn.functional.one_hot(task, self.num_tasks).float()), -1)

    def ref_state(self, f: torch.Tensor):
        S = (self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f])
        if self.has_object:
            return (*S, self.obj_p[f], self.obj_R[f], self.obj_v[f], self.obj_w[f])
        return S
